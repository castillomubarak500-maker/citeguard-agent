"""
CiteGuard Core Engine — Live Academic Citation Auditor, Hallucination Detector & Paper Radar.

Zero paid LLM keys required. Queries three free, authoritative live scholarly APIs in parallel:
- Crossref REST API (DOI resolution, bibliographic verification, publisher/retraction metadata)
- OpenAlex API (live citation counts, open-access PDF links, retraction flags, related works)
- arXiv Atom API (direct arXiv ID resolution and latest preprints)

Pure Python stdlib + `requests` only, so the exact same engine powers both:
1. Local / cloud uAgents (`agent.py`)
2. Agentverse Hosted Agents (`agentverse_hosted.py`)
"""

from __future__ import annotations

import json
import math
import os
import re
import time
import urllib.parse
import xml.etree.ElementTree as ET
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor, as_completed
from difflib import SequenceMatcher
from typing import Any, Callable, Optional

import requests

AGENT_BRAND = "CiteGuard"
USER_AGENT = "CiteGuard/1.0 (MerryShipmas Fetch.ai Specialist; mailto:citeguard@merryshipmas.dev)"
MAILTO = "citeguard@merryshipmas.dev"
HTTP_HEADERS = {"User-Agent": USER_AGENT, "Accept": "application/json"}
ARXIV_HEADERS = {"User-Agent": USER_AGENT, "Accept": "application/atom+xml"}

REQUEST_TIMEOUT = (2.5, 5.0)
TOTAL_API_BUDGET = 9.5


def _openalex_params(extra: dict[str, Any]) -> dict[str, Any]:
    params = dict(extra)
    params["mailto"] = MAILTO
    api_key = os.getenv("OPENALEX_API_KEY", "").strip()
    if api_key:
        params["api_key"] = api_key
    return params

DOI_RE = re.compile(r"\b(10\.\d{4,9}/[^\s,;\"'<>)\]]+)", re.IGNORECASE)
ARXIV_RE = re.compile(r"(?:arxiv[:\s/]*)?(\d{4}\.\d{4,5})(?:v\d+)?\b", re.IGNORECASE)
YEAR_RE = re.compile(r"\b(19[5-9]\d|20[0-2]\d)\b")

KNOWN_VENUES = (
    "nature",
    "science",
    "cell",
    "lancet",
    "pnas",
    "neurips",
    "nips",
    "icml",
    "iclr",
    "cvpr",
    "iccv",
    "eccv",
    "acl",
    "emnlp",
    "aaai",
    "ijcai",
    "ieee",
    "acm",
    "jama",
    "nejm",
    "arxiv",
)

STOPWORDS = {
    "a", "an", "the", "of", "in", "on", "for", "to", "and", "or", "with", "via",
    "from", "by", "at", "as", "is", "are", "be", "into", "using", "based", "towards",
    "verify", "check", "audit", "citation", "cite", "paper", "doi", "arxiv", "please",
    "this", "reference", "ref", "find", "search", "latest", "recent", "papers", "about",
}

DEMO_PROMPTS = {
    "demo": "10.1038/nature14539 Deep learning, LeCun, Bengio, Hinton, Nature 2015",
    "demo-real": "10.1038/nature14539 Deep learning, LeCun, Bengio, Hinton, Nature 2015",
    "demo-fake": (
        "Quantum Photonic Neural Chips for 6G Interconnects, J. Smith et al., "
        "Nature 2025, doi:10.1038/s41586-025-99999-x"
    ),
    "demo-broken": (
        "Quantum Photonic Neural Chips for 6G Interconnects, J. Smith et al., "
        "Nature 2025, doi:10.1038/s41586-025-99999-x"
    ),
    "demo-mismatch": "Attention Is All You Need, Vaswani et al., Science 2021",
    "demo-radar": "find agentic AI evaluation benchmarks",
}

# Bounded in-memory session store (used locally and as fast cache alongside ctx.storage)
_MAX_SESSIONS = 256
_SESSION_TTL = 1800.0
_SESSION_CACHE: OrderedDict[str, tuple[float, dict[str, Any]]] = OrderedDict()


def save_sender_state(
    sender: str,
    items: list[dict[str, Any]],
    storage_setter: Optional[Callable[[str, str], None]] = None,
) -> None:
    if not sender or not items:
        return
    compact = [
        {
            "title": it.get("title", ""),
            "authors": it.get("authors", [])[:6],
            "year": it.get("year"),
            "venue": it.get("venue", ""),
            "doi": it.get("doi", ""),
            "arxiv_id": it.get("arxiv_id", ""),
            "url": it.get("url", ""),
            "pdf_url": it.get("pdf_url", ""),
            "cited_by": it.get("cited_by"),
            "is_retracted": bool(it.get("is_retracted", False)),
            "openalex_id": it.get("openalex_id", ""),
            "source": it.get("source", ""),
        }
        for it in items[:5]
    ]
    payload = {"ts": time.time(), "items": compact}
    _SESSION_CACHE[sender] = (time.monotonic(), payload)
    _SESSION_CACHE.move_to_end(sender)
    while len(_SESSION_CACHE) > _MAX_SESSIONS:
        _SESSION_CACHE.popitem(last=False)
    if storage_setter is not None:
        try:
            storage_setter(f"cg_state:{sender}", json.dumps(compact))
        except Exception:
            pass


def load_sender_state(
    sender: str,
    storage_getter: Optional[Callable[[str], Any]] = None,
) -> list[dict[str, Any]]:
    if not sender:
        return []
    entry = _SESSION_CACHE.get(sender)
    if entry:
        ts, payload = entry
        if time.monotonic() - ts <= _SESSION_TTL:
            _SESSION_CACHE.move_to_end(sender)
            return list(payload.get("items") or [])
        _SESSION_CACHE.pop(sender, None)
    if storage_getter is not None:
        try:
            raw = storage_getter(f"cg_state:{sender}")
            if isinstance(raw, str) and raw.strip():
                data = json.loads(raw)
                if isinstance(data, list):
                    return data
            elif isinstance(raw, list):
                return raw
        except Exception:
            pass
    return []


def clear_sender_state() -> None:
    _SESSION_CACHE.clear()


def _normalize_text(text: str) -> str:
    cleaned = re.sub(r"[^a-z0-9\s]", " ", (text or "").lower())
    return re.sub(r"\s+", " ", cleaned).strip()


def _significant_tokens(text: str) -> set[str]:
    return {tok for tok in _normalize_text(text).split() if len(tok) > 1 and tok not in STOPWORDS}


def title_similarity(query_title: str, candidate_title: str) -> float:
    a = _normalize_text(query_title)
    b = _normalize_text(candidate_title)
    if not a or not b:
        return 0.0
    if a == b:
        return 1.0
    seq_ratio = SequenceMatcher(None, a, b).ratio()
    tok_a = _significant_tokens(a)
    tok_b = _significant_tokens(b)
    if not tok_a or not tok_b:
        return seq_ratio
    inter = len(tok_a & tok_b)
    jaccard = inter / len(tok_a | tok_b)
    containment = inter / min(len(tok_a), len(tok_b))
    # Weighted blend rewards exact substring titles while penalizing spurious single-word overlaps
    if min(len(tok_a), len(tok_b)) >= 3 and containment >= 0.85:
        return max(seq_ratio, 0.78 * containment + 0.22 * jaccard)
    return 0.55 * seq_ratio + 0.45 * jaccard


def _clean_doi(raw: str) -> str:
    return raw.strip().rstrip(".,;:)]}>'\"")


def parse_citation_query(raw_text: str) -> dict[str, Any]:
    text = (raw_text or "").strip()
    doi_match = DOI_RE.search(text)
    doi = _clean_doi(doi_match.group(1)) if doi_match else ""

    arxiv_id = ""
    if not doi:
        am = ARXIV_RE.search(text)
        if am:
            arxiv_id = am.group(1)

    years = [int(y) for y in YEAR_RE.findall(text)]
    # Ignore years embedded inside arXiv IDs or DOIs when extracting claimed publication year
    year_scan = text
    if doi:
        year_scan = year_scan.replace(doi, " ")
    if arxiv_id:
        year_scan = year_scan.replace(arxiv_id, " ")
    claimed_years = [int(y) for y in YEAR_RE.findall(year_scan)]
    claimed_year = claimed_years[-1] if claimed_years else (years[-1] if years and not doi and not arxiv_id else None)

    lowered = text.lower()
    claimed_venues = [v for v in KNOWN_VENUES if re.search(rf"\b{re.escape(v)}\b", lowered)]

    # Extract quoted title if present
    quoted = re.search(r"[\"“”']([^\"“”']{6,200})[\"“”']", text)
    search_title = ""
    if quoted:
        search_title = quoted.group(1).strip()
    else:
        # Strip leading command words, DOI/arXiv tokens, and trailing author/year clauses
        stripped = re.sub(
            r"^(?:verify|check|audit|validate|lookup|cite|citation|ref|reference|核查|验证|检查|查一下)\s*[:：\-]?\s*",
            "",
            text,
            flags=re.IGNORECASE,
        )
        if doi:
            stripped = re.sub(r"(?:https?://(?:dx\.)?doi\.org/|doi\s*[:：]\s*)?" + re.escape(doi), " ", stripped, flags=re.IGNORECASE)
        if arxiv_id:
            stripped = re.sub(r"(?:arxiv\s*[:：/]?\s*)?" + re.escape(arxiv_id) + r"(?:v\d+)?", " ", stripped, flags=re.IGNORECASE)
        # Split on comma/period if the first segment looks like a full title
        parts = [p.strip() for p in re.split(r"[,;\n]+", stripped) if p.strip()]
        if parts:
            # Drop segments that are pure author "et al." or pure year/venue
            title_candidates = [
                p for p in parts
                if not re.search(r"\bet\s+al\.?\b", p, re.IGNORECASE)
                and not re.fullmatch(r"(?:19|20)\d{2}", p)
                and len(p.split()) >= 2
            ]
            search_title = title_candidates[0] if title_candidates else parts[0]
        else:
            search_title = stripped.strip()
        # Trim trailing "(2017)" or venue/year tail if single comma-less string
        search_title = re.sub(r"\s*\((?:19|20)\d{2}\)\s*$", "", search_title).strip()

    # Extract claimed author surname hints (e.g., "Vaswani et al.", "LeCun, Bengio", "J. Smith et al.")
    claimed_authors: list[str] = []
    et_al = re.search(r"([A-Z][a-zA-Z\-]{2,20})\s+et\s+al\.?", text)
    if et_al:
        claimed_authors.append(et_al.group(1))
    else:
        # Check short comma-separated tokens after the title for surnames
        after_title = text.replace(search_title, " ", 1) if search_title else text
        for seg in re.split(r"[,;&]+", after_title):
            seg_c = re.sub(r"\b(?:19|20)\d{2}\b", "", seg).strip()
            seg_c = re.sub(r"\b(?:doi|arxiv|et|al|verify|check|audit)\b.*", "", seg_c, flags=re.IGNORECASE).strip()
            tokens = [t for t in re.findall(r"[A-Za-z][A-Za-z\-]{2,20}", seg_c) if t.lower() not in KNOWN_VENUES and t.lower() not in STOPWORDS]
            if 1 <= len(tokens) <= 2:
                claimed_authors.append(tokens[-1])

    # Deduplicate author hints
    seen_a: set[str] = set()
    dedup_authors: list[str] = []
    for a in claimed_authors:
        al = a.lower()
        if al not in seen_a and al not in _normalize_text(search_title).split():
            seen_a.add(al)
            dedup_authors.append(a)

    return {
        "raw": text,
        "doi": doi,
        "arxiv_id": arxiv_id,
        "title": search_title.strip(),
        "claimed_year": claimed_year,
        "claimed_venues": claimed_venues,
        "claimed_authors": dedup_authors[:4],
    }


def _normalize_crossref_work(item: dict[str, Any]) -> dict[str, Any]:
    titles = item.get("title") or []
    title = titles[0].strip() if titles else ""
    authors: list[str] = []
    for a in (item.get("author") or [])[:8]:
        given = (a.get("given") or "").strip()
        family = (a.get("family") or "").strip()
        full = f"{given} {family}".strip() or (a.get("name") or "").strip()
        if full:
            authors.append(full)
    year = None
    for field in ("published-print", "published-online", "issued", "created"):
        parts = ((item.get(field) or {}).get("date-parts") or [[]])[0]
        if parts and isinstance(parts[0], int):
            year = parts[0]
            break
    containers = item.get("container-title") or []
    venue = containers[0].strip() if containers else (item.get("publisher") or "").strip()
    doi = (item.get("DOI") or "").strip()
    url = (item.get("URL") or (f"https://doi.org/{doi}" if doi else "")).strip()
    pdf_url = ""
    for link in item.get("link") or []:
        if "pdf" in (link.get("content-type") or "").lower() and link.get("URL"):
            pdf_url = link["URL"]
            break
    is_retracted = False
    for upd in item.get("update-to") or []:
        if "retract" in (upd.get("type") or "").lower() or "retract" in (upd.get("label") or "").lower():
            is_retracted = True
    if "retracted" in title.lower():
        is_retracted = True
    return {
        "title": title,
        "authors": authors,
        "year": year,
        "venue": venue,
        "doi": doi,
        "arxiv_id": "",
        "url": url,
        "pdf_url": pdf_url,
        "cited_by": item.get("is-referenced-by-count"),
        "is_retracted": is_retracted,
        "openalex_id": "",
        "source": "Crossref",
    }


def _normalize_openalex_work(item: dict[str, Any]) -> dict[str, Any]:
    title = (item.get("display_name") or item.get("title") or "").strip()
    authors: list[str] = []
    for auth in (item.get("authorships") or [])[:8]:
        name = ((auth.get("author") or {}).get("display_name") or "").strip()
        if name:
            authors.append(name)
    year = item.get("publication_year")
    primary_loc = item.get("primary_location") or {}
    source_obj = primary_loc.get("source") or {}
    venue = (source_obj.get("display_name") or "").strip()
    doi_raw = (item.get("doi") or "").strip()
    doi = re.sub(r"^https?://(?:dx\.)?doi\.org/", "", doi_raw, flags=re.IGNORECASE)
    oa = item.get("open_access") or {}
    best_oa = item.get("best_oa_location") or {}
    pdf_url = (best_oa.get("pdf_url") or oa.get("oa_url") or primary_loc.get("pdf_url") or "").strip()
    url = (primary_loc.get("landing_page_url") or (f"https://doi.org/{doi}" if doi else "") or (item.get("id") or "")).strip()
    arxiv_id = ""
    for candidate in (url, pdf_url, str(item.get("ids") or "")):
        am = ARXIV_RE.search(candidate)
        if am and "arxiv" in candidate.lower():
            arxiv_id = am.group(1)
            break
    return {
        "title": title,
        "authors": authors,
        "year": year,
        "venue": venue,
        "doi": doi,
        "arxiv_id": arxiv_id,
        "url": url,
        "pdf_url": pdf_url,
        "cited_by": item.get("cited_by_count"),
        "is_retracted": bool(item.get("is_retracted", False)),
        "openalex_id": (item.get("id") or "").rsplit("/", 1)[-1],
        "source": "OpenAlex",
    }


def fetch_crossref_doi(doi: str) -> tuple[Optional[dict[str, Any]], int]:
    encoded = urllib.parse.quote(doi, safe="")
    url = f"https://api.crossref.org/works/{encoded}"
    resp = requests.get(url, params={"mailto": MAILTO}, headers=HTTP_HEADERS, timeout=REQUEST_TIMEOUT)
    if resp.status_code == 404:
        return None, 404
    resp.raise_for_status()
    msg = (resp.json() or {}).get("message") or {}
    return _normalize_crossref_work(msg), resp.status_code


def search_crossref(query: str, rows: int = 4, author: str = "") -> list[dict[str, Any]]:
    if not query.strip():
        return []
    url = "https://api.crossref.org/works"
    params: dict[str, Any] = {"rows": rows, "mailto": MAILTO}
    if author:
        params["query.title"] = query[:200]
        params["query.author"] = author[:80]
    else:
        params["query.bibliographic"] = query[:220]
    resp = requests.get(url, params=params, headers=HTTP_HEADERS, timeout=REQUEST_TIMEOUT)
    resp.raise_for_status()
    items = ((resp.json() or {}).get("message") or {}).get("items") or []
    return [_normalize_crossref_work(it) for it in items if it.get("title")]


def fetch_openalex_doi(doi: str) -> tuple[Optional[dict[str, Any]], int]:
    encoded = urllib.parse.quote(f"https://doi.org/{doi}", safe="")
    url = f"https://api.openalex.org/works/{encoded}"
    resp = requests.get(url, params=_openalex_params({}), headers=HTTP_HEADERS, timeout=REQUEST_TIMEOUT)
    if resp.status_code == 404:
        return None, 404
    if resp.status_code == 429:
        return None, 429
    resp.raise_for_status()
    return _normalize_openalex_work(resp.json() or {}), resp.status_code


def search_openalex(
    query: str,
    per_page: int = 5,
    sort: Optional[str] = None,
    title_only: bool = False,
) -> list[dict[str, Any]]:
    if not query.strip():
        return []
    url = "https://api.openalex.org/works"
    cleaned_q = re.sub(r"[,:|]+", " ", query[:220]).strip()
    if title_only:
        raw_params: dict[str, Any] = {
            "filter": f"title.search:{cleaned_q}",
            "sort": sort or "cited_by_count:desc",
            "per-page": per_page,
        }
    else:
        raw_params = {"search": cleaned_q, "per-page": per_page}
        if sort:
            raw_params["sort"] = sort
    resp = requests.get(url, params=_openalex_params(raw_params), headers=HTTP_HEADERS, timeout=REQUEST_TIMEOUT)
    if resp.status_code == 429:
        return []
    resp.raise_for_status()
    results = (resp.json() or {}).get("results") or []
    return [_normalize_openalex_work(it) for it in results if it.get("display_name") or it.get("title")]


def fetch_openalex_related(openalex_id: str, limit: int = 3) -> list[dict[str, Any]]:
    if not openalex_id:
        return []
    url = "https://api.openalex.org/works"
    params = _openalex_params({
        "filter": f"cites:{openalex_id}",
        "sort": "cited_by_count:desc",
        "per-page": limit,
    })
    resp = requests.get(url, params=params, headers=HTTP_HEADERS, timeout=REQUEST_TIMEOUT)
    if resp.status_code == 429:
        return []
    resp.raise_for_status()
    results = (resp.json() or {}).get("results") or []
    return [_normalize_openalex_work(it) for it in results if it.get("display_name") or it.get("title")]


def _parse_arxiv_atom(xml_text: str) -> list[dict[str, Any]]:
    ns = {"atom": "http://www.w3.org/2005/Atom"}
    root = ET.fromstring(xml_text)
    papers: list[dict[str, Any]] = []
    for entry in root.findall("atom:entry", ns):
        title_el = entry.find("atom:title", ns)
        title = re.sub(r"\s+", " ", (title_el.text or "")).strip() if title_el is not None else ""
        if not title:
            continue
        id_el = entry.find("atom:id", ns)
        entry_url = (id_el.text or "").strip() if id_el is not None else ""
        am = ARXIV_RE.search(entry_url)
        arxiv_id = am.group(1) if am else ""
        authors = [
            (a.find("atom:name", ns).text or "").strip()
            for a in entry.findall("atom:author", ns)[:8]
            if a.find("atom:name", ns) is not None and (a.find("atom:name", ns).text or "").strip()
        ]
        pub_el = entry.find("atom:published", ns)
        year = None
        if pub_el is not None and pub_el.text and len(pub_el.text) >= 4:
            try:
                year = int(pub_el.text[:4])
            except ValueError:
                year = None
        pdf_url = f"https://arxiv.org/pdf/{arxiv_id}.pdf" if arxiv_id else ""
        papers.append(
            {
                "title": title,
                "authors": authors,
                "year": year,
                "venue": f"arXiv:{arxiv_id}" if arxiv_id else "arXiv",
                "doi": f"10.48550/arXiv.{arxiv_id}" if arxiv_id else "",
                "arxiv_id": arxiv_id,
                "url": f"https://arxiv.org/abs/{arxiv_id}" if arxiv_id else entry_url,
                "pdf_url": pdf_url,
                "cited_by": None,
                "is_retracted": False,
                "openalex_id": "",
                "source": "arXiv",
            }
        )
    return papers


def fetch_arxiv_id(arxiv_id: str) -> Optional[dict[str, Any]]:
    url = "https://export.arxiv.org/api/query"
    resp = requests.get(url, params={"id_list": arxiv_id}, headers=ARXIV_HEADERS, timeout=REQUEST_TIMEOUT)
    resp.raise_for_status()
    items = _parse_arxiv_atom(resp.text)
    return items[0] if items else None


def search_arxiv(query: str, max_results: int = 3, title_exact: bool = False) -> list[dict[str, Any]]:
    if not query.strip():
        return []
    url = "https://export.arxiv.org/api/query"
    cleaned = re.sub(r"[\"<>]+", " ", query[:160]).strip()
    params = {
        "search_query": f'ti:"{cleaned}"' if title_exact else f"all:{cleaned}",
        "start": 0,
        "max_results": max_results,
        "sortBy": "relevance" if title_exact else "submittedDate",
        "sortOrder": "descending",
    }
    resp = requests.get(url, params=params, headers=ARXIV_HEADERS, timeout=REQUEST_TIMEOUT)
    resp.raise_for_status()
    return _parse_arxiv_atom(resp.text)


def _merge_paper_records(primary: dict[str, Any], secondary: Optional[dict[str, Any]]) -> dict[str, Any]:
    if not secondary:
        return dict(primary)
    merged = dict(primary)
    sources = {s.strip() for s in (merged.get("source") or "").split("+") if s.strip()}
    for s in (secondary.get("source") or "").split("+"):
        if s.strip():
            sources.add(s.strip())
    merged["source"] = " + ".join(sorted(sources))
    if not merged.get("authors") and secondary.get("authors"):
        merged["authors"] = secondary["authors"]
    if not merged.get("year") and secondary.get("year"):
        merged["year"] = secondary["year"]
    if (not merged.get("venue") or merged["venue"].startswith("arXiv")) and secondary.get("venue") and not secondary["venue"].startswith("arXiv"):
        merged["venue"] = secondary["venue"]
    if not merged.get("doi") and secondary.get("doi"):
        merged["doi"] = secondary["doi"]
    if not merged.get("arxiv_id") and secondary.get("arxiv_id"):
        merged["arxiv_id"] = secondary["arxiv_id"]
    if not merged.get("pdf_url") and secondary.get("pdf_url"):
        merged["pdf_url"] = secondary["pdf_url"]
    if not merged.get("url") and secondary.get("url"):
        merged["url"] = secondary["url"]
    if not merged.get("openalex_id") and secondary.get("openalex_id"):
        merged["openalex_id"] = secondary["openalex_id"]
    c1, c2 = merged.get("cited_by"), secondary.get("cited_by")
    if c2 is not None and (c1 is None or c2 > c1):
        merged["cited_by"] = c2
    merged["is_retracted"] = bool(merged.get("is_retracted") or secondary.get("is_retracted"))
    return merged


def format_authors(authors: list[str], limit: int = 3) -> str:
    if not authors:
        return "Unknown authors"
    if len(authors) <= limit:
        return ", ".join(authors)
    return ", ".join(authors[:limit]) + " et al."


def build_bibtex(paper: dict[str, Any]) -> str:
    authors = paper.get("authors") or ["Unknown"]
    first_surname = re.sub(r"[^a-zA-Z0-9]", "", authors[0].split()[-1].lower()) or "ref"
    year = str(paper.get("year") or "nd")
    title = (paper.get("title") or "Untitled").strip()
    title_words = [w for w in re.findall(r"[a-zA-Z0-9]+", title.lower()) if w not in STOPWORDS]
    slug_word = title_words[0] if title_words else "paper"
    cite_key = f"{first_surname}{year}{slug_word}"

    venue = (paper.get("venue") or "").strip()
    is_conf = any(k in venue.lower() for k in ("conference", "proceedings", "neurips", "icml", "iclr", "cvpr", "acl", "symposium", "workshop"))
    entry_type = "inproceedings" if is_conf else "article"
    venue_field = "booktitle" if is_conf else "journal"
    author_str = " and ".join(authors[:10])

    lines = [
        f"@{entry_type}{{{cite_key},",
        f"  title   = {{{title}}},",
        f"  author  = {{{author_str}}},",
    ]
    if venue:
        lines.append(f"  {venue_field} = {{{venue}}},")
    if paper.get("year"):
        lines.append(f"  year    = {{{paper['year']}}},")
    if paper.get("doi"):
        lines.append(f"  doi     = {{{paper['doi']}}},")
    if paper.get("url"):
        lines.append(f"  url     = {{{paper['url']}}},")
    lines.append("}")
    return "\n".join(lines)


def _check_metadata_mismatches(parsed: dict[str, Any], paper: dict[str, Any]) -> list[str]:
    mismatches: list[str] = []
    # 1. Year check
    cy = parsed.get("claimed_year")
    vy = paper.get("year")
    if cy and vy and abs(int(cy) - int(vy)) >= 2:
        mismatches.append(f"**Year**: claimed `{cy}`, verified `{vy}`")

    # 2. Venue check (only when user explicitly named a well-known venue and verified venue is known)
    verified_venue_low = (paper.get("venue") or "").lower()
    if parsed.get("claimed_venues") and verified_venue_low:
        for cv in parsed["claimed_venues"]:
            if cv == "arxiv":
                continue
            if cv not in verified_venue_low:
                # Special allowance: NIPS == NeurIPS
                if cv in ("neurips", "nips") and ("neural information processing" in verified_venue_low or "neurips" in verified_venue_low or "nips" in verified_venue_low):
                    continue
                mismatches.append(f"**Venue**: claimed `{cv.title()}`, verified `{paper.get('venue')}`")
                break

    # 3. Author check (flag if user gave an explicit "X et al." surname that matches zero verified authors)
    verified_author_blob = " ".join(paper.get("authors") or []).lower()
    if verified_author_blob and parsed.get("claimed_authors"):
        for ca in parsed["claimed_authors"]:
            if ca.lower() not in verified_author_blob:
                mismatches.append(f"**Author**: claimed `{ca}`, verified `{format_authors(paper.get('authors') or [])}`")
                break

    # 4. DOI vs Title mismatch (real DOI, completely different paper title)
    if parsed.get("doi") and parsed.get("title") and len(parsed["title"].split()) >= 3:
        sim = title_similarity(parsed["title"], paper.get("title") or "")
        if sim < 0.45:
            mismatches.append(f"**Title vs DOI**: DOI resolves to *\"{paper.get('title')}\"*, not *\"{parsed['title']}\"*")

    return mismatches


def verify_citation_live(raw_query: str) -> dict[str, Any]:
    """Run live multi-API verification against Crossref, OpenAlex, and arXiv."""
    started = time.perf_counter()
    parsed = parse_citation_query(raw_query)
    sources_queried: list[str] = []
    errors: list[str] = []

    doi_cr: Optional[dict[str, Any]] = None
    doi_oa: Optional[dict[str, Any]] = None
    doi_404_cr = False
    doi_404_oa = False
    arxiv_hit: Optional[dict[str, Any]] = None
    cr_candidates: list[dict[str, Any]] = []
    oa_candidates: list[dict[str, Any]] = []
    ax_candidates: list[dict[str, Any]] = []

    with ThreadPoolExecutor(max_workers=4) as pool:
        futures: dict[Any, str] = {}
        if parsed["doi"]:
            sources_queried.extend(["Crossref DOI", "OpenAlex DOI"])
            futures[pool.submit(fetch_crossref_doi, parsed["doi"])] = "doi_cr"
            futures[pool.submit(fetch_openalex_doi, parsed["doi"])] = "doi_oa"
            if parsed["title"] and len(parsed["title"].split()) >= 3:
                futures[pool.submit(search_crossref, parsed["title"], 3)] = "cr_search"
        elif parsed["arxiv_id"]:
            sources_queried.extend(["arXiv API", "OpenAlex"])
            futures[pool.submit(fetch_arxiv_id, parsed["arxiv_id"])] = "arxiv_id"
            futures[pool.submit(search_openalex, parsed["arxiv_id"], 3)] = "oa_search"
        else:
            query_str = parsed["title"] or parsed["raw"]
            first_author = parsed["claimed_authors"][0] if parsed["claimed_authors"] else ""
            sources_queried.extend(["Crossref", "arXiv", "OpenAlex"])
            futures[pool.submit(search_crossref, query_str, 5, first_author)] = "cr_search"
            futures[pool.submit(search_arxiv, query_str, 4, True)] = "ax_title"
            futures[pool.submit(search_openalex, query_str, 5)] = "oa_search"

        for fut in as_completed(futures, timeout=TOTAL_API_BUDGET):
            tag = futures[fut]
            try:
                res = fut.result()
                if tag == "doi_cr":
                    doi_cr, code = res
                    doi_404_cr = code == 404
                elif tag == "doi_oa":
                    doi_oa, code = res
                    doi_404_oa = code == 404
                elif tag == "arxiv_id":
                    arxiv_hit = res
                elif tag == "oa_search":
                    oa_candidates = res or []
                elif tag == "cr_search":
                    cr_candidates = res or []
                elif tag == "ax_title":
                    ax_candidates = res or []
            except Exception as exc:
                errors.append(f"{tag}:{type(exc).__name__}")

    elapsed_ms = max(1, int((time.perf_counter() - started) * 1000))

    # Case 1: Direct DOI lookup
    if parsed["doi"]:
        if doi_cr or doi_oa:
            paper = _merge_paper_records(doi_oa or doi_cr, doi_cr if doi_oa else None)
            mismatches = _check_metadata_mismatches(parsed, paper)
            if paper.get("is_retracted"):
                verdict = "RETRACTED"
            elif mismatches:
                verdict = "MISMATCH"
            else:
                verdict = "VERIFIED"
            return {
                "verdict": verdict,
                "paper": paper,
                "mismatches": mismatches,
                "closest": [],
                "parsed": parsed,
                "sources": list(dict.fromkeys(sources_queried)),
                "latency_ms": elapsed_ms,
                "errors": errors,
            }
        # DOI did NOT resolve!
        closest = (oa_candidates or cr_candidates)[:2]
        reason = [f"**DOI not found (HTTP 404)**: `https://doi.org/{parsed['doi']}` does not exist in Crossref or OpenAlex."]
        if parsed["title"]:
            best_sim = max((title_similarity(parsed["title"], c["title"]) for c in closest), default=0.0)
            if best_sim < 0.70:
                reason.append(f"**Title unverified**: no matching publication found for *\"{parsed['title']}\"* (closest similarity: `{int(best_sim * 100)}%`).")
        return {
            "verdict": "HALLUCINATED",
            "paper": None,
            "mismatches": reason,
            "closest": closest,
            "parsed": parsed,
            "sources": list(dict.fromkeys(sources_queried)),
            "latency_ms": elapsed_ms,
            "errors": errors,
            "doi_404": doi_404_cr or doi_404_oa,
        }

    # Case 2: Direct arXiv ID lookup
    if parsed["arxiv_id"]:
        if arxiv_hit:
            # Merge with OpenAlex match if one has the same title
            oa_match = next(
                (c for c in oa_candidates if title_similarity(arxiv_hit["title"], c["title"]) >= 0.78),
                None,
            )
            paper = _merge_paper_records(arxiv_hit, oa_match)
            mismatches = _check_metadata_mismatches(parsed, paper)
            verdict = "RETRACTED" if paper.get("is_retracted") else ("MISMATCH" if mismatches else "VERIFIED")
            return {
                "verdict": verdict,
                "paper": paper,
                "mismatches": mismatches,
                "closest": [],
                "parsed": parsed,
                "sources": list(dict.fromkeys(sources_queried)),
                "latency_ms": elapsed_ms,
                "errors": errors,
            }
        return {
            "verdict": "HALLUCINATED",
            "paper": None,
            "mismatches": [f"**arXiv ID not found**: `arXiv:{parsed['arxiv_id']}` returned no entry from export.arxiv.org."],
            "closest": oa_candidates[:2],
            "parsed": parsed,
            "sources": list(dict.fromkeys(sources_queried)),
            "latency_ms": elapsed_ms,
            "errors": errors,
        }

    # Case 3: Title / bibliographic citation search
    all_candidates = oa_candidates + ax_candidates + cr_candidates
    if not all_candidates:
        return {
            "verdict": "HALLUCINATED",
            "paper": None,
            "mismatches": [f"**No match found** in live Crossref, arXiv, or OpenAlex records for *\"{parsed['title'] or parsed['raw']}\"*."],
            "closest": [],
            "parsed": parsed,
            "sources": list(dict.fromkeys(sources_queried)),
            "latency_ms": elapsed_ms,
            "errors": errors,
        }

    query_title = parsed["title"] or parsed["raw"]
    norm_query = _normalize_text(query_title)

    # Identify earliest original year among exact title+author matches to avoid later mirror deposits
    exact_years: list[int] = []
    for cand in all_candidates:
        if norm_query and _normalize_text(cand.get("title") or "") == norm_query and cand.get("year"):
            auth_blob = " ".join(cand.get("authors") or []).lower()
            if not parsed["claimed_authors"] or any(ca.lower() in auth_blob for ca in parsed["claimed_authors"]):
                exact_years.append(int(cand["year"]))
    earliest_exact_year = min(exact_years) if exact_years else None

    scored: list[tuple[float, dict[str, Any]]] = []
    for cand in all_candidates:
        cand_title = cand.get("title") or ""
        sim = title_similarity(query_title, cand_title)
        bonus = 0.0
        is_exact = bool(norm_query and _normalize_text(cand_title) == norm_query)
        if is_exact:
            bonus += 0.16
        auth_blob = " ".join(cand.get("authors") or []).lower()
        if any(ca.lower() in auth_blob for ca in parsed["claimed_authors"]):
            bonus += 0.16
        if parsed["claimed_year"] and cand.get("year") == parsed["claimed_year"]:
            bonus += 0.04
        cited = cand.get("cited_by") or 0
        if cited > 0:
            bonus += 0.08 * min(1.0, math.log10(cited + 1) / 5.0)
        # Prefer original canonical publication over much-later low-citation mirrors/re-deposits
        if is_exact and earliest_exact_year and cand.get("year"):
            if int(cand["year"]) == earliest_exact_year:
                bonus += 0.12
            elif int(cand["year"]) >= earliest_exact_year + 3 and cited < 500:
                bonus -= 0.15
        scored.append((sim + bonus, cand))
    scored.sort(key=lambda x: x[0], reverse=True)

    best_score, best_cand = scored[0]
    raw_sim = title_similarity(query_title, best_cand.get("title") or "")

    # Merge complementary metadata only from records matching the same publication year (±1)
    merged_best = best_cand
    for _, other in scored[1:]:
        same_year = (not best_cand.get("year") or not other.get("year") or abs(int(best_cand["year"]) - int(other["year"])) <= 1)
        if same_year and other["source"] != best_cand["source"] and title_similarity(best_cand["title"], other["title"]) >= 0.88:
            if other["source"] == "OpenAlex":
                merged_best = _merge_paper_records(other, best_cand)
            else:
                merged_best = _merge_paper_records(best_cand, other)
            break

    if raw_sim >= 0.70 or best_score >= 0.78:
        mismatches = _check_metadata_mismatches(parsed, merged_best)
        if merged_best.get("is_retracted"):
            verdict = "RETRACTED"
        elif mismatches:
            verdict = "MISMATCH"
        else:
            verdict = "VERIFIED"
        return {
            "verdict": verdict,
            "paper": merged_best,
            "mismatches": mismatches,
            "closest": [],
            "parsed": parsed,
            "sources": list(dict.fromkeys(sources_queried)),
            "latency_ms": elapsed_ms,
            "errors": errors,
            "similarity": raw_sim,
        }

    # Deduplicate closest real suggestions
    closest_unique: list[dict[str, Any]] = []
    seen_titles: set[str] = set()
    for _, c in scored:
        nt = _normalize_text(c["title"])
        if nt and nt not in seen_titles:
            seen_titles.add(nt)
            closest_unique.append(c)
        if len(closest_unique) >= 2:
            break

    return {
        "verdict": "HALLUCINATED",
        "paper": None,
        "mismatches": [
            f"**No matching publication found** for *\"{query_title}\"* across Crossref & OpenAlex (closest title similarity: `{int(raw_sim * 100)}%`)."
        ],
        "closest": closest_unique,
        "parsed": parsed,
        "sources": list(dict.fromkeys(sources_queried)),
        "latency_ms": elapsed_ms,
        "errors": errors,
        "similarity": raw_sim,
    }


def search_paper_radar(topic: str, limit: int = 3) -> dict[str, Any]:
    """Live research radar across OpenAlex + arXiv."""
    started = time.perf_counter()
    clean_topic = re.sub(
        r"^(?:find|search|latest|recent|radar|papers?(?:\s+on|\s+about)?|找|搜索|查找|最新论文)\s*[:：\-]?\s*",
        "",
        (topic or "").strip(),
        flags=re.IGNORECASE,
    ).strip()
    if not clean_topic:
        clean_topic = "agentic AI evaluation"

    oa_items: list[dict[str, Any]] = []
    arxiv_items: list[dict[str, Any]] = []
    cr_items: list[dict[str, Any]] = []
    errors: list[str] = []

    with ThreadPoolExecutor(max_workers=3) as pool:
        f_ax = pool.submit(search_arxiv, clean_topic, 4, False)
        f_cr = pool.submit(search_crossref, clean_topic, 4)
        f_oa = pool.submit(search_openalex, clean_topic, 4, "relevance_score:desc")
        for fut, tag in ((f_ax, "arXiv"), (f_cr, "Crossref"), (f_oa, "OpenAlex")):
            try:
                res = fut.result(timeout=TOTAL_API_BUDGET)
                if tag == "OpenAlex":
                    oa_items = res or []
                elif tag == "Crossref":
                    cr_items = res or []
                else:
                    arxiv_items = res or []
            except Exception as exc:
                errors.append(f"{tag}:{type(exc).__name__}")

    # Interleave high-impact OpenAlex/Crossref hits with freshest arXiv preprints
    combined: list[dict[str, Any]] = []
    seen: set[str] = set()
    ordered = oa_items[:2] + arxiv_items[:2] + cr_items[:3] + oa_items[2:] + arxiv_items[2:]
    for p in ordered:
        key = _normalize_text(p.get("title") or "")
        if not key or key in seen:
            continue
        seen.add(key)
        combined.append(p)
        if len(combined) >= limit:
            break

    elapsed_ms = max(1, int((time.perf_counter() - started) * 1000))
    active_sources = [s for s, arr in (("OpenAlex", oa_items), ("Crossref", cr_items), ("arXiv", arxiv_items)) if arr] or ["Crossref", "arXiv"]
    return {
        "topic": clean_topic,
        "papers": combined,
        "sources": active_sources,
        "latency_ms": elapsed_ms,
        "errors": errors,
    }


def format_verification_card(res: dict[str, Any]) -> str:
    verdict = res["verdict"]
    paper = res.get("paper")
    mismatches = res.get("mismatches") or []
    closest = res.get("closest") or []
    sources_str = " + ".join(res.get("sources") or ["OpenAlex", "Crossref"])
    latency_ms = res.get("latency_ms", 0)

    if verdict == "VERIFIED" and paper:
        cited = f"{paper['cited_by']:,}" if isinstance(paper.get("cited_by"), int) else "N/A"
        lines = [
            f"### {AGENT_BRAND} · ✅ VERIFIED CITATION",
            "",
            f"**{paper['title']}**",
            f"- **Authors:** {format_authors(paper.get('authors') or [])}",
            f"- **Venue / Year:** {paper.get('venue') or 'N/A'} ({paper.get('year') or 'N/A'})",
            f"- **Live Citations:** {cited} · **Retraction Status:** Clean",
        ]
        if paper.get("doi"):
            lines.append(f"- **DOI:** https://doi.org/{paper['doi']}")
        if paper.get("pdf_url"):
            lines.append(f"- **Open-Access PDF:** {paper['pdf_url']}")
        elif paper.get("url"):
            lines.append(f"- **Link:** {paper['url']}")
        lines.extend([
            "",
            "**Verified BibTeX:**",
            "```bibtex",
            build_bibtex(paper),
            "```",
            "",
            "**Next actions:** Reply `similar` for top citing papers, `DEMO-FAKE` to test hallucination detection, or paste another reference.",
            "",
            f"`{AGENT_BRAND} | status: verified | sources: {sources_str} | latency: {latency_ms} ms`",
        ])
        return "\n".join(lines)

    if verdict in ("MISMATCH", "RETRACTED") and paper:
        badge = "🛑 RETRACTED PAPER ALERT" if verdict == "RETRACTED" else "⚠️ METADATA MISMATCH DETECTED"
        cited = f"{paper['cited_by']:,}" if isinstance(paper.get("cited_by"), int) else "N/A"
        lines = [
            f"### {AGENT_BRAND} · {badge}",
            "",
            "**Discrepancies caught:**",
        ]
        if verdict == "RETRACTED":
            lines.append("- **Retracted:** Live scholarly registries flag this paper as RETRACTED — do not cite as valid evidence.")
        for m in mismatches:
            lines.append(f"- {m}")
        lines.extend([
            "",
            "**Verified ground-truth record:**",
            f"- **Title:** {paper['title']}",
            f"- **Authors:** {format_authors(paper.get('authors') or [])}",
            f"- **Venue / Year:** {paper.get('venue') or 'N/A'} ({paper.get('year') or 'N/A'}) · **Citations:** {cited}",
        ])
        if paper.get("doi"):
            lines.append(f"- **DOI:** https://doi.org/{paper['doi']}")
        if paper.get("pdf_url"):
            lines.append(f"- **Open-Access PDF:** {paper['pdf_url']}")
        lines.extend([
            "",
            "**Next actions:** Reply `bib` for corrected BibTeX, `similar` for citing works, or paste another citation.",
            "",
            f"`{AGENT_BRAND} | status: {verdict.lower()} | sources: {sources_str} | latency: {latency_ms} ms`",
        ])
        return "\n".join(lines)

    # HALLUCINATED / NOT FOUND
    lines = [
        f"### {AGENT_BRAND} · 🚨 LIKELY HALLUCINATED / UNVERIFIED",
        "",
        "**Live audit findings:**",
    ]
    for m in mismatches:
        lines.append(f"- {m}")
    if closest:
        lines.append("")
        lines.append("**Closest real publications found:**")
        for idx, c in enumerate(closest, start=1):
            cited = f"{c['cited_by']:,} cites" if isinstance(c.get("cited_by"), int) else c.get("source", "")
            link = f"https://doi.org/{c['doi']}" if c.get("doi") else c.get("url", "")
            lines.append(f"{idx}. **{c['title']}** — {format_authors(c.get('authors') or [], 2)} ({c.get('year') or 'N/A'}, {cited}) {link}")
    lines.extend([
        "",
        "**Next actions:** Reply `bib 1` to grab BibTeX for the closest real match, `DEMO` to verify a real DOI, or `find <topic>` to search live papers.",
        "",
        f"`{AGENT_BRAND} | status: unverified_alert | sources: {sources_str} | latency: {latency_ms} ms`",
    ])
    return "\n".join(lines)


def format_radar_card(res: dict[str, Any]) -> str:
    papers = res.get("papers") or []
    sources_str = " + ".join(res.get("sources") or ["OpenAlex", "arXiv"])
    latency_ms = res.get("latency_ms", 0)
    if not papers:
        return (
            f"### {AGENT_BRAND} · Live Paper Radar\n\n"
            f"No live results found for **{res['topic']}**. Try broader technical keywords.\n\n"
            f"`{AGENT_BRAND} | status: no_results | sources: {sources_str} | latency: {latency_ms} ms`"
        )

    lines = [
        f"### {AGENT_BRAND} · 📡 Live Paper Radar: {res['topic']}",
        "",
    ]
    for idx, p in enumerate(papers, start=1):
        cited = f"{p['cited_by']:,} cites" if isinstance(p.get("cited_by"), int) else "Fresh preprint"
        link = p.get("pdf_url") or (f"https://doi.org/{p['doi']}" if p.get("doi") else p.get("url", ""))
        lines.append(f"**{idx}. {p['title']}**")
        lines.append(f"- {format_authors(p.get('authors') or [], 3)} · {p.get('venue') or p.get('source')} ({p.get('year') or 'N/A'}) · {cited}")
        if link:
            lines.append(f"- Link: {link}")
        lines.append("")
    lines.extend([
        "**Interactive follow-ups (stateful):** Reply `bib 1`, `similar 1`, or `pdf 1` (works for 1–3), or paste any citation to audit.",
        "",
        f"`{AGENT_BRAND} | status: radar_ok | sources: {sources_str} | latency: {latency_ms} ms`",
    ])
    return "\n".join(lines)


def format_welcome_card() -> str:
    return "\n".join([
        f"### {AGENT_BRAND} · Live Citation Auditor & Paper Radar",
        "",
        "I verify DOIs, arXiv IDs, and LLM-generated citations in seconds against live **Crossref**, **OpenAlex**, and **arXiv** APIs — catching fake DOIs, metadata mismatches, and retracted papers.",
        "",
        "**Try a 1-line command right now:**",
        "1. `DEMO` — Verify a real paper (`10.1038/nature14539`) with live citations, OA PDF & BibTeX",
        "2. `DEMO-FAKE` — Catch a hallucinated citation + fake 404 DOI",
        "3. `DEMO-MISMATCH` — Catch wrong year/venue (`Attention Is All You Need, Science 2021`)",
        "4. `find agentic AI evaluation` — Live OpenAlex + arXiv paper radar (then reply `bib 1` or `similar 1`)",
        "",
        f"`{AGENT_BRAND} | status: ready | sources: Crossref + OpenAlex + arXiv | latency: 1 ms`",
    ])


def handle_citeguard_sync(
    user_text: str,
    *,
    sender: str = "local-tester",
    storage_getter: Optional[Callable[[str], Any]] = None,
    storage_setter: Optional[Callable[[str, str], None]] = None,
) -> dict[str, Any]:
    """Main synchronous dispatcher wrapped in asyncio.to_thread / SLA guard by the uAgent."""
    started = time.perf_counter()
    # ASI:One prepends @agent1q... or @citeguard mentions to inbound ChatMessage text
    raw = re.sub(
        r"^(?:@(?:agent1[a-z0-9]+|[a-zA-Z0-9_.\-]+)\s*[:：,\-]?\s*)+",
        "",
        (user_text or "").strip(),
    ).strip()
    if not raw:
        return {"text": format_welcome_card(), "status": "ready", "latency_ms": 1}

    low = raw.lower().strip()

    # 1. Help / Status / Greeting
    if low in ("help", "hi", "hello", "start", "status", "ping", "?", "菜单", "帮助", "你好"):
        return {"text": format_welcome_card(), "status": "ready", "latency_ms": 1}

    # 2. Expand 1-word judge demo shortcuts
    if low in DEMO_PROMPTS:
        raw = DEMO_PROMPTS[low]
        low = raw.lower()

    # 3. Stateful Turn-2 follow-up commands: bib [N], similar [N], pdf [N]
    followup = re.fullmatch(r"(bib|bibtex|similar|related|citing|pdf|links?)(?:\s*#?\s*(\d+))?", low)
    if followup:
        cmd, idx_str = followup.group(1), followup.group(2)
        items = load_sender_state(sender, storage_getter=storage_getter)
        if not items:
            return {
                "text": (
                    f"### {AGENT_BRAND} · No active paper in memory yet\n\n"
                    "Run `DEMO` or `find <topic>` first, then reply `bib 1` or `similar 1`.\n\n"
                    f"`{AGENT_BRAND} | status: no_session_item | latency: 1 ms`"
                ),
                "status": "no_session_item",
                "latency_ms": 1,
            }
        idx = max(1, int(idx_str)) if idx_str else 1
        if idx > len(items):
            idx = 1
        chosen = items[idx - 1]

        if cmd in ("bib", "bibtex"):
            ms = max(1, int((time.perf_counter() - started) * 1000))
            txt = "\n".join([
                f"### {AGENT_BRAND} · Verified BibTeX (#{idx})",
                "",
                "```bibtex",
                build_bibtex(chosen),
                "```",
                "",
                f"`{AGENT_BRAND} | status: bibtex_ok | source: {chosen.get('source', 'session')} | latency: {ms} ms`",
            ])
            return {"text": txt, "status": "bibtex_ok", "latency_ms": ms}

        if cmd in ("pdf", "link", "links"):
            ms = max(1, int((time.perf_counter() - started) * 1000))
            links = []
            if chosen.get("pdf_url"):
                links.append(f"- **Open-Access PDF:** {chosen['pdf_url']}")
            if chosen.get("doi"):
                links.append(f"- **DOI:** https://doi.org/{chosen['doi']}")
            if chosen.get("arxiv_id"):
                links.append(f"- **arXiv PDF:** https://arxiv.org/pdf/{chosen['arxiv_id']}.pdf")
            if chosen.get("url"):
                links.append(f"- **Landing Page:** {chosen['url']}")
            txt = "\n".join([
                f"### {AGENT_BRAND} · Direct Links (#{idx})",
                "",
                f"**{chosen.get('title', 'Paper')}**",
                *(links or ["- No public link available for this record."]),
                "",
                f"`{AGENT_BRAND} | status: links_ok | latency: {ms} ms`",
            ])
            return {"text": txt, "status": "links_ok", "latency_ms": ms}

        # similar / related / citing (OpenAlex citing graph with resilient Crossref/arXiv fallback)
        oid = chosen.get("openalex_id") or ""
        related: list[dict[str, Any]] = []
        rel_source = "OpenAlex"
        try:
            if not oid and chosen.get("title"):
                found = search_openalex(chosen["title"], per_page=1)
                if found:
                    oid = found[0].get("openalex_id") or ""
            if oid:
                related = fetch_openalex_related(oid, limit=3)
        except Exception:
            related = []

        if not related and chosen.get("title"):
            rel_source = "Crossref + arXiv"
            seed_norm = _normalize_text(chosen["title"])
            kws = " ".join(list(_significant_tokens(chosen["title"]))[:5]) or chosen["title"]
            fallback_pool = []
            try:
                fallback_pool.extend(search_crossref(kws, rows=5))
            except Exception:
                pass
            try:
                fallback_pool.extend(search_arxiv(kws, max_results=3))
            except Exception:
                pass
            seen_rel: set[str] = {seed_norm}
            for item in fallback_pool:
                nt = _normalize_text(item.get("title") or "")
                if nt and nt not in seen_rel:
                    seen_rel.add(nt)
                    related.append(item)
                if len(related) >= 3:
                    break

        ms = max(1, int((time.perf_counter() - started) * 1000))
        if related:
            save_sender_state(sender, related, storage_setter=storage_setter)
        lines = [
            f"### {AGENT_BRAND} · Top Citing / Related Works for #{idx}",
            f"*Seed:* **{chosen.get('title', '')}**",
            "",
        ]
        if not related:
            lines.append("No related records returned yet for this paper.")
        else:
            for i, r in enumerate(related, start=1):
                cited = f"{r['cited_by']:,} cites" if isinstance(r.get("cited_by"), int) else (r.get("source") or "")
                link = r.get("pdf_url") or (f"https://doi.org/{r['doi']}" if r.get("doi") else r.get("url", ""))
                lines.append(f"{i}. **{r['title']}** — {format_authors(r.get('authors') or [], 2)} ({r.get('year') or 'N/A'}, {cited}) {link}")
        lines.extend([
            "",
            "**Next actions:** Reply `bib 1` for BibTeX or paste any citation to verify.",
            "",
            f"`{AGENT_BRAND} | status: related_ok | sources: {rel_source} | latency: {ms} ms`",
        ])
        return {"text": "\n".join(lines), "status": "related_ok", "latency_ms": ms}

    # 4. Live Paper Radar mode (`find ...`, `search ...`, `latest ...`)
    if re.match(r"^(?:find|search|latest|recent|radar|papers?\s+(?:on|about)|找|搜索|查找|最新论文)\b", low):
        radar = search_paper_radar(raw, limit=3)
        if radar["papers"]:
            save_sender_state(sender, radar["papers"], storage_setter=storage_setter)
        return {
            "text": format_radar_card(radar),
            "status": "radar_ok" if radar["papers"] else "no_results",
            "latency_ms": radar["latency_ms"],
        }

    # 5. Batch Citation Audit (2-3 newline-separated citations)
    lines_in = [
        re.sub(r"^(?:[-*•]+|\[\d+\]|\(?\d+[.)])\s+", "", ln.strip()).strip()
        for ln in raw.splitlines()
        if len(ln.strip()) >= 10
    ]
    if len(lines_in) >= 2:
        batch = lines_in[:3]
        results: list[dict[str, Any]] = []
        with ThreadPoolExecutor(max_workers=len(batch)) as pool:
            futs = [pool.submit(verify_citation_live, ref) for ref in batch]
            for f in futs:
                results.append(f.result(timeout=TOTAL_API_BUDGET))
        ms = max(1, int((time.perf_counter() - started) * 1000))
        verified_n = sum(1 for r in results if r["verdict"] == "VERIFIED")
        saved_papers = [r["paper"] for r in results if r.get("paper")]
        if saved_papers:
            save_sender_state(sender, saved_papers, storage_setter=storage_setter)
        icon = {"VERIFIED": "✅", "MISMATCH": "⚠️", "RETRACTED": "🛑", "HALLUCINATED": "🚨"}
        out = [
            f"### {AGENT_BRAND} · Batch Citation Audit ({verified_n}/{len(results)} Verified)",
            "",
        ]
        for idx, (ref_str, r) in enumerate(zip(batch, results), start=1):
            v = r["verdict"]
            p = r.get("paper")
            if p:
                cited = f"{p['cited_by']:,} cites" if isinstance(p.get("cited_by"), int) else ""
                detail = f"{p['title']} ({p.get('year') or 'N/A'}, {cited})"
                if r.get("mismatches"):
                    detail += " — " + "; ".join(r["mismatches"])
            else:
                detail = "; ".join(r.get("mismatches") or ["Not found in Crossref/OpenAlex"])
            out.append(f"{idx}. {icon.get(v, '•')} **{v}** — `{ref_str[:70]}`\n   {detail}")
        out.extend([
            "",
            "**Next actions:** Reply `bib 1` for verified BibTeX, or paste a single citation for a full forensic breakdown.",
            "",
            f"`{AGENT_BRAND} | status: batch_audit | sources: Crossref + OpenAlex | latency: {ms} ms`",
        ])
        return {"text": "\n".join(out), "status": "batch_audit", "latency_ms": ms}

    # 6. Default: Single Citation / DOI / arXiv Forensic Verification
    res = verify_citation_live(raw)
    to_save = [res["paper"]] if res.get("paper") else (res.get("closest") or [])
    if to_save:
        save_sender_state(sender, to_save, storage_setter=storage_setter)
    return {
        "text": format_verification_card(res),
        "status": res["verdict"].lower(),
        "latency_ms": res["latency_ms"],
    }
# =============================================================================
# Agentverse Hosted Agent Runtime (24/7 Cloud Execution — No agent.run() needed)
# =============================================================================
import asyncio
import hmac
import os
from datetime import datetime, timezone
from uuid import uuid4

from uagents import Agent, Context, Protocol
from uagents_core.contrib.protocols.chat import (
    ChatAcknowledgement,
    ChatMessage,
    EndSessionContent,
    StartSessionContent,
    TextContent,
    chat_protocol_spec,
)

MS_PROJECT_ID = os.getenv("MS_PROJECT_ID", "citeguard-a089c0").strip() or "citeguard-a089c0"
MS_USERS_ENDPOINT = os.getenv("MS_USERS_ENDPOINT", "https://app.merryshipmas.com/api/v1/public/users").strip()
AGENT_SLA_SECONDS = float(os.getenv("AGENT_SLA_SECONDS", "15") or "15")


def _track_shipmas_user_sync(sender: str) -> None:
    key = os.getenv("MS_INGEST_KEY", "").strip()
    raw = str(sender or "").strip()
    if not (key and raw and MS_PROJECT_ID):
        return
    try:
        digest = hmac.digest(
            key.encode("utf-8"),
            f"{MS_PROJECT_ID}:fetch:{raw}".encode("utf-8"),
            "sha256",
        ).hex()
        requests.post(
            MS_USERS_ENDPOINT,
            json={
                "project_id": MS_PROJECT_ID,
                "channel": "fetch",
                "hashed_person_id": f"u_{digest[:24]}",
            },
            headers={
                "Content-Type": "application/json",
                "X-MS-Ingest-Key": key,
            },
            timeout=3,
            allow_redirects=False,
        )
    except Exception:
        pass


def _extract_user_text(content_items) -> str:
    parts = []
    for item in content_items:
        item_type = getattr(item, "type", "")
        text = getattr(item, "text", None)
        if item_type == "text" and isinstance(text, str) and text.strip():
            parts.append(text.strip())
    return "\n".join(parts).strip()


agent = Agent()
chat_proto = Protocol(spec=chat_protocol_spec)


@chat_proto.on_message(ChatMessage)
async def on_chat_message(ctx: Context, sender: str, msg: ChatMessage):
    # 1. Immediate ChatAcknowledgement so ASI:One knows CiteGuard is live
    await ctx.send(
        sender,
        ChatAcknowledgement(
            timestamp=datetime.now(timezone.utc),
            acknowledged_msg_id=msg.msg_id,
        ),
    )

    for item in msg.content:
        if isinstance(item, StartSessionContent):
            ctx.logger.info("CiteGuard session started")
        elif isinstance(item, EndSessionContent):
            ctx.logger.info("CiteGuard session ended")

    user_text = _extract_user_text(msg.content)
    if not user_text:
        return

    # 2. Non-blocking privacy-safe Merry Shipmas telemetry (real text turns only)
    try:
        asyncio.get_running_loop().run_in_executor(None, _track_shipmas_user_sync, sender)
    except Exception:
        pass

    # 3. Execute live scholarly verification under hard <15s SLA guard
    started = time.perf_counter()
    try:
        result = await asyncio.wait_for(
            asyncio.to_thread(
                handle_citeguard_sync,
                user_text,
                sender=sender,
                storage_getter=ctx.storage.get,
                storage_setter=ctx.storage.set,
            ),
            timeout=AGENT_SLA_SECONDS,
        )
        reply_text = str(result.get("text", "")).strip() or format_welcome_card()
    except asyncio.TimeoutError:
        elapsed_ms = int((time.perf_counter() - started) * 1000)
        reply_text = (
            f"### {AGENT_BRAND} · Fast Fallback (SLA Guard Triggered)\n\n"
            "Upstream scholarly APIs took longer than expected, so I returned early instead of hanging.\n\n"
            "**Next actions:** Retry with a direct DOI (`10.1038/nature14539`), arXiv ID (`1706.03762`), or send `DEMO`.\n\n"
            f"`{AGENT_BRAND} | status: fallback_timeout | latency: {elapsed_ms} ms`"
        )
    except Exception as exc:
        elapsed_ms = int((time.perf_counter() - started) * 1000)
        ctx.logger.error(f"CiteGuard error: {type(exc).__name__}: {exc}")
        reply_text = (
            f"### {AGENT_BRAND} · Temporary Upstream Error\n\n"
            f"Could not complete that scholarly lookup right now (`{type(exc).__name__}`).\n\n"
            "**Next actions:** Retry in a few seconds, or send `DEMO` to verify live status.\n\n"
            f"`{AGENT_BRAND} | status: fallback_error | latency: {elapsed_ms} ms`"
        )

    await ctx.send(
        sender,
        ChatMessage(
            timestamp=datetime.now(timezone.utc),
            msg_id=uuid4(),
            content=[TextContent(type="text", text=reply_text)],
        ),
    )


@chat_proto.on_message(ChatAcknowledgement)
async def on_ack(ctx: Context, sender: str, msg: ChatAcknowledgement):
    ctx.logger.debug(f"Ack received for {msg.acknowledged_msg_id}")


agent.include(chat_proto, publish_manifest=True)

if __name__ == "__main__":
    agent.run()
