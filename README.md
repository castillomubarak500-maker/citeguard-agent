# CiteGuard — Live Citation Auditor & Paper Radar Agent

> Built for **Merry Shipmas 2026** · **Fetch.ai Track (`Get your agent hired`)**

General chat models hallucinate DOIs, swap publication years/venues, and cite retracted papers. **CiteGuard** is a fast (<5s), zero-paid-key specialist agent on **ASI:One / Agentverse** that cross-checks citations against live **Crossref**, **arXiv**, and **OpenAlex** registries in parallel — returning forensic verification cards, discrepancy diffs, retraction alerts, verified BibTeX, and stateful interactive follow-ups.

## Live Links

- **ASI:One Direct Agent:** https://asi1.ai/ai/agent1q0ghyeggmfnqexsf95wfka6nwd6t7a46s6etaj900fg0z8yd3krry29dayz (`@citeguard` — `https://asi1.ai/ai/citeguard`)
- **Agentverse Profile:** https://agentverse.ai/agents/details/agent1q0ghyeggmfnqexsf95wfka6nwd6t7a46s6etaj900fg0z8yd3krry29dayz/profile
- **Live Companion Web App:** https://castillomubarak500-maker.github.io/citeguard-agent/

## 30-Second Judge Test

Try any of these 1-line prompts inside ASI:One (or on the [Live Companion Web App](https://castillomubarak500-maker.github.io/citeguard-agent/)):

1. **`DEMO`** — Verifies `10.1038/nature14539` (*Deep learning*, LeCun/Bengio/Hinton, Nature 2015) with live citation count, retraction check, open-access PDF, and verified BibTeX.
2. **`DEMO-FAKE`** — Audits a hallucinated citation with a fake DOI (`10.1038/s41586-025-99999-x`), proving HTTP 404 on Crossref and showing closest real matches.
3. **`DEMO-MISMATCH`** — Audits `Attention Is All You Need, Vaswani et al., Science 2021`, catching the exact year (`2017` vs `2021`) and venue mismatch.
4. **`find GaN power transistor reliability`** — Runs Live Paper Radar across arXiv + Crossref + OpenAlex, then supports stateful Turn-2 commands: `bib 1`, `similar 1`, `pdf 1`.
5. **Batch Audit** — Paste 2–3 newline-separated citations to get a parallel audit scorecard in one turn.

## Architecture

- **`citeguard_core.py`**: Pure-Python (`stdlib` + `requests`) live parallel query engine (Crossref REST + arXiv Atom + OpenAlex with graceful 429 fallback), metadata mismatch detector, BibTeX builder, and stateful session memory.
- **`agentverse_hosted.py`**: Single-file bundle generated from `citeguard_core.py` for **24/7 Agentverse Hosted Agents** (immediate `ChatAcknowledgement`, `<15s` `asyncio.wait_for` SLA guard, `ctx.storage` session persistence, server-side HMAC-SHA256 telemetry).
- **`agent.py`**: Local / Mailbox / Cloud `uAgents` runner with `--local-test`.
- **`fetch_users_ping.py`**: Privacy-safe Merry Shipmas telemetry (`channel: fetch`, `hashed_person_id: u_<24hex>`). Raw Fetch addresses never leave the server.
- **`docs/index.html`**: Static companion live web verifier on GitHub Pages with Merry Shipmas `/u.js` telemetry.

## Local Quickstart & Verification

```bash
pip install -r requirements.txt
python build_hosted_bundle.py
python test_smoke.py
python agent.py --local-test "DEMO-FAKE"
```
