"""
CiteGuard automated test suite — offline invariants + live Crossref/OpenAlex/arXiv verification.
"""

from __future__ import annotations

import asyncio
import os
import re
import sys
import time
from types import SimpleNamespace

import agent
import citeguard_core as cg
from fetch_users_ping import hash_sender_id


def test_offline_invariants() -> None:
    # 1. Seed validation
    assert agent.is_placeholder_seed("")
    assert agent.is_placeholder_seed("replace-with-a-random-seed-phrase")
    assert not agent.is_placeholder_seed("a1b2c3d4e5f60718293a4b5c6d7e8f90")

    # 2. Control frame filtering (no empty text turns)
    ctrl_only = [
        SimpleNamespace(type="start-session"),
        SimpleNamespace(type="text", text="   "),
        SimpleNamespace(type="end-session"),
    ]
    assert agent.extract_user_text(ctrl_only) == ""

    mixed = [
        SimpleNamespace(type="start-session"),
        SimpleNamespace(type="text", text="  DEMO  "),
    ]
    assert agent.extract_user_text(mixed) == "DEMO"

    # 3. Telemetry HMAC-SHA256 format check (privacy-safe, deterministic, no raw sender)
    sender = "agent1q2w3e4r5t6y7u8i9o0p"
    hashed = hash_sender_id(sender, "citeguard-a089c0", "msk_test_secret_123456")
    assert re.fullmatch(r"u_[0-9a-f]{24}", hashed), f"Bad hash format: {hashed}"
    assert sender not in hashed

    # 4. Hard SLA timeout guard (never hangs!)
    async def slow_worker(_: str) -> dict:
        await asyncio.sleep(0.4)
        return {"text": "too late"}

    reply = asyncio.run(
        agent.handle_user_query(
            "DEMO",
            sender="timeout-tester",
            sla_seconds=0.05,
            worker=slow_worker,
            track_usage=False,
        )
    )
    assert "fallback_timeout" in reply
    assert "CiteGuard" in reply

    # 5. Welcome card & ASI:One @mention stripping
    welcome = asyncio.run(agent.handle_user_query("help", track_usage=False))
    assert "CiteGuard" in welcome and "DEMO-FAKE" in welcome
    mention_welcome = asyncio.run(
        agent.handle_user_query("@agent1q0ghyeggmfnqexsf95wfka6nwd6t7a46s6etaj900fg0z8yd3krry29dayz help", track_usage=False)
    )
    assert "CiteGuard" in mention_welcome and "DEMO-FAKE" in mention_welcome
    print("[PASS] Offline invariants (seed, control frames, HMAC telemetry, SLA guard, @mention strip, welcome)")


def test_live_scholarly_apis() -> None:
    cg.clear_sender_state()
    sender = "live-judge-session"

    # 1. DEMO (Real DOI: Nature 2015 Deep Learning)
    t0 = time.perf_counter()
    r_real = asyncio.run(agent.handle_user_query("DEMO", sender=sender, track_usage=False))
    dt_real = int((time.perf_counter() - t0) * 1000)
    assert "VERIFIED CITATION" in r_real, f"Expected VERIFIED:\n{r_real}"
    assert "Deep learning" in r_real or "Deep Learning" in r_real, f"Missing title:\n{r_real}"
    assert "@article{" in r_real, f"Missing BibTeX:\n{r_real}"
    assert dt_real < 15000, f"Too slow: {dt_real} ms"
    print(f"[PASS] Live DEMO (real DOI verified in {dt_real} ms)")

    # 2. DEMO-FAKE (Fake 404 DOI + hallucinated title)
    t0 = time.perf_counter()
    r_fake = asyncio.run(agent.handle_user_query("DEMO-FAKE", sender=sender, track_usage=False))
    dt_fake = int((time.perf_counter() - t0) * 1000)
    assert "LIKELY HALLUCINATED" in r_fake, f"Expected HALLUCINATED:\n{r_fake}"
    assert "404" in r_fake, f"Expected 404 proof:\n{r_fake}"
    assert dt_fake < 15000, f"Too slow: {dt_fake} ms"
    print(f"[PASS] Live DEMO-FAKE (hallucination + 404 DOI caught in {dt_fake} ms)")

    # 3. DEMO-MISMATCH (Real paper, wrong venue + wrong year)
    t0 = time.perf_counter()
    r_mis = asyncio.run(agent.handle_user_query("DEMO-MISMATCH", sender=sender, track_usage=False))
    dt_mis = int((time.perf_counter() - t0) * 1000)
    assert "METADATA MISMATCH" in r_mis, f"Expected MISMATCH:\n{r_mis}"
    assert "2017" in r_mis, f"Expected verified year 2017:\n{r_mis}"
    assert dt_mis < 15000, f"Too slow: {dt_mis} ms"
    print(f"[PASS] Live DEMO-MISMATCH (wrong year/venue caught in {dt_mis} ms)")

    # 4. Direct arXiv ID resolution (1706.03762)
    t0 = time.perf_counter()
    r_ax = asyncio.run(agent.handle_user_query("arXiv:1706.03762", sender=sender, track_usage=False))
    dt_ax = int((time.perf_counter() - t0) * 1000)
    assert "Attention Is All You Need" in r_ax, f"Expected Attention paper:\n{r_ax}"
    assert "VERIFIED CITATION" in r_ax, f"Expected VERIFIED:\n{r_ax}"
    print(f"[PASS] Live arXiv ID resolution (1706.03762 verified in {dt_ax} ms)")

    # 5. Live Paper Radar + Stateful Turn-2 (bib 1, similar 1)
    t0 = time.perf_counter()
    r_rad = asyncio.run(agent.handle_user_query("find GaN power transistor reliability", sender=sender, track_usage=False))
    dt_rad = int((time.perf_counter() - t0) * 1000)
    assert "Live Paper Radar" in r_rad and "**1." in r_rad, f"Expected radar list:\n{r_rad}"
    print(f"[PASS] Live Paper Radar (returned papers in {dt_rad} ms)")

    r_bib = asyncio.run(agent.handle_user_query("bib 1", sender=sender, track_usage=False))
    assert "```bibtex" in r_bib and "bibtex_ok" in r_bib, f"Expected stateful bibtex:\n{r_bib}"
    print("[PASS] Stateful Turn-2 `bib 1` resolved from session memory")

    r_sim = asyncio.run(agent.handle_user_query("similar 1", sender=sender, track_usage=False))
    assert "Top Citing / Related Works" in r_sim, f"Expected citing works:\n{r_sim}"
    print("[PASS] Stateful Turn-2 `similar 1` resolved live from OpenAlex")

    # 6. Batch Citation Audit (1 real + 1 fake)
    batch_prompt = (
        "10.1038/nature14539\n"
        "Quantum Neural Chips for Mars Colonies, Z. Nobody et al., Nature 2025, doi:10.1038/fake-999999"
    )
    t0 = time.perf_counter()
    r_bat = asyncio.run(agent.handle_user_query(batch_prompt, sender=sender, track_usage=False))
    dt_bat = int((time.perf_counter() - t0) * 1000)
    assert "Batch Citation Audit (1/2 Verified)" in r_bat, f"Expected 1/2 batch verdict:\n{r_bat}"
    print(f"[PASS] Live Batch Citation Audit (1/2 verified in {dt_bat} ms)")


if __name__ == "__main__":
    test_offline_invariants()
    if "--offline-only" not in sys.argv:
        test_live_scholarly_apis()
    print("\nALL CITEGUARD SMOKE TESTS PASSED!")
