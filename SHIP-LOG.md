# CiteGuard — SHIP-LOG.md

## v1.0 (2026-12-13)
- Shipped parallel 3-source live citation auditor (`Crossref` + `arXiv` + `OpenAlex` with graceful 429 fallback).
- Added instant 30-second judge demos (`DEMO`, `DEMO-FAKE`, `DEMO-MISMATCH`, `DEMO-RADAR`), batch citation audit (up to 3 refs in parallel), and stateful Turn-2 follow-ups (`bib 1`, `similar 1`, `pdf 1`).
- Wired immediate `ChatAcknowledgement`, hard `15s` `asyncio.wait_for` SLA guard, and privacy-safe HMAC-SHA256 Merry Shipmas telemetry (`channel: fetch`).
- Shipped zero-login companion web verifier on GitHub Pages with `/u.js` telemetry.
- Verified with `test_smoke.py` covering offline invariants + live API scenarios.
