# CiteGuard — PLAN.md

- **Project Slug:** `citeguard-a089c0`
- **Track:** Fetch.ai Main Challenge (`Get your agent hired`, USD 1,500)
- **Builder:** `@duc-102` (solo)
- **Who it is for:** Researchers, graduate students, developers, and reviewers who cite papers or audit AI-generated references.
- **Core Problem:** General chat LLMs hallucinate DOIs, fabricate paper titles, misquote years/venues, and miss retractions.
- **Live Capabilities (Zero Paid Keys):** Parallel real-time Crossref REST API + arXiv Atom API + OpenAlex API verification, metadata mismatch detection, retraction checking, BibTeX generation, and stateful 2-turn paper radar (`bib 1`, `similar 1`, `pdf 1`).
- **Deployment Targets:**
  1. 24/7 Agentverse Hosted Agent (`agentverse_hosted.py`) + direct ASI:One handle URL (`https://asi1.ai/ai/<handle>`).
  2. Live Companion Web App on GitHub Pages (`https://castillomubarak500-maker.github.io/citeguard-agent/`).
- **Next Milestone:** Complete Agentverse Hosted deployment, claim direct ASI:One handle today (Sun Dec 13) for 8–24h indexing, save live URLs on Merry Shipmas, and run peer review swaps (2 given, 2 received, 1 feedback-driven v2 update).
