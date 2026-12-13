# CiteGuard Agent Working Rules

- Keep `citeguard_core.py` as the single source of truth; always regenerate `agentverse_hosted.py` via `python build_hosted_bundle.py` after core edits.
- Never hardcode or commit `MS_INGEST_KEY`, `AGENT_SEED`, or raw sender addresses.
- Always run `python test_smoke.py` before shipping updates, ensuring every live query finishes well under 15 seconds.
- Preserve immediate `ChatAcknowledgement` on inbound `ChatMessage` and ignore empty session control frames for telemetry.
