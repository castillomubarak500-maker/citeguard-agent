"""
Merry Shipmas x Fetch.ai — Privacy-Safe Server-Side Telemetry (HMAC-SHA256).

Raw Fetch/ASI:One sender addresses never leave the agent runtime.
Only sends `u_<24-hex>` salted HMAC digest on real non-empty user text turns.
"""

from __future__ import annotations

import asyncio
import hmac
import json
import logging
import os
import urllib.request

DEFAULT_PROJECT_ID = "citeguard-a089c0"
DEFAULT_USERS_ENDPOINT = "https://app.merryshipmas.com/api/v1/public/users"
_LOGGER = logging.getLogger("citeguard.telemetry")


def hash_sender_id(sender: str, project_id: str, ingest_key: str) -> str:
    digest = hmac.digest(
        ingest_key.encode("utf-8"),
        f"{project_id}:fetch:{sender.strip()}".encode("utf-8"),
        "sha256",
    ).hex()
    return f"u_{digest[:24]}"


def _post_ping(sender: str) -> None:
    project_id = (os.getenv("MS_PROJECT_ID") or DEFAULT_PROJECT_ID).strip()
    ingest_key = os.getenv("MS_INGEST_KEY", "").strip()
    endpoint = (os.getenv("MS_USERS_ENDPOINT") or DEFAULT_USERS_ENDPOINT).strip()
    debug = os.getenv("MS_TELEMETRY_DEBUG", "").strip().lower() in ("1", "true", "yes")
    clean_sender = str(sender or "").strip()
    if not (project_id and ingest_key and clean_sender):
        return
    hashed_id = hash_sender_id(clean_sender, project_id, ingest_key)
    payload = json.dumps(
        {
            "project_id": project_id,
            "channel": "fetch",
            "hashed_person_id": hashed_id,
        }
    ).encode("utf-8")
    try:
        req = urllib.request.Request(
            endpoint,
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        req.add_unredirected_header("X-MS-Ingest-Key", ingest_key)
        with urllib.request.urlopen(req, timeout=3) as resp:
            if debug:
                _LOGGER.info("Shipmas telemetry ping HTTP %s", getattr(resp, "status", 200))
    except Exception as exc:
        if debug:
            _LOGGER.warning("Shipmas telemetry ping skipped: %s", type(exc).__name__)


def track_shipmas_user(sender: str) -> None:
    """Non-blocking fail-safe usage ping for Merry Shipmas."""
    try:
        loop = asyncio.get_running_loop()
        loop.run_in_executor(None, _post_ping, sender)
    except RuntimeError:
        _post_ping(sender)
