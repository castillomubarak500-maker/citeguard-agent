"""
Build a single self-contained `agentverse_hosted.py` for Agentverse Hosted Agents.
Keeps `citeguard_core.py` as the single source of truth so hosted and local code never drift.
"""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent
CORE = (ROOT / "citeguard_core.py").read_text(encoding="utf-8")

HOSTED_WRAPPER = '''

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
    return "\\n".join(parts).strip()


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
            f"### {AGENT_BRAND} · Fast Fallback (SLA Guard Triggered)\\n\\n"
            "Upstream scholarly APIs took longer than expected, so I returned early instead of hanging.\\n\\n"
            "**Next actions:** Retry with a direct DOI (`10.1038/nature14539`), arXiv ID (`1706.03762`), or send `DEMO`.\\n\\n"
            f"`{AGENT_BRAND} | status: fallback_timeout | latency: {elapsed_ms} ms`"
        )
    except Exception as exc:
        elapsed_ms = int((time.perf_counter() - started) * 1000)
        ctx.logger.error(f"CiteGuard error: {type(exc).__name__}: {exc}")
        reply_text = (
            f"### {AGENT_BRAND} · Temporary Upstream Error\\n\\n"
            f"Could not complete that scholarly lookup right now (`{type(exc).__name__}`).\\n\\n"
            "**Next actions:** Retry in a few seconds, or send `DEMO` to verify live status.\\n\\n"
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
'''

out_path = ROOT / "agentverse_hosted.py"
out_path.write_text(CORE.rstrip() + "\n" + HOSTED_WRAPPER.lstrip(), encoding="utf-8")
print(f"Built {out_path} ({out_path.stat().st_size} bytes)")
