"""
CiteGuard Fetch.ai uAgents / Agentverse Runner.

Features:
- Immediate ChatAcknowledgement on every inbound ChatMessage (prevents silent hangs)
- Hard 15s asyncio.wait_for SLA guard with clean fallback card
- Live parallel Crossref + OpenAlex + arXiv verification & paper radar
- Per-sender stateful interactive follow-ups (bib 1, similar 1, pdf 1)
- Non-blocking Merry Shipmas HMAC-SHA256 telemetry on real text turns only
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import os
import time
from datetime import datetime, timezone
from typing import Awaitable, Callable, Sequence
from uuid import uuid4

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass

from citeguard_core import AGENT_BRAND, handle_citeguard_sync
from fetch_users_ping import track_shipmas_user

logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(name)s: %(message)s")
LOGGER = logging.getLogger("citeguard.agent")

_PLACEHOLDER_SEEDS = {
    "",
    "replace-with-a-unique-random-seed-phrase",
    "replace-with-a-random-seed-phrase",
    "shipmas-dev-seed-change-me",
}


def _float_env(name: str, default: float) -> float:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        val = float(raw)
        return val if val > 0 else default
    except ValueError:
        return default


def _int_env(name: str, default: int) -> int:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        val = int(raw)
        return val if val > 0 else default
    except ValueError:
        return default


def is_placeholder_seed(seed: str) -> bool:
    cleaned = (seed or "").strip()
    return cleaned in _PLACEHOLDER_SEEDS or cleaned.startswith("replace-with-")


def extract_user_text(content_items: Sequence[object]) -> str:
    """Extract non-empty text parts while ignoring session control frames."""
    parts: list[str] = []
    for item in content_items:
        item_type = getattr(item, "type", "")
        text = getattr(item, "text", None)
        if item_type == "text" and isinstance(text, str) and text.strip():
            parts.append(text.strip())
    return "\n".join(parts).strip()


async def run_specialist_task(
    user_text: str,
    *,
    sender: str = "local-tester",
    storage_getter=None,
    storage_setter=None,
) -> dict:
    return await asyncio.to_thread(
        handle_citeguard_sync,
        user_text,
        sender=sender,
        storage_getter=storage_getter,
        storage_setter=storage_setter,
    )


async def handle_user_query(
    user_text: str,
    *,
    sender: str = "local-tester",
    sla_seconds: float | None = None,
    worker: Callable[[str], Awaitable[dict]] | None = None,
    track_usage: bool = True,
    storage_getter=None,
    storage_setter=None,
) -> str:
    """Core async query handler enforcing hard <15s SLA guard and telemetry ping."""
    clean_text = (user_text or "").strip()
    if not clean_text:
        return ""

    if track_usage:
        track_shipmas_user(sender)

    deadline = _float_env("AGENT_SLA_SECONDS", 15.0) if sla_seconds is None else sla_seconds
    started = time.perf_counter()

    try:
        if worker is not None:
            result = await asyncio.wait_for(worker(clean_text), timeout=deadline)
        else:
            result = await asyncio.wait_for(
                run_specialist_task(
                    clean_text,
                    sender=sender,
                    storage_getter=storage_getter,
                    storage_setter=storage_setter,
                ),
                timeout=deadline,
            )
        return str(result.get("text", "")).strip()
    except asyncio.TimeoutError:
        elapsed_ms = int((time.perf_counter() - started) * 1000)
        LOGGER.warning("SLA timeout after %d ms (deadline=%.1fs)", elapsed_ms, deadline)
        return (
            f"### {AGENT_BRAND} · Fast Fallback (SLA Guard Triggered)\n\n"
            "Upstream scholarly APIs took longer than expected, so I returned early instead of hanging.\n\n"
            "**Next actions:** Retry with a direct DOI (`10.1038/nature14539`), arXiv ID (`1706.03762`), or send `DEMO`.\n\n"
            f"`{AGENT_BRAND} | status: fallback_timeout | latency: {elapsed_ms} ms`"
        )
    except Exception as exc:
        elapsed_ms = int((time.perf_counter() - started) * 1000)
        LOGGER.error("Specialist task failed after %d ms: %s: %s", elapsed_ms, type(exc).__name__, exc)
        return (
            f"### {AGENT_BRAND} · Temporary Upstream Error\n\n"
            f"Could not complete that scholarly lookup right now (`{type(exc).__name__}`).\n\n"
            "**Next actions:** Retry in a few seconds, or send `DEMO` to verify live status.\n\n"
            f"`{AGENT_BRAND} | status: fallback_error | latency: {elapsed_ms} ms`"
        )


def create_uagent():
    """Construct the uAgents Agent + Chat Protocol instance."""
    from uagents import Agent, Context, Protocol
    from uagents_core.contrib.protocols.chat import (
        ChatAcknowledgement,
        ChatMessage,
        EndSessionContent,
        StartSessionContent,
        TextContent,
        chat_protocol_spec,
    )

    seed = os.getenv("AGENT_SEED", "").strip()
    if is_placeholder_seed(seed) and os.getenv("ALLOW_DEV_SEED", "").lower() != "true":
        raise ValueError(
            "Set a unique AGENT_SEED in .env so your agent does not collide on Agentverse. "
            'Generate one with: python -c "import secrets; print(secrets.token_hex(24))"'
        )

    agent = Agent(
        name=os.getenv("AGENT_NAME", "citeguard"),
        seed=seed or "shipmas-dev-seed-change-me",
        port=_int_env("AGENT_PORT", 8001),
        mailbox=os.getenv("AGENT_MAILBOX", "true").lower() == "true",
    )

    chat_proto = Protocol(spec=chat_protocol_spec)

    @chat_proto.on_message(ChatMessage)
    async def on_chat_message(ctx: Context, sender: str, msg: ChatMessage):
        # 1. Immediate acknowledgement so ASI:One knows the agent is alive
        await ctx.send(
            sender,
            ChatAcknowledgement(
                timestamp=datetime.now(timezone.utc),
                acknowledged_msg_id=msg.msg_id,
            ),
        )

        # 2. Inspect session lifecycle frames and extract user text
        for item in msg.content:
            if isinstance(item, StartSessionContent):
                ctx.logger.info("Chat session started (msg_id=%s)", msg.msg_id)
            elif isinstance(item, EndSessionContent):
                ctx.logger.info("Chat session ended (msg_id=%s)", msg.msg_id)

        user_text = extract_user_text(msg.content)
        if not user_text:
            return

        # 3. Non-blocking Merry Shipmas usage ping (real text turns only)
        track_shipmas_user(sender)
        ctx.logger.info("CiteGuard handling inbound text (%d chars)", len(user_text))

        # 4. Run specialist workflow under the hard <15s SLA guard
        reply_text = await handle_user_query(
            user_text,
            sender=sender,
            track_usage=False,
            storage_getter=ctx.storage.get,
            storage_setter=ctx.storage.set,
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
        ctx.logger.debug("Ack for %s", msg.acknowledged_msg_id)

    agent.include(chat_proto, publish_manifest=True)
    return agent


def main() -> None:
    parser = argparse.ArgumentParser(description="CiteGuard Fetch.ai uAgent")
    parser.add_argument(
        "--local-test",
        type=str,
        default=None,
        help="Run a single query locally and print the structured reply without starting uAgents.",
    )
    args = parser.parse_args()

    if args.local_test is not None:
        output = asyncio.run(handle_user_query(args.local_test, track_usage=False))
        print(output)
        return

    agent = create_uagent()
    print(f"Starting {AGENT_BRAND} Fetch.ai agent: {agent.name}")
    print(f"Agentverse address: {agent.address}")
    print(f"Agentverse profile: https://agentverse.ai/agents/details/{agent.address}/profile")
    agent.run()


if __name__ == "__main__":
    main()
