"""
Agentverse registration helper for CiteGuard.
"""

from __future__ import annotations

import os
from urllib.parse import quote

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass

from agent import is_placeholder_seed


def get_agent_address() -> str:
    seed = os.getenv("AGENT_SEED", "").strip()
    if is_placeholder_seed(seed):
        return "(set a unique AGENT_SEED in .env first)"
    name = os.getenv("AGENT_NAME", "citeguard")
    try:
        from uagents import Agent

        agent = Agent(name=name, seed=seed)
        return str(agent.address)
    except ImportError:
        return "(install requirements.txt to derive your live agent1q... address)"


def main() -> None:
    handle = os.getenv("NEXT_PUBLIC_FETCH_HANDLE", "citeguard").strip().lstrip("@")
    address = get_agent_address()
    project_id = os.getenv("MS_PROJECT_ID", "citeguard-a089c0").strip()
    ingest_key = os.getenv("MS_INGEST_KEY", "").strip()
    has_live_address = address.startswith("agent1")
    profile_url = (
        f"https://agentverse.ai/agents/details/{address}/profile"
        if has_live_address
        else "(derived once AGENT_SEED is set and requirements.txt is installed)"
    )

    print("=== CiteGuard · Fetch.ai Registration Card ===")
    print(f"Agent name:         {os.getenv('AGENT_NAME', 'citeguard')}")
    print(f"Agentverse address: {address}")
    print(f"Public profile URL: {profile_url}")
    print(f"ASI:One handle:     @{handle}")
    print(f"Direct ASI:One URL: https://asi1.ai/ai/{quote(handle, safe='')}")
    print(f"Live APIs:          Crossref + OpenAlex + arXiv (Zero paid keys)")
    print(f"Shipmas telemetry:  {'READY' if (project_id and ingest_key) else 'MISSING MS_INGEST_KEY'}")


if __name__ == "__main__":
    main()
