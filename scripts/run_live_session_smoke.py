"""Standalone smoke test for LiveSession (Step 1 of the live dashboard,
no WebSocket/frontend involved yet). Prints every yielded message type
and a few samples, so pacing and real reoptimise() calls can be checked
by eye before building the transport layer around it.
"""

from __future__ import annotations

import asyncio
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from api.live.session import LiveConfig, LiveSession  # noqa: E402


async def main():
    cfg = LiveConfig(
        instance_path="data/instances/bengaluru_n100_seed42.json",
        seed=1,
        policy_name="P1",
        speed_multiplier=1800.0,  # 30 sim-minutes per real second
        new_request_rate=3.0,
        customer_cancel_rate=0.3,
        station_outage_rate=0.2,
        breakdown_rate=0.5,
        traffic_surge_rate=1.0,
        held_out_fraction=0.1,
        static_budget_seconds=10.0,
    )
    session = LiveSession(cfg)

    t0 = time.perf_counter()
    session.setup()
    print(f"setup() took {time.perf_counter() - t0:.1f}s")
    print(f"transcript: {session._transcript_path}")

    counts: dict[str, int] = {}
    t_start = time.perf_counter()
    async for msg in session.run():
        counts[msg["type"]] = counts.get(msg["type"], 0) + 1
        if msg["type"] in ("disruption_fired", "reoptimise_outcome", "session_done"):
            print(msg)
    wall = time.perf_counter() - t_start

    print(f"\nPlayback wall time: {wall:.1f}s")
    print("Message counts:", counts)


if __name__ == "__main__":
    asyncio.run(main())
