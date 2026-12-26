"""Live session control + WebSocket streaming.

v1 scope: one active session at a time (a single curated demo run, not
a multi-tenant product -- see the live dashboard plan). Every message
`LiveSession.run()` yields is broadcast to every connected client. A
client connecting mid-session is replayed the run so far, compacted:
every non-position message in order, then only the *latest*
`vehicle_position` per vehicle (a full day is thousands of ticks per
vehicle, none of which a late joiner needs).

Control messages added on top of `LiveSession`'s own stream:
  - "session_reset": {}, broadcast when a new session starts, so every
    open client (not just the one that pressed Start) drops the previous
    run's state.
  - "phase": {phase, detail, started_at_ms}, phase is one of "idle" | "solving" |
    "running" | "done" | "stopped" | "error". "solving" covers the static
    GA solve inside `LiveSession.setup`, which can take the full static
    budget when the solve is not cached. `started_at_ms` is the wall-clock
    time the run was started, so a late joiner can show true elapsed time.

Saved runs: every session writes a JSONL transcript (see session.py).
`/live/transcripts` lists them and `/live/transcripts/{name}` returns one
without its position ticks, for whole-day replay in the Simulation view.
"""

from __future__ import annotations

import asyncio
import json
import re
import time
from typing import Literal

from fastapi import APIRouter, HTTPException, WebSocket, WebSocketDisconnect
from pydantic import BaseModel, Field, field_validator

from api.live.session import ROOT, TRANSCRIPT_DIR, LiveConfig, LiveSession

router = APIRouter()

_TRANSCRIPT_NAME = re.compile(r"^live_[0-9a-f]+_\d+$")


class StartRequest(BaseModel):
    """What a visitor may ask for. The bounds keep one request from tying up
    the machine; within them any run is legitimate."""

    instance_path: str = "data/instances/bengaluru_n100_seed42.json"
    seed: int = Field(1, ge=0, le=2**31)
    policy_name: Literal["P0", "P1", "P2", "P3", "P4"] = "P2"
    speed_multiplier: float = Field(120.0, ge=1, le=100_000)
    new_request_rate: float = Field(3.0, ge=0, le=60)
    customer_cancel_rate: float = Field(0.3, ge=0, le=60)
    station_outage_rate: float = Field(0.2, ge=0, le=60)
    breakdown_rate: float = Field(0.0, ge=0, le=60)
    traffic_surge_rate: float = Field(0.0, ge=0, le=60)
    held_out_fraction: float = Field(0.1, ge=0, le=0.9)
    static_budget_seconds: float = Field(30.0, gt=0, le=300)
    energy_model: Literal["constant_rate", "physics"] = "constant_rate"

    @field_validator("instance_path")
    @classmethod
    def _known_instance(cls, value: str) -> str:
        path = (ROOT / value).resolve()
        if path.parent != (ROOT / "data/instances").resolve() or not path.is_file():
            raise ValueError("no such instance")
        return value


class LiveManager:
    def __init__(self) -> None:
        self.session: LiveSession | None = None
        self.task: asyncio.Task | None = None
        self.clients: set[WebSocket] = set()
        self.history: list[dict] = []
        self.latest_positions: dict[int, dict] = {}
        self.started_at_ms: float | None = None
        self.phase: dict = dict(
            type="phase", phase="idle", detail="", started_at_ms=None,
        )
        # Held while broadcasting and while replaying to a new client, so a
        # late joiner receives replay-then-live in order, never interleaved.
        self.lock = asyncio.Lock()

    @property
    def running(self) -> bool:
        return self.task is not None and not self.task.done()

    async def start(self, req: StartRequest) -> None:
        if self.running:
            raise RuntimeError("a live session is already running")
        cfg = LiveConfig(
            instance_path=req.instance_path, seed=req.seed,
            policy_name=req.policy_name, speed_multiplier=req.speed_multiplier,
            new_request_rate=req.new_request_rate,
            customer_cancel_rate=req.customer_cancel_rate,
            station_outage_rate=req.station_outage_rate,
            breakdown_rate=req.breakdown_rate,
            traffic_surge_rate=req.traffic_surge_rate,
            held_out_fraction=req.held_out_fraction,
            static_budget_seconds=req.static_budget_seconds,
            energy_model_name=req.energy_model,
        )
        self.history = []
        self.latest_positions = {}
        self.started_at_ms = time.time() * 1000.0
        await self._broadcast(dict(type="session_reset"))
        # Setup (the static GA solve) runs inside the task, so the HTTP
        # request returns immediately and clients see "solving" over the
        # socket instead of a request hanging for the whole static budget.
        self.task = asyncio.create_task(self._run(cfg))

    async def _set_phase(self, phase: str, detail: str = "") -> None:
        self.phase = dict(
            type="phase", phase=phase, detail=detail,
            started_at_ms=self.started_at_ms,
        )
        await self._broadcast(self.phase)

    async def _run(self, cfg: LiveConfig) -> None:
        try:
            await self._set_phase("solving", "Building the initial plan")
            self.session = LiveSession(cfg)
            await asyncio.to_thread(self.session.setup)
            await self._set_phase("running")
            async for msg in self.session.run():
                if msg["type"] == "vehicle_position":
                    self.latest_positions[msg["vehicle_id"]] = msg
                else:
                    self.history.append(msg)
                await self._broadcast(msg)
            await self._set_phase("done")
        except asyncio.CancelledError:
            await self._set_phase("stopped")
            raise
        except Exception as exc:  # surfaced to the UI, not swallowed
            await self._set_phase("error", f"{type(exc).__name__}: {exc}")
            raise

    async def _broadcast(self, msg: dict) -> None:
        async with self.lock:
            dead = []
            for ws in list(self.clients):
                try:
                    await ws.send_json(msg)
                except Exception:
                    dead.append(ws)
            for ws in dead:
                self.clients.discard(ws)

    def stop(self) -> None:
        if self.task is not None:
            self.task.cancel()


manager = LiveManager()


@router.post("/live/start")
async def live_start(req: StartRequest) -> dict:
    try:
        await manager.start(req)
    except RuntimeError as e:
        raise HTTPException(status_code=409, detail=str(e)) from e
    return {"status": "started"}


@router.post("/live/stop")
async def live_stop() -> dict:
    manager.stop()
    return {"status": "stopped"}


@router.get("/live/status")
async def live_status() -> dict:
    return {
        "running": manager.running,
        "phase": manager.phase["phase"],
        "n_messages": len(manager.history),
    }


@router.get("/live/transcripts")
async def live_transcripts() -> list[dict]:
    """Saved runs, newest first, each with its run configuration (the
    transcript's first line) and whether it reached `session_done`."""
    if not TRANSCRIPT_DIR.exists():
        return []
    out = []
    paths = sorted(
        TRANSCRIPT_DIR.glob("live_*.jsonl"), key=lambda q: q.stat().st_mtime,
        reverse=True,
    )
    for p in paths:
        try:
            with p.open("rb") as f:
                first = json.loads(f.readline())
                f.seek(max(0, p.stat().st_size - 4096))
                tail = f.read().decode("utf-8", errors="replace")
        except (OSError, json.JSONDecodeError):
            continue
        if first.get("type") != "session_config":
            continue
        final_cost = None
        for line in tail.splitlines()[1:]:  # first line may be cut mid-way
            if '"session_done"' in line:
                final_cost = json.loads(line)["final_cost"]
        out.append(dict(
            name=p.stem, modified=p.stat().st_mtime, size_bytes=p.stat().st_size,
            complete=final_cost is not None, final_cost=final_cost,
            config=first,
        ))
    return out


@router.get("/live/transcripts/{name}")
async def live_transcript(name: str) -> list[dict]:
    if not _TRANSCRIPT_NAME.match(name):
        raise HTTPException(status_code=400, detail="bad transcript name")
    p = TRANSCRIPT_DIR / f"{name}.jsonl"
    if not p.exists():
        raise HTTPException(status_code=404, detail="transcript not found")
    msgs = []
    with p.open() as f:
        for line in f:
            # Cheap pre-filter: position ticks are ~all of a transcript's
            # bytes and the replay view recomputes positions from stops.
            if '"vehicle_position"' in line:
                continue
            msgs.append(json.loads(line))
    return msgs


@router.websocket("/live/stream")
async def live_stream(ws: WebSocket) -> None:
    await ws.accept()
    try:
        async with manager.lock:
            replay = [
                manager.phase, *manager.history,
                *manager.latest_positions.values(),
            ]
            for msg in replay:
                await ws.send_json(msg)
            manager.clients.add(ws)
        while True:
            await ws.receive_text()
    except WebSocketDisconnect:
        pass
    finally:
        manager.clients.discard(ws)
