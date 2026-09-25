"""Live session runner for the operational dashboard (E8 case study).

Runs the dynamic engine for real -- the initial static solve (cached to
disk so session start is instant after the first run) and every
re-optimisation genuinely execute -- while pacing playback so idle
travel time is compressed and only real GA compute takes real wall time.
This is deliberately not `evrp.dynamic.engine.run_dynamic`: that function
blocks until the whole horizon is done and returns only the final state.
Here we need to yield incremental progress (vehicle positions,
disruption events, re-optimisation outcomes) as they happen, so a
WebSocket layer can stream them live.

Message types yielded by `LiveSession.run()`:
  - "session_config": {instance_path, seed, policy_name, speed_multiplier,
    static_budget_seconds, energy_model_name, population_size,
    offspring_per_generation, held_out_fraction, new_request_rate,
    customer_cancel_rate, station_outage_rate, horizon_s}, once, before
    anything else -- the run parameters, for display (not re-derivable
    from later messages). `horizon_s` is the simulated day length; with
    `speed_multiplier` it lets a client estimate real-world session
    duration.
  - "initial_plan": {vehicle_id: [stop dicts]} for every vehicle, once,
    before playback starts. Each stop dict is {node_id, kind, lat, lon,
    arrival_s, departure_s, charge_kwh}; charge_kwh is non-null only for
    kind="station" stops (from the same EvaluationResult.charge_kwh
    accounting the GA itself uses, not a separate estimate).
  - "vehicle_position": {vehicle_id, lat, lon, status, target_node_id,
    t_sim}, emitted at a fixed real-time cadence during playback.
  - "disruption_fired": {event_type, t_sim, payload}, the instant an
    event is dispatched (before its re-optimisation is computed).
  - "reoptimise_outcome": {vehicle_id, scope, accepted, reason, wall_s,
    old_cost, new_cost, churn, n_generations, n_evaluations, event_type},
    the instant a re-optimisation finishes.
  - "route_updated": {vehicle_id, stops}, whenever a vehicle's plan
    changes, so the frontend can refresh that vehicle's polyline.
  - "kpi_update": {t_sim, total_cost, vehicles_active, events_handled,
    events_accepted}, emitted alongside every other message.
  - "session_done": {final_cost}, once, at the end.

Every message is also appended to a JSONL transcript on disk -- the
permanent record of one live run, usable as a fallback replay if
anything glitches live, and as the E8 write-up's raw data.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from pathlib import Path

from api.live.timeline import VehicleTimeline, build_vehicle_timeline
from evrp.config import GAConfig
from evrp.domain.entities import Instance, Vehicle
from evrp.dynamic.events import (
    DisruptionRates,
    Event,
    EventType,
    generate_disruption_stream,
)
from evrp.dynamic.fleet_manager import FleetManager
from evrp.dynamic.policies import build_policy
from evrp.dynamic.reoptimise import reoptimise
from evrp.dynamic.rolling import advance_fleet
from evrp.dynamic.subinstance import build_sub_instance
from evrp.ga.engine import run_ga
from evrp.model.energy import ConstantRateModel, EnergyModel, PhysicsModel
from evrp.optimise.evaluator import compute_routes_cost
from evrp.rng import make_rng

ROOT = Path(__file__).resolve().parents[2]
STATIC_SOLVE_CACHE_DIR = Path(__file__).resolve().parent / ".cache" / "static_solve"
TRANSCRIPT_DIR = ROOT / "results" / "live_transcripts"

TICK_INTERVAL_S = 0.1  # real seconds between position updates during playback
# Bumped whenever solver behaviour changes enough that a cached static solve
# is no longer the answer the current code would give. 2: charging dwell in
# real seconds (Instance.time_units_per_hour) and rolling-horizon replans.
STATIC_SOLVE_CACHE_VERSION = 2


@dataclass
class LiveConfig:
    instance_path: str
    seed: int = 1
    policy_name: str = "P2"
    speed_multiplier: float = 60.0
    new_request_rate: float = 3.0
    customer_cancel_rate: float = 0.3
    station_outage_rate: float = 0.2
    held_out_fraction: float = 0.1
    static_budget_seconds: float = 30.0
    energy_model_name: str = "constant_rate"
    # docs/05 sec 5.4 knob 1, same default as run_dynamic / SimulatorConfig.
    commit_horizon_s: float = 900.0
    ga_overrides: dict = field(default_factory=dict)

    def ga_config(self) -> GAConfig:
        return GAConfig(
            population_size=25, offspring_per_generation=40,
            budget_seconds=self.static_budget_seconds,
            use_local_search=True, p_ls=0.20, **self.ga_overrides,
        )

    def cache_key(self) -> str:
        # energy_model_name must be part of this key -- the cached file is
        # the *static solve*, and a solve done under ConstantRateModel is
        # not a valid cached answer for a PhysicsModel session with the
        # same seed/instance/budget (found by comparing two live sessions
        # that differed only in energy_model_name and got byte-identical
        # initial routes -- the physics session was silently serving a
        # stale constant-rate solve).
        payload = json.dumps(
            dict(
                version=STATIC_SOLVE_CACHE_VERSION,
                instance_path=self.instance_path, seed=self.seed,
                held_out_fraction=self.held_out_fraction,
                static_budget_seconds=self.static_budget_seconds,
                energy_model_name=self.energy_model_name,
                ga_overrides=self.ga_overrides,
            ),
            sort_keys=True,
        )
        return hashlib.sha256(payload.encode()).hexdigest()[:16]


def _energy_model(name: str) -> EnergyModel:
    if name == "physics":
        return PhysicsModel()
    return ConstantRateModel(0.15)


def _stop_dicts(timeline: VehicleTimeline) -> list[dict]:
    return [
        dict(node_id=s.node_id, kind=s.kind, lat=s.lat, lon=s.lon,
             arrival_s=s.arrival_s, departure_s=s.departure_s,
             charge_kwh=s.charge_kwh)
        for s in timeline.stops
    ]


class LiveSession:
    def __init__(self, cfg: LiveConfig):
        self.cfg = cfg
        self.instance: Instance = Instance.from_json(ROOT / cfg.instance_path)
        self.vehicle: Vehicle = self.instance.vehicles[0]
        self.stations = {s.id: s for s in self.instance.stations}
        self.energy_model = _energy_model(cfg.energy_model_name)
        self.ga_cfg = cfg.ga_config()
        self.fleet = FleetManager()
        self.policy = build_policy(cfg.policy_name, self.instance)
        self.timelines: dict[int, VehicleTimeline] = {}
        self.horizon_s = self.instance.metadata.get("horizon_s", 28800.0)
        self._events: list[Event] = []
        self._transcript_path: Path | None = None

    def _rebuild_timeline(self, vid: int) -> None:
        """New timeline for a re-planned vehicle: the stops it has already
        driven are kept verbatim from its old timeline, the rest is walked
        from its last executed node at the time and charge it left it."""
        vs = self.fleet.state.vehicles[vid]
        if not vs.executed:
            route = vs.committed + vs.planned
            self.timelines[vid] = build_vehicle_timeline(
                vid, route, self.instance, self.energy_model, self.vehicle,
                self.stations,
            )
            return
        self.timelines[vid] = build_vehicle_timeline(
            vid, [vs.executed[-1], *vs.committed, *vs.planned], self.instance,
            self.energy_model, self.vehicle, self.stations,
            start_time_s=vs.free_at, start_soc_kwh=vs.soc_kwh,
            prefix=self.timelines[vid].stops[: len(vs.executed)],
        )

    # ------------------------------------------------------------------ #
    # Setup: static solve (cached) + held-out/cancel pools + event stream
    # ------------------------------------------------------------------ #

    def _load_or_solve_static(self) -> list[list[int]]:
        cache_path = STATIC_SOLVE_CACHE_DIR / f"{self.cfg.cache_key()}.json"
        if cache_path.exists():
            return json.loads(cache_path.read_text())["routes"]

        all_ids = sorted(c.id for c in self.instance.customers)
        n_hold = max(1, round(self.cfg.held_out_fraction * len(all_ids)))
        rng_hold = make_rng(self.cfg.seed, "live:held_out")
        held_out = set(rng_hold.choice(all_ids, size=n_hold, replace=False).tolist())
        self._held_out = held_out
        initial_ids = [i for i in all_ids if i not in held_out]

        sub0, node_map0 = build_sub_instance(self.instance, set(initial_ids))
        sub0_stations = {s.id: s for s in sub0.stations}
        routes0, _cost0, *_ = run_ga(
            sub0, self.vehicle, self.energy_model, sub0_stations, self.ga_cfg,
            seed=self.cfg.seed,
        )
        routes_full = [node_map0.translate_route(r) for r in routes0]

        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(dict(
            routes=routes_full, held_out=sorted(held_out),
        )))
        return routes_full

    def setup(self) -> None:
        cache_path = STATIC_SOLVE_CACHE_DIR / f"{self.cfg.cache_key()}.json"
        routes_full = self._load_or_solve_static()
        cached = json.loads(cache_path.read_text())
        held_out = set(cached["held_out"])
        self._held_out = held_out

        self.fleet.commit(routes_full)
        self.fleet.state.pending_requests.extend(sorted(held_out))

        all_ids = sorted(c.id for c in self.instance.customers)
        initial_ids = [i for i in all_ids if i not in held_out]

        rates = DisruptionRates(
            new_request=self.cfg.new_request_rate,
            customer_cancel=self.cfg.customer_cancel_rate,
            station_outage=self.cfg.station_outage_rate,
        )
        events = generate_disruption_stream(
            rates, horizon_s=self.horizon_s,
            rng=make_rng(self.cfg.seed, "live:events"),
            n_vehicles=len(routes_full), n_stations=len(self.instance.stations),
        )

        held_out_order = list(held_out)
        make_rng(self.cfg.seed, "live:assign").shuffle(held_out_order)
        request_pool = iter(held_out_order)
        cancellable_order = list(initial_ids)
        make_rng(self.cfg.seed, "live:cancel").shuffle(cancellable_order)
        cancel_pool = iter(cancellable_order)

        resolved: list[Event] = []
        for e in events:
            if e.type == EventType.NEW_REQUEST:
                cid = next(request_pool, None)
                if cid is None:
                    continue
                e = Event(e.type, e.time, {"customer_id": cid})
            elif e.type == EventType.CUSTOMER_CANCEL:
                cid = next(cancel_pool, None)
                if cid is None:
                    continue
                e = Event(e.type, e.time, {"customer_id": cid})
            resolved.append(e)
        self._events = resolved

        for vid, route in enumerate(routes_full):
            self.timelines[vid] = build_vehicle_timeline(
                vid, route, self.instance, self.energy_model, self.vehicle,
                self.stations,
            )

        TRANSCRIPT_DIR.mkdir(parents=True, exist_ok=True)
        self._transcript_path = (
            TRANSCRIPT_DIR / f"live_{self.cfg.cache_key()}_{int(time.time())}.jsonl"
        )

    # ------------------------------------------------------------------ #
    # Playback
    # ------------------------------------------------------------------ #

    def _log(self, msg: dict) -> None:
        if self._transcript_path is None:
            return
        with self._transcript_path.open("a") as f:
            f.write(json.dumps(msg) + "\n")

    def _kpi(self, t_sim: float, events_handled: int, events_accepted: int) -> dict:
        routes = [
            vs.executed + vs.committed + vs.planned
            for vs in self.fleet.state.vehicles.values()
        ]
        cost = compute_routes_cost(
            routes, self.instance, {s.id: s for s in self.instance.stations},
            self.energy_model, self.vehicle, c_vehicle=self.ga_cfg.c_vehicle,
        )
        return dict(
            type="kpi_update", t_sim=t_sim, total_cost=cost,
            vehicles_active=len(self.fleet.state.vehicles),
            events_handled=events_handled, events_accepted=events_accepted,
        )

    async def _animate_between(
        self, t0: float, t1: float
    ) -> AsyncIterator[dict]:
        if t1 <= t0:
            return
        real_duration = (t1 - t0) / self.cfg.speed_multiplier
        n_ticks = max(1, int(real_duration / TICK_INTERVAL_S))
        for i in range(1, n_ticks + 1):
            await asyncio.sleep(min(TICK_INTERVAL_S, real_duration / n_ticks))
            t_sim = t0 + (t1 - t0) * (i / n_ticks)
            for vid, tl in self.timelines.items():
                lat, lon, status, target = tl.position_at(t_sim)
                yield dict(
                    type="vehicle_position", vehicle_id=vid, lat=lat, lon=lon,
                    status=status, target_node_id=target, t_sim=t_sim,
                )

    async def run(self) -> AsyncIterator[dict]:
        config_msg = dict(
            type="session_config",
            instance_path=self.cfg.instance_path,
            seed=self.cfg.seed,
            policy_name=self.cfg.policy_name,
            speed_multiplier=self.cfg.speed_multiplier,
            static_budget_seconds=self.cfg.static_budget_seconds,
            energy_model_name=self.cfg.energy_model_name,
            population_size=self.ga_cfg.population_size,
            offspring_per_generation=self.ga_cfg.offspring_per_generation,
            held_out_fraction=self.cfg.held_out_fraction,
            new_request_rate=self.cfg.new_request_rate,
            customer_cancel_rate=self.cfg.customer_cancel_rate,
            station_outage_rate=self.cfg.station_outage_rate,
            horizon_s=self.horizon_s,
        )
        self._log(config_msg)
        yield config_msg

        initial_plan = {
            vid: _stop_dicts(tl)
            for vid, tl in self.timelines.items()
        }
        msg = dict(type="initial_plan", routes=initial_plan)
        self._log(msg)
        yield msg

        t_sim = 0.0
        events_handled = 0
        events_accepted = 0
        for event in self._events:
            async for tick in self._animate_between(t_sim, event.time):
                self._log(tick)
                yield tick
            t_sim = event.time

            # Freeze whatever has already happened (docs/05 sec 5.3-5.4)
            # before re-planning, so a replan continues each van's day from
            # where it is instead of restarting it from the depot.
            advance_fleet(
                self.fleet, t_sim, self.instance, self.energy_model,
                self.vehicle, self.stations, self.cfg.commit_horizon_s,
            )

            fired = dict(
                type="disruption_fired", event_type=event.type, t_sim=t_sim,
                payload=event.payload,
            )
            self._log(fired)
            yield fired

            outcome = await asyncio.to_thread(
                reoptimise, event, self.fleet, self.policy, self.instance,
                self.vehicle, self.energy_model, self.stations, self.ga_cfg,
                self.cfg.seed,
            )
            events_handled += 1
            if outcome.accepted:
                events_accepted += 1

            outcome_msg = dict(
                type="reoptimise_outcome", vehicle_id=outcome.vehicle_id,
                scope=list(outcome.scope), accepted=outcome.accepted,
                reason=outcome.reason, wall_s=outcome.wall_s,
                old_cost=outcome.old_cost, new_cost=outcome.new_cost,
                churn=outcome.churn, t_sim=t_sim,
                n_generations=outcome.n_generations,
                n_evaluations=outcome.n_evaluations,
                event_type=event.type,
            )
            self._log(outcome_msg)
            yield outcome_msg

            # p0_direct outcomes (a NEW_REQUEST inserted or a customer
            # cancelled with no re-optimisation) mutate exactly
            # outcome.vehicle_id's plan but report an empty `scope` (P0
            # never had a scope to begin with) -- without this fallback,
            # that vehicle's polyline would silently go stale after every
            # direct insertion/removal.
            changed_vehicles = set(outcome.scope)
            direct_change = (
                not changed_vehicles
                and outcome.accepted
                and outcome.vehicle_id is not None
            )
            if direct_change:
                changed_vehicles = {outcome.vehicle_id}

            for vid in changed_vehicles:
                self._rebuild_timeline(vid)
                updated = dict(
                    type="route_updated", vehicle_id=vid,
                    stops=_stop_dicts(self.timelines[vid]),
                )
                self._log(updated)
                yield updated

            kpi = self._kpi(t_sim, events_handled, events_accepted)
            self._log(kpi)
            yield kpi

        async for tick in self._animate_between(t_sim, self.horizon_s):
            self._log(tick)
            yield tick

        final = self._kpi(self.horizon_s, events_handled, events_accepted)
        done = dict(type="session_done", final_cost=final["total_cost"])
        self._log(done)
        yield done
