"""The day as it would have been driven had everything been known in advance.

The reference re-planning is measured against (docs/11 sec 11.3). The same
vans, the same prices and the same rules hold as for the policies, but at the
start of the day the plan already knows

* which new orders come in. They still cannot be served before they do;
* which orders are cancelled. They are never driven to;
* when and where roads are slow and stations closed;
* which van breaks down when. What it has collected by then counts, and
  bringing it home is paid for, as for the policies.

It is found by search (evrp.dynamic.joint), so it is the best plan *found*:
an upper bound on the cost of perfect information, not a proven optimum.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from evrp.config import DynamicConfig, GAConfig
from evrp.domain.conditions import Conditions, Slowdown
from evrp.domain.entities import Instance, Vehicle
from evrp.domain.state import FleetState, VehicleStatus
from evrp.dynamic.events import Event, EventType
from evrp.dynamic.fleet_manager import FleetManager
from evrp.dynamic.joint import Plan, improve_plan, plan_rank, van_rank
from evrp.dynamic.kpi import check_run, executed_cost, recovery_cost
from evrp.dynamic.planner import Planner
from evrp.dynamic.rolling import advance_fleet
from evrp.model.energy import EnergyModel


@dataclass(frozen=True)
class KnownDay:
    instance: Instance  # windows of new orders open when they come in, or later
    conditions: Conditions
    promised: frozenset[int]  # orders known from the start and not cancelled
    released: frozenset[int]  # orders that come in during the day
    cancelled: frozenset[int]
    gone_from: dict[int, float]  # van -> time of its total breakdown


def known_day(
    instance: Instance, events: Sequence[Event], held_out: Sequence[int],
    dynamic: DynamicConfig,
) -> KnownDay:
    """Everything a day's (resolved) events will bring."""
    conditions, release = Conditions(), {}
    cancelled, gone_from = set(), {}
    for e in sorted(events, key=lambda e: e.time):
        load = e.payload
        if e.type == EventType.NEW_REQUEST:
            release[load["customer_id"]] = e.time
        elif e.type == EventType.CUSTOMER_CANCEL:
            cancelled.add(load["customer_id"])
        elif e.type == EventType.STATION_OUTAGE:
            sid = 1 + len(instance.customers) + load["station_idx"]
            until = e.time + load.get("duration_s", dynamic.outage_duration_s)
            # A station holds one closure. Two separate ones are joined, which
            # can only make this reference dearer.
            start = conditions.closures.get(sid, (e.time, 0.0))[0]
            conditions = conditions.close_station(sid, start, until)
        elif e.type == EventType.VEHICLE_BREAKDOWN:
            vid = load["vehicle_id"]
            if load.get("severity") == "total":
                gone_from.setdefault(vid, e.time)
            else:
                conditions = conditions.slow_down(Slowdown(
                    e.time, e.time + load.get(
                        "duration_s", dynamic.partial_breakdown_s),
                    1.0 / dynamic.partial_breakdown_speed, vehicle_id=vid))
        elif e.type == EventType.TRAFFIC_SURGE:
            nodes = load.get("nodes")
            conditions = conditions.slow_down(Slowdown(
                e.time, e.time + load["duration_s"], load["multiplier"],
                None if nodes is None else frozenset(nodes)))
    customers = tuple(
        dataclasses.replace(c, tw_start=max(c.tw_start, release.get(c.id, 0.0)))
        for c in instance.customers)
    return KnownDay(
        dataclasses.replace(instance, customers=customers), conditions,
        frozenset(c.id for c in customers) - set(held_out) - cancelled,
        frozenset(release), frozenset(cancelled), gone_from)


def solve_hindsight(
    day: KnownDay,
    starts: Sequence[Sequence[Sequence[int]]],
    vehicle: Vehicle,
    energy_model: EnergyModel | None,
    config: GAConfig,
    dynamic: DynamicConfig,
    budget_s: float,
    rng: np.random.Generator,
) -> FleetState:
    """Search from each of `starts` (routes by van; whoever is missing in them
    is inserted) and drive the best plan found. Returns the finished fleet."""
    n_vans = max(len(s) for s in starts)
    wanted = day.promised | day.released
    fleet = FleetManager()
    fleet.commit([[0, 0] for _ in range(n_vans)])
    fleet.state.conditions = day.conditions
    planner = Planner(fleet, day.instance, vehicle, energy_model, config, dynamic)
    leave_out = {c: config.unserved_penalty for c in day.released}

    best, best_rank = None, (math.inf, math.inf)
    for routes in starts:
        tails = {vid: [0] for vid in range(n_vans)}
        for vid, route in enumerate(routes):
            seq = [n for n in route[1:] if n == 0 or n in wanted]
            if any(seq):
                # The route as given, chargers included, is among the options:
                # what a policy has driven must stay possible.
                given = [n for n in route[1:] if n in wanted or n in (
                    0, *planner.stations)]
                tails[vid] = min(
                    (planner.best_tail(vid, seq), given if given[-1] == 0
                     else [*given, 0]),
                    key=lambda t, v=vid: van_rank(planner, v, t, day.gone_from))
        served = {n for t in tails.values() for n in planner.customers(t)}
        plan, _n = improve_plan(
            planner, Plan(tails, tuple(sorted(wanted - served))), leave_out,
            budget_s / len(starts), rng, day.gone_from)
        rank = plan_rank(planner, plan, leave_out, day.gone_from)
        if rank < best_rank:
            best, best_rank = plan, rank

    if best_rank[0]:
        raise RuntimeError("no hindsight plan that every van can drive was found")
    state = fleet.state
    planned = sum(
        van_rank(planner, vid, tail, day.gone_from)[1]
        for vid, tail in best.tails.items())
    for vid, tail in best.tails.items():
        if vid in day.gone_from:
            tail = planner.until_breakdown(vid, tail, day.gone_from[vid])[0]
        planner.install(vid, tail)
    advance_fleet(
        fleet, math.inf, day.instance, energy_model, vehicle, planner.stations, 0.0)
    state.cancelled = sorted(day.cancelled)
    state.rejected = sorted(set(best.left_out) & day.released)
    state.unserved = sorted(set(best.left_out) & day.promised)
    everyone = {c.id for c in day.instance.customers}
    state.pending_requests = sorted(everyone - wanted - day.cancelled)
    check_run(state, day.instance, vehicle)
    for vid, until in day.gone_from.items():
        vs = state.vehicles.get(vid)
        if vs and planner.customers(vs.executed) and vs.log[-1].arrival_s > until:
            raise RuntimeError(f"vehicle {vid} drives on after its breakdown")
        if vs:
            vs.status = VehicleStatus.BROKEN  # its way home is paid for
    # A plan chosen on a wrong price is not the best one found.
    cost, _kpi = executed_cost(state, day.instance, config, dynamic)
    driven = cost.total - cost.penalty_unserved + recovery_cost(
        state, day.instance, config)
    if not math.isclose(planned, driven, rel_tol=1e-6, abs_tol=1e-6):
        raise RuntimeError(f"planned at {planned:.2f} but driven at {driven:.2f}")
    return state



def book_vans(
    instance: Instance,
    routes: Sequence[Sequence[int]],
    held_out: Sequence[int],
    vehicle: Vehicle,
    energy_model: EnergyModel | None,
    config: GAConfig,
    dynamic: DynamicConfig,
    lateness_weight: float,
    budget_s: float,
    rng: np.random.Generator,
) -> tuple[list[list[int]], FleetState]:
    """The morning plan: go on from the GA's one-trip `routes` with second
    trips and `config.c_vehicle` for every van that goes out. Returns the
    routes of the vans needed and the day as it goes if nothing happens.

    lateness_weight: high, so that nobody is promised a late visit."""
    state = solve_hindsight(
        known_day(instance, [], held_out, dynamic), [routes], vehicle, energy_model,
        config, dynamic.model_copy(update=dict(lateness_weight=lateness_weight)),
        budget_s, rng)
    driven = [vs.executed for vs in state.vehicles.values()]
    return [r for r in driven if any(r)], state


__all__ = ["KnownDay", "book_vans", "known_day", "solve_hindsight"]
