"""Rolling-horizon clock advancement (docs/05 sec 5.3-5.5).

`advance_fleet` moves every vehicle's plan forward to clock time `t`:

* a node whose departure time is <= t is **executed**, and what happened
  there is written to the vehicle's log;
* the node the vehicle is currently driving to or serving is **committed**
  (the current leg is always frozen, assumption A8), as is every later
  node it reaches by `t + commit_horizon_s` (sec 5.4 knob 1);
* the rest stays **planned**, the only part a re-optimisation may touch.

Times come from `evaluate_route`'s earliest-feasible schedule, walked from
the vehicle's last executed node at its recorded departure time and state
of charge, under the conditions in force -- the same walk the optimiser
costs routes with, so what counts as "already happened" is exactly what the
plan said would happen. The log is therefore the record the final figures
are computed from (evrp.dynamic.kpi): nothing is simulated a second time.

With `wait_first`, a vehicle that would arrive before a customer's window
opens waits where it is instead of at the customer's door. Service starts at
the same time, but until it leaves its next leg is not frozen, so it can
still be sent elsewhere.

`plan_start` gives a re-optimisation its starting point: the last frozen
node, when the vehicle leaves it, with what charge and with what load on
board (sec 5.5's start_nodes / start_time / start_soc).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from evrp.domain.entities import Instance, Station, Vehicle
from evrp.domain.state import (
    FleetState,
    StationStatus,
    StopRecord,
    VehicleState,
    VehicleStatus,
)
from evrp.dynamic.fleet_manager import FleetManager
from evrp.model.energy import EnergyModel
from evrp.optimise.evaluator import EvaluationResult, evaluate_route


@dataclass(frozen=True)
class PlanStart:
    """Where the re-plannable part of one vehicle's route begins.

    `keep` is the part of `planned` that must survive a re-plan unchanged:
    only non-empty for a vehicle that has not been advanced yet, whose
    `planned` still begins with the depot it starts from. The re-plannable
    nodes are `tail`; a new plan is installed as `keep + new_tail`.
    """

    anchor: int
    depart_s: float
    soc_kwh: float
    keep: list[int]
    tail: list[int]
    payload_kg: float = 0.0
    # Already lost on the frozen stretch before the anchor. A decision about a
    # frozen stop (evrp.dynamic.reoptimise._repair) has to answer for them.
    late_s: float = 0.0
    short_kwh: float = 0.0


def _start_vehicle(vs: VehicleState, instance: Instance, vehicle: Vehicle) -> None:
    """A vehicle that has never been advanced leaves the depot when it opens,
    charged to its initial state -- move that depot into `executed`."""
    if vs.executed or not vs.planned:
        return
    vs.executed = [vs.planned[0]]
    vs.planned = vs.planned[1:]
    vs.free_at = instance.depot.tw_start_s
    vs.soc_kwh = vehicle.soc_init_frac * vehicle.capacity_kwh
    vs.log = [StopRecord(vs.executed[0], vs.free_at, vs.free_at, vs.free_at,
                         0.0, vs.soc_kwh)]


def payload_after(payload_kg: float, nodes: list[int], instance: Instance) -> float:
    """Load on board after visiting `nodes`: orders are collected on the way
    and unloaded at the depot, as in `evaluate_route`."""
    for n in nodes:
        if n == 0:
            payload_kg = 0.0
        elif n <= len(instance.customers):
            payload_kg += instance.customers_by_id(n).demand_kg
    return payload_kg


def walk_plan(
    vs: VehicleState,
    state: FleetState,
    instance: Instance,
    energy_model: EnergyModel | None,
    vehicle: Vehicle,
    stations: Mapping[int, Station],
) -> tuple[list[int], EvaluationResult]:
    """The vehicle's remaining route from its last executed node, and its
    schedule. Charges at committed stations are as decided when they were
    frozen; the others follow from the rest of the plan."""
    route = [vs.executed[-1], *vs.committed, *vs.planned]
    return route, evaluate_route(
        route, instance, energy_model, vehicle, stations,
        start_time_s=vs.free_at, start_soc_kwh=vs.soc_kwh,
        start_payload_kg=vs.payload_kg,
        fixed_charge_kwh={i + 1: q for i, q in vs.committed_charge.items()},
        conditions=state.conditions.for_vehicle(vs.vehicle_id),
    )


def _execute(
    vs: VehicleState, route: list[int], res: EvaluationResult, n_done: int,
    instance: Instance, wait_first: bool,
) -> None:
    """Move route[1 : n_done + 1] into the vehicle's past."""
    n_c = len(instance.customers)
    for k in range(1, n_done + 1):
        node, arrival = route[k], res.arrival_s[k]
        start = arrival
        if 0 < node <= n_c:
            start = max(arrival, instance.customers_by_id(node).tw_start)
            if wait_first:
                arrival = start
        vs.log.append(StopRecord(
            node, arrival, start, res.departure_s[k],
            res.charge_kwh.get(k, 0.0), res.soc_arrival[k],
            res.shortfall_kwh[k]))
    done = route[1 : n_done + 1]
    vs.executed = vs.executed + done
    vs.payload_kg = payload_after(vs.payload_kg, done, instance)
    if n_done > 0:
        vs.free_at = res.departure_s[n_done]
        # soc_arrival at a station is recorded after its charge, so this is
        # the charge on *leaving* the last executed node.
        vs.soc_kwh = res.soc_arrival[n_done]


def advance_fleet(
    fleet: FleetManager,
    t: float,
    instance: Instance,
    energy_model: EnergyModel | None,
    vehicle: Vehicle,
    stations: dict[int, Station],
    commit_horizon_s: float,
    wait_first: bool = False,
) -> None:
    """Advance every vehicle to clock time `t`. Never moves backwards: an
    earlier `t` than the current clock changes nothing already executed."""
    state = fleet.state
    t = state.clock = max(state.clock, t)
    for sid, (_from, until) in state.conditions.closures.items():
        if until <= t:
            state.station_status[sid] = StationStatus.AVAILABLE

    n_c = len(instance.customers)
    for vs in state.vehicles.values():
        if vs.status == VehicleStatus.BROKEN:
            continue
        _start_vehicle(vs, instance, vehicle)
        if not vs.executed:
            continue
        if not vs.committed and not vs.planned:
            vs.free_at = max(vs.free_at, t)  # idle: next leaves now or later
            continue

        route, res = walk_plan(vs, state, instance, energy_model, vehicle, stations)
        n_done = 0
        for k in range(1, len(route)):
            if res.departure_s[k] > t:
                break
            n_done = k

        # When the vehicle leaves for its next stop.
        leave = res.departure_s[n_done]
        nxt = route[n_done + 1] if n_done + 1 < len(route) else 0
        if wait_first and 0 < nxt <= n_c:
            travel = res.arrival_s[n_done + 1] - leave
            leave = max(leave, instance.customers_by_id(nxt).tw_start - travel)
        waiting = leave > t

        n_frozen = n_done
        for k in range(n_done + 1, len(route)):
            arrival = res.arrival_s[k]
            if wait_first and 0 < route[k] <= n_c:
                arrival = max(arrival, instance.customers_by_id(route[k]).tw_start)
            under_way = k == n_done + 1 and not waiting
            if not under_way and arrival > t + commit_horizon_s:
                break
            n_frozen = k

        _execute(vs, route, res, n_done, instance, wait_first)
        vs.committed = route[n_done + 1 : n_frozen + 1]
        # Standing still, it can leave now at the earliest; under way, it left
        # when it had to.
        still = waiting or not vs.committed
        vs.free_at = max(vs.free_at, t if still else leave)
        vs.planned = route[n_frozen + 1 :]
        vs.committed_charge = {
            k - n_done - 1: res.charge_kwh.get(k, 0.0)
            for k in range(n_done + 1, n_frozen + 1) if route[k] in stations
        }


def stop_vehicle(
    vs: VehicleState,
    state: FleetState,
    instance: Instance,
    energy_model: EnergyModel | None,
    vehicle: Vehicle,
    stations: Mapping[int, Station],
) -> list[int]:
    """Total breakdown at the current clock time. A stop the vehicle has
    already reached is finished; everything after it is given up. Returns the
    customers it leaves behind. The leg being driven is not logged."""
    if vs.committed:
        route, res = walk_plan(vs, state, instance, energy_model, vehicle, stations)
        if res.arrival_s[1] <= state.clock:
            _execute(vs, route, res, 1, instance, wait_first=False)
            vs.committed = vs.committed[1:]
    left = [
        n for n in vs.committed + vs.planned if 0 < n <= len(instance.customers)]
    vs.committed, vs.planned, vs.committed_charge = [], [], {}
    vs.status = VehicleStatus.BROKEN
    return left


def plan_start(
    vs: VehicleState,
    state: FleetState,
    instance: Instance,
    energy_model: EnergyModel | None,
    vehicle: Vehicle,
    stations: Mapping[int, Station],
) -> PlanStart:
    """Starting point for re-planning one vehicle (see module docstring)."""
    if not vs.executed:
        # Not advanced yet (e.g. a re-plan at t=0, or a caller that drives
        # reoptimise() directly): the route starts at its leading depot.
        head = vs.planned[:1]
        return PlanStart(
            anchor=head[0] if head else 0,
            depart_s=max(instance.depot.tw_start_s, state.clock),
            soc_kwh=vehicle.soc_init_frac * vehicle.capacity_kwh,
            keep=head,
            tail=vs.planned[1:],
        )
    if not vs.committed:
        # Not under way (the current leg is always committed), so a new plan
        # cannot start in the past.
        return PlanStart(
            vs.executed[-1], max(vs.free_at, state.clock), vs.soc_kwh, [],
            list(vs.planned), vs.payload_kg,
        )
    route, res = walk_plan(vs, state, instance, energy_model, vehicle, stations)
    k = len(vs.committed)
    return PlanStart(
        route[k], res.departure_s[k], res.soc_arrival[k], [], list(vs.planned),
        payload_after(vs.payload_kg, vs.committed, instance),
        late_s=sum(_lateness(n, res, i, instance) for i, n in enumerate(route[:k + 1])),
        short_kwh=sum(res.shortfall_kwh[: k + 1]),
    )


def _lateness(node: int, res: EvaluationResult, pos: int, instance: Instance) -> float:
    if node > len(instance.customers) or pos == 0:
        return 0.0
    end = instance.customers_by_id(node).tw_end if node else instance.depot.tw_end_s
    return max(0.0, res.arrival_s[pos] - end)
