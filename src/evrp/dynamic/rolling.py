"""Rolling-horizon clock advancement (docs/05 sec 5.3-5.5).

`advance_fleet` moves every vehicle's plan forward to clock time `t`:

* a node whose departure time is <= t is **executed**;
* the node the vehicle is currently driving to or serving is **committed**
  (the current leg is always frozen, assumption A8), as is every later
  node it reaches by `t + commit_horizon_s` (sec 5.4 knob 1);
* the rest stays **planned**, the only part a re-optimisation may touch.

Times come from `evaluate_route`'s earliest-feasible schedule, walked from
the vehicle's last executed node at its recorded departure time and state
of charge -- the same walk the optimiser costs routes with, so what counts
as "already happened" is exactly what the plan said would happen. Arrival
time stands in for service start in the commitment test (a wait for an
opening window is not modelled as its own event).

`plan_start` gives a re-optimisation its starting point: the last frozen
node, when the vehicle leaves it, and with what charge (sec 5.5's
start_nodes / start_time / start_soc). Before this module existed nothing
ever advanced, so every re-plan restarted each vehicle's whole route from
the depot at t=0 -- see tests/test_rolling_horizon.py.
"""

from __future__ import annotations

from dataclasses import dataclass

from evrp.domain.entities import Instance, Vehicle
from evrp.domain.state import VehicleState
from evrp.dynamic.fleet_manager import FleetManager
from evrp.model.energy import EnergyModel
from evrp.optimise.evaluator import evaluate_route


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


def _start_vehicle(vs: VehicleState, instance: Instance, vehicle: Vehicle) -> None:
    """A vehicle that has never been advanced leaves the depot when it opens,
    fully charged to its initial state -- move that depot into `executed`."""
    if vs.executed or not vs.planned:
        return
    vs.executed = [vs.planned[0]]
    vs.planned = vs.planned[1:]
    vs.free_at = instance.depot.tw_start_s
    vs.soc_kwh = vehicle.soc_init_frac * vehicle.capacity_kwh


def advance_fleet(
    fleet: FleetManager,
    t: float,
    instance: Instance,
    energy_model: EnergyModel | None,
    vehicle: Vehicle,
    stations: dict[int, object],
    commit_horizon_s: float,
) -> None:
    """Advance every vehicle to clock time `t`. Never moves backwards: an
    earlier `t` than the current clock changes nothing already executed."""
    fleet.state.clock = max(fleet.state.clock, t)
    for vs in fleet.state.vehicles.values():
        _start_vehicle(vs, instance, vehicle)
        tail = vs.committed + vs.planned
        if not vs.executed or not tail:
            continue

        route = [vs.executed[-1], *tail]
        res = evaluate_route(
            route, instance, energy_model, vehicle, stations,
            start_time_s=vs.free_at, start_soc_kwh=vs.soc_kwh,
        )

        n_done = 0
        for k in range(1, len(route)):
            if res.departure_s[k] > t:
                break
            n_done = k

        n_frozen = n_done
        for k in range(n_done + 1, len(route)):
            current_leg = k == n_done + 1
            if not current_leg and res.arrival_s[k] > t + commit_horizon_s:
                break
            n_frozen = k

        if n_done > 0:
            vs.executed = vs.executed + route[1 : n_done + 1]
            vs.free_at = res.departure_s[n_done]
            # soc_arrival at a station is recorded after its charge, so this
            # is the charge on *leaving* the last executed node.
            vs.soc_kwh = res.soc_arrival[n_done]
        vs.committed = route[n_done + 1 : n_frozen + 1]
        vs.planned = route[n_frozen + 1 :]


def plan_start(
    vs: VehicleState,
    instance: Instance,
    energy_model: EnergyModel | None,
    vehicle: Vehicle,
    stations: dict[int, object],
) -> PlanStart:
    """Starting point for re-planning one vehicle (see module docstring)."""
    if not vs.executed:
        # Not advanced yet (e.g. a re-plan at t=0, or a caller that drives
        # reoptimise() directly): the route starts at its leading depot.
        head = vs.planned[:1]
        return PlanStart(
            anchor=head[0] if head else 0,
            depart_s=instance.depot.tw_start_s,
            soc_kwh=vehicle.soc_init_frac * vehicle.capacity_kwh,
            keep=head,
            tail=vs.planned[1:],
        )

    frozen = [vs.executed[-1], *vs.committed]
    if len(frozen) == 1:
        return PlanStart(vs.executed[-1], vs.free_at, vs.soc_kwh, [], list(vs.planned))

    res = evaluate_route(
        frozen, instance, energy_model, vehicle, stations,
        start_time_s=vs.free_at, start_soc_kwh=vs.soc_kwh,
    )
    return PlanStart(
        frozen[-1], res.departure_s[-1], res.soc_arrival[-1], [], list(vs.planned),
    )
