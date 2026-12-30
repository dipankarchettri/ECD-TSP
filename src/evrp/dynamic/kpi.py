"""Figures of a finished dynamic run, computed from what the vehicles did.

Everything comes from the vehicles' logs (evrp.dynamic.rolling), never from
simulating the final routes again: that would lose every delay on the way.
"""

from __future__ import annotations

import math
from copy import deepcopy
from itertools import pairwise

from evrp.config import DynamicConfig, GAConfig
from evrp.domain.entities import Instance, Vehicle
from evrp.domain.solution import CostBreakdown
from evrp.domain.state import FleetState, VehicleStatus
from evrp.dynamic.fleet_manager import FleetManager
from evrp.dynamic.rolling import advance_fleet
from evrp.model.energy import EnergyModel
from evrp.optimise.evaluator import CostWeights

TOL = 1e-6


def executed_cost(
    state: FleetState, instance: Instance, config: GAConfig, dynamic: DynamicConfig,
) -> tuple[CostBreakdown, dict[str, float]]:
    """Weighted cost of the executed day, and the same in natural units."""
    n_c = len(instance.customers)
    degradation = CostWeights().degradation
    distance = energy = route_time = battery = lateness = charged = short = 0.0
    n_late = n_served = n_used = 0
    for vs in state.vehicles.values():
        served = [s for s in vs.log if 0 < s.node <= n_c]
        n_served += len(served)
        if not served:
            continue
        n_used += 1
        route_time += vs.log[-1].departure_s
        short += sum(s.shortfall_kwh for s in vs.log)
        for a, b in pairwise(vs.log):
            distance += float(instance.distance_m[a.node, b.node])
            energy += a.soc_kwh + b.charge_kwh - b.soc_kwh
            if b.node > n_c:
                charged += b.charge_kwh
                battery += b.charge_kwh * (
                    instance.stations_by_id(b.node).price + degradation)
        for s in served:
            late = max(0.0, s.start_s - instance.customers_by_id(s.node).tw_end)
            lateness += late
            n_late += late > TOL
        if vs.log[-1].node == 0:
            lateness += max(0.0, vs.log[-1].arrival_s - instance.depot.tw_end_s)
    n_unserved = len(state.unserved) + len(state.rejected)
    w = config.objective
    cost = CostBreakdown(
        distance=w.distance * distance, energy=w.energy * energy,
        time=w.time * route_time, battery=w.battery * battery,
        vehicle=config.c_vehicle * n_used,
        penalty_tw=dynamic.lateness_weight * lateness,
        penalty_soc=dynamic.shortfall_weight * short,
        penalty_unserved=config.unserved_penalty * n_unserved,
    )
    return cost, dict(
        distance=distance, energy_kwh=energy, charged_kwh=charged,
        shortfall_kwh=short,
        lateness=lateness, n_late=n_late, n_served=n_served, vehicles=n_used,
        n_rejected=len(state.rejected), n_unserved=len(state.unserved),
        n_stranded=len(state.stranded), n_cancelled=len(state.cancelled),
    )


def recovery_cost(state: FleetState, instance: Instance, config: GAConfig) -> float:
    """Bringing broken-down vans home, which `executed_cost` leaves out: the
    way from their last stop at the ordinary price per distance and time.
    Without it, breaking down would save a van the drive back."""
    w, total = config.objective, 0.0
    for vs in state.vehicles.values():
        if vs.status == VehicleStatus.BROKEN and vs.log:
            last = vs.log[-1].node
            total += (
                w.distance * float(instance.distance_m[last, 0])
                + w.time * float(instance.duration_s[last, 0]))
    return total


def projected(
    fleet: FleetManager, instance: Instance, energy_model: EnergyModel | None,
    vehicle: Vehicle, config: GAConfig, dynamic: DynamicConfig,
) -> tuple[CostBreakdown, dict[str, float]]:
    """`executed_cost` of the day so far plus the rest of the current plan,
    if nothing else happened. The fleet itself is not advanced."""
    copy = FleetManager()
    copy.state = deepcopy(fleet.state)
    advance_fleet(
        copy, math.inf, instance, energy_model, vehicle,
        {s.id: s for s in instance.stations}, 0.0)
    return executed_cost(copy.state, instance, config, dynamic)


def check_run(state: FleetState, instance: Instance, vehicle: Vehicle) -> None:
    """docs/05 sec 5.7 checks 1-3 on a finished run; raises on the first
    violation."""
    floor = vehicle.soc_min_frac * vehicle.capacity_kwh
    full = vehicle.soc_max_frac * vehicle.capacity_kwh
    served: list[int] = []
    for vid, vs in state.vehicles.items():
        if vs.committed or vs.planned:
            raise AssertionError(f"vehicle {vid} has not finished its day")
        if [s.node for s in vs.log] != vs.executed:
            raise AssertionError(f"vehicle {vid}: log and route differ")
        for a, b in pairwise(vs.log):
            if b.arrival_s < a.departure_s - TOL or b.departure_s < b.start_s - TOL:
                raise AssertionError(f"vehicle {vid}: time runs backwards at {b}")
            if not floor - TOL <= b.soc_kwh <= full + TOL:
                raise AssertionError(f"vehicle {vid}: charge out of range at {b}")
            # Coming home with less than the reserve is costed; less than the
            # floor, anywhere, must not happen.
            if b.shortfall_kwh > TOL + (vehicle.home_reserve_kwh if b.node == 0 else 0):
                raise AssertionError(f"vehicle {vid}: ran out of charge at {b}")
        load = 0.0
        for n in vs.executed:
            if n == 0:
                load = 0.0
            elif n <= len(instance.customers):
                served.append(n)
                load += instance.customers_by_id(n).demand_kg
                if load > vehicle.payload_max_kg + TOL:
                    raise AssertionError(f"vehicle {vid}: overloaded")
    everyone = sorted(
        served + state.cancelled + state.rejected + state.unserved
        + state.pending_requests)
    if everyone != sorted(c.id for c in instance.customers):
        raise AssertionError("customers lost or counted twice")
