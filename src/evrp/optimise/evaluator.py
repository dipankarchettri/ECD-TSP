"""T0/T1/T2 evaluator cascade — central abstraction of the optimisation layer.

Tier enum and Evaluator protocol live here.  T0 evaluator (evaluate_route)
is implemented here.  EvaluationCascade (the T0→T1→T2 dispatcher) is
wired in at Milestone 5.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import IntEnum
from typing import Protocol

from evrp.domain.entities import Arc, Instance, Station, Vehicle
from evrp.domain.interfaces import Context, Evaluation
from evrp.domain.solution import CostBreakdown
from evrp.model.energy import EnergyModel, PhysicsModel


class Tier(IntEnum):
    T0_GREEDY = 0
    T1_LINEAR_LP = 1
    T2_SOS2_MILP = 2


class Evaluator(Protocol):
    def evaluate(self, routes: list[list[int]], ctx: Context) -> list[Evaluation]:
        """Run station insertion + LP.  Returns cost, feasibility, duals."""


# ------------------------------------------------------------------ #
# T0: greedy route evaluator
# ------------------------------------------------------------------ #


@dataclass(frozen=True)
class EvaluationResult:
    cost: CostBreakdown
    feasible: bool
    soc_arrival: list[float]
    violations: dict[str, float]
    charge_kwh: dict[int, float]


def evaluate_route(
    route_nodes: list[int],
    instance: Instance,
    energy_model: EnergyModel | None,
    vehicle: Vehicle,
    stations: dict[int, Station],
    charge_policy: str = "greedy",
) -> EvaluationResult:
    """Walk a route, tracking SoC, payload, time, and capacity.

    Time window propagation follows the EVRPTW verifier convention:
    deltaWT = wait time (arrive before tw_start - L), deltaTW = late time.
    E, L, TW update per the verifier's formulas.

    Parameters
    ----------
    route_nodes : ordered list of node IDs (depot, customers, stations)
    instance : problem instance with distance/duration matrices
    energy_model : arc energy calculator. Pass ``None`` to skip all
        energy/SoC accounting (used for dimensionless benchmark instances
        with no physical energy model, e.g. Solomon).
    vehicle : vehicle specification
    stations : dict of station ID -> Station
    charge_policy : "greedy" (charge only what's needed) or "full" (charge to capacity)

    Returns EvaluationResult with CostBreakdown, feasibility flag, SoC history,
    violations dict, and per-position charge_kwh.
    """
    assert charge_policy in ("greedy", "full"), (
        f"unknown charge_policy: {charge_policy}"
    )

    if energy_model is None:
        return _evaluate_no_energy(route_nodes, instance, vehicle, stations)

    if instance.elevation_m is None and isinstance(energy_model, PhysicsModel):
        raise ValueError(
            "PhysicsModel requires elevation data; instance has elevation_m=None. "
            "Use ConstantRateModel or load an instance with terrain."
        )

    soc_kwh = vehicle.soc_init_frac * vehicle.capacity_kwh
    soc_min_kwh = vehicle.soc_min_frac * vehicle.capacity_kwh
    soc_max_kwh = vehicle.soc_max_frac * vehicle.capacity_kwh
    payload_kg = 0.0

    dist = instance.distance_m
    dur = instance.duration_s
    elev = instance.elevation_m

    total_distance = 0.0
    total_energy = 0.0
    D = instance.depot.tw_start_s  # total route duration (starts at depot service=0)
    TW = 0.0  # accumulated late time
    E = instance.depot.tw_start_s  # earliest possible arrival at current node
    L = instance.depot.tw_end_s  # latest possible arrival at current node
    M = 1e6  # large number for L clamping

    lateness_s = 0.0
    capacity_excess = 0.0
    soc_shortfall = 0.0

    soc_arrival: list[float] = []
    charge_kwh: dict[int, float] = {}
    n = len(route_nodes)

    for pos in range(n):
        curr = route_nodes[pos]

        if pos == 0:
            soc_arrival.append(soc_kwh)
            continue

        prev = route_nodes[pos - 1]
        arc_dist = float(dist[prev, curr])
        arc_dur = float(dur[prev, curr])
        if instance.elevation_delta_m is not None:
            arc_elev = float(instance.elevation_delta_m[prev, curr])
        elif elev is not None:
            arc_elev = float(elev[curr] - elev[prev])
        else:
            arc_elev = 0.0

        arc = Arc(prev, curr, arc_dist, arc_dur, arc_elev)
        temp_c = (
            float(instance.temperature_c[curr])
            if instance.temperature_c is not None
            else 22.0
        )
        energy = energy_model.arc_energy(arc, payload_kg, temp_c)

        soc_kwh -= energy
        total_energy += energy
        total_distance += arc_dist

        # Record SOC shortfall on arrival (when at floor, before station refuel
        # or next arc). Stations then restore; customers trip elastic slack.
        if soc_kwh < soc_min_kwh:
            soc_shortfall += soc_min_kwh - soc_kwh
            soc_kwh = soc_min_kwh

        # ---- Time window propagation (per verifier) ----
        delta = D - TW + arc_dur  # projected arrival without any adjustments

        if curr == 0:
            # Return to depot
            arrival = delta
            D = D + arc_dur
            TW_late = max(0.0, arrival - instance.depot.tw_end_s)
            lateness_s += TW_late
            time_s = max(arrival, instance.depot.tw_start_s)
            soc_arrival.append(soc_kwh)
            continue

        if curr in stations:
            # Station node: refuel, then propagate TW
            sta = stations[curr]
            if charge_policy == "full":
                charge = soc_max_kwh - soc_kwh
            else:
                if pos + 1 < n:
                    next_node = route_nodes[pos + 1]
                    if instance.elevation_delta_m is not None:
                        next_elev = float(instance.elevation_delta_m[curr, next_node])
                    elif elev is not None:
                        next_elev = float(elev[next_node] - elev[curr])
                    else:
                        next_elev = 0.0
                    needed = energy_model.arc_energy(
                        Arc(
                            curr,
                            next_node,
                            float(dist[curr, next_node]),
                            float(dur[curr, next_node]),
                            next_elev,
                        ),
                        payload_kg,
                        temp_c,
                    )
                else:
                    needed = 0.0
                charge = max(0.0, min(soc_max_kwh - soc_kwh, needed))

            if charge > 0:
                soc_kwh += charge
                refuel_time = charge / sta.power_kw
                time_s = delta + refuel_time
                charge_kwh[pos] = charge
            else:
                time_s = delta

            # TW propagation for station (after refuel)
            deltaWT = max(0.0, sta.tw_start_s - time_s - L)
            deltaTW = max(0.0, E + delta - sta.tw_end_s)
            D = D + (time_s - delta) + deltaWT + arc_dur  # refuel + deltaWT + travel
            TW += deltaTW
            E = max(sta.tw_start_s - delta, E) - deltaWT
            L = min(M, sta.tw_end_s - delta, L) + deltaTW

        else:
            # Customer node
            customer = instance.customers_by_id(curr)
            # TW propagation
            deltaWT = max(0.0, customer.tw_start - delta - L)
            deltaTW = max(0.0, E + delta - customer.tw_end)

            D = D + customer.service_time_s + deltaWT + arc_dur
            TW += deltaTW
            E = max(customer.tw_start - delta, E) - deltaWT
            L = min(M, customer.tw_end - delta, L) + deltaTW

            payload_kg += customer.demand_kg
            if payload_kg > vehicle.payload_max_kg:
                capacity_excess += payload_kg - vehicle.payload_max_kg

        soc_arrival.append(soc_kwh)

    cost = CostBreakdown(
        distance=total_distance,
        energy=total_energy,
        time=D,
        penalty_tw=TW,
        penalty_soc=soc_shortfall,
        penalty_capacity=capacity_excess,
    )
    feasible = capacity_excess == 0.0 and TW == 0.0 and soc_shortfall == 0.0

    return EvaluationResult(
        cost=cost,
        feasible=feasible,
        soc_arrival=soc_arrival,
        violations={
            "capacity": capacity_excess,
            "time_window": TW,
            "soc": soc_shortfall,
        },
        charge_kwh=charge_kwh,
    )


# ------------------------------------------------------------------ #
# No-energy evaluator — for dimensionless benchmark instances
# ------------------------------------------------------------------ #


def _evaluate_no_energy(
    route_nodes: list[int],
    instance: Instance,
    vehicle: Vehicle,
    stations: dict[int, Station],
) -> EvaluationResult:
    """Evaluate a route skipping all energy/SoC accounting.

    Used for Solomon-style instances where distances are abstract units and
    there is no physical energy model. Feasible iff payload and time
    windows pass. Distance cost IS accumulated — it is the routing cost.
    """
    dist = instance.distance_m
    dur = instance.duration_s

    total_distance = 0.0
    total_energy = 0.0  # zero — no energy model
    D = instance.depot.tw_start_s
    TW = 0.0
    E = instance.depot.tw_start_s
    L = instance.depot.tw_end_s
    M = 1e6

    payload_kg = 0.0
    soc_arrival: list[float] = []
    charge_kwh: dict[int, float] = {}
    n = len(route_nodes)

    for pos in range(n):
        curr = route_nodes[pos]

        if pos == 0:
            soc_arrival.append(vehicle.soc_init_frac * vehicle.capacity_kwh)
            continue

        prev = route_nodes[pos - 1]
        arc_dur = float(dur[prev, curr])
        arc_dist = float(dist[prev, curr])

        total_distance += arc_dist

        # Time window propagation (no energy transit)
        delta = D - TW + arc_dur

        if curr == 0:
            arrival = delta
            D = D + arc_dur
            TW_late = max(0.0, arrival - instance.depot.tw_end_s)
            TW += TW_late
            soc_arrival.append(0.0)
            continue

        if curr in stations:
            time_s = delta
            deltaWT = max(0.0, stations[curr].tw_start_s - time_s - L)
            deltaTW = max(0.0, E + delta - stations[curr].tw_end_s)
            D = D + deltaWT + arc_dur
            TW += deltaTW
            E = max(stations[curr].tw_start_s - delta, E) - deltaWT
            L = min(M, stations[curr].tw_end_s - delta, L) + deltaTW
        else:
            customer = instance.customers_by_id(curr)
            deltaWT = max(0.0, customer.tw_start - delta - L)
            deltaTW = max(0.0, E + delta - customer.tw_end)
            D = D + customer.service_time_s + deltaWT + arc_dur
            TW += deltaTW
            E = max(customer.tw_start - delta, E) - deltaWT
            L = min(M, customer.tw_end - delta, L) + deltaTW
            payload_kg += customer.demand_kg
            if payload_kg > vehicle.payload_max_kg:
                pass  # handled below

        soc_arrival.append(0.0)

    capacity_excess = max(0.0, payload_kg - vehicle.payload_max_kg)

    cost = CostBreakdown(
        distance=total_distance,
        energy=total_energy,
        time=D,
        penalty_tw=TW,
        penalty_soc=0.0,
        penalty_capacity=capacity_excess,
    )
    feasible = capacity_excess == 0.0 and TW == 0.0

    return EvaluationResult(
        cost=cost,
        feasible=feasible,
        soc_arrival=soc_arrival,
        violations={
            "capacity": capacity_excess,
            "time_window": TW,
            "soc": 0.0,
        },
        charge_kwh=charge_kwh,
    )


def compute_routes_cost(
    routes: list[list[int]],
    instance: Instance,
    station_map: Mapping[int, Station],
    energy_model: EnergyModel | None,
    vehicle: Vehicle,
    c_vehicle: float = 1000.0,
    omega_cap: float = 0.0,
    omega_tw: float = 0.0,
    omega_soc: float = 0.0,
) -> float:
    """Compute the full GA cost for a set of decoded routes.

    Formula: c_vehicle * n_routes + distance + energy + time
             + omega_cap * penalty_capacity
             + omega_tw * penalty_time_window
             + omega_soc * penalty_soc

    This is the single authoritative cost function. Both the GA engine
    (_evaluate_chromosome) and local_search use it — one formula, two
    paths.  Move-selection deltas inside local_search operators remain
    distance-only approximations; this function is called once after
    the routes are finalised.
    """
    total = c_vehicle * len(routes)
    for route in routes:
        result = evaluate_route(route, instance, energy_model, vehicle, station_map)
        cb = result.cost
        total += cb.distance + cb.energy + cb.time
        total += omega_cap * result.violations["capacity"]
        total += omega_tw * result.violations["time_window"]
        total += omega_soc * result.violations["soc"]
    return total
