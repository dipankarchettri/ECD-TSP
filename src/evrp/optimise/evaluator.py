"""T0/T1/T2 evaluator cascade — central abstraction of the optimisation layer.

Tier enum and Evaluator protocol live here.  T0 evaluator (evaluate_route)
is implemented here.  EvaluationCascade (the T0→T1→T2 dispatcher) is
wired in at Milestone 5.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import IntEnum
from itertools import pairwise
from typing import Protocol

import numpy as np

from evrp.config import ObjectiveWeights
from evrp.domain.conditions import Conditions
from evrp.domain.entities import Arc, Instance, Station, Vehicle
from evrp.domain.interfaces import Context, Evaluation
from evrp.domain.solution import CostBreakdown
from evrp.model.energy import EnergyModel, PhysicsModel
from evrp.optimise.lp_charging import solve_charging_lp, solve_charging_pwl
from evrp.optimise.types import CostWeights, LPResult, Node, VehicleSpec

# Violations below this are floating-point noise, not lateness or shortfall.
FEASIBILITY_TOL = 1e-6


class Tier(IntEnum):
    T0_GREEDY = 0
    T1_LINEAR_LP = 1
    T2_SOS2_MILP = 2


class Evaluator(Protocol):
    def evaluate(self, routes: list[list[int]], ctx: Context) -> list[Evaluation]:
        """Run station insertion + LP.  Returns cost, feasibility, duals."""


@dataclass
class EvaluationCache:
    """Memoises LP/MILP route evaluations.

    Cache key = (tier, route_nodes): T1 and T2 solve different charging models,
    so one must never be answered with the other's result.

    Guard: assert vehicle.soc_init_frac is constant across the population
    before enabling the cache.  On the static problem it is; if M11's dynamic
    layer varies initial SoC between individuals sharing the same route, the
    cache would serve wrong schedules.
    """
    _store: dict[tuple[Tier, tuple[int, ...]], LPResult] = field(default_factory=dict)
    hits: int = 0
    misses: int = 0

    def get(self, tier: Tier, route_nodes: tuple[int, ...]) -> LPResult | None:
        if (tier, route_nodes) in self._store:
            self.hits += 1
            return self._store[tier, route_nodes]
        self.misses += 1
        return None

    def put(
        self, tier: Tier, route_nodes: tuple[int, ...], result: LPResult,
    ) -> None:
        self._store[tier, route_nodes] = result

    @property
    def stats(self) -> dict:
        total = self.hits + self.misses
        return {"hits": self.hits, "misses": self.misses,
                "hit_rate": self.hits / total if total else 0.0}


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
    # Per-position schedule of the earliest-feasible walk: arrival at, and
    # departure from, route_nodes[pos]. Position 0 arrives and departs at
    # the route's start time. Used by the rolling horizon to decide which
    # nodes are executed by a given clock time (evrp.dynamic.rolling).
    arrival_s: list[float] = field(default_factory=list)
    departure_s: list[float] = field(default_factory=list)
    # Per position: energy missing on arrival. The walk goes on from the floor,
    # so soc_arrival alone never shows a shortage.
    shortfall_kwh: list[float] = field(default_factory=list)


def planning_temperature_c(
    instance: Instance, energy_model: EnergyModel | None,
) -> float:
    """Temperature charging decisions are made at: the hour of the day with
    the highest cabin load. Charging for the current hour instead could leave
    a vehicle short when the day warms up before its next stop."""
    if instance.temperature_c is None or not isinstance(energy_model, PhysicsModel):
        return 22.0
    temps = np.asarray(instance.temperature_c, float)
    return float(
        temps[int(np.argmax(np.abs(temps - energy_model.params.comfort_temp_c)))]
    )


def energy_to_next_charge_stop(
    route_nodes: list[int],
    pos: int,
    instance: Instance,
    energy_model: EnergyModel,
    payload_kg: float,
    stations: dict[int, Station],
    temp_c: float = 22.0,
    home_reserve_kwh: float = 0.0,
) -> float:
    """Energy needed from position `pos` (a station just arrived at) until
    the NEXT station or the end of the route, whichever comes first; at the
    depot `home_reserve_kwh` has to be left over.

    The "greedy" charge policy means "charge only what's needed" -- but
    what's needed to do WHAT? Charging only enough for the immediate next
    arc (the previous implementation, in both `evaluate_route` and
    `insert_stations`) is wrong: if two ordinary customer arcs follow
    before another charging opportunity, that formula leaves the vehicle
    unable to complete the second arc, even though the station it just
    left had plenty of capacity to top up further. This under-charging
    was traced as the direct cause of `insert_stations` stacking
    redundant, ever-more-desperate station insertions instead of
    recognizing that a single, correctly-placed station already resolves
    everything downstream. Charging to
    `soc_max` unconditionally ("full") fixes that but overshoots whenever
    less would do, costing unnecessary charging TIME that can blow a
    downstream time window the myopic-but-insufficient formula would not
    have (the RQ1 A0-vs-A1 tradeoff already documents this exact effect).
    This function computes the minimum correct amount: enough to survive
    until charging is possible again, no more. On terrain that is the highest
    point of cumulative use on the way, not the total: a descent at the end
    gives energy back only after the climb has been paid for.
    """
    dist = instance.distance_m
    dur = instance.duration_s
    elev = instance.elevation_m
    total = peak = 0.0
    for k in range(pos + 1, len(route_nodes)):
        prev, curr = route_nodes[k - 1], route_nodes[k]
        if instance.elevation_delta_m is not None:
            arc_elev = float(instance.elevation_delta_m[prev, curr])
        elif elev is not None:
            arc_elev = float(elev[curr] - elev[prev])
        else:
            arc_elev = 0.0
        total += energy_model.arc_energy(
            Arc(prev, curr, float(dist[prev, curr]), float(dur[prev, curr]), arc_elev),
            payload_kg, temp_c,
        )
        peak = max(peak, total + (home_reserve_kwh if curr == 0 else 0.0))
        if curr in stations:
            break
        # Between two trips a vehicle unloads but does not charge.
        payload_kg = (
            payload_kg + instance.customers_by_id(curr).demand_kg if curr else 0.0)
    return peak


def _idle_until(
    route_nodes: list[int], pos: int, instance: Instance,
    stations: Mapping[int, Station],
) -> float:
    """Latest departure from the stop at `pos` that delays neither a customer
    before the next charging stop nor the arrival there. -inf when no charging
    stop follows (extra charge would be wasted) or no wait lies in between."""
    drive, earliest, latest = 0.0, -np.inf, np.inf
    for a, b in pairwise(route_nodes[pos:]):
        if b in stations:
            return min(latest, earliest - drive)
        leg = float(instance.duration_s[a, b])
        if b == 0:  # between two trips, or the end
            latest = min(latest, instance.depot.tw_end_s - drive - leg)
            earliest += leg
            drive += leg
            continue
        c = instance.customers_by_id(b)
        latest = min(latest, c.tw_end - drive - leg)
        earliest = max(earliest + leg, c.tw_start) + c.service_time_s
        drive += leg + c.service_time_s
    return -np.inf


def evaluate_route(
    route_nodes: list[int],
    instance: Instance,
    energy_model: EnergyModel | None,
    vehicle: Vehicle,
    stations: dict[int, Station],
    charge_policy: str = "idle",
    charge_weights: CostWeights | None = None,
    start_time_s: float | None = None,
    start_soc_kwh: float | None = None,
    start_payload_kg: float = 0.0,
    fixed_charge_kwh: Mapping[int, float] | None = None,
    conditions: Conditions | None = None,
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
    charge_policy : how much to charge at each stop.
        "greedy": just enough to reach the next stop (RQ1's A1).
        "full": to capacity.
        "idle" (default): greedy, or greedy plus whatever fits into time the
        vehicle would otherwise spend waiting for a customer's window,
        whichever serves this route better. Buying early in idle time can
        save time at a later stop where there is none to spare.
    start_time_s, start_soc_kwh : where a mid-route walk starts. By
        default a route leaves route_nodes[0] (the depot) when the depot
        opens, with soc_init. A rolling-horizon re-plan instead starts at
        the vehicle's last frozen node, at its departure time and state of
        charge (docs/05 sec 5.5 start_time / start_soc).
    start_payload_kg : load on board at that point.
    fixed_charge_kwh : position -> kWh for stops whose charge is already
        decided. 0 means drive on without waiting for the station.
    conditions : slow roads and closed stations (docs/05 sec 5.1). Energy
        use and charge amounts are those of the undisturbed leg.
    charge_weights : priced as kwh * (station.price + charge_weights.degradation),
        matching solve_charging_lp's identical formula. Populates
        cost.battery (docs/09_ga_code_audit.md previously flagged this
        field as "dead in the GA loop").

    Returns EvaluationResult with CostBreakdown, feasibility flag, SoC history,
    violations dict, and per-position charge_kwh.
    """
    if charge_policy == "idle":
        args = (route_nodes, instance, energy_model, vehicle, stations)
        rest = (charge_weights, start_time_s, start_soc_kwh, start_payload_kg,
                fixed_charge_kwh, conditions)
        plain = evaluate_route(*args, "greedy", *rest)
        if energy_model is None or sum(n in stations for n in route_nodes) < 2:
            return plain
        early = evaluate_route(*args, "top_up", *rest)

        def badness(r: EvaluationResult) -> tuple[float, float]:
            return sum(r.violations.values()), r.cost.battery + r.cost.time

        return early if badness(early) < badness(plain) else plain

    weights = charge_weights or CostWeights()
    assert charge_policy in ("greedy", "full", "top_up"), (
        f"unknown charge_policy: {charge_policy}"
    )

    if instance.elevation_m is None and isinstance(energy_model, PhysicsModel):
        raise ValueError(
            "PhysicsModel requires elevation data; instance has elevation_m=None. "
            "Use ConstantRateModel or load an instance with terrain."
        )

    soc_kwh = (
        start_soc_kwh if start_soc_kwh is not None
        else vehicle.soc_init_frac * vehicle.capacity_kwh
    )
    soc_min_kwh = vehicle.soc_min_frac * vehicle.capacity_kwh
    soc_max_kwh = vehicle.soc_max_frac * vehicle.capacity_kwh
    payload_kg = start_payload_kg
    fixed = fixed_charge_kwh or {}
    plan_temp_c = planning_temperature_c(instance, energy_model)

    dist = instance.distance_m
    dur = instance.duration_s
    elev = instance.elevation_m

    total_distance = 0.0
    total_energy = 0.0
    # Time propagation: earliest-feasible schedule for this fixed node
    # sequence under hard time windows. `depart` is the time the vehicle
    # leaves the node just processed (service end, or refuel end at a
    # station); `route_time` becomes the final depot-arrival time, used as
    # cost.time. This is the unique minimum feasible completion time for a
    # fixed sequence: wait exactly until a window opens if early, nothing
    # more. (Previously this used a forward-time-slack-style D/E/L
    # accumulator that under-counted mandatory waiting once an earlier
    # customer's window had already forced a wait -- verified wrong against
    # a hand-computed schedule on a real instance, where it reported 190s
    # less than the provably minimal feasible completion time.)
    depart = start_time_s if start_time_s is not None else instance.depot.tw_start_s
    route_time = depart
    TW = 0.0  # accumulated lateness (arrival past a node's tw_end)
    arrivals: list[float] = []
    departures: list[float] = []

    capacity_excess = 0.0
    soc_shortfall = 0.0
    charge_cost = 0.0

    soc_arrival: list[float] = []
    short: list[float] = [0.0]
    charge_kwh: dict[int, float] = {}
    n = len(route_nodes)

    for pos in range(n):
        curr = route_nodes[pos]

        if pos == 0:
            soc_arrival.append(soc_kwh)
            arrivals.append(depart)
            departures.append(depart)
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
        if instance.temperature_c is not None:
            # temperature_c is an hourly series over the horizon ("hour 0
            # = start of horizon", instance_builder.py), not per-node --
            # index by elapsed simulation time (depart, the time leaving
            # `prev`), not by the node id `curr`.
            hours_elapsed = (depart - instance.depot.tw_start_s) / 3600.0
            hour_idx = int(hours_elapsed + (instance.temperature_start_hour or 0))
            hour_idx = max(0, min(hour_idx, len(instance.temperature_c) - 1))
            temp_c = float(instance.temperature_c[hour_idx])
        else:
            temp_c = 22.0
        energy = (
            energy_model.arc_energy(arc, payload_kg, temp_c)
            if energy_model is not None else 0.0
        )

        soc_kwh -= energy
        total_energy += energy
        total_distance += arc_dist

        # Record SOC shortfall on arrival (when at floor, before station refuel
        # or next arc). Stations then restore; customers trip elastic slack.
        needed = soc_min_kwh + (vehicle.home_reserve_kwh if curr == 0 else 0.0)
        short.append(max(0.0, needed - soc_kwh))
        soc_shortfall += short[-1]
        soc_kwh = max(soc_kwh, soc_min_kwh)

        # ---- Time window propagation: earliest-feasible schedule ----
        arrival = depart + (
            arc_dur if conditions is None
            else conditions.travel_time(prev, curr, depart, arc_dur))

        arrivals.append(arrival)
        if curr == 0:
            # Return to depot: no service, just check lateness against close.
            TW += max(0.0, arrival - instance.depot.tw_end_s)
            # A second trip starts empty, once the vehicle is back.
            route_time = depart = arrival
            payload_kg = 0.0
            soc_arrival.append(soc_kwh)
            departures.append(arrival)
            continue

        if curr in stations:
            # Station node: wait for window, refuel, then depart.
            sta = stations[curr]
            start = max(arrival, sta.tw_start_s)
            if conditions is not None:
                start = conditions.usable_from(curr, start)
            if fixed.get(pos) == 0.0:
                start = arrival
            TW += max(0.0, start - sta.tw_end_s)

            if energy_model is None:
                charge = 0.0
            elif pos in fixed:
                charge = min(fixed[pos], soc_max_kwh - soc_kwh)
            elif charge_policy == "full":
                charge = soc_max_kwh - soc_kwh
            else:
                needed = energy_to_next_charge_stop(
                    route_nodes, pos, instance, energy_model, payload_kg,
                    stations, plan_temp_c, vehicle.home_reserve_kwh,
                )
                # Only the shortfall: charge already on board counts.
                shortfall = needed - (soc_kwh - soc_min_kwh)
                charge = max(0.0, min(soc_max_kwh - soc_kwh, shortfall))
                if charge_policy == "top_up":
                    per_kwh = instance.time_units_per_hour / sta.power_kw
                    idle = _idle_until(route_nodes, pos, instance, stations) - (
                        start + charge * per_kwh)
                    charge += max(
                        0.0, min(soc_max_kwh - soc_kwh - charge, idle / per_kwh))

            if charge > 0:
                soc_kwh += charge
                refuel_time = charge / sta.power_kw * instance.time_units_per_hour
                charge_kwh[pos] = charge
                charge_cost += charge * (sta.price + weights.degradation)
                depart = start + refuel_time
            else:
                depart = start

        else:
            # Customer node: wait for window, service, then depart.
            customer = instance.customers_by_id(curr)
            start = max(arrival, customer.tw_start)
            TW += max(0.0, start - customer.tw_end)
            depart = start + customer.service_time_s

            payload_kg += customer.demand_kg
            if payload_kg > vehicle.payload_max_kg:
                capacity_excess += payload_kg - vehicle.payload_max_kg

        soc_arrival.append(soc_kwh)
        departures.append(depart)

    if TW <= FEASIBILITY_TOL:
        TW = 0.0
    if soc_shortfall <= FEASIBILITY_TOL:
        soc_shortfall = 0.0
    if capacity_excess <= FEASIBILITY_TOL:
        capacity_excess = 0.0

    cost = CostBreakdown(
        distance=total_distance,
        energy=total_energy,
        time=route_time,
        battery=charge_cost,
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
        arrival_s=arrivals,
        departure_s=departures,
        shortfall_kwh=short,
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
    charge_policy: str = "idle",
    charge_weights: CostWeights | None = None,
    start_time_s: float | None = None,
    start_soc_kwh: float | None = None,
    objective: ObjectiveWeights | None = None,
) -> float:
    """Compute the full GA cost for a set of decoded routes.

    Formula: c_vehicle * n_routes + distance + energy + time + charging_cost
             + omega_cap * penalty_capacity
             + omega_tw * penalty_time_window
             + omega_soc * penalty_soc

    This is the single authoritative cost function. Both the GA engine
    (_evaluate_chromosome) and local_search use it — one formula, two
    paths.  Move-selection deltas inside local_search operators remain
    distance-only approximations; this function is called once after
    the routes are finalised.

    charging_cost = sum over every station stop of kwh * (price +
    degradation) -- previously missing entirely (this function summed
    distance + energy-*consumed* + time only, never the currency price
    paid to *buy* that energy at a station). Invisible while the energy
    calibration bug made charging happen rarely; once
    fixed, this meant the GA had literally no cost signal distinguishing a
    cheap station from an expensive one, and disagreed with
    solve_milp_exact's objective (which always priced it) on any route
    that charges -- see
    tests/test_milp_exact.py::test_objective_matches_compute_routes_cost.
    Matches solve_charging_lp's identical `nd.price + weights.degradation`
    formula (lp_charging.py) for consistency across T0/T1/T2.

    charge_policy: passed straight to evaluate_route. The default is the
    rule the GA's own routes are planned with (optimise/kernel.py).
    Pass "full" only when comparing against a route whose charging was
    decided by the T1 LP or the exact MILP, which may move charge between
    stops in ways no fixed rule reproduces (cross-checked in
    tests/test_milp_exact.py).

    start_time_s / start_soc_kwh: passed to evaluate_route for every route;
    used to cost one vehicle's remaining plan from its current position
    (evrp.dynamic.reoptimise).

    objective: weights of the four cost terms, all 1 by default. Benchmark
    runs set energy, time and battery to 0 so the solver minimises what the
    literature reports: vehicles, then distance.
    """
    objective = objective or ObjectiveWeights()
    total = c_vehicle * len(routes)
    for route in routes:
        result = evaluate_route(
            route, instance, energy_model, vehicle, station_map,
            charge_policy=charge_policy, charge_weights=charge_weights,
            start_time_s=start_time_s, start_soc_kwh=start_soc_kwh,
        )
        total += objective.apply(result.cost)
        total += omega_cap * result.violations["capacity"]
        total += omega_tw * result.violations["time_window"]
        total += omega_soc * result.violations["soc"]
    return total


# ------------------------------------------------------------------ #
# T1/T2 helpers: route → Node / arc arrays / LP cost conversion
# ------------------------------------------------------------------ #


def _node_from_route(
    route_nodes: list[int],
    instance: Instance,
    stations: dict[int, Station],
) -> list[Node]:
    """Convert route node IDs to LP-compatible Node objects."""
    nodes: list[Node] = []
    for nid in route_nodes:
        if nid == 0:
            nodes.append(Node(
                name="depot", service_time=0.0,
                tw_start=instance.depot.tw_start_s,
                tw_end=instance.depot.tw_end_s,
            ))
        elif nid in stations:
            s = stations[nid]
            nodes.append(Node(
                name=f"s_{nid}", is_station=True,
                service_time=0.0,
                tw_start=getattr(s, "tw_start_s", 0),
                tw_end=getattr(s, "tw_end_s", 1_000_000),
                # The LP's dwell is z / power_kw in arc-time units, so hand it
                # kWh per time unit (Instance.time_units_per_hour).
                power_kw=getattr(s, "power_kw", 0.0) / instance.time_units_per_hour,
                price=getattr(s, "price", 0.0),
            ))
        else:
            c = instance.customers_by_id(nid)
            nodes.append(Node(
                name=f"c_{nid}", service_time=c.service_time_s,
                tw_start=c.tw_start, tw_end=c.tw_end,
            ))
    return nodes


def _build_arc_arrays(
    route_nodes: list[int],
    instance: Instance,
    energy_model: EnergyModel | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Energy and time of each arc of a route, with the load on board at that
    point and the temperature charging is planned for, as in evaluate_route."""
    n = len(route_nodes)
    arc_energy = np.zeros(n - 1)
    arc_time = np.zeros(n - 1)
    temp_c = planning_temperature_c(instance, energy_model)
    elev = instance.elevation_m
    payload_kg = 0.0
    for i, (a, b) in enumerate(pairwise(route_nodes)):
        arc_time[i] = float(instance.duration_s[a, b])
        if instance.elevation_delta_m is not None:
            climb = float(instance.elevation_delta_m[a, b])
        elif elev is not None:
            climb = float(elev[b] - elev[a])
        else:
            climb = 0.0
        if energy_model is not None:
            arc = Arc(a, b, float(instance.distance_m[a, b]), arc_time[i], climb)
            arc_energy[i] = energy_model.arc_energy(arc, payload_kg, temp_c)
        if 0 < b <= len(instance.customers):
            payload_kg += instance.customers_by_id(b).demand_kg
    return arc_energy, arc_time


def compute_cost_from_lp(
    route_nodes: list[int],
    lp_result: LPResult,
    instance: Instance,
    energy_model,  # EnergyModel | None
    stations: Mapping[int, Station] | None = None,
    omega_cap: float = 0.0,
    omega_tw: float = 0.0,
    omega_soc: float = 0.0,
    charge_weights: CostWeights | None = None,
) -> CostBreakdown:
    """Build CostBreakdown from LP results, matching T0's formula.

    energy = total battery drain (arc_energy sum), same as T0.
    Infeasible LP (status != "optimal") uses lp_result.cost (elastic penalty
    cost) as a graded penalty — never returns inf.
    battery = charging cost (kwh * (price + degradation)), matching
    evaluate_route's identical formula -- previously missing here too
    (this field was dead across BOTH the T0 and
    T1 evaluation paths, not just T0).
    """
    weights = charge_weights or CostWeights()
    charge_cost = 0.0
    if stations:
        for i, nid in enumerate(route_nodes):
            if nid in stations and lp_result.energy_purchased[i] > 1e-9:
                sta = stations[nid]
                charge_cost += float(lp_result.energy_purchased[i]) * (
                    sta.price + weights.degradation
                )
    dist = instance.distance_m
    total_distance = sum(
        float(dist[route_nodes[i], route_nodes[i + 1]])
        for i in range(len(route_nodes) - 1)
    )
    # energy = battery drain (same metric as T0's evaluate_route)
    arc_energy, _ = _build_arc_arrays(route_nodes, instance, energy_model)
    total_energy = float(arc_energy.sum())
    time_elapsed = float(lp_result.service_start[-1] - instance.depot.tw_start_s)
    penalty_tw = float(lp_result.lateness.sum())
    penalty_soc = float(lp_result.soc_shortfall.sum())

    return CostBreakdown(
        distance=total_distance,
        energy=total_energy,
        time=time_elapsed,
        battery=charge_cost,
        penalty_tw=omega_tw * penalty_tw,
        penalty_soc=omega_soc * penalty_soc,
        penalty_capacity=omega_cap * 0.0,
    )


def _evaluate_route_tier(
    route_nodes: list[int],
    instance: Instance,
    vehicle: Vehicle,
    energy_model: EnergyModel | None,
    stations: dict[int, Station],
    tier: Tier,
    cache: EvaluationCache | None = None,
    omega_cap: float = 0.0,
    omega_tw: float = 0.0,
    omega_soc: float = 0.0,
) -> EvaluationResult:
    """Evaluate one route at the specified tier.

    T0: greedy evaluate_route (existing behaviour, unchanged).
    T1: solve_charging_lp → convert to EvaluationResult.
    T2: solve_charging_pwl (SOS2 MILP).

    Infeasible LP/PWL returns graded elastic penalty cost, never inf.
    """
    if tier == Tier.T0_GREEDY:
        return evaluate_route(route_nodes, instance, energy_model, vehicle, stations)

    vspec = VehicleSpec.from_vehicle(vehicle)
    nodes = _node_from_route(route_nodes, instance, stations)
    arc_energy, arc_time = _build_arc_arrays(route_nodes, instance, energy_model)

    solvers = {
        Tier.T1_LINEAR_LP: solve_charging_lp, Tier.T2_SOS2_MILP: solve_charging_pwl,
    }
    if tier in solvers:
        key = tuple(route_nodes)
        lp_result = cache.get(tier, key) if cache is not None else None
        if lp_result is None:
            lp_result = solvers[tier](nodes, arc_energy, arc_time, vspec)
            if cache is not None:
                cache.put(tier, key, lp_result)
        return _lp_to_evaluation(
            route_nodes, lp_result, instance, energy_model, stations,
            omega_cap, omega_tw, omega_soc)

    raise ValueError(f"Unknown tier: {tier}")


def _lp_to_evaluation(
    route_nodes: list[int],
    lp_result: LPResult,
    instance: Instance,
    energy_model: EnergyModel | None,
    stations: Mapping[int, Station] | None,
    omega_cap: float,
    omega_tw: float,
    omega_soc: float,
) -> EvaluationResult:
    """Convert LPResult → EvaluationResult for GA consumption."""
    if not lp_result.feasible:
        # Infeasible: graded penalty from elastic cost, never inf
        cost = CostBreakdown(
            distance=0.0,
            energy=lp_result.cost,
            time=0.0,
            penalty_tw=0.0,
            penalty_soc=0.0,
            penalty_capacity=0.0,
        )
        return EvaluationResult(
            cost=cost, feasible=False, soc_arrival=[],
            violations={"capacity": 0.0, "time_window": 0.0, "soc": 0.0},
            charge_kwh={},
        )

    cb = compute_cost_from_lp(
        route_nodes, lp_result, instance, energy_model, stations,
        omega_cap=omega_cap, omega_tw=omega_tw, omega_soc=omega_soc,
    )

    charge_kwh: dict[int, float] = {}

    return EvaluationResult(
        cost=cb, feasible=True,
        soc_arrival=[float(s) for s in lp_result.soc_arrival],
        violations={
            "capacity": 0.0,
            "time_window": float(lp_result.lateness.sum()),
            "soc": float(lp_result.soc_shortfall.sum()),
        },
        charge_kwh=charge_kwh,
    )
