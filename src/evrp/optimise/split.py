"""Prins' Split: the best partition of a giant tour into vehicle routes.

The dynamic programme itself is `kernel.split_kernel`. Arc (i, j) means "one
vehicle serves customers i+1..j"; its weight is that route's full cost
(vehicle, distance, energy, time, charging) after station placement, i.e. the
same number local search and the final evaluation use. Segments that no
station plan can make feasible have no arc.
"""

from __future__ import annotations

import numpy as np

from evrp.config import ObjectiveWeights
from evrp.domain.entities import Instance, Vehicle
from evrp.model.energy import EnergyModel
from evrp.optimise.evaluator import evaluate_route
from evrp.optimise.kernel import (
    Problem,
    Work,
    build_problem,
    make_work,
    routes_for,
    split_capped_kernel,
    split_kernel,
)
from evrp.optimise.station_insertion import insert_stations_dual_guided


def prins_split(
    giant_tour: list[int],
    instance: Instance,
    energy_model: EnergyModel | None,
    vehicle: Vehicle,
    stations: dict[int, object],
    relaxed: bool = False,
    omega_tw: float = 1.0,
    use_station_insertion: bool = True,
    use_dual_guided_repair: bool = False,
    c_vehicle: float = 1000.0,
    objective: ObjectiveWeights | None = None,
    problem: Problem | None = None,
    work: Work | None = None,
    max_vehicles: int | None = None,
    unserved_penalty: float = 10_000.0,
) -> tuple[list[list[int]], float]:
    """Split a giant tour (customer ids only) into routes.

    relaxed : admit late service at `omega_tw` per unit of lateness instead
        of rejecting the segment. Load and charge stay hard limits.
    use_station_insertion : False forbids charging stops.
    use_dual_guided_repair : second attempt at the station choice of each
        final route using LP duals (docs/04 sec 4.7), kept only if it is no
        less feasible and shorter. Post-processing, not part of the DP.
    problem, work : arrays from `build_problem` / `make_work`. A GA run
        builds them once; when omitted they are built here from the other
        arguments, and when given they take precedence over `c_vehicle`,
        `objective` and `use_station_insertion`.

    max_vehicles : cap on the number of routes. Customers that do not fit are
        left out of the routes and charged `unserved_penalty` each.

    Returns (routes, total cost), each route [0, ..., 0] with its stations,
    or ([], inf) when some customer cannot be served.
    """
    if not giant_tour:
        return [], 0.0
    if problem is None:
        problem = build_problem(
            instance, vehicle, energy_model, c_vehicle, objective,
            use_stations=use_station_insertion,
        )
    if work is None:
        work = make_work(len(giant_tour))

    tour = np.asarray(giant_tour, np.int64)
    v = 0
    if max_vehicles is None:
        total, prev = split_kernel(problem, work, tour, relaxed, omega_tw)
        prev = prev[None, :]
    else:
        total, v, prev = split_capped_kernel(
            problem, work, tour, relaxed, omega_tw, max_vehicles, unserved_penalty)
    if not np.isfinite(total):
        return [], float("inf")

    segments: list[list[int]] = []
    j = len(giant_tour)
    while j > 0:
        i = int(prev[v, j])
        if i == -2:  # customer j-1 is left out
            j -= 1
            continue
        if max_vehicles is not None:
            v -= 1
        segments.append(giant_tour[i:j])
        j = i
    segments.reverse()
    partition = routes_for(problem, work, segments, relaxed, omega_tw)
    assert None not in partition, "Split chose a segment it cannot rebuild"

    if use_dual_guided_repair and instance.stations and energy_model is not None:
        partition = [
            _dual_guided(r, instance, energy_model, vehicle, stations)
            for r in partition
        ]
    return partition, float(total)


def _dual_guided(route, instance, energy_model, vehicle, stations) -> list[int]:
    if not any(node in stations for node in route):
        return route
    repaired = insert_stations_dual_guided(
        [n for n in route if n not in stations],
        instance, energy_model, vehicle, stations,
    )
    if repaired is None:
        return route
    old = evaluate_route(route, instance, energy_model, vehicle, stations)
    new = evaluate_route(repaired, instance, energy_model, vehicle, stations)
    no_worse = all(new.violations[k] <= old.violations[k] for k in old.violations)
    return repaired if no_worse and new.cost.distance < old.cost.distance else route


__all__ = ["prins_split"]
