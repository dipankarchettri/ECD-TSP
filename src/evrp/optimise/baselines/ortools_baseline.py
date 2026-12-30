"""Google OR-Tools as an outside check of the search (docs/11 sec 11.6).

For days on which no van has to charge: then the problem is a vehicle routing
problem with time windows and OR-Tools can state it exactly as this project
does, with the same prices, vans and windows. Partial recharging at optional,
repeatable stops with a charge-dependent duration has no direct counterpart in
its routing library, so no comparison is made on days that need it.

Needs the `baseline` extra: pip install -e ".[baseline]"
"""

from __future__ import annotations

import math

import numpy as np

from evrp.config import ObjectiveWeights
from evrp.domain.entities import Instance, Vehicle

MONEY = 1_000_000  # OR-Tools computes in integers: micro-rupees
TICKS = 10  # and tenths of a second


def solve_without_charging(
    instance: Instance, customers: list[int], vehicle: Vehicle, n_vans: int,
    objective: ObjectiveWeights, kwh_per_km: float, budget_s: float,
) -> list[list[int]] | None:
    """Routes [0, ..., 0] for at most n_vans vans serving `customers` on time,
    by guided local search. None if no plan was found."""
    from ortools.constraint_solver import pywrapcp, routing_enums_pb2

    nodes = [0, *customers]
    grid = np.ix_(nodes, nodes)
    per_metre = objective.distance + objective.energy * kwh_per_km / 1000.0
    cost = np.rint(instance.distance_m[grid] * per_metre * MONEY).astype(np.int64)
    at = [instance.customers_by_id(c) for c in customers]
    service = np.array([0.0, *(c.service_time_s for c in at)])
    # Rounded up, so that what is on time here is on time.
    drive = np.ceil((instance.duration_s[grid] + service[:, None]) * TICKS)
    drive = drive.astype(np.int64)
    np.fill_diagonal(drive, 0)
    load = [0, *(math.ceil(c.demand_kg * 1000) for c in at)]

    manager = pywrapcp.RoutingIndexManager(len(nodes), n_vans, 0)
    routing = pywrapcp.RoutingModel(manager)
    routing.SetArcCostEvaluatorOfAllVehicles(
        routing.RegisterTransitMatrix(cost.tolist()))
    routing.AddDimensionWithVehicleCapacity(
        routing.RegisterUnaryTransitVector(load), 0,
        [math.floor(vehicle.payload_max_kg * 1000)] * n_vans, True, "load")
    end = math.floor(instance.depot.tw_end_s * TICKS)
    # Clock from the opening of the depot, waiting allowed: the driver is paid
    # from then until the van is back.
    routing.AddDimension(
        routing.RegisterTransitMatrix(drive.tolist()), end, end, True, "time")
    clock = routing.GetDimensionOrDie("time")
    clock.SetSpanCostCoefficientForAllVehicles(round(objective.time / TICKS * MONEY))
    for k, c in enumerate(at, start=1):
        clock.CumulVar(manager.NodeToIndex(k)).SetRange(
            math.ceil(c.tw_start * TICKS), math.floor(c.tw_end * TICKS))

    search = pywrapcp.DefaultRoutingSearchParameters()
    search.first_solution_strategy = (
        routing_enums_pb2.FirstSolutionStrategy.PARALLEL_CHEAPEST_INSERTION)
    search.local_search_metaheuristic = (
        routing_enums_pb2.LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH)
    search.time_limit.FromMilliseconds(int(budget_s * 1000))
    found = routing.SolveWithParameters(search)
    if found is None:
        return None
    routes = []
    for v in range(n_vans):
        i, route = routing.Start(v), []
        while not routing.IsEnd(i):
            route.append(nodes[manager.IndexToNode(i)])
            i = found.Value(routing.NextVar(i))
        if len(route) > 1:
            routes.append([*route, 0])
    return routes


__all__ = ["solve_without_charging"]
