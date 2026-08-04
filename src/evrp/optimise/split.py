"""Prins' Split — decompose giant tour into optimal vehicle routes.

Splits a giant tour into feasible routes using an auxiliary DAG.
Per docs/04 §4.2: giant_tour is a permutation of CUSTOMERS ONLY — no
depot at either end. Arc (i,j) with j>i represents one route built as
[depot] + giant_tour[i..j] + [depot]. The depot is implicit at every
route boundary.

Capacity constraint enforced: any arc whose cumulative demand exceeds vehicle
capacity is pruned from the DAG.
"""

from __future__ import annotations

from evrp.domain.entities import Instance, Vehicle
from evrp.model.energy import EnergyModel
from evrp.optimise.evaluator import evaluate_route
from evrp.optimise.station_insertion import build_corridor_table, insert_stations


def prins_split(
    giant_tour: list[int],
    instance: Instance,
    energy_model: EnergyModel,
    vehicle: Vehicle,
    stations: dict[int, object],
) -> tuple[list[list[int]], float]:
    """Split a giant tour into optimal routes.

    Parameters
    ----------
    giant_tour : permutation of CUSTOMER IDs only (no depot at either end).
        E.g. [3, 1, 4, 2] means route 1 visits customers 3 then 1,
        route 2 visits customers 4 then 2.
    instance, energy_model, vehicle : problem specification
    stations : station dict (empty for Solomon instances)

    Returns
    -------
    (partition, total_cost) where each route is [depot, c..., depot].
    """
    corridor = build_corridor_table(instance) if instance.stations else []

    n = len(giant_tour)
    inf = float("inf")
    dist: list[float] = [inf] * (n + 1)
    prev: list[int | None] = [None] * (n + 1)
    dist[0] = 0.0

    demand: list[float] = [0.0] * (n + 1)
    for k in range(1, n + 1):
        demand[k] = demand[k - 1] + _node_demand(giant_tour[k - 1], instance)

    for j in range(1, n + 1):
        for i in range(j - 1, -1, -1):
            if dist[i] == inf:
                continue
            seg_demand = demand[j] - demand[i]
            if seg_demand > vehicle.payload_max_kg:
                continue
            route_segment = [0] + giant_tour[i:j] + [0]
            repaired = _repair_route(route_segment, instance, energy_model, vehicle, corridor)
            if repaired is None:
                continue
            result = evaluate_route(repaired, instance, energy_model, vehicle, stations)
            if result.violations["capacity"] > 0:
                continue
            arc_cost = result.cost.distance
            if dist[i] + arc_cost < dist[j]:
                dist[j] = dist[i] + arc_cost
                prev[j] = i

    if dist[n] == inf:
        return [], inf

    partition: list[list[int]] = []
    j = n
    while j > 0:
        i = prev[j]
        assert i is not None
        route = [0] + giant_tour[i:j] + [0]
        partition.insert(0, route)
        j = i

    return partition, dist[n]


def _node_demand(node_id: int, instance: Instance) -> float:
    if node_id == 0:
        return 0.0
    for c in instance.customers:
        if c.id == node_id:
            return c.demand_kg
    return 0.0


def _repair_route(
    route_segment: list[int],
    instance: Instance,
    energy_model: EnergyModel,
    vehicle: Vehicle,
    corridor: list[list[list[int]]],
) -> list[int] | None:
    if not instance.stations:
        return list(route_segment)
    return insert_stations(route_segment, instance, energy_model, vehicle, corridor)
