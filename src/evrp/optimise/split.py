"""Prins' Split — decompose giant tour into optimal vehicle routes.

Splits a giant tour into feasible routes using an auxiliary DAG with
INCREMENTAL state propagation.  For each segment start i, TW, load, and
distance are carried forward one customer at a time; the inner loop breaks
on the first infeasibility.  This avoids the O(n) evaluate_route call per
arc, reducing Split from O(n³) to O(n²) for no-energy instances.
"""

from __future__ import annotations

from evrp.domain.entities import Arc, Instance, Vehicle
from evrp.model.energy import EnergyModel
from evrp.optimise.evaluator import evaluate_route
from evrp.optimise.station_insertion import build_corridor_table, insert_stations


def prins_split(
    giant_tour: list[int],
    instance: Instance,
    energy_model: EnergyModel | None,
    vehicle: Vehicle,
    stations: dict[int, object],
    relaxed: bool = False,
    omega_tw: float = 1.0,
) -> tuple[list[list[int]], float]:
    """Split a giant tour into optimal routes.

    Parameters
    ----------
    giant_tour : permutation of CUSTOMER IDs only (no depot at either end).
    instance, energy_model, vehicle : problem specification
    stations : station dict (empty for Solomon instances)
    relaxed : when True, TW violations are admitted at a penalty of
        omega_tw * lateness instead of rejecting the arc. Capacity and
        SoC hard-floors remain strict. Default False (strict mode).
    omega_tw : penalty weight for TW lateness when relaxed=True.

    Returns
    -------
    (partition, total_cost) where each route is [depot, c..., depot].
    """
    n = len(giant_tour)
    if n == 0:
        return [], 0.0

    inf = float("inf")
    dist_table: list[float] = [inf] * (n + 1)
    prev: list[int | None] = [None] * (n + 1)
    dist_table[0] = 0.0

    dist_m = instance.distance_m
    dur_s = instance.duration_s
    station_ids = set(stations.keys()) if stations else set()

    # Pre-compute per-customer attributes (avoids dict lookup per inner iteration)
    cust_ids = giant_tour
    customers = [instance.customers_by_id(c) for c in cust_ids]
    demands = [c.demand_kg for c in customers]
    tw_starts = [c.tw_start for c in customers]
    tw_ends = [c.tw_end for c in customers]
    svc_times = [c.service_time_s for c in customers]

    depot_tw_start = instance.depot.tw_start_s
    depot_tw_end = instance.depot.tw_end_s
    M = 1e6

    # Energy model state
    has_energy = energy_model is not None and len(instance.stations) > 0
    if has_energy:
        soc_init = vehicle.soc_init_frac * vehicle.capacity_kwh
        soc_min = vehicle.soc_min_frac * vehicle.capacity_kwh
        temp_c = 22.0
        elev_delta = instance.elevation_delta_m
        elev = instance.elevation_m

    # Pre-build corridor table (only needed for Schneider-style instances)
    corridor = build_corridor_table(instance) if instance.stations else None

    for i in range(n):
        if dist_table[i] == inf:
            continue

        # --- Incremental state for segment starting at i ---
        load = 0.0
        seg_dist = 0.0
        D = depot_tw_start
        TW = 0.0
        E = depot_tw_start
        L = depot_tw_end

        if has_energy:
            soc = soc_init
            payload = 0.0

        for j in range(i, n):
            cust_id = cust_ids[j]
            prev_node = 0 if j == i else cust_ids[j - 1]

            arc_dist = float(dist_m[prev_node, cust_id])
            arc_dur = float(dur_s[prev_node, cust_id])
            seg_dist += arc_dist

            # ---- TW propagation (mirrors evaluator) ----
            delta = D - TW + arc_dur

            if cust_id in station_ids:
                sta = stations[cust_id]
                deltaWT = max(0.0, sta.tw_start_s - delta - L)
                deltaTW = max(0.0, E + delta - sta.tw_end_s)
                D = D + deltaWT + arc_dur
                TW = TW + deltaTW
                E = max(sta.tw_start_s - delta, E) - deltaWT
                L = min(M, sta.tw_end_s - delta, L) + deltaTW
            else:
                deltaWT = max(0.0, tw_starts[j] - delta - L)
                deltaTW = max(0.0, E + delta - tw_ends[j])
                D = D + svc_times[j] + deltaWT + arc_dur
                TW = TW + deltaTW
                E = max(tw_starts[j] - delta, E) - deltaWT
                L = min(M, tw_ends[j] - delta, L) + deltaTW

            if TW > 0 and not relaxed:
                break

            # ---- Capacity ----
            load += demands[j]
            if load > vehicle.payload_max_kg:
                break

            # ---- Energy (only when stations exist for insertion) ----
            if has_energy:
                if elev_delta is not None:
                    arc_elev = float(elev_delta[prev_node, cust_id])
                elif elev is not None:
                    arc_elev = float(elev[cust_id] - elev[prev_node])
                else:
                    arc_elev = 0.0
                energy = energy_model.arc_energy(
                    Arc(prev_node, cust_id, arc_dist, arc_dur, arc_elev),
                    payload,
                    temp_c,
                )
                soc -= energy
                payload += demands[j]
                if soc < soc_min:
                    break

            # ---- Survived all checks: record arc cost ----
            return_arc = float(dist_m[cust_id, 0])
            arc_cost = seg_dist + return_arc

            # For instances WITH stations, evaluate_route gives the exact
            # distance after station insertion.  Call it only on arcs that
            # passed the cheap incremental pre-check.
            if corridor is not None:
                route_segment = [0] + cust_ids[i : j + 1] + [0]
                repaired = insert_stations(
                    route_segment, instance, energy_model, vehicle, corridor
                )
                if repaired is None:
                    continue
                result = evaluate_route(
                    repaired, instance, energy_model, vehicle, stations
                )
                if not result.feasible:
                    continue
                arc_cost = result.cost.distance

            if TW > 0:
                arc_cost += TW * omega_tw

            if dist_table[i] + arc_cost < dist_table[j + 1]:
                dist_table[j + 1] = dist_table[i] + arc_cost
                prev[j + 1] = i

    if dist_table[n] == inf:
        return [], inf

    # Backtrack
    partition: list[list[int]] = []
    j = n
    while j > 0:
        i = prev[j]
        assert i is not None
        partition.insert(0, [0] + cust_ids[i:j] + [0])
        j = i

    return partition, dist_table[n]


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
    energy_model: EnergyModel | None,
    vehicle: Vehicle,
    corridor: list[list[list[int]]],
) -> list[int] | None:
    if not instance.stations:
        return list(route_segment)
    return insert_stations(route_segment, instance, energy_model, vehicle, corridor)
