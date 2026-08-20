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
from evrp.optimise.station_insertion import (
    build_corridor_table,
    insert_stations,
    insert_stations_dual_guided,
)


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
    station_scorer: str = "min_detour",
    c_vehicle: float = 1000.0,
    corridor: list[list[list[int]]] | None = None,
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
    use_station_insertion : when True, build corridor table and insert
        stations via min-detour. When False, arc cost = pure distance (used
        by T1/T2 cascade where station insertion is handled by the LP
        directly). Named distinctly from the `insert_stations` function
        imported below -- a prior version used that exact name for this
        parameter, which shadowed the import inside this function's scope
        and made every call on a station instance raise `TypeError: 'bool'
        object is not callable` at line ~166 (now the `insert_stations(...)`
        call further down, which relies on the import being reachable).
    use_dual_guided_repair : when True, any route in the final partition
        that used a station gets a second, dual-guided attempt (docs/04 sec
        4.7): strip the min-detour station(s) back out, then re-insert using
        LP duals (lambda_soc) to pick where a station is most needed, rather
        than nearest-detour. Kept only if it's feasible and cheaper -- this
        targets suboptimal (not infeasible) min-detour choices, since
        Split's DP already discards genuinely infeasible arcs before they
        ever reach the final partition, so "still infeasible after
        min-detour" never fires here. Post-processing on the finished
        partition, not per-arc during the DP -- insert_stations_dual_guided
        rebuilds the corridor table and solves an LP internally, too
        expensive for the O(n^2) inner loop. Off by default.
    corridor : precomputed via build_corridor_table(instance), reused across
        every prins_split call in a GA run (built once in run_ga's setup,
        matching how nn_lists is precomputed once, not rebuilt per
        individual). If None, built internally as before -- kept for
        standalone/test callers. build_corridor_table only depends on
        static instance geometry, never on the giant_tour or generation, so
        rebuilding it per call changes nothing except cost: profiled at
        85% of total run_ga time on a 100-customer/21-station instance
        (0.106s x once per chromosome evaluation), the actual reason a
        "GA is slow at Schneider-large scale" investigation (M8 prep)
        turned out to be a performance bug, not a GA quality one -- every
        C5-scale investigation this session was too small to ever notice
        it (m7.md's twenty-eighth finding).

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
    # Winning arc's station-repaired route, when one was computed. Backtrack
    # must reuse this, not rebuild the arc from bare customer IDs -- the DP
    # only used the repaired route to compute arc_cost and then discarded it,
    # so the returned partition silently dropped every inserted station
    # while still charging its distance. Real, pre-existing bug (predates
    # this session): a route accepted into the DP because station insertion
    # made it feasible would come back from prins_split without the station
    # at all, i.e. genuinely infeasible under a fresh evaluate_route call.
    repaired_route: list[list[int] | None] = [None] * (n + 1)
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

    # Energy model state
    has_energy = energy_model is not None and len(instance.stations) > 0
    if has_energy:
        soc_init = vehicle.soc_init_frac * vehicle.capacity_kwh
        soc_min = vehicle.soc_min_frac * vehicle.capacity_kwh
        temp_c = 22.0
        elev_delta = instance.elevation_delta_m
        elev = instance.elevation_m

    # Pre-build corridor table (only needed for Schneider-style instances),
    # unless the caller already has one to reuse (see the `corridor` param
    # docstring above). use_station_insertion=False always wins regardless
    # of what the caller passed in, matching its documented meaning (T1/T2
    # cascade calls where station insertion is handled by the LP directly).
    if not use_station_insertion:
        corridor = None
    elif corridor is None:
        corridor = build_corridor_table(instance) if instance.stations else None

    for i in range(n):
        if dist_table[i] == inf:
            continue

        # --- Incremental state for segment starting at i ---
        load = 0.0
        seg_dist = 0.0
        depart = depot_tw_start  # earliest-feasible schedule, see evaluator.py
        TW = 0.0

        if has_energy:
            soc = soc_init
            payload = 0.0

        for j in range(i, n):
            cust_id = cust_ids[j]
            prev_node = 0 if j == i else cust_ids[j - 1]

            arc_dist = float(dist_m[prev_node, cust_id])
            arc_dur = float(dur_s[prev_node, cust_id])
            seg_dist += arc_dist

            # ---- TW propagation: earliest-feasible schedule ----
            # (mirrors evaluator.py's evaluate_route -- same fix, same reason:
            # wait exactly until a window opens if early, nothing more. The
            # previous D/E/L accumulator under-counted mandatory waiting once
            # an earlier node's window had already forced a wait.)
            arrival = depart + arc_dur

            if cust_id in station_ids:
                sta = stations[cust_id]
                start = max(arrival, sta.tw_start_s)
                TW = TW + max(0.0, start - sta.tw_end_s)
                # Charging duration isn't tracked here -- this incremental
                # check only needs feasibility; insert_stations/evaluate_route
                # (called below when a corridor exists) computes the exact
                # post-refuel schedule.
                depart = start
            else:
                start = max(arrival, tw_starts[j])
                TW = TW + max(0.0, start - tw_ends[j])
                depart = start + svc_times[j]

            if TW > 0 and not relaxed:
                break
            # Relaxed mode admits a TW violation at a penalty instead of
            # rejecting the arc outright -- but TW only ever accumulates
            # (never decreases) and seg_dist only grows as j increases, so
            # once TW > 0 there is essentially no way a LARGER j produces a
            # cheaper arc_cost than stopping right here: continuing to grow
            # can only add more distance on top of an already-nonzero,
            # non-decreasing penalty. Record this one position (below) and
            # then stop -- restores the same pruning strict mode gets, just
            # one position later. Without this, relaxed mode explored every
            # position up to n for every start i regardless of TW, turning
            # an O(n) inner loop into a real O(n^2) one and running the
            # expensive corridor-repair retry loop (see below) on almost
            # every candidate arc instead of a handful -- confirmed
            # directly: ~800x slower per Split call on a 100-customer
            # instance (m7.md's twenty-ninth finding, now fixed as the
            # thirtieth).
            stop_after_this = TW > 0 and relaxed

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
                # This is the RAW (no-station) SoC -- dropping below the
                # floor here does NOT mean the segment is unfixable when a
                # corridor exists, only that it needs a station somewhere.
                # Breaking unconditionally used to foreclose every segment
                # a station could have rescued, because the expensive
                # insert_stations/evaluate_route call below (the actual
                # arbiter once a corridor exists) was never reached for
                # exactly the segments that needed it most -- confirmed
                # directly on r105C5: the DP never even attempted the
                # 3-customer segment [3,4,2] because the RAW walk alone
                # already dipped negative at customer 4, even though a
                # single well-placed station (id 7) makes the whole
                # segment, all the way through customer 2, fully feasible
                # (m7.md's twentieth finding). Only break here when no
                # corridor exists to possibly repair it (Solomon-style
                # instances, or station insertion disabled) -- there, a
                # raw deficit really is unfixable and the original
                # early-termination optimisation still applies.
                if soc < soc_min and corridor is None:
                    break

            # ---- Survived all checks: record arc cost ----
            return_arc = float(dist_m[cust_id, 0])
            arc_cost = seg_dist + return_arc

            # For instances WITH stations, evaluate_route gives the exact
            # distance after station insertion.  Call it only on arcs that
            # passed the cheap incremental pre-check.
            repaired = None
            if corridor is not None:
                route_segment = [0] + cust_ids[i : j + 1] + [0]
                # Retry with the previously-used station(s) excluded when
                # the repair is SoC-feasible but fails on TIME WINDOW.
                # insert_stations' own simulation only checks SoC -- a
                # downstream TW violation is invisible to it, so its
                # min-detour scorer can (and does) pick a station that
                # causes one, while a less-immediately-convenient
                # candidate at the same or an earlier gap would have
                # worked. Bounded to a few retries, not a full search --
                # confirmed as the actual mechanism behind an "unexplained
                # GA quality gap" on c101C5 (m7.md's twenty-second
                # finding): the true optimum needs station 8 before
                # customer 5, but min-detour picks station 6 there
                # instead (smaller detour, but it causes a later TW
                # violation) and the DP just discarded the whole segment
                # rather than trying the next-best station.
                seed_failed_at: dict[int, set[int]] = {}
                result = None
                for _ in range(3):
                    repaired = insert_stations(
                        route_segment, instance, energy_model, vehicle, corridor,
                        scorer=station_scorer,
                        seed_failed_at=seed_failed_at,
                    )
                    if repaired is None:
                        break
                    result = evaluate_route(
                        repaired, instance, energy_model, vehicle, stations,
                    )
                    if result.feasible:
                        break
                    soc_v = result.violations["soc"]
                    cap_v = result.violations["capacity"]
                    if soc_v > 0.0 or cap_v > 0.0:
                        break  # not a TW-only failure -- retrying won't help
                    # Rule out only the FIRST (leftmost) station choice this
                    # attempt made, not every station in the failed route --
                    # a later insertion in the same attempt is often already
                    # correct (matches what the true optimum does too), so
                    # excluding it as well over-corrects and can make the
                    # segment unreachable (confirmed directly on c101C5:
                    # excluding every station found made insert_stations
                    # return None, because the correct solution reuses one
                    # of them at a different departure point).
                    for pos in range(1, len(repaired)):
                        if repaired[pos] in station_ids:
                            seed_failed_at.setdefault(repaired[pos - 1], set()).add(
                                repaired[pos]
                            )
                            break
                if repaired is None or result is None:
                    continue
                if not result.feasible:
                    # Genuinely unfixable (SoC/capacity) always rejects.
                    # A pure TW violation -- whether it's the raw walk's
                    # own estimate or one the station detour itself just
                    # introduced -- is only rejected in strict mode.
                    # Relaxed mode admits it at a penalty instead, same as
                    # the raw-walk check above; previously this branch
                    # unconditionally discarded the segment regardless of
                    # `relaxed`, which meant relaxed mode paid for the full
                    # 3-attempt retry loop above and then never used the
                    # result anyway (m7.md's thirtieth finding).
                    if (
                        relaxed
                        and result.violations["soc"] == 0.0
                        and result.violations["capacity"] == 0.0
                    ):
                        TW = result.violations["time_window"]
                        # The raw walk may not have seen this violation at
                        # all (it doesn't model station detour/wait time) --
                        # apply the same "stop after recording this one"
                        # pruning regardless of which check first noticed
                        # a nonzero TW.
                        stop_after_this = TW > 0
                    else:
                        continue
                arc_cost = result.cost.distance

            if TW > 0:
                arc_cost += TW * omega_tw

            # Arc (i,j) means "start a new route here" -- its weight must
            # include the fixed per-vehicle cost, not just this route's own
            # distance/energy/time. Without it (confirmed missing entirely
            # from this DP until now -- m7.md's twenty-fourth finding), the
            # DP purely minimizes total distance across however many routes
            # result, which almost always means MORE, shorter routes: it
            # can never make the tradeoff "one extra vehicle costs 1000,
            # but saves more than that in distance by consolidating" that
            # the true objective (compute_routes_cost, milp_exact.py --
            # every other cost function in this codebase) requires.
            # Confirmed directly on c101C5: without this term, Split always
            # preferred 3 short routes over the true, cheaper 2-route
            # optimum, no matter how well stations were placed on either
            # side -- explaining what looked like an unexplained GA quality
            # gap on several C5-scale instances.
            arc_cost += c_vehicle

            if dist_table[i] + arc_cost < dist_table[j + 1]:
                dist_table[j + 1] = dist_table[i] + arc_cost
                prev[j + 1] = i
                repaired_route[j + 1] = repaired

            if stop_after_this:
                break

    if dist_table[n] == inf:
        return [], inf

    # Backtrack. Reuse the winning arc's station-repaired route when one
    # exists (see repaired_route's comment above) -- rebuilding from bare
    # customer IDs here would silently drop any inserted stations.
    partition: list[list[int]] = []
    j = n
    while j > 0:
        i = prev[j]
        assert i is not None
        if repaired_route[j] is not None:
            partition.insert(0, repaired_route[j])
        else:
            partition.insert(0, [0] + cust_ids[i:j] + [0])
        j = i

    if use_dual_guided_repair and instance.stations and energy_model is not None:
        for idx, route in enumerate(partition):
            if not any(node in station_ids for node in route):
                continue  # min-detour never touched this route -- nothing to improve
            result = evaluate_route(route, instance, energy_model, vehicle, stations)
            customers_only = [node for node in route if node not in station_ids]
            repaired = insert_stations_dual_guided(
                customers_only, instance, energy_model, vehicle, stations,
            )
            if repaired is None:
                continue
            repaired_result = evaluate_route(
                repaired, instance, energy_model, vehicle, stations
            )
            better_feasibility = (
                repaired_result.violations["soc"] < result.violations["soc"]
            )
            same_feasibility_cheaper = (
                repaired_result.violations["soc"] <= result.violations["soc"]
                and repaired_result.cost.distance < result.cost.distance
            )
            if better_feasibility or same_feasibility_cheaper:
                partition[idx] = repaired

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
