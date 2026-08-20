"""Local search operators: relocate, swap, 2-opt, 2-opt*.
First-improvement, granular-neighbourhood restricted.
Scoring: distance delta + c_vehicle * route-count delta, so moves that
consolidate routes (vehicle reduction) are preferred over pure distance savings.
"""

from __future__ import annotations

import copy

from evrp.optimise.evaluator import compute_routes_cost


def _candidate_ids(routes: list[list[int]]) -> set[int]:
    ids: set[int] = set()
    for r in routes:
        for node in r:
            if node != 0:
                ids.add(node)
    return ids


def _node_to_route_pos(routes: list[list[int]]) -> dict[int, tuple[int, int]]:
    mapping: dict[int, tuple[int, int]] = {}
    for ri, r in enumerate(routes):
        for pi, node in enumerate(r):
            if node != 0:
                mapping[node] = (ri, pi)
    return mapping


def _route_distance(routes: list[list[int]], dist_m) -> float:
    total = 0.0
    for r in routes:
        for k in range(len(r) - 1):
            total += float(dist_m[r[k], r[k + 1]])
    return total


def _route_feasible(r: list[int], instance, vehicle) -> bool:
    """Check payload + time-window feasibility using the earliest-feasible
    schedule: wait at each node until its window opens if arriving early,
    nothing more. Returns False on first violation — no CostBreakdown needed.

    Matches evaluator.py's evaluate_route and split.py's prins_split, which
    use the same fix for the same reason (see evaluator.py's comment): a
    prior D/E/L forward-time-slack accumulator under-counted mandatory
    waiting once an earlier node's window had already forced a wait.

    Stations may appear in `r` now that prins_split's backtracking actually
    returns the routes it costed (a separate, previously-hidden bug fixed
    the same session -- see m7.md). This treats a station stop as a
    zero-duration, zero-demand passthrough with its own time window: an
    approximation for this *quick* move-feasibility gate, not the
    authoritative cost -- local_search's final cost still goes through
    compute_routes_cost -> evaluate_route, which correctly accounts for
    real charging dwell time.
    """
    load = 0.0
    depart = instance.depot.tw_start_s
    dur = instance.duration_s
    depot_end = instance.depot.tw_end_s
    station_map = {s.id: s for s in instance.stations} if instance.stations else {}

    for pos in range(1, len(r)):
        curr = r[pos]
        prev = r[pos - 1]
        arc_dur = float(dur[prev, curr])
        arrival = depart + arc_dur

        if curr == 0:
            if arrival > depot_end:
                return False
            continue

        if curr in station_map:
            sta = station_map[curr]
            tw_start = getattr(sta, "tw_start_s", 0.0)
            tw_end = getattr(sta, "tw_end_s", float("inf"))
            start = max(arrival, tw_start)
            if start > tw_end:
                return False
            depart = start
            continue

        c = instance.customers_by_id(curr)
        start = max(arrival, c.tw_start)
        if start > c.tw_end:
            return False
        depart = start + c.service_time_s

        load += c.demand_kg
        if load > vehicle.payload_max_kg:
            return False

    return True


def _quick_feasible(
    routes: list[list[int]], instance, vehicle, check_ris: set[int],
) -> bool:
    for ri in check_ris:
        r = routes[ri]
        if len(r) <= 2:
            continue
        if not _route_feasible(r, instance, vehicle):
            return False
    return True


def _relocate_delta(dist_m, routes, src_ri, src_pi, dst_ri, dst_pi):
    """Returns (delta_dist, delta_route_count)."""
    src = routes[src_ri]
    dst = routes[dst_ri]
    cid = src[src_pi]
    prev_src = src[src_pi - 1]
    next_src = src[src_pi + 1]
    delta_dist = (dist_m[prev_src, cid] + dist_m[cid, next_src]
                  - dist_m[prev_src, next_src])
    prev_dst = dst[dst_pi - 1] if dst_pi > 0 else dst[0]
    next_dst = dst[dst_pi + 1] if dst_pi + 1 < len(dst) else dst[-1]
    delta_dist += (dist_m[prev_dst, cid] + dist_m[cid, next_dst]
                   - dist_m[prev_dst, next_dst])
    n_before = len(routes)
    n_after = n_before - 1 if len(routes[src_ri]) == 3 else n_before
    return float(delta_dist), n_after - n_before


def _swap_delta(dist_m, routes, a_ri, a_pi, b_ri, b_pi):
    """Returns (delta_dist, 0)."""
    ra = routes[a_ri]
    rb = routes[b_ri]
    ca, cb = ra[a_pi], rb[b_pi]
    prev_a, next_a = ra[a_pi - 1], ra[a_pi + 1]
    prev_b, next_b = rb[b_pi - 1], rb[b_pi + 1]
    delta = (
        dist_m[prev_a, cb] + dist_m[cb, next_a]
        - dist_m[prev_a, ca] - dist_m[ca, next_a]
        + dist_m[prev_b, ca] + dist_m[ca, next_b]
        - dist_m[prev_b, cb] - dist_m[cb, next_b]
    )
    return float(delta), 0


def _two_opt_delta(dist_m, route, i, j):
    """Returns (delta_dist, 0)."""
    a, b = route[i], route[i + 1]
    c, d = route[j], route[j + 1]
    removed = dist_m[a, b] + dist_m[c, d]
    added = dist_m[a, c] + dist_m[b, d]
    return float(added - removed), 0


def _two_opt_star_delta(dist_m, routes, ra, rb, cut_a, cut_b):
    """Returns (delta_dist, delta_route_count)."""
    ta = routes[ra][1:-1]
    tb = routes[rb][1:-1]
    a = ta[cut_a - 1]
    b = ta[cut_a] if cut_a < len(ta) else routes[ra][-2]
    c = tb[cut_b - 1]
    d = tb[cut_b] if cut_b < len(tb) else routes[rb][-2]
    removed = dist_m[a, b] + dist_m[c, d]
    added = dist_m[a, c] + dist_m[b, d]
    delta_dist = float(added - removed)
    new_a_len = len(ta[:cut_a]) + len(tb[cut_b:]) + 2
    new_b_len = len(tb[:cut_b]) + len(ta[cut_a:]) + 2
    delta_routes = (1 if new_a_len <= 2 else 0) + (1 if new_b_len <= 2 else 0) - 0
    return delta_dist, delta_routes


def _improving(delta_dist, delta_routes, c_vehicle):
    """A move is improving if it reduces the full GA objective."""
    return (delta_dist + c_vehicle * delta_routes) < 0


def relocate(
    routes, nn_lists, instance, vehicle, energy_model, stations,
    c_vehicle, max_evals,
):
    dist_m = instance.distance_m
    pos_map = _node_to_route_pos(routes)
    evals = 0

    for cid in _candidate_ids(routes):
        src_ri, src_pi = pos_map.get(cid, (-1, -1))
        if src_ri < 0 or len(routes[src_ri]) <= 2:
            continue
        for nbr in nn_lists.get(cid, []):
            if nbr not in pos_map or evals >= max_evals:
                continue
            dst_ri, dst_pi = pos_map[nbr]
            if src_ri == dst_ri:
                for new_pi in range(1, len(routes[dst_ri]) - 1):
                    if new_pi == src_pi or new_pi == src_pi - 1:
                        continue
                    if evals >= max_evals:
                        return None
                    delta_dist, delta_routes = _relocate_delta(
                        dist_m, routes, src_ri, src_pi, dst_ri, new_pi)
                    if not _improving(delta_dist, delta_routes, c_vehicle):
                        continue
                    evals += 1
                    trial = copy.deepcopy(routes)
                    trial[src_ri].pop(src_pi)
                    adjusted = new_pi if new_pi < src_pi else new_pi - 1
                    trial[dst_ri].insert(adjusted, cid)
                    affected = {src_ri, dst_ri}
                    if not _quick_feasible(trial, instance, vehicle, affected):
                        continue
                    if len(trial[src_ri]) <= 2:
                        trial = [r for r in trial if len(r) > 2]
                    return trial
                continue
            if evals >= max_evals:
                return None
            delta_dist, delta_routes = _relocate_delta(
                dist_m, routes, src_ri, src_pi, dst_ri, dst_pi)
            if not _improving(delta_dist, delta_routes, c_vehicle):
                continue
            evals += 1
            trial = copy.deepcopy(routes)
            trial[src_ri].pop(src_pi)
            insert_pos = (dst_pi if dst_pi <= len(trial[dst_ri]) - 1
                          else len(trial[dst_ri]) - 1)
            trial[dst_ri].insert(insert_pos, cid)
            affected = {src_ri, dst_ri}
            if not _quick_feasible(trial, instance, vehicle, affected):
                continue
            if len(trial[src_ri]) <= 2:
                trial = [r for r in trial if len(r) > 2]
            return trial
    return None


def swap(
    routes, nn_lists, instance, vehicle, energy_model, stations,
    c_vehicle, max_evals,
):
    dist_m = instance.distance_m
    pos_map = _node_to_route_pos(routes)
    evals = 0

    for cid in _candidate_ids(routes):
        for nbr in nn_lists.get(cid, []):
            if nbr not in pos_map or evals >= max_evals:
                continue
            src_ri, src_pi = pos_map[cid]
            dst_ri, dst_pi = pos_map[nbr]
            if src_ri == dst_ri:
                continue
            delta_dist, _ = _swap_delta(
                dist_m, routes, src_ri, src_pi, dst_ri, dst_pi)
            if delta_dist >= 0:
                continue
            evals += 1
            trial = copy.deepcopy(routes)
            a, b = trial[src_ri][src_pi], trial[dst_ri][dst_pi]
            trial[src_ri][src_pi] = b
            trial[dst_ri][dst_pi] = a
            if _quick_feasible(trial, instance, vehicle, {src_ri, dst_ri}):
                return trial
    return None


def two_opt(
    routes, nn_lists, instance, vehicle, energy_model, stations,
    c_vehicle, max_evals,
):
    dist_m = instance.distance_m
    evals = 0

    for ri, r in enumerate(routes):
        if len(r) <= 4:
            continue
        for i in range(len(r) - 3):
            for j in range(i + 2, len(r) - 1):
                if evals >= max_evals:
                    return None
                delta_dist, _ = _two_opt_delta(dist_m, r, i, j)
                if delta_dist >= 0:
                    continue
                evals += 1
                trial_r = list(r)
                trial_r[i + 1 : j + 1] = reversed(trial_r[i + 1 : j + 1])
                trial = list(routes)
                trial[ri] = trial_r
                if _quick_feasible(trial, instance, vehicle, {ri}):
                    return trial
    return None


def two_opt_star(
    routes, nn_lists, instance, vehicle, energy_model, stations,
    c_vehicle, max_evals,
):
    dist_m = instance.distance_m
    if len(routes) < 2:
        return None
    evals = 0

    for ri_a in range(len(routes)):
        for ri_b in range(ri_a + 1, len(routes)):
            ta = routes[ri_a][1:-1]
            tb = routes[ri_b][1:-1]
            for cut_a in range(1, len(ta)):
                for cut_b in range(1, len(tb)):
                    if evals >= max_evals:
                        return None
                    delta_dist, delta_routes = _two_opt_star_delta(
                        dist_m, routes, ri_a, ri_b, cut_a, cut_b)
                    if not _improving(delta_dist, delta_routes, c_vehicle):
                        continue
                    evals += 1
                    new_a = [0] + ta[:cut_a] + tb[cut_b:] + [0]
                    new_b = [0] + tb[:cut_b] + ta[cut_a:] + [0]
                    trial = list(routes)
                    trial[ri_a] = new_a
                    trial[ri_b] = new_b
                    affected = {ri_a, ri_b}
                    if not _quick_feasible(trial, instance, vehicle, affected):
                        continue
                    trial = [r for r in trial if len(r) > 2]
                    return trial
    return None


_OPERATORS = [
    ("relocate", relocate),
    ("swap", swap),
    ("2-opt", two_opt),
    ("2-opt*", two_opt_star),
]


def local_search(
    chrom,
    routes_in,
    instance,
    vehicle,
    energy_model,
    stations,
    nn_lists,
    c_vehicle: float = 1000.0,
    max_evals: int = 200,
    omega_cap: float = 0.0,
    omega_tw: float = 0.0,
    omega_soc: float = 0.0,
):
    """First-improvement LS on already-decoded routes.

    Returns (improved_routes, ls_cost, ls_time_s).
    Scoring: full GA objective (distance + c_vehicle * route_delta).
    """
    import time
    t0 = time.perf_counter()
    routes = routes_in
    total_evals = 0
    budget_per_op = max_evals // len(_OPERATORS) if _OPERATORS else max_evals

    while total_evals < max_evals:
        improved = False
        for name, op_fn in _OPERATORS:
            remaining = max_evals - total_evals
            op_budget = min(budget_per_op, remaining)
            if op_budget <= 0:
                break
            result = op_fn(
                routes, nn_lists, instance, vehicle, energy_model, stations,
                c_vehicle, op_budget)
            if result is not None:
                routes = result
                improved = True
                total_evals += op_budget
                break
        if not improved:
            break

    ls_time = time.perf_counter() - t0
    ls_cost = compute_routes_cost(
        routes,
        instance,
        {s.id: s for s in instance.stations},
        energy_model,
        vehicle,
        c_vehicle=c_vehicle,
        omega_cap=omega_cap,
        omega_tw=omega_tw,
        omega_soc=omega_soc,
    )
    return routes, ls_cost, ls_time


__all__ = ["local_search"]
