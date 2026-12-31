"""Joint re-planning of several vans, each from where it is now.

Ruin and recreate over all vans' remaining routes at once (Christiaens and
Vanden Berghe, 2020, "Slack induction by string removals for vehicle routing
problems"): short strings of neighbouring customers are taken out of a few
routes and put back one by one at the cheapest place in any route, with
simulated annealing deciding what to keep. Every van has its own compiled
problem (kernel.anchored) with its own place, time, charge and load, so no
common start is assumed, unlike in `Split`.

The search is elastic. Lateness is priced instead of forbidden, and a customer
may stay out at the price given for them, so there is always a current plan
to improve on. Its view of the day is approximate in three ways: travel times
are those expected from when the current plan reaches each place, and where
charging makes a van late, the stops are chosen as if it did not matter; and
only the nearest stations are looked at, for the most promising places of an
order (joint_station_candidates, joint_exact_trials). Without that last
shortcut vans that have to charge got about ten steps a second. The plans it
returns are therefore only candidates: they get their stops from all stations,
and the caller costs them with `Planner.rank`.

A van may unload at the depot and go out again. That stop is tried only right
before or after an order whose load does not fit otherwise.

`improve_plan` is the whole search; `evrp.dynamic.reoptimise` uses it from the
middle of a day and `evrp.dynamic.hindsight` from the start of one.
"""

from __future__ import annotations

import time
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
from numba import njit
from numba.typed import List

from evrp.dynamic.planner import FAR, Planner
from evrp.ga.fleet import _with_insertion
from evrp.ga.local_search import _cost
from evrp.ga.neighbourhood import build_nn_lists
from evrp.optimise.kernel import (
    EPS,
    INF,
    _energy,
    _route_nodes,
    routes_for,
    sequence_cost,
)

MEMO_BITS = 14  # per van
CHUNK = 20  # iterations between two looks at the clock
BLINK = 0.01  # chance to overlook a position, as in the paper

_compiled = False


# --------------------------------------------------------------------- #
# Compiled core
# --------------------------------------------------------------------- #


@njit(cache=True)
def _late_bound(p, seq, m, omega):
    """(lower bound on the route's cost with lateness priced, exact cost if no
    charge is needed, lateness without charging stops). Both costs are INF
    when the load does not fit."""
    dist = used = peak = late = 0.0
    load = p.load_start
    depart = p.tw_start[0]
    prev = p.origin
    for t in range(m + 1):
        c = seq[t] if t < m else 0
        e = p.a_kwh[prev, c] + p.b_kwh[prev, c] * load
        if e < 0.0:
            e = -min(-e * p.regen_factor, p.regen_cap_kwh[prev, c])
        used += e + p.aux_kwh[prev, c]
        peak = max(peak, used + (p.home_reserve if c == 0 else 0.0))
        dist += p.dist[prev, c]
        start = max(depart + p.dur[prev, c], p.tw_start[c] if t < m else 0.0)
        late += max(0.0, start - p.tw_end[c])
        load = load + p.demand[c] if c else 0.0
        if load > p.payload_max + EPS:
            return INF, INF, INF
        depart = start + p.service[c]
        prev = c
    bound = p.w_distance * dist + p.w_time * start + omega * late
    if peak <= p.soc_start + EPS:
        exact = bound + p.w_energy * used
        return exact, exact, late
    kwh = p.energy_floor * used
    bound += p.w_energy * kwh
    bound += p.w_battery * p.min_price * max(
        0.0, kwh + p.home_reserve - p.soc_start)
    return bound, INF, late


@njit(cache=True)
def _lateness(p, tw_end, nodes, n):
    """How late a route with stations (nodes[0] its start, the rest up to n)
    is in total against `tw_end`, charging what is needed up to the next stop."""
    depart, soc, load = p.tw_start[0], p.soc_start, p.load_start
    prev, late = p.origin, 0.0
    for i in range(1, n):
        c = nodes[i]
        soc -= _energy(p, prev, c, load)
        start = max(depart + p.dur[prev, c], p.tw_start[c])
        if c <= p.n_customers:
            late += max(0.0, start - tw_end[c])
            load = load + p.demand[c] if c else 0.0
            depart = start + p.service[c]
        else:
            used = peak = 0.0
            a, aboard = c, load
            for j in range(i + 1, n):
                b = nodes[j]
                used += _energy(p, a, b, aboard)
                peak = max(peak, used + (p.home_reserve if b == 0 else 0.0))
                if b > p.n_customers:
                    break
                aboard = aboard + p.demand[b] if b else 0.0
                a = b
            kwh = max(0.0, peak - soc)
            soc += kwh
            depart = start + kwh * p.time_per_kwh[c]
        prev = c
    return late


@njit(cache=True)
def _late_cost(p, tw_end, w, key, val, seq, m, omega, lateness, ub):
    """Cost of the cheapest way to drive seq if deadlines did not matter, plus
    what its lateness costs; INF if at least `ub`. `lateness` is what is there
    without charging. Memoised like local_search._cost."""
    h = np.uint64(1469598103934665603)
    for t in range(m):
        h = (h ^ np.uint64(seq[t])) * np.uint64(1099511628211)
        h ^= h >> np.uint64(29)
    slot = h & np.uint64(len(key) - 1)
    v = val[slot]
    if key[slot] != h or (v < 0.0 and -v < ub):
        v = sequence_cost(p, w, seq, m, False, 0.0, ub - omega * lateness)
        if v < INF:
            nodes = np.zeros(4 * m + 8, np.int64)
            n = _route_nodes(w, seq, m, nodes)
            v += omega * max(lateness, _lateness(p, tw_end, nodes, n))
        elif ub < INF:
            v = -ub
        key[slot], val[slot] = h, v
    return v if 0.0 <= v < ub else INF


@njit(cache=True)
def _exact(strict, late, w, key, val, r, seq, m, omega, lateness, ub):
    """Cost of van r's route when it has to charge, or INF from `ub` on."""
    v = INF
    if lateness <= EPS:
        v = _cost(strict[r], w, key[2 * r], val[2 * r], seq, m, ub)
    if v == INF:
        v = _late_cost(
            late[r], strict[r].tw_end, w, key[2 * r + 1], val[2 * r + 1], seq, m,
            omega[r], lateness, ub)
    return v if v < ub else INF


@njit(cache=True)
def _price(strict, late, w, key, val, r, seq, m, omega, empty):
    if m == 0:
        return empty[r]
    _bound, exact, lateness = _late_bound(strict[r], seq, m, omega[r])
    if exact < INF or lateness == INF:
        return exact
    return _exact(strict, late, w, key, val, r, seq, m, omega, lateness, INF)


@njit(cache=True)
def _without_spare_depots(p, seq, m):
    """Drop, in place, depot stops the load does not ask for. Returns the new
    length. What is left never begins (unless loaded), ends or repeats one."""
    load, n = p.load_start, 0
    for t in range(m):
        c = seq[t]
        if c == 0:
            trip, k = 0.0, t + 1
            while k < m and seq[k] != 0:
                trip += p.demand[seq[k]]
                k += 1
            if load + trip <= p.payload_max + EPS:
                continue
            load = 0.0
        load += p.demand[c]
        seq[n] = c
        n += 1
    return n


@njit(cache=True)
def _place(src, m, pos, c, how, out):
    """src with c before position pos, and the depot right before c (how 1) or
    right after it (how 2). Returns the new length."""
    m = _with_insertion(src, m, pos, c, -1, -1, out)
    if how == 0:
        return m
    at = pos if how == 1 else pos + 1
    for t in range(m, at, -1):
        out[t] = out[t - 1]
    out[at] = 0
    return m + 1


@njit(cache=True)
def _remove_strings(strict, routes, length, cost, where, nbrs, mean_removed, max_string,
                    pool, n_pool, touched):
    """Take strings of customers out of the routes around a random customer.
    Depot stops in between go with them, or stay if the load asks for them."""
    n_in = int(length.sum())
    if n_in == 0:
        return n_pool
    longest = min(float(max_string), n_in / max(1, (length > 0).sum()))
    n_strings = int(np.random.random() * max(
        1.0, 4.0 * mean_removed / (1.0 + max(1.0, longest)) - 1.0)) + 1
    # The seed: a random customer who is in a route.
    k = np.random.randint(n_in)
    seed = -1
    for r in range(len(length)):
        if k < length[r]:
            # A depot stop is always followed by a customer.
            seed = routes[r, k] if routes[r, k] else routes[r, k + 1]
            break
        k -= length[r]
    done = 0
    for j in range(-1, nbrs.shape[1]):
        c = seed if j < 0 else nbrs[seed, j]
        if c < 0 or done >= n_strings:
            break
        r = where[c]
        if r < 0 or touched[r]:
            continue
        m = length[r]
        size = int(np.random.random() * min(float(m), max(1.0, longest))) + 1
        at = 0
        while routes[r, at] != c:
            at += 1
        lo = np.random.randint(max(0, at - size + 1), min(at, m - size) + 1)
        for t in range(lo, lo + size):
            if routes[r, t]:
                pool[n_pool] = routes[r, t]
                where[routes[r, t]] = -1
                n_pool += 1
        for t in range(lo + size, m):
            routes[r, t - size] = routes[r, t]
        length[r] = _without_spare_depots(strict[r], routes[r], m - size)
        touched[r] = True
        done += 1
    return n_pool


@njit(cache=True)
def _order(strict, pool, n_pool):
    """Sort the pool by a rule drawn at random: any, heaviest, farthest,
    nearest, or first deadline first."""
    p = strict[0]
    rule = np.random.randint(5)
    rank = np.random.random(n_pool)
    for k in range(n_pool):
        c = pool[k]
        if rule == 1:
            rank[k] = -p.demand[c]
        elif rule == 2:
            rank[k] = -p.dist[c, 0]
        elif rule == 3:
            rank[k] = p.dist[c, 0]
        elif rule == 4:
            rank[k] = p.tw_end[c]
    pool[:n_pool] = pool[:n_pool][np.argsort(rank)]


@njit(cache=True)
def _insert_all(strict, late, w, key, val, routes, length, cost, where, pool,
                n_pool, omega, empty, leave_out, n_exact):
    """Put the pool back, each at the cheapest place. Those for whom staying
    out is cheaper are kept in pool[:returned].

    A route that has to charge is slow to cost. Such places are tried in the
    order of the detour they need without charging, and after n_exact of them
    the best so far is taken, unless there is none yet."""
    n_r = len(length)
    tmp = np.zeros(routes.shape[1] + 3, np.int64)
    n_pos = 2 * (int(length.sum()) + 2 * n_pool + n_r + 1)
    try_bound, try_detour = np.zeros(n_pos), np.zeros(n_pos)
    plain = np.zeros(n_r)  # cost of the routes if charging were not needed
    for r in range(n_r):
        plain[r] = _late_bound(strict[r], routes[r], length[r], omega[r])[0]
    try_late = np.zeros(n_pos)
    try_r, try_pos = np.zeros(n_pos, np.int64), np.zeros(n_pos, np.int64)
    try_how = np.zeros(n_pos, np.int64)
    n_out = 0
    for i in range(n_pool):
        c = pool[i]
        best, b_r, b_pos, b_how = leave_out[c], -1, -1, 0
        n_try = 0
        for r in range(n_r):
            for pos in range(length[r] + 1):
                if np.random.random() < BLINK:
                    continue
                for how in range(3):
                    if how == 2 and pos == length[r]:
                        continue  # the route ends there anyway
                    m = _place(routes[r], length[r], pos, c, how, tmp)
                    bound, exact, lateness = _late_bound(strict[r], tmp, m, omega[r])
                    if bound - cost[r] < best:
                        if exact < INF:
                            best, b_r, b_pos, b_how = exact - cost[r], r, pos, how
                        else:
                            try_bound[n_try] = bound - cost[r]
                            try_detour[n_try] = bound - plain[r]
                            try_late[n_try] = lateness
                            try_r[n_try], try_pos[n_try] = r, pos
                            try_how[n_try] = how
                            n_try += 1
                    if how == 0 and lateness < INF:
                        break  # the load fits, no need to unload
        n_tried = 0
        for k in np.argsort(try_detour[:n_try]):
            if try_bound[k] >= best:
                continue
            if n_tried >= n_exact and b_r >= 0:
                break
            n_tried += 1
            r, pos, how = try_r[k], try_pos[k], try_how[k]
            m = _place(routes[r], length[r], pos, c, how, tmp)
            exact = _exact(strict, late, w, key, val, r, tmp, m, omega,
                           try_late[k], cost[r] + best)
            if exact - cost[r] < best:
                best, b_r, b_pos, b_how = exact - cost[r], r, pos, how
        if b_r < 0:
            pool[n_out] = c
            n_out += 1
            continue
        m = _place(routes[b_r], length[b_r], b_pos, c, b_how, tmp)
        routes[b_r, :m] = tmp[:m]
        length[b_r] = m
        cost[b_r] += best
        plain[b_r] = _late_bound(strict[b_r], tmp, m, omega[b_r])[0]
        where[c] = b_r
    return n_out


@njit(cache=True)
def _copy(routes, length, cost, where, out, into):
    r2, l2, c2, w2, o2 = into
    for r in range(len(length)):
        r2[r, : length[r]] = routes[r, : length[r]]
    l2[:], c2[:], w2[:], o2[:] = length, cost, where, out


@njit(cache=True)
def _run(strict, late, w, key, val, cur, best, new, nbrs, omega, empty,
         leave_out, mean_removed, max_string, n_exact, temperature, n_iter, seed):
    """n_iter ruin-and-recreate steps. cur, best, new: (routes, length, cost
    per route, van of each customer, [count, ids...] of those left out)."""
    np.random.seed(seed)  # numba's own generator, not NumPy's global one
    n_r = len(omega)
    touched = np.zeros(n_r, np.bool_)

    def total(sol):
        out = 0.0
        for k in range(1, sol[4][0] + 1):
            out += leave_out[sol[4][k]]
        return sol[2].sum() + out

    now, record = total(cur), total(best)
    pool = np.zeros(len(leave_out) + 1, np.int64)
    for _ in range(n_iter):
        _copy(cur[0], cur[1], cur[2], cur[3], cur[4], new)
        routes, length, cost, where, out = new
        n_pool = out[0]
        pool[:n_pool] = out[1 : n_pool + 1]
        touched[:] = False
        n_pool = _remove_strings(
            strict, routes, length, cost, where, nbrs, mean_removed, max_string, pool,
            n_pool, touched)
        for r in range(n_r):
            if touched[r]:
                cost[r] = _price(strict, late, w, key, val, r, routes[r],
                                 length[r], omega, empty)
        if not np.isfinite(cost.sum()):
            continue  # the rest of a route no longer reaches its chargers
        _order(strict, pool, n_pool)
        n_out = _insert_all(
            strict, late, w, key, val, routes, length, cost, where, pool, n_pool,
            omega, empty, leave_out, n_exact)
        out[0] = n_out
        out[1 : n_out + 1] = pool[:n_out]
        value = total(new)
        if value < now - temperature * np.log(np.random.random()):
            now = value
            _copy(routes, length, cost, where, out, cur)
            if value < record - 1e-9:
                record = value
                _copy(routes, length, cost, where, out, best)
    return record


# --------------------------------------------------------------------- #
# From the fleet to arrays and back
# --------------------------------------------------------------------- #


@dataclass(frozen=True)
class Plan:
    """Remaining routes of some vans, stations included, and who is left out."""

    tails: dict[int, list[int]]
    left_out: tuple[int, ...]


def expected_durations(planner: Planner, vid: int, plan: Plan) -> np.ndarray | None:
    """Travel times for van `vid` when leaving each customer at the time the
    plan does (at the window's middle for customers of nobody). None while
    roads are free: the usual times hold."""
    cond = planner.fleet.state.conditions.for_vehicle(vid)
    if not cond.slowdowns:
        return None
    inst = planner.instance
    leave = {
        c.id: 0.5 * (c.tw_start + c.tw_end) + c.service_time_s for c in inst.customers}
    for v, tail in plan.tails.items():
        res = planner.evaluate(v, tail)
        leave.update(
            (n, t) for n, t in zip(tail, res.departure_s[1:], strict=True)
            if 0 < n <= planner.n_customers)
    dur = inst.duration_s.astype(float).copy()
    last = max(s.end_s for s in cond.slowdowns)
    first = min(s.start_s for s in cond.slowdowns)
    slowest = 24 * 3600.0
    for c, t in leave.items():
        if first - slowest < t < last:
            dur[c] = [
                cond.travel_time(c, b, t, float(d))
                for b, d in enumerate(inst.duration_s[c])]
    return dur


def _solution(plan: Plan, vids: list[int], planner: Planner):
    n = planner.n_customers
    routes = np.zeros((len(vids), 2 * n + 2), np.int64)  # with depot stops
    length = np.zeros(len(vids), np.int64)
    where = np.full(n + 1, -1, np.int64)
    for r, vid in enumerate(vids):
        seq = planner.stops(vid, plan.tails[vid])
        routes[r, : len(seq)], length[r] = seq, len(seq)
        where[seq] = r
    where[0] = -1
    out = np.zeros(n + 2, np.int64)
    out[0] = len(plan.left_out)
    out[1 : len(plan.left_out) + 1] = plan.left_out
    return routes, length, np.zeros(len(vids)), where, out


def improve_plan(
    planner: Planner,
    plan: Plan,
    leave_out: Mapping[int, float],
    budget_s: float,
    rng: np.random.Generator,
    gone_from: Mapping[int, float] | None = None,
    max_iterations: int | None = None,
) -> tuple[Plan, int]:
    """Search for a cheaper `plan` over the same vans and customers. Returns
    the best plan by `plan_rank`, never worse than the one given, and the
    number of iterations.

    leave_out: price of not serving a customer; anyone not listed must be
    served (at a price no detour reaches). gone_from: van -> time at which it
    breaks down for good (Planner.until_breakdown). The search plans as if it
    needed the charge to come home all the same; the true cost does not.
    """
    global _compiled
    if not _compiled:
        # The first call in a process compiles: not on the budget.
        _compiled = True
        improve_plan(
            planner, plan, leave_out, 0.0, np.random.default_rng(0), gone_from, 1)
    t_end = time.perf_counter() + budget_s
    settings, vids = planner.dynamic, sorted(plan.tails)
    everyone = [c for t in plan.tails.values() for c in planner.customers(t)]
    everyone += plan.left_out
    if not everyone or not vids:
        return plan, 0
    must = settings.must_serve_price
    out_price = np.full(planner.n_customers + 1, must)
    for c, price in leave_out.items():
        out_price[c] = price
    nn = build_nn_lists(
        planner.instance.distance_m, sorted(everyone), gamma=len(everyone))
    nbrs = np.full((planner.n_customers + 1, max(1, len(everyone) - 1)), -1, np.int64)
    for c, near in nn.items():
        nbrs[c, : len(near)] = near
    deadline = gone_from or {}
    omega = np.array([
        must if vid in deadline else settings.lateness_weight for vid in vids])
    # The fixed price of a van is taken off when it stays unused, since the
    # compiled costs of routes leave it out.
    empty = np.array([
        planner.cost_ahead(vid, planner.way_home(vid))
        - planner.config.c_vehicle * planner.unused(vid) for vid in vids])
    key = np.zeros((2 * len(vids), 1 << MEMO_BITS), np.uint64)
    val = np.zeros((2 * len(vids), 1 << MEMO_BITS))

    best_plan, best_rank = plan, plan_rank(planner, plan, leave_out, deadline)
    rounds, done = settings.joint_rounds, 0
    t_start = time.perf_counter()
    for k in range(rounds):
        # Each round sees travel times as of the best plan so far.
        strict, late = List(), List()
        for vid in vids:
            p = planner.anchored_problem(
                vid, False, expected_durations(planner, vid, best_plan))
            if vid in deadline:
                tw_end = np.minimum(p.tw_end, deadline[vid])
                tw_end[0] = p.tw_end[0]  # it need not be home by then
                p = p._replace(tw_end=tw_end)
            late.append(p._replace(tw_end=np.full_like(p.tw_end, FAR)))
            strict.append(_after_closures(planner, vid, p))
        # The search looks at the nearest stations only; the plans it finds get
        # their stops from all candidates.
        quick_strict, quick_late = List(), List()
        for full, quick in ((strict, quick_strict), (late, quick_late)):
            for p in full:
                quick.append(p._replace(cand=np.ascontiguousarray(
                    p.cand[:, :, : settings.joint_station_candidates])))
        key[:], val[:] = 0, 0.0
        cur = _solution(best_plan, vids, planner)
        for r in range(len(vids)):
            cur[2][r] = _price(
                quick_strict, quick_late, planner._work, key, val, r, cur[0][r],
                cur[1][r], omega, empty)
        if not np.isfinite(cur[2]).all():
            # Not drivable as it stands: hand every such route out again.
            broken = np.flatnonzero(~np.isfinite(cur[2]))
            for r in broken:
                freed = cur[0][r, : cur[1][r]]
                freed = freed[freed > 0]
                n_out = cur[4][0]
                cur[4][n_out + 1 : n_out + 1 + len(freed)] = freed
                cur[4][0] += len(freed)
                cur[3][freed] = -1
                cur[1][r], cur[2][r] = 0, empty[r]
        best = tuple(a.copy() for a in cur)
        new = tuple(a.copy() for a in cur)
        scale = max(1.0, float(cur[2].sum() - planner.sunk(vids)))
        t_round = t_start + (t_end - t_start) * k / rounds
        t_stop = t_start + (t_end - t_start) * (k + 1) / rounds
        n_round = 0
        while True:
            now = time.perf_counter()
            share = (now - t_round) / max(1e-9, t_stop - t_round)
            if max_iterations is not None:
                share = max(share, n_round * rounds / max_iterations)
            if share >= 1.0 and n_round:
                break
            hot, cold = settings.joint_start_temperature, settings.joint_end_temperature
            temperature = scale * hot * (cold / hot) ** min(1.0, max(0.0, share))
            _run(quick_strict, quick_late, planner._work, key, val, cur, best, new,
                 nbrs, omega, empty, out_price, settings.joint_mean_removed,
                 settings.joint_max_string, settings.joint_exact_trials,
                 temperature, CHUNK,
                 int(rng.integers(2**31)))
            n_round += CHUNK
        done += n_round
        for found in (best, cur):
            left = tuple(int(c) for c in found[4][1 : found[4][0] + 1])
            seqs = [found[0][r, : found[1][r]].tolist() for r in range(len(vids))]
            tails = _with_stations(planner, vids, seqs, strict, late, deadline)
            candidate = Plan(tails, left)
            rank = plan_rank(planner, candidate, leave_out, deadline)
            if rank < best_rank:
                best_plan, best_rank = candidate, rank
    return best_plan, done


def _after_closures(planner: Planner, vid: int, p):
    """A problem holds one opening time per station. One that is known to
    close later on (hindsight only) counts as open from its reopening."""
    depart = planner.start(vid).depart_s
    ahead = {
        sid: until for sid, (since, until)
        in planner.fleet.state.conditions.closures.items() if since > depart}
    if not ahead:
        return p
    tw_start = p.tw_start.copy()
    for sid, until in ahead.items():
        tw_start[sid] = max(tw_start[sid], until)
    return p._replace(tw_start=tw_start)


def _with_stations(
    planner, vids, seqs, strict, late, gone_from,
) -> dict[int, list[int]]:
    """Charging stops for every sequence: the best of the planner's own
    placements and those made with the expected travel times."""
    tails = {}
    for r, (vid, seq) in enumerate(zip(vids, seqs, strict=True)):
        options = [planner.best_tail(vid, seq)]
        if seq:
            for problem in (strict[r], late[r]):
                route = routes_for(problem, planner._work, [seq])[0]
                if route is not None:
                    options.append(route[1:])
        tails[vid] = min(options, key=lambda t: van_rank(planner, vid, t, gone_from))
    return tails


def van_rank(
    planner: Planner, vid: int, tail: list[int],
    gone_from: Mapping[int, float] | None = None,
) -> tuple[bool, float]:
    """`Planner.rank`, for a van that may be known to break down."""
    until = (gone_from or {}).get(vid)
    if until is None:
        return planner.rank(vid, tail)
    return planner.until_breakdown(vid, tail, until)[1:]


def plan_rank(
    planner: Planner, plan: Plan, leave_out: Mapping[int, float],
    gone_from: Mapping[int, float] | None = None,
) -> tuple[int, float]:
    """(vans that cannot drive their route, true cost). A van that breaks
    down before its last order is one that cannot."""
    failures, total = 0, 0.0
    for vid, tail in plan.tails.items():
        dry, cost = van_rank(planner, vid, tail, gone_from)
        failures += dry
        total += cost
    must = planner.dynamic.must_serve_price
    return failures, total + sum(leave_out.get(c, must) for c in plan.left_out)


__all__ = ["Plan", "expected_durations", "improve_plan", "plan_rank", "van_rank"]
