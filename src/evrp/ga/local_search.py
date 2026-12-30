"""Local search: relocate, swap, 2-opt and 2-opt* (docs/04 sec 4.4).

Routes are sequences of customers. A move is judged by the full cost of the
one or two routes it changes, stations and charging included, from the same
compiled evaluator Split uses (`evrp.optimise.kernel`), so every accepted move
is feasible and really is cheaper. The table's station-relocate and
station-swap moves need no operators of their own: stations are re-placed
optimally (within the kernel's beam) whenever a route is costed.

Two filters keep that affordable. First, a move's straight-line distance and
station-free schedule are lower bounds on its cost, and most moves fail there.
Second, station plans are memoised by customer sequence for the whole run.

Moves are first-improvement and granular: customer u is only ever placed next
to one of its nearest neighbours v.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numba import njit

from evrp.optimise.kernel import (
    EPS,
    INF,
    Problem,
    Work,
    make_work,
    pack,
    sequence_cost,
)

MIN_GAIN = 1e-6  # guards against cycling on rounding
MAX_SEGMENT = 3  # customers moved together, as in Or-opt
MEMO_BITS = 18


@dataclass
class SearchSpace:
    """Per-run state: problem arrays, neighbour lists, scratch and memo."""

    problem: Problem
    neighbours: np.ndarray  # [customer id, rank] -> customer id, -1 padded
    work: Work = None
    memo_key: np.ndarray = field(
        default_factory=lambda: np.zeros(1 << MEMO_BITS, np.uint64))
    memo_cost: np.ndarray = field(default_factory=lambda: np.zeros(1 << MEMO_BITS))

    def __post_init__(self) -> None:
        if self.work is None:
            self.work = make_work(self.problem.n_customers)


def neighbour_array(nn_lists: dict[int, list[int]], n_customers: int) -> np.ndarray:
    width = max((len(v) for v in nn_lists.values()), default=0)
    out = np.full((n_customers + 1, max(width, 1)), -1, np.int64)
    for c, nbrs in nn_lists.items():
        out[c, : len(nbrs)] = nbrs
    return out


@njit(cache=True)
def _station_free(p, seq, m):
    """(lower bound on the route's cost, exact cost if no charge is needed).
    Both INF when load or time windows already rule the sequence out."""
    if m == 0:
        return 0.0, 0.0
    load = dist = used = peak = 0.0
    depart = p.tw_start[0]
    prev = 0
    for t in range(m + 1):
        c = seq[t] if t < m else 0
        e = p.a_kwh[prev, c] + p.b_kwh[prev, c] * load
        if e < 0.0:
            e = -min(-e * p.regen_factor, p.regen_cap_kwh[prev, c])
        used += e + p.aux_kwh[prev, c]
        peak = max(peak, used + (p.home_reserve if t == m else 0.0))
        dist += p.dist[prev, c]
        start = max(depart + p.dur[prev, c], p.tw_start[c])
        load += p.demand[c]
        if start > p.tw_end[c] + EPS or load > p.payload_max + EPS:
            return INF, INF
        depart = start + p.service[c]
        prev = c
    bound = p.c_vehicle + p.w_distance * dist + p.w_time * start
    if peak <= p.soc_start + EPS:
        exact = bound + p.w_energy * used
        return exact, exact
    kwh = p.energy_floor * used
    bound += p.w_energy * kwh
    bound += p.w_battery * p.min_price * max(
        0.0, kwh + p.home_reserve - p.soc_start)
    return bound, INF


@njit(cache=True)
def _cost(p, w, key, val, seq, m, ub):
    """Route cost, or INF if it is at least `ub`. Memoised, direct-mapped on
    a 64-bit hash; a search cut off at ub is stored as -ub."""
    h = np.uint64(1469598103934665603)
    for t in range(m):
        h = (h ^ np.uint64(seq[t])) * np.uint64(1099511628211)
        h ^= h >> np.uint64(29)
    slot = h & np.uint64(len(key) - 1)
    v = val[slot]
    if key[slot] != h or (v < 0.0 and -v < ub):
        v = sequence_cost(p, w, seq, m, False, 0.0, ub)
        if v == INF and ub < INF:
            v = -ub
        key[slot], val[slot] = h, v
    return v if 0.0 <= v < ub else INF


@njit(cache=True)
def _new_cost(p, w, key, val, a, ma, b, mb, old):
    """Cost of the two changed routes if below `old`, else INF. Also returns
    whether an exact evaluation was needed (what max_evals counts)."""
    lb_a, ex_a = _station_free(p, a, ma)
    if lb_a >= old:
        return INF, INF, 0
    lb_b, ex_b = _station_free(p, b, mb)
    if lb_a + lb_b >= old:
        return INF, INF, 0
    n = 0
    if ex_a == INF:
        ex_a = _cost(p, w, key, val, a, ma, old - lb_b)
        n = 1
        if ex_a == INF:
            return INF, INF, n
    if ex_b == INF:
        ex_b = _cost(p, w, key, val, b, mb, old - ex_a)
        n = 1
    if ex_a + ex_b >= old:
        return INF, INF, n
    return ex_a, ex_b, n


@njit(cache=True)
def _splice(out, src, m, i, k, ins, k_ins):
    """out = src[:m] with src[i:i+k] replaced by ins[:k_ins]; new length."""
    n = 0
    for t in range(i):
        out[n] = src[t]
        n += 1
    for t in range(k_ins):
        out[n] = ins[t]
        n += 1
    for t in range(i + k, m):
        out[n] = src[t]
        n += 1
    return n


@njit(cache=True)
def _build_move(kind, k1, k2, ru, mu, i, rv, mv, j, same, a, b):
    """Write the changed routes for one move of u = ru[i] towards v = rv[j].
    Returns (len a, len b), or (-1, -1) if the move does not apply.

    kind 0/1: relocate k1 customers starting/ending at u to after/before v
    kind 2:   swap k1 customers starting at u with k2 starting at v
    kind 3/4: join u -> v / v -> u (2-opt* between routes, 2-opt within one)
    """
    none = (-1, -1)
    if kind <= 1:
        lo = i if kind == 0 else i - k1 + 1
        if lo < 0 or lo + k1 > mu:
            return none
        at = j + 1 if kind == 0 else j
        if not same:
            return (
                _splice(a, ru, mu, lo, k1, ru, 0),
                _splice(b, rv, mv, at, 0, ru[lo:], k1),
            )
        if lo <= at <= lo + k1:
            return none
        n = _splice(b, ru, mu, lo, k1, ru, 0)
        return _splice(a, b, n, at if at < lo else at - k1, 0, ru[lo:], k1), 0
    if kind == 2:
        if i + k1 > mu or j + k2 > mv:
            return none
        if not same:
            return (
                _splice(a, ru, mu, i, k1, rv[j:], k2),
                _splice(b, rv, mv, j, k2, ru[i:], k1),
            )
        if i + k1 > j:  # overlapping, or the mirror image of another pair
            return none
        n = _splice(b, ru, mu, j, k2, ru[i:], k1)
        return _splice(a, b, n, i, k1, ru[j:], k2), 0
    if not same:
        if kind == 3:  # u -> v: head of ru with tail of rv
            return (
                _splice(a, ru, mu, i + 1, mu - i - 1, rv[j:], mv - j),
                _splice(b, rv, mv, j, mv - j, ru[i + 1:], mu - i - 1),
            )
        return (  # v -> u: head of rv with tail of ru
            _splice(a, rv, mv, j + 1, mv - j - 1, ru[i:], mu - i),
            _splice(b, ru, mu, i, mu - i, rv[j + 1:], mv - j - 1),
        )
    lo, hi = (i + 1, j) if kind == 3 else (i, j - 1)
    if hi <= lo:
        return none
    for t in range(mu):
        a[t] = ru[lo + hi - t] if lo <= t <= hi else ru[t]
    return mu, 0


@njit(cache=True)
def _distance_change(p, kind, k1, k2, ru, mu, i, rv, mv, j, same):
    """Station-free distance after minus before for the move `_build_move`
    would write, in constant time; -INF where that shortcut does not hold."""
    d = p.dist
    u, v = ru[i], rv[j]
    pu = ru[i - 1] if i > 0 else 0
    nu = ru[i + 1] if i + 1 < mu else 0
    pv = rv[j - 1] if j > 0 else 0
    nv = rv[j + 1] if j + 1 < mv else 0
    if kind <= 1:
        lo = i if kind == 0 else i - k1 + 1
        hi = lo + k1 - 1
        if lo < 0 or hi >= mu:
            return INF
        before = ru[lo - 1] if lo > 0 else 0
        after = ru[hi + 1] if hi + 1 < mu else 0
        left, right = (v, nv) if kind == 0 else (pv, v)
        return (
            d[before, after] - d[before, ru[lo]] - d[ru[hi], after]
            + d[left, ru[lo]] + d[ru[hi], right] - d[left, right]
        )
    if kind == 2:
        if i + k1 > mu or j + k2 > mv:
            return INF
        if same and i + k1 >= j:
            return -INF
        ul, vl = ru[i + k1 - 1], rv[j + k2 - 1]
        au = ru[i + k1] if i + k1 < mu else 0
        av = rv[j + k2] if j + k2 < mv else 0
        return (
            d[pu, v] + d[vl, au] - d[pu, u] - d[ul, au]
            + d[pv, u] + d[ul, av] - d[pv, v] - d[vl, av]
        )
    if not same:
        if kind == 3:
            return d[u, v] + d[pv, nu] - d[u, nu] - d[pv, v]
        return d[v, u] + d[pu, nv] - d[v, nv] - d[pu, u]
    if not p.symmetric:
        return -INF
    if kind == 3:
        return d[u, v] + d[nu, nv] - d[u, nu] - d[v, nv]
    return d[pu, pv] + d[u, v] - d[pu, u] - d[pv, v]


@njit(cache=True)
def _distance(p, seq, m):
    total, prev = 0.0, 0
    for t in range(m):
        total += p.dist[prev, seq[t]]
        prev = seq[t]
    return total + p.dist[prev, 0]


@njit(cache=True)
def _improve(p, w, key, val, routes, length, cost, nbrs, order, max_evals):
    """Run all moves to a local optimum, in place. Returns exact evaluations."""
    n_r = len(length)
    where = np.full((p.n_customers + 1, 2), -1, np.int64)
    for r in range(n_r):
        for t in range(length[r]):
            where[routes[r, t]] = (r, t)
    a = np.zeros(routes.shape[1] + MAX_SEGMENT, np.int64)
    b = np.zeros_like(a)
    direct = np.array([_distance(p, routes[r], length[r]) for r in range(n_r)])
    changed = np.ones(n_r, np.int64)  # step at which the route last changed
    tested = np.zeros(p.n_customers + 1, np.int64)
    step = 1
    evals = 0
    improved = True
    while improved:
        improved = False
        for u in order:
            last = tested[u]
            tested[u] = step
            for v in nbrs[u]:
                if v < 0:
                    break
                ru, i = where[u]
                rv, j = where[v]
                if ru < 0 or rv < 0 or max(changed[ru], changed[rv]) <= last:
                    continue
                same = ru == rv
                old = cost[ru] + (0.0 if same else cost[rv]) - MIN_GAIN
                # Distance a move must save, stations aside, to be worth building.
                spare = old - p.per_distance * (
                    direct[ru] + (0.0 if same else direct[rv]))
                done = False
                for kind in range(5):
                    for k1 in range(1, MAX_SEGMENT + 1 if kind <= 1 else
                                    3 if kind == 2 else 2):
                        for k2 in range(1, 3 if kind == 2 else 2):
                            fixed = p.c_vehicle * (
                                1 if same or (length[ru] <= k1 and kind <= 1)
                                or kind >= 3 else 2)
                            if fixed + p.per_distance * _distance_change(
                                p, kind, k1, k2, routes[ru], length[ru], i,
                                routes[rv], length[rv], j, same,
                            ) >= spare:
                                continue
                            ma, mb = _build_move(
                                kind, k1, k2, routes[ru], length[ru], i,
                                routes[rv], length[rv], j, same, a, b)
                            if ma < 0:
                                continue
                            ca, cb, n = _new_cost(
                                p, w, key, val, a, ma, b, mb, old)
                            evals += n
                            if ca == INF:
                                continue
                            step += 1
                            for r, m, src, c in (
                                (ru, ma, a, ca), (rv, mb, b, cb),
                            ):
                                if same and r == rv and src is b:
                                    continue
                                routes[r, :m] = src[:m]
                                length[r], cost[r], changed[r] = m, c, step
                                direct[r] = _distance(p, src, m)
                                for t in range(m):
                                    where[src[t]] = (r, t)
                            done = improved = True
                            break
                        if done:
                            break
                    if done:
                        break
                if evals >= max_evals:
                    return evals
    return evals


@njit(cache=True)
def route_costs(p, w, key, val, routes, length):
    cost = np.zeros(len(length))
    for r in range(len(length)):
        if length[r]:
            cost[r] = _cost(p, w, key, val, routes[r], length[r], INF)
    return cost


@njit(cache=True)
def _search(p, w, key, val, routes, length, neighbours, order, max_evals):
    cost = route_costs(p, w, key, val, routes, length)
    _improve(
        p, w, key, val, routes, length, cost, neighbours, order, max_evals)
    # Costs found under a bound can sit slightly above the full (beam) search
    # that `routes_for` runs, so the total is taken from the full search.
    total = 0.0
    for r in range(len(length)):
        total += sequence_cost(p, w, routes[r], length[r])
    return total


def local_search(
    routes_in: list[list[int]],
    space: SearchSpace,
    rng: np.random.Generator,
    max_evals: int = 20_000,
) -> tuple[list[list[int]], float]:
    """Improve feasible routes. Stations in the input are ignored: they are
    re-placed by the evaluator. Returns (customer sequences, total cost); use
    `kernel.route_for` to get a sequence's stations back.

    max_evals caps exact route evaluations, not accepted moves.
    """
    p = space.problem
    seqs = [[c for c in r if 0 < c <= p.n_customers] for r in routes_in]
    seqs = [s for s in seqs if s]
    if not seqs:
        return [], 0.0
    routes, length = pack(seqs)
    order = rng.permutation(np.concatenate([np.array(s, np.int64) for s in seqs]))
    total = _search(
        p, space.work, space.memo_key, space.memo_cost, routes, length,
        space.neighbours, order, max_evals,
    )
    kept = [r for r in range(len(seqs)) if length[r]]
    return [routes[r, : length[r]].tolist() for r in kept], float(total)


__all__ = ["SearchSpace", "local_search", "neighbour_array"]
