"""Fitting customers into a fixed number of routes, by ejection.

Moves that only ever improve cost rarely empty a route: every intermediate
step makes things worse. The ejection pool of Nagata and Braysy (2009, "A
powerful route minimization heuristic for the vehicle routing problem with
time windows") instead takes a whole route apart and fits its customers into
the others. When one fits nowhere, it is forced in and one or two customers
that have been easier to place are pushed out to be placed in turn.

Used for three things: removing a route (`reduce_fleet`), serving customers
that a fleet cap left over (`absorb`), and as a mutation that rearranges one
neighbourhood without needing another vehicle (`ruin_recreate`).
"""

from __future__ import annotations

import numpy as np
from numba import njit

from evrp.ga.local_search import SearchSpace, _cost, _station_free, route_costs
from evrp.optimise.kernel import INF, pack

SHAKE_MOVES = 10  # random feasible relocations after each ejection


@njit(cache=True)
def _with_insertion(src, m, pos, c, skip1, skip2, out):
    """Copy src without positions skip1 and skip2, with c before position
    pos (pos = m appends). Returns the new length."""
    k = 0
    for t in range(m + 1):
        if t == pos:
            out[k] = c
            k += 1
        if t < m and t != skip1 and t != skip2:
            out[k] = src[t]
            k += 1
    return k


@njit(cache=True)
def _absorb(p, w, key, val, routes, length, cost, pool, n_pool, max_evals, seed):
    """Place pool[:n_pool] into the existing routes, all strictly feasible.
    Returns how many are left over; routes stay feasible throughout."""
    np.random.seed(seed)  # numba's own generator, not NumPy's global one
    n_r = len(length)
    tmp = np.zeros(routes.shape[1] + 1, np.int64)
    n_pos = routes.shape[1] + n_r + 1
    try_bound = np.zeros(n_pos)
    try_r, try_pos = np.zeros(n_pos, np.int64), np.zeros(n_pos, np.int64)
    load = np.zeros(n_r)
    for r in range(n_r):
        for t in range(length[r]):
            load[r] += p.demand[routes[r, t]]
    hard = np.ones(p.n_customers + 1)  # how often a customer fitted nowhere
    evals = steps = 0
    while n_pool > 0 and evals < max_evals and steps < max_evals:
        steps += 1
        c = pool[n_pool - 1]

        # 1. The cheapest place where it simply fits. Positions are tried in
        # order of their lower bound, so few need the exact station search.
        n_try = 0
        best, b_r, b_pos = INF, -1, -1
        for r in range(n_r):
            if length[r] == 0 or load[r] + p.demand[c] > p.payload_max + 1e-9:
                continue
            for pos in range(length[r] + 1):
                m = _with_insertion(routes[r], length[r], pos, c, -1, -1, tmp)
                bound, exact = _station_free(p, tmp, m)
                if bound - cost[r] >= best:
                    continue
                if exact < INF:
                    best, b_r, b_pos = exact - cost[r], r, pos
                else:
                    try_bound[n_try] = bound - cost[r]
                    try_r[n_try], try_pos[n_try] = r, pos
                    n_try += 1
        for k in np.argsort(try_bound[:n_try]):
            if try_bound[k] >= best:
                break
            r, pos = try_r[k], try_pos[k]
            m = _with_insertion(routes[r], length[r], pos, c, -1, -1, tmp)
            exact = _cost(p, w, key, val, tmp, m, cost[r] + best)
            evals += 1
            if exact - cost[r] < best:
                best, b_r, b_pos = exact - cost[r], r, pos
        if b_r >= 0:
            m = _with_insertion(
                routes[b_r], length[b_r], b_pos, c, -1, -1, tmp)
            routes[b_r, :m] = tmp[:m]
            length[b_r] = m
            cost[b_r] += best
            load[b_r] += p.demand[c]
            n_pool -= 1
            continue

        # 2. Force it in, ejecting the one or two easiest customers.
        hard[c] += 1.0
        least, b_r, b_pos, b_1, b_2, ties = INF, -1, -1, -1, -1, 0
        for r in range(n_r):
            mr = length[r]
            for x in range(mr):
                for y in range(x, mr):  # y == x: eject one only
                    u, v = routes[r, x], routes[r, y]
                    price = hard[u] + (hard[v] if y > x else 0.0)
                    out = p.demand[u] + (p.demand[v] if y > x else 0.0)
                    if price > least or (
                        load[r] - out + p.demand[c] > p.payload_max + 1e-9
                    ):
                        continue
                    for pos in range(mr + 1):
                        if pos == x + 1 or (y > x and pos == y + 1):
                            continue  # same sequence as pos == x (or y)
                        if price == least:
                            # Keep one of the equals, uniformly at random,
                            # before paying for its feasibility check.
                            ties += 1
                            if np.random.random() * ties >= 1.0:
                                continue
                        m = _with_insertion(routes[r], mr, pos, c, x, y, tmp)
                        bound, exact = _station_free(p, tmp, m)
                        if bound == INF:
                            continue
                        if exact == INF:
                            if evals >= max_evals:
                                continue
                            exact = _cost(p, w, key, val, tmp, m, INF)
                            evals += 1
                            if exact == INF:
                                continue
                        if price < least:
                            ties = 1
                        least, b_r, b_pos, b_1, b_2 = price, r, pos, x, y
        if b_r < 0:
            break
        u, v = routes[b_r, b_1], routes[b_r, b_2]
        m = _with_insertion(routes[b_r], length[b_r], b_pos, c, b_1, b_2, tmp)
        routes[b_r, :m] = tmp[:m]
        length[b_r] = m
        cost[b_r] = _cost(p, w, key, val, tmp, m, INF)
        load[b_r] += p.demand[c] - p.demand[u]
        pool[n_pool - 1] = u
        if b_2 != b_1:
            load[b_r] -= p.demand[v]
            pool[n_pool] = v
            n_pool += 1

        # 3. Shake, so that the same ejections do not simply repeat.
        for _ in range(SHAKE_MOVES):
            a, b = np.random.randint(n_r), np.random.randint(n_r)
            if a == b or length[a] < 2 or length[b] == 0:
                continue
            x = np.random.randint(length[a])
            c2 = routes[a, x]
            if load[b] + p.demand[c2] > p.payload_max + 1e-9:
                continue
            pos = np.random.randint(length[b] + 1)
            m = _with_insertion(routes[b], length[b], pos, c2, -1, -1, tmp)
            bound, exact = _station_free(p, tmp, m)
            if bound == INF:
                continue
            if exact == INF:
                exact = _cost(p, w, key, val, tmp, m, INF)
                evals += 1
                if exact == INF:
                    continue
            # Taking a customer out can still break a route: the stations it
            # was reached through may no longer line up.
            left = routes[a].copy()
            k = _with_insertion(left, length[a], -1, 0, x, x, routes[a])
            rest = _cost(p, w, key, val, routes[a], k, INF)
            if rest == INF:
                routes[a] = left
                continue
            routes[b, :m] = tmp[:m]
            length[a], length[b] = k, m
            cost[a], cost[b] = rest, exact
            load[a] -= p.demand[c2]
            load[b] += p.demand[c2]
    return n_pool


def absorb(
    seqs: list[list[int]],
    pool: list[int],
    space: SearchSpace,
    rng: np.random.Generator,
    max_evals: int,
) -> tuple[list[list[int]], list[int]]:
    """Fit `pool` into the customer sequences `seqs` without adding a route.
    Returns (sequences, customers left over)."""
    p = space.problem
    if not pool or not seqs:
        return seqs, pool
    routes, length = pack(seqs, spare=len(pool))
    cost = route_costs(
        p, space.work, space.memo_key, space.memo_cost, routes, length)
    if not np.isfinite(cost).all():
        return seqs, pool
    waiting = np.zeros(routes.shape[1], np.int64)
    waiting[: len(pool)] = rng.permutation(np.asarray(pool, np.int64))
    left = _absorb(
        p, space.work, space.memo_key, space.memo_cost, routes, length, cost,
        waiting, len(pool), max_evals, int(rng.integers(2**31)),
    )
    return (
        [routes[r, : length[r]].tolist() for r in range(len(seqs)) if length[r]],
        waiting[:left].tolist(),
    )


def min_fleet(space: SearchSpace) -> int:
    """No plan can use fewer routes than the total load needs."""
    p = space.problem
    return max(1, int(np.ceil(p.demand[1:].sum() / p.payload_max - 1e-9)))


def reduce_fleet(
    seqs: list[list[int]],
    space: SearchSpace,
    rng: np.random.Generator,
    max_evals: int,
) -> list[list[int]] | None:
    """One attempt at serving everyone with one route fewer, or None."""
    if len(seqs) <= min_fleet(space):
        return None
    # Short routes are easier to dissolve, but the shortest is not always it.
    weight = np.array([1.0 / len(s) for s in seqs])
    drop = int(rng.choice(len(seqs), p=weight / weight.sum()))
    rest = [s for r, s in enumerate(seqs) if r != drop]
    out, left = absorb(rest, seqs[drop], space, rng, max_evals)
    return None if left else out


def ruin_recreate(
    seqs: list[list[int]],
    space: SearchSpace,
    rng: np.random.Generator,
    max_removed: int,
    max_evals: int,
) -> list[list[int]] | None:
    """Take out a random customer with some of its nearest neighbours and fit
    them back in, in random order. None if they no longer all fit."""
    customers = [c for s in seqs for c in s]
    centre = customers[int(rng.integers(len(customers)))]
    near = [int(c) for c in space.neighbours[centre] if c > 0]
    size = int(rng.integers(2, max(3, max_removed + 1)))
    out = {centre, *near[: size - 1]} & set(customers)
    rest = [[c for c in s if c not in out] for s in seqs]
    fixed, left = absorb(
        [s for s in rest if s], sorted(out), space, rng, max_evals)
    return None if left else fixed


__all__ = ["absorb", "min_fleet", "reduce_fleet", "ruin_recreate"]
