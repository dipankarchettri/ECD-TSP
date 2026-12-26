"""Local search: every accepted move must be feasible and really cheaper."""

from __future__ import annotations

import numpy as np
import pytest

from evrp.config import ObjectiveWeights
from evrp.data.benchmark import parse_schneider
from evrp.ga.local_search import (
    SearchSpace,
    _build_move,
    _distance,
    _distance_change,
    _station_free,
    local_search,
    neighbour_array,
)
from evrp.ga.neighbourhood import build_nn_lists
from evrp.model.energy import (
    AbstractUnitRateModel,
    ConstantRateModel,
    PhysicsModel,
)
from evrp.optimise.evaluator import compute_routes_cost, evaluate_route
from evrp.optimise.kernel import (
    build_problem,
    make_work,
    route_for,
    sequence_cost,
)
from evrp.optimise.split import prins_split
from evrp.paths import project_root
from tests.test_kernel import _hilly_city

DISTANCE_ONLY = ObjectiveWeights(energy=0.0, time=0.0, battery=0.0)


def _setup(name, objective=None, c_vehicle=1000.0):
    inst = parse_schneider(
        project_root() / f"data/instances/benchmark/schneider/{name}.txt")
    model = AbstractUnitRateModel(rate=inst.metadata["energy_rate"])
    n = len(inst.customers)
    problem = build_problem(inst, inst.vehicles[0], model, c_vehicle, objective)
    nn = build_nn_lists(inst.distance_m, list(range(1, n + 1)), gamma=20)
    return inst, model, SearchSpace(problem, neighbour_array(nn, n))


@pytest.mark.parametrize("name", ["c103_21", "r105_21", "rc106_21", "r208_21"])
@pytest.mark.parametrize("objective", [None, DISTANCE_ONLY])
def test_result_is_feasible_complete_cheaper_and_honestly_costed(name, objective):
    inst, model, space = _setup(name, objective)
    vehicle = inst.vehicles[0]
    stations = {s.id: s for s in inst.stations}
    rng = np.random.default_rng(0)
    for _ in range(3):
        tour = (rng.permutation(len(inst.customers)) + 1).tolist()
        start, start_cost = prins_split(
            tour, inst, model, vehicle, stations, problem=space.problem)
        seqs, cost = local_search(start, space, rng)
        assert sorted(c for s in seqs for c in s) == sorted(tour)
        routes = [route_for(space.problem, space.work, s) for s in seqs]
        for r in routes:
            res = evaluate_route(r, inst, model, vehicle, stations)
            assert res.feasible, (r, res.violations)
        assert cost == pytest.approx(compute_routes_cost(
            routes, inst, stations, model, vehicle, objective=objective))
        # From a random tour the improvement is large, not a few moves' worth.
        assert cost < 0.8 * start_cost


def test_it_can_empty_a_vehicle():
    inst, model, space = _setup("c101C5", DISTANCE_ONLY)
    singles = [[0, c, 0] for c in range(1, 6)]
    seqs, _ = local_search(singles, space, np.random.default_rng(0))
    assert len(seqs) < 5


def test_moves_keep_every_customer_exactly_once():
    rng = np.random.default_rng(1)
    for _ in range(4000):
        same = bool(rng.integers(2))
        mu, mv = rng.integers(1, 8, 2)
        ru = np.arange(1, mu + 1)
        rv = ru if same else np.arange(20, 20 + mv)
        mv = mu if same else mv
        i, j = int(rng.integers(mu)), int(rng.integers(mv))
        if same and i == j:
            continue
        kind, k1, k2 = (int(x) for x in (rng.integers(5), *rng.integers(1, 3, 2)))
        a, b = np.zeros(20, np.int64), np.zeros(20, np.int64)
        ma, mb = _build_move(kind, k1, k2, ru, mu, i, rv, mv, j, same, a, b)
        if ma < 0:
            continue
        before = sorted([*ru] if same else [*ru, *rv])
        assert sorted([*a[:ma], *b[:mb]]) == before, (kind, k1, k2, i, j, same)


def test_distance_change_matches_the_rebuilt_routes():
    """The plan's gate: the predicted change equals the true one, for every
    operator. (The formulas this replaced were wrong for relocate and 2-opt*.)"""
    _, _, space = _setup("r105_21")
    p = space.problem
    rng = np.random.default_rng(1)
    seen = {}
    for _ in range(20_000):
        same = bool(rng.integers(2))
        mu, mv = (int(x) for x in rng.integers(1, 9, 2))
        ids = rng.permutation(100) + 1
        ru = ids[:mu]
        rv, mv = (ru, mu) if same else (ids[20 : 20 + mv], mv)
        i, j = int(rng.integers(mu)), int(rng.integers(mv))
        if same and i == j:
            continue
        kind, k1, k2 = (int(x) for x in (rng.integers(5), *rng.integers(1, 3, 2)))
        a, b = np.zeros(20, np.int64), np.zeros(20, np.int64)
        ma, mb = _build_move(kind, k1, k2, ru, mu, i, rv, mv, j, same, a, b)
        got = _distance_change(p, kind, k1, k2, ru, mu, i, rv, mv, j, same)
        if ma < 0 or got == -np.inf:
            continue
        old = _distance(p, ru, mu) + (0.0 if same else _distance(p, rv, mv))
        new = _distance(p, a, ma) + (_distance(p, b, mb) if mb else 0.0)
        assert got == pytest.approx(new - old, abs=1e-9), (kind, k1, k2, i, j, same)
        seen[kind, same] = seen.get((kind, same), 0) + 1
    assert len(seen) == 10 and min(seen.values()) > 100


def _bound_cases():
    for objective in (None, DISTANCE_ONLY):
        inst, _, space = _setup("rc106_21", objective)
        yield inst, space.problem
    for model in (ConstantRateModel(0.2), PhysicsModel()):
        inst, vehicle = _hilly_city()
        yield inst, build_problem(inst, vehicle, model, 100.0)


def test_bounds_never_exceed_the_true_cost():
    """A bound above the real cost would silently hide improving moves. Both
    bounds are checked: the station-free one, and the cut-off inside the
    station search, which must still find a plan just under its limit."""
    for inst, p in _bound_cases():
        n = len(inst.customers)
        work = make_work(n)
        due = [c.tw_end for c in inst.customers]
        rng = np.random.default_rng(2)
        finite = charged = 0
        for _ in range(3000):
            seq = rng.choice(np.arange(1, n + 1), rng.integers(1, 7), replace=False)
            seq = np.array(sorted(seq, key=lambda c: due[c - 1]))
            m = len(seq)
            bound, exact = _station_free(p, seq, m)
            cost = sequence_cost(p, work, seq, m)
            if not np.isfinite(cost):
                continue
            finite += 1
            charged += np.isinf(exact)
            assert bound <= cost * (1 + 1e-9)
            assert exact == pytest.approx(cost) or np.isinf(exact)
            assert p.c_vehicle + p.per_distance * _distance(p, seq, m) <= (
                cost * (1 + 1e-9))
            limited = sequence_cost(p, work, seq, m, False, 0.0, cost * (1 + 1e-6))
            # Cheaper is possible: pruning frees places in the beam.
            assert limited <= cost * (1 + 1e-6)
        assert finite > 200 and charged > 20


def test_local_optimum_is_stable_and_seeded():
    inst, model, space = _setup("r105_21", DISTANCE_ONLY)
    start, _ = prins_split(
        list(range(1, 101)), inst, model, inst.vehicles[0],
        {s.id: s for s in inst.stations}, problem=space.problem)
    once = local_search(start, space, np.random.default_rng(3))
    again = local_search(start, space, np.random.default_rng(3))
    assert once == again
    twice = local_search(once[0], space, np.random.default_rng(4))
    assert twice[1] == pytest.approx(once[1])
