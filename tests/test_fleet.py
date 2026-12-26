"""Route elimination, the fleet cap, and repair in relaxed mode."""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from evrp.analysis.verify import verify
from evrp.config import GAConfig
from evrp.ga.engine import run_ga
from evrp.ga.fleet import (
    _with_insertion,
    absorb,
    min_fleet,
    reduce_fleet,
    ruin_recreate,
)
from evrp.optimise.evaluator import evaluate_route
from evrp.optimise.kernel import make_work, route_for, sequence_cost
from evrp.optimise.split import prins_split
from evrp.paths import project_root
from tests.test_local_search import DISTANCE_ONLY, _setup

DATA = project_root() / "data/instances/benchmark/schneider"


def _verified(name, inst, model, routes):
    stations = {s.id: s for s in inst.stations}
    charges = [
        evaluate_route(r, inst, model, inst.vehicles[0], stations).charge_kwh
        for r in routes
    ]
    return verify(DATA / f"{name}.txt", routes, charges)[0]


def test_with_insertion_covers_every_position():
    src, out = np.array([1, 2, 3, 0]), np.zeros(6, np.int64)
    wanted = [[9, 1, 2, 3], [1, 9, 2, 3], [1, 2, 9, 3], [1, 2, 3, 9]]
    for pos, want in enumerate(wanted):
        assert out[: _with_insertion(src, 3, pos, 9, -1, -1, out)].tolist() == want
    assert out[: _with_insertion(src, 3, 1, 9, 0, 2, out)].tolist() == [9, 2]
    assert out[: _with_insertion(src, 3, 3, 9, 2, 2, out)].tolist() == [1, 2, 9]


@pytest.mark.parametrize("name", ["r101_21", "rc102_21", "c101_21"])
def test_reduce_fleet_serves_everyone_feasibly_with_one_route_fewer(name):
    inst, model, space = _setup(name, DISTANCE_ONLY)
    rng = np.random.default_rng(0)
    stations = {s.id: s for s in inst.stations}
    tour = (rng.permutation(100) + 1).tolist()
    routes, _ = prins_split(
        tour, inst, model, inst.vehicles[0], stations, problem=space.problem)
    seqs = [[c for c in r if 0 < c <= 100] for r in routes]
    start = len(seqs)
    for _ in range(15):
        smaller = reduce_fleet(seqs, space, rng, 1000)
        if smaller is not None:
            assert len(smaller) < len(seqs)
            seqs = smaller
    assert len(seqs) <= start - 5
    assert len(seqs) >= min_fleet(space)
    # Judged by a checker that shares no code with the solver.
    assert _verified(name, inst, model, [
        route_for(space.problem, space.work, s) for s in seqs]) == []


def test_ruin_recreate_keeps_every_customer_and_never_adds_a_route():
    inst, _, space = _setup("rc101_21", DISTANCE_ONLY)
    rng = np.random.default_rng(1)
    routes, _ = prins_split(
        (rng.permutation(100) + 1).tolist(), inst, None, inst.vehicles[0], {},
        problem=space.problem)
    seqs = [[c for c in r if 0 < c <= 100] for r in routes]
    changed = 0
    for _ in range(30):
        new = ruin_recreate(seqs, space, rng, 15, 300)
        if new is None:
            continue
        assert sorted(c for s in new for c in s) == list(range(1, 101))
        assert len(new) <= len(seqs)
        changed += new != seqs
    assert changed > 5


def test_absorb_leaves_over_what_cannot_fit_and_keeps_routes_feasible():
    inst, model, space = _setup("r101_21", DISTANCE_ONLY)
    seqs, left = absorb(
        [[c] for c in (1, 2, 3)], list(range(4, 101)), space,
        np.random.default_rng(0), 500)
    assert left
    assert sorted([c for s in seqs for c in s] + left) == list(range(1, 101))
    stations = {s.id: s for s in inst.stations}
    for s in seqs:
        route = route_for(space.problem, space.work, s)
        assert evaluate_route(
            route, inst, model, inst.vehicles[0], stations).feasible


@pytest.mark.parametrize("cap", [1, 2, 3])
def test_capped_split_equals_brute_force(cap):
    """Every customer is either in one of at most `cap` consecutive segments
    of what remains contiguous in the tour, or left out at the penalty."""
    inst, model, space = _setup("r104C5", None, c_vehicle=50.0)
    p, w, penalty = space.problem, make_work(5), 70.0
    price = {}
    for tour in itertools.islice(itertools.permutations(range(1, 6)), 0, 120, 7):
        best = np.inf
        # Label each tour position: 0 = out, else belongs to segment k.
        for labels in itertools.product(range(cap + 1), repeat=5):
            segments = {}
            for t, k in enumerate(labels):
                if k:
                    segments.setdefault(k, []).append(t)
            if any(ts[-1] - ts[0] + 1 != len(ts) for ts in segments.values()):
                continue
            total = penalty * labels.count(0)
            for ts in segments.values():
                key = tuple(tour[t] for t in ts)
                if key not in price:
                    price[key] = sequence_cost(p, w, np.array(key), len(key))
                total += price[key]
            best = min(best, total)
        routes, total = prins_split(
            list(tour), inst, model, inst.vehicles[0], {}, problem=p, work=w,
            max_vehicles=cap, unserved_penalty=penalty)
        assert total == pytest.approx(best)
        assert len(routes) <= cap


def _config(**kw):
    base = dict(
        population_size=8, offspring_per_generation=8, use_local_search=True,
        p_ls=1.0, budget_seconds=600.0, max_generations=3, objective=DISTANCE_ONLY,
        fleet_reduction_evals=1000, p_ruin=0.5,
    )
    return GAConfig(**{**base, **kw})


def test_ga_respects_a_cap_below_the_unconstrained_optimum():
    inst, model, _ = _setup("r104C5", DISTANCE_ONLY)
    stations = {s.id: s for s in inst.stations}
    vehicle = inst.vehicles[0]
    free, _, _, _, d = run_ga(inst, vehicle, model, stations, _config())
    assert len(free) == 2 and d["unserved"] == []
    capped, cost, _, _, d = run_ga(
        inst, vehicle, model, stations, _config(max_vehicles=1))
    assert len(capped) == 1
    assert d["unserved"] and d["feasible"]
    assert d["cost_breakdown"].penalty_unserved == 10_000.0 * len(d["unserved"])
    assert cost > d["cost_breakdown"].penalty_unserved
    served = {n for r in capped for n in r if 0 < n <= 5}
    assert served | set(d["unserved"]) == {1, 2, 3, 4, 5}


def test_a_generous_cap_changes_nothing_about_service():
    inst, model, _ = _setup("r101_21", DISTANCE_ONLY)
    routes, _, _, _, d = run_ga(
        inst, inst.vehicles[0], model, {s.id: s for s in inst.stations},
        _config(max_vehicles=25))
    assert d["unserved"] == [] and len(routes) <= 25
    assert _verified("r101_21", inst, model, routes) == []


@pytest.mark.parametrize("use_local_search", [True, False])
def test_relaxed_mode_still_returns_a_punctual_plan(use_local_search):
    """Low lateness penalties make every relaxed decode late; the run used to
    return such a plan although punctual ones are easy to find."""
    inst, model, _ = _setup("rc101_21", DISTANCE_ONLY)
    routes, _, _, _, d = run_ga(
        inst, inst.vehicles[0], model, {s.id: s for s in inst.stations},
        _config(use_subpops_and_adaptive=True, use_biased_fitness=True,
                use_local_search=use_local_search))
    assert d["feasible"]
    assert _verified("rc101_21", inst, model, routes) == []
