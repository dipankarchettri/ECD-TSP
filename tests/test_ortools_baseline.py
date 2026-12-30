"""OR-Tools states the same problem: same optimum on small cases."""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from evrp.config import ObjectiveWeights
from evrp.optimise.baselines.ortools_baseline import solve_without_charging
from evrp.optimise.evaluator import evaluate_route
from tests.test_disruptions import _world

pytest.importorskip("ortools")


def _splits(order):
    for cuts in itertools.product((False, True), repeat=len(order) - 1):
        out = [0, order[0]]
        for c, cut in zip(order[1:], cuts, strict=True):
            out += [0, c] if cut else [c]
        yield [*out, 0]


@pytest.mark.parametrize("van_price", [0.0, 40.0])
@pytest.mark.parametrize("payload", [2.0, 3.0])
@pytest.mark.parametrize("seed", range(3))
def test_matches_enumeration(seed, payload, van_price):
    rng = np.random.default_rng(seed)
    coords = [(0.0, 0.0), *map(tuple, rng.uniform(-50, 50, (5, 2)))]
    windows = {i: (s, s + 300.0) for i, s in enumerate(rng.uniform(0, 100, 5), 1)}
    inst, model = _world(coords, windows, payload=payload)
    vehicle = inst.vehicles[0]
    w = ObjectiveWeights(distance=0.5, energy=0.0, time=0.2, battery=0.0)

    def price(route):
        r = evaluate_route(route, inst, model, vehicle, {})
        return w.apply(r.cost) + van_price if r.feasible else np.inf

    best = np.inf
    for order in itertools.permutations(range(1, 6)):
        for cut in range(6):
            parts = [p for p in (order[:cut], order[cut:]) if p]
            best = min(best, sum(min(map(price, _splits(p))) for p in parts))
    routes = solve_without_charging(
        inst, [1, 2, 3, 4, 5], vehicle, 2, w, 0.0, van_price, 3, 1.0)
    if routes is None:
        assert best == np.inf
    else:
        assert sum(map(price, routes)) == pytest.approx(best, abs=0.2)
