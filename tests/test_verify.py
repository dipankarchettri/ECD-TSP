"""The independent checker is only worth something if it rejects bad plans."""

from __future__ import annotations

import copy

import pytest

from evrp.analysis.verify import verify
from evrp.data.benchmark import parse_schneider
from evrp.model.energy import AbstractUnitRateModel
from evrp.optimise.evaluator import evaluate_route
from evrp.optimise.split import prins_split
from evrp.paths import project_root

PATH = project_root() / "data/instances/benchmark/schneider/rc101_21.txt"


@pytest.fixture(scope="module")
def plan():
    inst = parse_schneider(PATH)
    model = AbstractUnitRateModel(rate=inst.metadata["energy_rate"])
    stations = {s.id: s for s in inst.stations}
    due = sorted(range(1, 101), key=lambda c: inst.customers_by_id(c).tw_end)
    routes, _ = prins_split(due, inst, model, inst.vehicles[0], stations)
    results = [
        evaluate_route(r, inst, model, inst.vehicles[0], stations) for r in routes]
    distance = sum(r.cost.distance for r in results)
    return routes, [dict(r.charge_kwh) for r in results], distance


def test_accepts_a_good_plan_and_measures_its_distance(plan):
    routes, charges, distance = plan
    problems, total = verify(PATH, routes, charges)
    assert problems == []
    assert total == pytest.approx(distance)


def test_rejects_every_kind_of_bad_plan(plan):
    routes, charges, _ = plan
    r = next(i for i, c in enumerate(charges) if any(v > 1 for v in c.values()))
    pos = max(charges[r], key=charges[r].get)

    def problems(edit):
        new_routes, new_charges = copy.deepcopy(routes), copy.deepcopy(charges)
        edit(new_routes, new_charges)
        return " | ".join(verify(PATH, new_routes, new_charges)[0])

    def less_charge(_, c):
        c[r][pos] *= 0.5

    def too_much_charge(_, c):
        c[r][pos] += 1000.0

    def drop_route(rs, c):
        rs.pop()
        c.pop()

    def one_big_route(rs, c):
        rs[:] = [[0, *[n for x in rs for n in x if 0 < n <= 100], 0]]
        c[:] = [{}]

    def no_return(rs, _):
        rs[0].pop()

    assert "battery -" in problems(less_charge)
    assert "overfilled" in problems(too_much_charge)
    assert "exactly once" in problems(drop_route)
    big = problems(one_big_route)
    assert "late" in big and "load" in big
    assert "depot" in problems(no_return)
