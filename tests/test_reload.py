"""A van may unload at the depot and go out again: planned, driven and known in
hindsight the same way."""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from evrp.dynamic.engine import run_dynamic
from evrp.dynamic.events import Event, EventType
from evrp.dynamic.hindsight import known_day, solve_hindsight
from evrp.dynamic.joint import Plan, _lateness, improve_plan, plan_rank
from evrp.dynamic.kpi import executed_cost
from evrp.optimise.evaluator import evaluate_route
from evrp.optimise.kernel import routes_for
from evrp.rng import make_rng
from tests.test_disruptions import _Run, _world
from tests.test_joint import GA, _planner, _random_world


def _splits(planner, vid, seq):
    """seq with the depot put in at any set of places that `best_tail` tells
    apart (it drops stops the load does not ask for)."""
    seen = set()
    for cuts in itertools.product((False, True), repeat=len(seq)):
        out = []
        for c, cut in zip(seq, cuts, strict=True):
            out += [0, c] if cut else [c]
        seen.add(tuple(planner.stops(vid, out)))
    return seen


def _best_by_enumeration(planner, vids, customers):
    cheapest = {}
    for vid in vids:
        for k in range(len(customers) + 1):
            for group in itertools.combinations(customers, k):
                cheapest[vid, group] = min(
                    planner.rank(vid, planner.best_tail(vid, list(s)))
                    for p in itertools.permutations(group)
                    for s in _splits(planner, vid, p))
    return min(
        tuple(map(sum, zip(*(
            cheapest[v, tuple(c for c, o in zip(customers, owner, strict=True)
                              if o == v)] for v in vids), strict=True)))
        for owner in itertools.product(vids, repeat=len(customers)))


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("clock", [0.0, 9.0])
def test_joint_search_with_too_little_room(seed, clock):
    """Two vans for two orders each and five to be collected."""
    inst, model = _random_world(40 + seed, 5, payload=2.0)
    run = _Run(inst, model, [[0, 1, 2, 0], [0, 3, 4, 0]])
    if clock:
        run.advance(clock)
    planner = _planner(run)
    tails = {v: planner.start(v).tail for v in (0, 1)}
    left = sorted(c for t in tails.values() for c in planner.customers(t))
    found, _ = improve_plan(
        planner, Plan(tails, (5,)), {}, 60.0, make_rng(seed, "t"),
        max_iterations=3000)
    assert found.left_out == ()
    served = [c for t in found.tails.values() for c in planner.customers(t)]
    assert sorted(served) == [*left, 5]
    assert plan_rank(planner, found, {}) == pytest.approx(
        _best_by_enumeration(planner, [0, 1], [*left, 5]))


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("clock", [0.0, 9.0])
def test_kernel_routes_with_depot_stops_are_drivable(seed, clock):
    """What the compiled planner calls punctual and drivable is so when driven,
    and where nothing has to be charged both agree on what is possible."""
    inst, model = _random_world(
        60 + seed, 5, payload=2.0, capacity_kwh=45.0,
        station_at=((3.0, 3.0), (-3.0, -3.0), (3.0, -3.0)))
    run = _Run(inst, model, [[0, 1, 2, 0]])
    if clock:
        run.advance(clock)
    planner = _planner(run)
    s = planner.start(0)
    gone = set(run.state.vehicles[0].executed) | {s.anchor}
    todo = [c for c in range(1, 6) if c not in gone]
    problem = planner.anchored_problem(0, late_allowed=False)
    n_found = 0
    for perm in itertools.permutations(todo, 3):
        for seq in ([*perm[:1], 0, *perm[1:]], [*perm[:2], 0, *perm[2:]]):
            route = routes_for(problem, planner._work, [seq])[0]
            plain = evaluate_route(
                [s.anchor, *seq, 0], inst, model, planner.vehicle, planner.stations,
                start_time_s=s.depart_s, start_soc_kwh=s.soc_kwh,
                start_payload_kg=s.payload_kg)
            if route is None:
                assert not plain.feasible
                continue
            n_found += 1
            tail = route[1:]
            assert [n for n in tail if n <= 5] == [*seq, 0]
            res = planner.evaluate(0, tail)
            assert res.feasible, (tail, res.violations)
    if not clock:
        assert n_found


def test_charge_before_the_depot_covers_the_second_trip():
    """Nothing is charged at the depot, so a stop has to look past it."""
    inst, model = _world(
        [(0, 0), (10, 0), (0, 10)], station_at=((5.0, 0.0),), capacity_kwh=26.0)
    res = evaluate_route(
        [0, 1, 3, 0, 2, 0], inst, model, inst.vehicles[0],
        {s.id: s for s in inst.stations})
    assert res.feasible
    assert res.charge_kwh[2] == pytest.approx(25.0 - 11.0)
    assert res.soc_arrival[-1] == pytest.approx(0.0)


def test_the_start_of_a_van_has_every_property_the_kernel_looks_up():
    """Regression: a van short of the next charger by a rounding error was
    charged for it at a price read from beyond the end of the array."""
    inst, model = _world(
        [(0, 0), (10, 0), (20, 0)], station_at=((13.0, 0.0),), capacity_kwh=40.0)
    run = _Run(inst, model, [[0, 1, 2, 0]])
    run.advance(10.5)
    run.state.vehicles[0].soc_kwh = 13.0 - 4e-15
    planner = _planner(run)
    p = planner.anchored_problem(0, late_allowed=False)
    assert p.origin == len(p.dist) - 1
    assert len(p.price_per_kwh) == len(p.time_per_kwh) == p.origin + 1
    assert p.price_per_kwh[p.origin] == 0.0


def test_an_order_too_much_for_the_load_goes_on_a_second_trip():
    """Three orders of one unit for a van that holds two."""
    inst, model = _world([(0, 0), (10, 0), (12, 0), (0, 5)], payload=2.0)
    run = _Run(inst, model, [[0, 1, 2, 0]])
    run.state.pending_requests = [3]
    outcome = run.fire(EventType.NEW_REQUEST, 5.0, customer_id=3)
    assert outcome.rejected == ()
    assert run.state.vehicles[0].planned.count(0) == 2
    run.advance(1000.0)
    assert run.state.vehicles[0].executed[-1] == 0
    assert 3 in run.state.vehicles[0].executed


def test_depot_stops_go_when_the_load_no_longer_asks_for_them():
    inst, model = _world([(0, 0), (10, 0), (12, 0), (0, 5)], payload=2.0)
    run = _Run(inst, model, [[0, 1, 2, 0, 3, 0]])
    planner = _planner(run)
    assert planner.stops(0, [1, 2, 0, 3, 0]) == [1, 2, 0, 3]
    assert planner.stops(0, [1, 0, 3, 0]) == [1, 3]
    run.fire(EventType.CUSTOMER_CANCEL, 0.0, customer_id=2)
    planned = run.plan(0)  # 1 is already under way
    assert planned.count(0) == 1 and sorted(planned) == [0, 1, 3]


@pytest.mark.parametrize("policy", ["P0", "P4"])
def test_hindsight_is_no_dearer_when_vans_go_out_twice(policy):
    """Regression: hindsight planned one trip per van and turned orders down
    that the policies served on a second one."""
    rng = np.random.default_rng(5)
    coords = [(0.0, 0.0), *map(tuple, rng.uniform(-10, 10, (7, 2)))]
    inst, model = _world(coords, payload=2.0)
    vehicle = inst.vehicles[0]
    ga = GA.model_copy(update=dict(unserved_penalty=500.0))
    run = _Run(inst, model, [[0, 1, 2, 0], [0, 3, 4, 0]])
    dyn = run.dynamic.model_copy(update=dict(
        replan_solver="joint",
        policy_budget_s={**run.dynamic.policy_budget_s, "P4": 0.2}))
    held = [5, 6, 7]
    events = [Event(EventType.NEW_REQUEST, 4.0 + 3 * k, {"customer_id": c})
              for k, c in enumerate(held)]
    routes, cost, _g, _e, diag = run_dynamic(
        inst, vehicle, model, {}, ga, seed=1, policy_name=policy,
        plan=([[0, 1, 2, 0], [0, 3, 4, 0]], held, (0, 0, {})), dynamic=dyn,
        events=events)
    assert diag["rejected_customer_ids"] == []
    day = known_day(inst, events, held, dyn)
    state = solve_hindsight(
        day, [[[0, 1, 2, 0], [0, 3, 4, 0]], routes], vehicle, model, ga, dyn, 2.0,
        make_rng(1, "h"))
    assert state.rejected == []
    assert executed_cost(state, inst, ga, dyn)[0].total <= cost + 1e-6


@pytest.mark.parametrize("seed", range(3))
def test_the_price_of_a_van_decides_how_many_go_out(seed):
    """Two trips of one van against one trip each of two."""
    inst, model = _random_world(80 + seed, 5, payload=3.0)
    start = [[0, 1, 2, 3, 0], [0, 4, 5, 0]]
    used = {}
    for price in (0.0, 30.0, 1000.0):
        run = _Run(inst, model, start)
        planner = _planner(run)
        planner.config = GA.model_copy(update=dict(c_vehicle=price))
        plan = Plan({v: planner.start(v).tail for v in (0, 1)}, ())
        found, _ = improve_plan(
            planner, plan, {}, 60.0, make_rng(seed, "t"), max_iterations=3000)
        assert plan_rank(planner, found, {}) == pytest.approx(
            _best_by_enumeration(planner, [0, 1], [1, 2, 3, 4, 5]))
        used[price] = sum(bool(planner.customers(t)) for t in found.tails.values())
    assert used[1000.0] <= used[30.0] <= used[0.0]


@pytest.mark.parametrize("seed", range(4))
def test_lateness_behind_a_charging_stop_is_priced_in_the_search(seed):
    """The compiled lateness of a route is the one it has when driven."""
    inst, model = _random_world(
        90 + seed, 5, payload=3.0, capacity_kwh=30.0,
        station_at=((3.0, 3.0), (-3.0, -3.0), (3.0, -3.0)))
    run = _Run(inst, model, [[0, 1, 2, 0]])
    planner = _planner(run)
    late, strict = (planner.anchored_problem(0, x) for x in (True, False))
    n_late = 0
    for perm in itertools.permutations(range(1, 6), 4):
        seq = [*perm[:2], 0, *perm[2:]]
        route = routes_for(late, planner._work, [seq])[0]
        if route is None:
            continue
        s = planner.start(0)
        driven = evaluate_route(
            [s.anchor, *route[1:]], inst, model, planner.vehicle, planner.stations,
            charge_policy="greedy")
        found = _lateness(late, strict.tw_end, np.array(route), len(route))
        assert found == pytest.approx(driven.cost.penalty_tw, abs=1e-6)
        n_late += found > 0
    assert n_late


def test_driver_time_runs_to_the_last_stop_of_a_route_that_ends_away():
    """Regression: a van that broke down on its way was charged for its time
    up to its last visit to the depot only, so hindsight gave it too much."""
    inst, model = _world([(0, 0), (10, 0), (0, 10)])
    args = inst, model, inst.vehicles[0], {}
    assert evaluate_route([0, 1], *args).cost.time == pytest.approx(11.0)
    assert evaluate_route([0, 1, 0, 2], *args).cost.time == pytest.approx(32.0)
    assert evaluate_route([0, 1, 0, 2, 0], *args).cost.time == pytest.approx(42.0)
