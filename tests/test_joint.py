"""Joint re-planning across vans and the hindsight reference, checked against
enumeration on cases small enough for it."""

from __future__ import annotations

import dataclasses
import itertools

import numpy as np
import pytest

from evrp.config import load_dynamic_config
from evrp.costs import load_costs
from evrp.domain.state import VehicleStatus
from evrp.dynamic.engine import day_events, initial_plan, run_dynamic
from evrp.dynamic.events import DisruptionRates, Event, EventType
from evrp.dynamic.hindsight import known_day, solve_hindsight
from evrp.dynamic.joint import Plan, improve_plan, plan_rank
from evrp.dynamic.kpi import executed_cost, recovery_cost
from evrp.dynamic.planner import Planner
from evrp.dynamic.reoptimise import reoptimise
from evrp.ga.local_search import _station_free
from evrp.optimise.kernel import build_problem, make_work, sequence_cost
from evrp.rng import make_rng
from tests.test_disruptions import CFG, _Run, _world

GA = CFG.model_copy(update=dict(c_vehicle=0.0))


def _random_world(seed: int, n: int, **kw):
    rng = np.random.default_rng(seed)
    coords = [(0.0, 0.0), *map(tuple, rng.uniform(-10, 10, (n, 2)))]
    windows = {
        i: (s, s + 25.0) for i, s in enumerate(rng.uniform(0, 40, n), start=1)}
    return _world(coords, windows, **kw)


def _planner(run: _Run) -> Planner:
    return Planner(
        run.fleet, run.inst, run.inst.vehicles[0], run.model, GA, run.dynamic)


def _enumerate(planner: Planner, vids: list[int], customers: list[int]) -> float:
    """Cost of the best way to share out and order the customers."""
    cheapest: dict[tuple, float] = {}
    for vid in vids:
        for k in range(len(customers) + 1):
            for group in itertools.combinations(customers, k):
                cheapest[vid, group] = min(
                    planner.rank(vid, planner.best_tail(vid, list(p)))
                    for p in itertools.permutations(group))
    best = (np.inf, np.inf)
    for owner in itertools.product(vids, repeat=len(customers)):
        parts = [
            cheapest[v, tuple(c for c, o in zip(customers, owner) if o == v)]  # noqa: B905
            for v in vids]
        best = min(best, (sum(d for d, _ in parts), sum(c for _, c in parts)))
    return best[1]


@pytest.mark.parametrize("seed", range(4))
def test_joint_search_finds_the_best_plan_from_the_depot(seed):
    inst, model = _random_world(seed, 6)
    run = _Run(inst, model, [[0, 1, 2, 3, 0], [0, 4, 5, 6, 0]])
    planner = _planner(run)
    plan = Plan({v: planner.start(v).tail for v in (0, 1)}, ())
    found, _ = improve_plan(
        planner, plan, {}, 60.0, make_rng(seed, "t"), max_iterations=2000)
    served = planner.customers(found.tails[0] + found.tails[1])
    assert sorted(served) == [1, 2, 3, 4, 5, 6]
    assert plan_rank(planner, found, {})[1] == pytest.approx(
        _enumerate(planner, [0, 1], [1, 2, 3, 4, 5, 6]))


@pytest.mark.parametrize("seed", range(3))
def test_joint_search_from_the_middle_of_the_day(seed):
    """Every van has its own place, time and load by then."""
    inst, model = _random_world(10 + seed, 7, payload=5.0)
    run = _Run(inst, model, [[0, 1, 2, 3, 0], [0, 4, 5, 6, 7, 0]])
    run.advance(12.0)
    planner = _planner(run)
    tails = {v: planner.start(v).tail for v in (0, 1)}
    left = [c for t in tails.values() for c in planner.customers(t)]
    found, _ = improve_plan(
        planner, Plan(tails, ()), {}, 60.0, make_rng(seed, "t"), max_iterations=2000)
    assert plan_rank(planner, found, {})[1] == pytest.approx(
        _enumerate(planner, [0, 1], sorted(left)))


@pytest.mark.parametrize("seed", range(3))
def test_joint_search_with_charging(seed):
    inst, model = _random_world(
        20 + seed, 5, station_at=((3.0, 3.0), (-3.0, -3.0)), capacity_kwh=30.0)
    run = _Run(inst, model, [[0, 1, 2, 3, 0], [0, 4, 5, 0]])
    planner = _planner(run)
    plan = Plan({v: planner.best_tail(v, planner.customers(planner.start(v).tail))
                 for v in (0, 1)}, ())
    found, _ = improve_plan(
        planner, plan, {}, 60.0, make_rng(seed, "t"), max_iterations=2000)
    best = _enumerate(planner, [0, 1], [1, 2, 3, 4, 5])
    failures, cost = plan_rank(planner, found, {})
    assert failures == 0
    # Lateness behind a charging stop is only seen when the plan is costed.
    assert best - 1e-6 <= cost <= best * 1.05


def test_a_customer_is_left_out_only_at_a_price():
    inst, model = _world([(0, 0), (10, 0), (0, 10)])
    run = _Run(inst, model, [[0, 1, 0]])
    planner = _planner(run)
    start = Plan({0: [1, 0]}, (2,))

    def left_out(price):
        found, _ = improve_plan(
            planner, start, {2: price}, 60.0, make_rng(1, "t"), max_iterations=300)
        return found.left_out

    assert left_out(5.0) == (2,)
    assert left_out(500.0) == ()


def test_quick_check_of_local_search_keeps_the_end_reserve():
    """A route that comes home below the reserve is not free of charging."""
    inst, model = _world([(0, 0), (8, 0)], station_at=((4.0, 1.0),), capacity_kwh=20.0)
    vehicle = dataclasses.replace(inst.vehicles[0], soc_end_frac=0.25)
    p = build_problem(inst, vehicle, model, 0.0)
    seq = np.array([1])  # 16 kWh there and back, 4 left, 5 to be kept
    _bound, exact = _station_free(p, seq, 1)
    assert exact == np.inf
    assert sequence_cost(p, make_work(1), seq, 1) > 32.0


def test_a_station_exactly_within_reach_can_be_planned():
    """Vans charge what they need for the next station, so sitting exactly at
    the edge is the rule, and rounding must not put the station out of reach."""
    inst, model = _world(
        [(0, 0), (10, 0), (20, 0)], station_at=((13.0, 1.7),), capacity_kwh=40.0)
    run = _Run(inst, model, [[0, 1, 2, 0]])
    run.advance(10.5)
    vs = run.state.vehicles[0]
    vs.executed, vs.committed, vs.planned = [0, 1], [], [3, 2, 0]
    vs.soc_kwh = float(np.nextafter(inst.distance_m[1, 3], 0.0))
    assert _planner(run).tails(0, [[2]])[0] == [3, 2, 0]


def test_joint_replan_serves_an_order_the_direct_response_turns_down():
    """Van 0 is full and van 1 is due elsewhere first, so the order fits only
    if van 1 takes over one of van 0's customers. Unloading in between would
    make van 0 late."""
    inst, model = _world(
        [(0, 0), (10, 0), (10, 1), (10, 2), (-10, 0)],
        {1: (0.0, 32.5), 2: (0.0, 32.5), 3: (0.0, 14.0), 4: (0.0, 11.0)}, payload=2.0)
    rejected = {}
    for solver in ("decomposed", "joint"):
        run = _Run(inst, model, [[0, 1, 2, 0], [0, 4, 0]], policy="P4",
                   replan_solver=solver, policy_budget_s=dict(P4=0.5))
        run.state.pending_requests.append(3)
        out = reoptimise(
            Event(EventType.NEW_REQUEST, 0.0, {"customer_id": 3}), run.fleet,
            run.policy, inst, inst.vehicles[0], model, run.stations,
            GA.model_copy(update=dict(unserved_penalty=1000.0)), 1, run.dynamic)
        run.fleet.assert_invariants({1, 2, 3, 4})
        rejected[solver] = list(run.state.rejected), out.rejected
    assert rejected["decomposed"] == ([3], (3,))
    assert rejected["joint"] == ([], ())


def test_nothing_happened_changes_nothing_without_replanning():
    inst, model = _random_world(3, 6)
    run = _Run(inst, model, [[0, 1, 2, 3, 0], [0, 4, 5, 6, 0]])
    before = {v: run.plan(v) for v in (0, 1)}
    run.advance(0.0)
    out = run.fire(EventType.REVIEW, 0.0, vehicle_id=0)
    assert out.reason == "p0_direct"
    assert [run.state.vehicles[v].executed + run.plan(v) for v in (0, 1)] == [
        before[0], before[1]]


# --------------------------------------------------------------------- #
# Hindsight
# --------------------------------------------------------------------- #

DYN = load_dynamic_config(
    commit_horizon_s=0.0, kappa_churn=0.0, replan_solver="joint",
    policy_budget_s=dict(P0=0.0, P1=0.1, P2=0.1, P3=0.1, P4=0.1))


def _hindsight(inst, model, events, held_out, starts, budget=0.6):
    day = known_day(inst, events, held_out, DYN)
    state = solve_hindsight(
        day, starts, inst.vehicles[0], model, GA, DYN, budget, make_rng(1, "h"))
    return state, day


def test_hindsight_waits_for_orders_but_knows_them():
    inst, model = _world([(0, 0), (10, 0), (11, 0)])
    events = [Event(EventType.NEW_REQUEST, 30.0, {"customer_id": 2})]
    state, day = _hindsight(inst, model, events, [2], [[[0, 1, 0]]])
    log = state.vehicles[0].log
    assert day.promised == {1} and day.released == {2}
    assert sorted(s.node for s in log if s.node) == [1, 2]
    assert next(s.start_s for s in log if s.node == 2) >= 30.0


def test_hindsight_never_drives_to_cancelled_orders():
    inst, model = _world([(0, 0), (10, 0), (-10, 0)])
    events = [Event(EventType.CUSTOMER_CANCEL, 5.0, {"customer_id": 2})]
    state, _ = _hindsight(inst, model, events, [], [[[0, 1, 2, 0]]])
    assert [s.node for s in state.vehicles[0].log] == [0, 1, 0]
    assert state.cancelled == [2]


def test_a_doomed_van_does_no_more_than_it_can():
    inst, model = _world([(0, 0), (10, 0), (0, 10), (-10, 0)])
    events = [Event(EventType.VEHICLE_BREAKDOWN, 25.0,
                    {"vehicle_id": 0, "severity": "total"})]
    state, _ = _hindsight(
        inst, model, events, [], [[[0, 1, 2, 3, 0], [0, 0]]])
    assert state.vehicles[0].log[-1].arrival_s <= 25.0
    assert not state.unserved


def test_hindsight_may_do_what_a_policy_did_with_a_doomed_van():
    """Regression: it had to have the van home by the breakdown, while a policy
    keeps the orders collected until then and pays for the way home."""
    # The windows ask for both vans.
    inst, model = _world(
        [(0, 0), (10, 0), (20, 0), (0, 10)],
        {1: (0.0, 25.0), 2: (0.0, 25.0), 3: (0.0, 12.0)})
    plan = [[0, 1, 2, 0], [0, 3, 0]]
    events = [Event(EventType.VEHICLE_BREAKDOWN, 25.0,
                    {"vehicle_id": 0, "severity": "total"})]
    ran = _Run(inst, model, plan)
    ran.fire(EventType.VEHICLE_BREAKDOWN, 25.0, vehicle_id=0, severity="total")
    assert ran.state.vehicles[0].executed == [0, 1, 2]
    day = known_day(inst, events, [], DYN)
    state = solve_hindsight(
        day, [[[0, 1, 2], [0, 3, 0]]], inst.vehicles[0], model, GA, DYN, 0.2,
        make_rng(1, "h"))
    assert state.vehicles[0].executed == [0, 1, 2]
    assert state.vehicles[0].status == VehicleStatus.BROKEN
    assert recovery_cost(state, inst, GA) == pytest.approx(
        recovery_cost(ran.state, inst, GA))


def test_two_closures_of_one_station_are_both_known():
    inst, model = _world([(0, 0), (10, 0)], station_at=((5.0, 0.0),))
    events = [Event(EventType.STATION_OUTAGE, t, {"station_idx": 0, "duration_s": 5.0})
              for t in (10.0, 50.0)]
    cond = known_day(inst, events, [], DYN).conditions
    assert cond.usable_from(2, 12.0) > 12.0 and cond.usable_from(2, 52.0) == 55.0


def test_towing_is_paid_for():
    inst, model = _world([(0, 0), (10, 0)])
    run = _Run(inst, model, [[0, 1, 0]])
    run.fire(EventType.VEHICLE_BREAKDOWN, 12.0, vehicle_id=0, severity="total")
    assert run.state.vehicles[0].status == VehicleStatus.BROKEN
    assert recovery_cost(run.state, inst, GA) == pytest.approx(20.0)


@pytest.mark.parametrize("seed", range(3))
def test_hindsight_beats_what_the_policies_did(seed):
    """And what was driven, driven again knowing the day, costs no more."""
    costs = load_costs(lateness_per_hour=3600.0, maintenance_per_km=1000.0)
    inst, model = _random_world(30 + seed, 10)
    dyn = costs.dynamic_config(DYN)
    ga = costs.ga_config(CFG, vans_booked=True)
    plan = initial_plan(
        inst, inst.vehicles[0], model, costs.ga_config(CFG, False), seed, 0.3)
    rates = DisruptionRates(
        new_request=400.0, traffic_surge=150.0, customer_cancel=100.0,
        breakdown=150.0)
    events = day_events(rates, inst, plan[1], len(plan[0]), 0.3, seed)
    assert events
    policy = {}
    for name in ("P0", "P4"):
        routes, cost, *_ , diag = run_dynamic(
            inst, inst.vehicles[0], model, {}, ga, seed=seed, policy_name=name,
            dynamic=dyn, plan=plan, events=events)
        policy[name] = cost + diag["recovery_cost"], routes
    day = known_day(inst, events, plan[1], dyn)
    state = solve_hindsight(
        day, [plan[0], policy["P0"][1], policy["P4"][1]], inst.vehicles[0], model, ga,
        dyn, 1.5, make_rng(seed, "h"))
    cost, kpi = executed_cost(state, day.instance, ga, dyn)
    assert kpi["n_cancelled"] == len(day.cancelled)
    towing = recovery_cost(state, day.instance, ga)
    assert cost.total + towing <= min(c for c, _ in policy.values()) + 1e-6


def test_same_seed_same_plan():
    inst, model = _random_world(5, 8)
    found = []
    for _ in range(2):
        run = _Run(inst, model, [[0, 1, 2, 3, 4, 0], [0, 5, 6, 7, 8, 0]])
        planner = _planner(run)
        plan = Plan({v: planner.start(v).tail for v in (0, 1)}, ())
        found.append(improve_plan(
            planner, plan, {}, 0.0, make_rng(3, "t"), max_iterations=100)[0])
    assert found[0] == found[1]




def test_the_last_trip_of_a_doomed_van_is_not_free():
    """Regression: hindsight priced the driver of a van that breaks down only
    up to its last visit to the depot, and piled orders on that trip."""
    inst, model = _world([(0, 0), (10, 0), (0, 10), (0, 11), (0, 12)])
    events = [Event(EventType.VEHICLE_BREAKDOWN, 45.0,
                    {"vehicle_id": 0, "severity": "total"})]
    day = known_day(inst, events, [], DYN)
    run = _Run(inst, model, [[0, 1, 0, 2, 3, 4, 0], [0, 0]])
    run.state.conditions = day.conditions
    planner = _planner(run)
    tail, dry, cost = planner.until_breakdown(0, [1, 0, 2, 3, 4, 0], 40.0)
    assert tail[-1] == 4 and not dry
    # As if it had driven home, but for the energy, which nobody pays for.
    home = planner.evaluate(0, [*tail, 0]).cost
    saved = home.energy - planner.evaluate(0, tail).cost.energy
    assert saved > 0
    assert cost == pytest.approx(
        GA.objective.apply(home) - GA.objective.energy * saved)
