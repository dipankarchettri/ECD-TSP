"""How the fleet responds to each disruption, and that the figures of a run
come from what the vehicles really did (docs/05 sec 5.1-5.7)."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from evrp.config import GAConfig, load_dynamic_config
from evrp.data.benchmark import parse_schneider
from evrp.domain.conditions import Conditions, Slowdown
from evrp.domain.entities import Customer, Depot, Instance, LatLon, Station, Vehicle
from evrp.domain.state import VehicleStatus
from evrp.dynamic.engine import initial_plan, run_dynamic
from evrp.dynamic.events import Event, EventType
from evrp.dynamic.fleet_manager import FleetManager
from evrp.dynamic.planner import Planner
from evrp.dynamic.policies import build_policy
from evrp.dynamic.reoptimise import reoptimise
from evrp.dynamic.rolling import advance_fleet
from evrp.dynamic.simulator import Simulator
from evrp.model.energy import AbstractUnitRateModel
from evrp.optimise.evaluator import evaluate_route
from evrp.optimise.kernel import build_problem, make_work, route_for

CFG = GAConfig(population_size=6, offspring_per_generation=8, budget_seconds=0.3)


# --------------------------------------------------------------------- #
# Conditions
# --------------------------------------------------------------------- #


def test_leg_is_slowed_only_while_the_slow_period_lasts():
    c = Conditions((Slowdown(10.0, 30.0, 2.0),))
    assert c.travel_time(0, 1, 0.0, 5.0) == 5.0  # over before it starts
    assert c.travel_time(0, 1, 12.0, 5.0) == 10.0  # entirely inside
    assert c.travel_time(0, 1, 5.0, 10.0) == 15.0  # 5 normal, 5 at half speed
    assert c.travel_time(0, 1, 20.0, 10.0) == 15.0  # 5 done by t=30, 5 after
    assert c.travel_time(0, 1, 30.0, 5.0) == 5.0
    arrive = [t + c.travel_time(0, 1, t, 8.0) for t in np.linspace(0, 40, 200)]
    assert np.all(np.diff(arrive) >= -1e-9)  # leaving later never arrives earlier


def test_slowdowns_apply_to_their_area_and_vehicle_and_multiply():
    c = Conditions((
        Slowdown(0.0, 100.0, 2.0, nodes=frozenset({1})),
        Slowdown(0.0, 100.0, 1.5, vehicle_id=7),
    ))
    assert c.for_vehicle(3).travel_time(0, 1, 0.0, 4.0) == 8.0
    assert c.for_vehicle(3).travel_time(0, 2, 0.0, 4.0) == 4.0
    assert c.for_vehicle(7).travel_time(1, 2, 0.0, 4.0) == pytest.approx(12.0)


def test_closure_extends_but_does_not_stop_a_running_charge():
    c = Conditions().close_station(9, 10.0, 20.0).close_station(9, 15.0, 40.0)
    assert c.usable_from(9, 5.0) == 5.0
    assert c.usable_from(9, 12.0) == 40.0
    assert c.usable_from(9, 41.0) == 41.0


# --------------------------------------------------------------------- #
# A small world where the right answer is obvious
# --------------------------------------------------------------------- #


def _world(coords, windows=None, station_at=(), capacity_kwh=1e6, payload=100.0):
    """Unit-speed plane; coords[0] is the depot. 1 kWh per distance unit."""
    pts = [*coords, *station_at]
    n_c = len(coords) - 1
    windows = windows or {}
    xy = np.array(pts, float)
    dist = np.hypot(*(xy[:, None] - xy[None, :]).transpose(2, 0, 1))

    def at(i):
        return LatLon(lat=pts[i][1], lon=pts[i][0])

    inst = Instance(
        metadata={"routing_provider": "euclidean", "horizon_s": 1000.0},
        depot=Depot(coords=at(0), tw_start_s=0.0, tw_end_s=10_000.0),
        customers=tuple(
            Customer(id=i, demand_kg=1.0, service_time_s=1.0, coords=at(i),
                     tw_start=windows.get(i, (0.0, 1e4))[0],
                     tw_end=windows.get(i, (0.0, 1e4))[1])
            for i in range(1, n_c + 1)),
        stations=tuple(
            Station(id=n_c + 1 + k, coords=at(n_c + 1 + k), power_kw=10.0,
                    tw_start_s=0.0, tw_end_s=1e9, price=1.0)
            for k in range(len(station_at))),
        vehicles=(Vehicle(
            id=0, capacity_kwh=capacity_kwh, payload_max_kg=payload, soc_min_frac=0.0,
            soc_max_frac=1.0, soc_init_frac=1.0, soc_end_frac=0.0),),
        distance_m=dist, duration_s=dist.copy(), elevation_m=np.zeros(len(pts)),
        elevation_delta_m=None, temperature_c=None,
    )
    return inst, AbstractUnitRateModel(rate=1.0)


class _Run:
    def __init__(self, inst, model, routes, policy="P0", **dynamic):
        self.inst, self.model = inst, model
        self.dynamic = load_dynamic_config(
            **{"commit_horizon_s": 0.0, "kappa_churn": 0.0, **dynamic})
        self.stations = {s.id: s for s in inst.stations}
        self.fleet = FleetManager()
        self.fleet.commit(routes)
        self.policy = build_policy(policy, inst, self.dynamic)

    @property
    def state(self):
        return self.fleet.state

    def advance(self, t):
        advance_fleet(
            self.fleet, t, self.inst, self.model, self.inst.vehicles[0],
            self.stations, self.dynamic.commit_horizon_s, self.dynamic.wait_first)

    def fire(self, kind, t, **payload):
        self.advance(t)
        return reoptimise(
            Event(kind, t, payload), self.fleet, self.policy, self.inst,
            self.inst.vehicles[0], self.model, self.stations, CFG, 1, self.dynamic)

    def plan(self, vid):
        vs = self.state.vehicles[vid]
        return vs.committed + vs.planned


def test_new_order_goes_where_it_costs_least_not_to_the_nearest_centre():
    # Vehicle 0 passes right by the new customer 4 on its way far out;
    # vehicle 1's centre is nearer to it, but in the other direction.
    inst, model = _world([(0, 0), (100, 0), (-8, 0), (-9, 0), (10, 0)])
    run = _Run(inst, model, [[0, 1, 0], [0, 2, 3, 0]])
    out = run.fire(EventType.NEW_REQUEST, 0.0, customer_id=4)
    assert out.reason == "p0_direct" and out.changed == (0,)
    assert run.plan(1) == [2, 3, 0]
    assert sorted(run.plan(0)) == [0, 1, 4]


def test_new_order_nobody_can_serve_in_time_is_rejected_and_counted():
    inst, model = _world([(0, 0), (10, 0), (100, 0)], windows={2: (0.0, 50.0)})
    run = _Run(inst, model, [[0, 1, 0]])
    out = run.fire(EventType.NEW_REQUEST, 1.0, customer_id=2)
    assert out.rejected == (2,) and run.state.rejected == [2]
    run.fleet.assert_invariants({1, 2})


def test_new_order_respects_the_load_already_on_board():
    # Whatever goes on a second trip would come too late.
    inst, model = _world(
        [(0, 0), (10, 0), (20, 0), (30, 0), (21, 0)],
        dict.fromkeys((2, 3, 4), (0.0, 40.0)), payload=3.0)
    run = _Run(inst, model, [[0, 1, 2, 3, 0]])
    out = run.fire(EventType.NEW_REQUEST, 15.0, customer_id=4)  # 1 collected
    assert out.rejected == (4,)


def test_idle_vehicle_is_sent_out_now_not_in_the_past():
    inst, model = _world([(0, 0), (10, 0), (5, 0)])
    run = _Run(inst, model, [[0, 1, 0]])
    run.fire(EventType.NEW_REQUEST, 200.0, customer_id=2)
    run.advance(np.inf)
    stop = next(s for s in run.state.vehicles[0].log if s.node == 2)
    assert stop.arrival_s == pytest.approx(205.0)


def test_second_trip_starts_after_the_first_has_ended():
    inst, model = _world([(0, 0), (10, 0), (5, 0)])
    run = _Run(inst, model, [[0, 1, 0]])
    run.fire(EventType.NEW_REQUEST, 15.0, customer_id=2)  # on the way home
    run.advance(np.inf)
    log = run.state.vehicles[0].log
    assert [s.node for s in log] == [0, 1, 0, 2, 0]
    assert [s.arrival_s for s in log] == pytest.approx([0, 10, 21, 26, 32])


def test_total_breakdown_hands_customers_over_and_vehicle_goes_nowhere():
    inst, model = _world([(0, 0), (10, 0), (20, 0), (0, 10)])
    run = _Run(inst, model, [[0, 1, 2, 0], [0, 3, 0]])
    out = run.fire(EventType.VEHICLE_BREAKDOWN, 15.0, vehicle_id=0, severity="total")
    broken = run.state.vehicles[0]
    assert broken.status == VehicleStatus.BROKEN
    assert broken.executed == [0, 1] and run.plan(0) == []
    assert 2 in run.plan(1) and set(out.changed) == {0, 1}
    run.advance(np.inf)
    assert broken.executed == [0, 1]
    # It takes no new work either.
    assert run.fire(EventType.VEHICLE_BREAKDOWN, 1e9, vehicle_id=0,
                    severity="total").reason == "no_affected_vehicle"


def test_customers_of_the_last_vehicle_are_unserved_not_lost():
    inst, model = _world([(0, 0), (10, 0), (20, 0)])
    run = _Run(inst, model, [[0, 1, 2, 0]])
    out = run.fire(EventType.VEHICLE_BREAKDOWN, 5.0, vehicle_id=0, severity="total")
    assert out.unserved == (1, 2)
    run.fleet.assert_invariants({1, 2})


def test_partial_breakdown_delays_the_rest_of_that_vehicle_only():
    inst, model = _world([(0, 0), (10, 0), (20, 0), (0, 10), (0, 20)])
    run = _Run(inst, model, [[0, 1, 2, 0], [0, 3, 4, 0]],
               partial_breakdown_speed=0.5)
    run.fire(EventType.VEHICLE_BREAKDOWN, 10.0, vehicle_id=0, severity="partial",
             duration_s=1000.0)
    run.advance(np.inf)
    log = {v: {s.node: s.arrival_s for s in vs.log}
           for v, vs in run.state.vehicles.items()}
    assert log[0][1] == 10.0
    assert log[0][2] == pytest.approx(11.0 + 20.0)
    assert log[1][4] == pytest.approx(21.0)


def test_surge_is_ignored_where_nobody_gets_late_but_still_costs_time():
    inst, model = _world([(0, 0), (10, 0), (20, 0)])
    run = _Run(inst, model, [[0, 1, 2, 0]])
    out = run.fire(EventType.TRAFFIC_SURGE, 0.5, multiplier=2.0, duration_s=1000.0)
    assert out.reason == "no_affected_vehicle"
    run.advance(np.inf)
    # The first half unit was driven at normal speed.
    assert run.state.vehicles[0].log[1].arrival_s == pytest.approx(0.5 + 2 * 9.5)


def test_outage_moves_the_charging_stop_elsewhere():
    # Range 50; customer at 40. Stations at 42 (closed) and at 38.
    inst, model = _world(
        [(0, 0), (40, 0)], station_at=[(42, 0), (38, 0)], capacity_kwh=50.0)
    run = _Run(inst, model, [[0, 1, 2, 0]])
    out = run.fire(EventType.STATION_OUTAGE, 1.0, station_idx=0, duration_s=1e6)
    assert out.changed == (0,)
    assert 2 not in run.plan(0) and 3 in run.plan(0)
    run.advance(np.inf)
    assert min(s.soc_kwh for s in run.state.vehicles[0].log) >= -1e-9


def test_outage_waits_for_repair_when_that_is_the_only_station():
    inst, model = _world([(0, 0), (40, 0)], station_at=[(42, 0)], capacity_kwh=50.0)
    run = _Run(inst, model, [[0, 1, 2, 0]])
    run.fire(EventType.STATION_OUTAGE, 1.0, station_idx=0, duration_s=99.0)
    run.advance(np.inf)
    vs = run.state.vehicles[0]
    assert vs.executed == [0, 1, 2, 0]
    charged = next(s for s in vs.log if s.node == 2)
    assert charged.departure_s == pytest.approx(100.0 + charged.charge_kwh / 10.0)
    # And a later re-plan still knows about the closure while it lasts.
    assert run.state.conditions.closures[2] == (1.0, 100.0)


def test_closed_station_on_the_frozen_stretch_is_not_skipped_at_any_price():
    """Regression: skipping it was judged by the route behind the frozen part
    only, so running dry before that point cost nothing."""
    inst, model = _world(
        [(0, 0), (40, 0), (40, 6)], station_at=[(42, 0)], capacity_kwh=60.0)
    run = _Run(inst, model, [[0, 1, 3, 2, 0]], commit_horizon_s=1e6)
    run.advance(1.0)
    assert run.state.vehicles[0].planned == []
    run.fire(EventType.STATION_OUTAGE, 1.0, station_idx=0, duration_s=99.0)
    run.advance(np.inf)
    vs = run.state.vehicles[0]
    assert vs.executed == [0, 1, 3, 2, 0]
    assert sum(s.shortfall_kwh for s in vs.log) == pytest.approx(0.0)
    assert next(s for s in vs.log if s.node == 3).departure_s > 100.0


def test_going_home_on_the_end_reserve_beats_dropping_a_customer():
    inst, model = _world([(0, 0), (40, 0)], capacity_kwh=100.0)
    inst = dataclasses.replace(inst, vehicles=(
        dataclasses.replace(inst.vehicles[0], soc_end_frac=0.3),))
    run = _Run(inst, model, [[0, 1, 0]])
    run.fire(EventType.VEHICLE_BREAKDOWN, 1.0, vehicle_id=0, severity="partial")
    run.advance(np.inf)
    assert run.state.vehicles[0].executed == [0, 1, 0]
    assert run.state.stranded == run.state.unserved == []


def test_replans_know_about_an_outage_from_an_earlier_event():
    inst, model = _world(
        [(0, 0), (40, 0), (0, 5)], station_at=[(42, 0), (38, 0)], capacity_kwh=50.0)
    run = _Run(inst, model, [[0, 2, 0]], policy="P4", policy_budget_s=dict(P4=0.2))
    run.fire(EventType.STATION_OUTAGE, 0.0, station_idx=0, duration_s=1e6)
    run.fire(EventType.NEW_REQUEST, 1.0, customer_id=1)
    assert 1 in run.plan(0)
    assert 3 not in run.plan(0)  # node 3 is the closed station


def test_waiting_first_keeps_the_next_leg_open():
    # Customer 1 opens at 100, ten away: without waiting first the van sits
    # at its door and customer 2, next to the depot, costs a detour back.
    coords, windows = [(0, 0), (10, 0), (0, 2)], {1: (100.0, 120.0)}
    ends = {}
    for wait in (False, True):
        inst, model = _world(coords, windows)
        run = _Run(inst, model, [[0, 1, 0]], wait_first=wait)
        run.fire(EventType.NEW_REQUEST, 50.0, customer_id=2)
        run.advance(np.inf)
        log = run.state.vehicles[0].log
        assert next(s for s in log if s.node == 1).start_s == 100.0
        ends[wait] = [s.node for s in log]
    assert ends[False] == [0, 1, 2, 0]
    assert ends[True] == [0, 2, 1, 0]


def test_committed_charge_does_not_change_when_the_plan_behind_it_does():
    inst, model = _world(
        [(0, 0), (40, 0), (45, 5)], station_at=[(42, 0)], capacity_kwh=60.0)
    run = _Run(inst, model, [[0, 1, 3, 0]])
    run.advance(41.5)  # on the way to the station
    planned = dict(run.state.vehicles[0].committed_charge)
    assert planned[0] > 0
    run.fire(EventType.NEW_REQUEST, 41.6, customer_id=2)
    run.advance(np.inf)
    stop = next(s for s in run.state.vehicles[0].log if s.node == 3)
    assert stop.charge_kwh == pytest.approx(planned[0])


@pytest.mark.parametrize("name", ["rc103C15", "r202C15"])
def test_planning_from_the_road_agrees_with_a_sub_instance(name):
    """`kernel.anchored` against building and solving a separate instance that
    starts at the vehicle's anchor: same feasibility, same cost."""
    inst = parse_schneider(f"data/instances/benchmark/schneider/{name}.txt")
    model = AbstractUnitRateModel(rate=inst.metadata["energy_rate"])
    routes, _, _ = initial_plan(inst, inst.vehicles[0], model, CFG, 1, 0.1)
    run = _Run(inst, model, routes)
    rng = np.random.default_rng(3)
    compared = 0
    for t in np.linspace(0, 0.6 * inst.depot.tw_end_s, 6):
        run.advance(t)
        planner = Planner(
            run.fleet, inst, inst.vehicles[0], model, CFG, run.dynamic)
        for vid in planner.active:
            seqs = [rng.permutation(15)[:k].tolist() for k in (1, 2, 2, 3, 3, 4)]
            seqs = [[c + 1 for c in s] for s in seqs]
            for seq, tail in zip(seqs, planner.tails(vid, seqs), strict=True):
                if planner.start(vid).anchor in seq:
                    continue
                sub, nodes, vehicle, m = planner.sub_problem(vid, frozenset(seq))
                p = build_problem(sub, vehicle, m, 0.0, CFG.objective)
                r = route_for(
                    p, make_work(len(seq)), [nodes.old_to_new[c] for c in seq])
                if r is None:
                    continue
                other = [nodes.new_to_old[n] for n in r[1:-1]] + [0]
                assert tail is not None
                assert planner.cost(vid, tail) <= planner.cost(vid, other) + 1e-6
                compared += 1
    assert compared > 10


# --------------------------------------------------------------------- #
# Whole runs
# --------------------------------------------------------------------- #


@pytest.mark.parametrize("wait_first", [False, True])
def test_undisturbed_execution_equals_the_plan(wait_first):
    inst = parse_schneider("data/instances/benchmark/schneider/c101C10.txt")
    model = AbstractUnitRateModel(rate=inst.metadata["energy_rate"])
    routes, held_out, _ = initial_plan(inst, inst.vehicles[0], model, CFG, 1, 0.1)
    stations = {s.id: s for s in inst.stations}
    fleet = FleetManager()
    fleet.commit(routes)
    sim = Simulator(
        inst.depot.tw_end_s, fleet, None, inst, inst.vehicles[0], model, stations,
        CFG, dynamic=load_dynamic_config(wait_first=wait_first))
    for t in np.linspace(0, inst.depot.tw_end_s, 23):
        sim._advance(t, 30.0)
    sim.run()
    for route, vs in zip(routes, fleet.state.vehicles.values(), strict=True):
        plan = evaluate_route(route, inst, model, inst.vehicles[0], stations)
        assert vs.executed == route
        assert [s.departure_s for s in vs.log] == pytest.approx(plan.departure_s)
        assert [s.soc_kwh for s in vs.log] == pytest.approx(plan.soc_arrival)


@pytest.mark.parametrize("policy", ["P0", "P1", "P2", "P4"])
@pytest.mark.parametrize("seed", [1, 2])
def test_every_disruption_at_once_keeps_the_books_straight(policy, seed):
    """check_run (inside run_dynamic) asserts conservation, causality, charge
    and load on what was driven; the cost must be the sum of its parts."""
    inst = parse_schneider("data/instances/benchmark/schneider/rc103C15.txt")
    model = AbstractUnitRateModel(rate=inst.metadata["energy_rate"])
    dynamic = load_dynamic_config(
        commit_horizon_s=10.0, wait_first=seed == 2, outage_duration_s=60.0,
        partial_breakdown_s=60.0, replan_lateness_s=1.0,
        policy_budget_s=dict(P0=0.0, P1=0.1, P2=0.1, P4=0.2))
    per_day = 3600.0 / inst.depot.tw_end_s
    inst.metadata["horizon_s"] = inst.depot.tw_end_s
    routes, _cost, _g, _e, diag = run_dynamic(
        inst, inst.vehicles[0], model, {s.id: s for s in inst.stations}, CFG,
        seed=seed, policy_name=policy, held_out_fraction=0.3,
        disruption_rate=6 * per_day, customer_cancel_rate=2 * per_day,
        station_outage_rate=4 * per_day, breakdown_rate=2 * per_day,
        traffic_surge_rate=3 * per_day, dynamic=dynamic)
    kpi = diag["kpi"]
    assert _cost == pytest.approx(diag["cost_breakdown"].total)
    assert kpi["n_served"] == sum(0 < n <= 15 for r in routes for n in r)
    assert len(diag["reoptimise_outcomes"]) >= 5
