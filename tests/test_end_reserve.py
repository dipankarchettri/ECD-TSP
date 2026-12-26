"""docs/03 eq. 16: a vehicle comes home with at least sigma_end * Q on board.
Every layer that decides or checks charging has to agree on that."""

from __future__ import annotations

import itertools
import time
from dataclasses import replace

import numpy as np
import pytest

from evrp.config import GAConfig, load_dynamic_config
from evrp.domain.entities import Customer, Depot, Instance, LatLon, Station, Vehicle
from evrp.domain.state import StopRecord
from evrp.dynamic.fleet_manager import FleetManager
from evrp.dynamic.kpi import check_run
from evrp.dynamic.planner import Planner
from evrp.dynamic.reoptimise import rebalance
from evrp.model.energy import AbstractUnitRateModel, ConstantRateModel
from evrp.optimise.evaluator import _build_arc_arrays, _node_from_route, evaluate_route
from evrp.optimise.kernel import build_problem, make_work, route_for, sequence_cost
from evrp.optimise.lp_charging import solve_charging_lp
from evrp.optimise.milp_exact import solve_milp_exact
from evrp.optimise.types import VehicleSpec

HERE = LatLon(0.0, 0.0)
RATE = AbstractUnitRateModel(rate=1.0)


def _line(end_frac: float, capacity: float = 100.0) -> Instance:
    """Depot at 0, customer at 40, station at 20 on a line; one unit of energy
    per unit of distance. There and back takes 80 of the 90 usable units, so
    only the reserve decides whether the van has to charge."""
    x = np.array([0.0, 40.0, 20.0])
    dist = np.abs(x[:, None] - x[None])
    return Instance(
        metadata={}, depot=Depot(HERE, 0.0, 1000.0),
        customers=(Customer(1, 1.0, 0.0, 0.0, 1000.0, HERE),),
        stations=(Station(2, HERE, 1.0, price=0.0),),
        vehicles=(Vehicle(0, capacity, 10.0, 0.0, 1.0, 0.9, end_frac),),
        distance_m=dist, duration_s=dist.copy(), elevation_m=None,
        elevation_delta_m=None, temperature_c=None,
    )


@pytest.mark.parametrize("end_frac, charge", [(0.0, 0.0), (0.10, 0.0), (0.25, 15.0)])
def test_every_layer_buys_just_enough_for_the_reserve(end_frac, charge):
    inst = _line(end_frac)
    vehicle, stations = inst.vehicles[0], {2: inst.stations[0]}
    direct = evaluate_route([0, 1, 0], inst, RATE, vehicle, stations)
    assert direct.feasible == (charge == 0.0)
    assert direct.violations["soc"] == pytest.approx(charge)

    route = [0, 1, 2, 0]
    greedy = evaluate_route(route, inst, RATE, vehicle, stations)
    assert greedy.feasible
    assert sum(greedy.charge_kwh.values()) == pytest.approx(charge)

    lp = solve_charging_lp(
        _node_from_route(route, inst, stations), *_build_arc_arrays(route, inst, RATE),
        VehicleSpec.from_vehicle(vehicle))
    assert lp.energy_purchased.sum() == pytest.approx(charge)

    problem = build_problem(inst, vehicle, RATE)
    plan = route_for(problem, make_work(1), [1])
    assert plan is not None and (2 in plan) == (charge > 0.0)
    assert evaluate_route(plan, inst, RATE, vehicle, stations).feasible


@pytest.mark.parametrize("end_frac, stops", [(0.10, 0), (0.25, 1)])
def test_exact_milp_agrees(end_frac, stops):
    """Also a regression test: charge bought at the last stop before the depot
    used to be ignored, so such a route counted as impossible."""
    inst = _line(end_frac)
    stations = {2: inst.stations[0]}
    routes, _cost, diag = solve_milp_exact(inst, RATE, inst.vehicles[0])
    assert diag.feasible and len(routes) == 1
    if stops:  # passing the station without charging costs nothing here
        assert 2 in routes[0]
    assert evaluate_route(
        routes[0], inst, RATE, inst.vehicles[0], stations, "full").feasible


def test_kernel_and_evaluator_agree_in_real_units():
    rng = np.random.default_rng(5)
    n_c, n_s = 5, 4
    xy = rng.uniform(0, 9_000, (1 + n_c + n_s, 2))
    dist = np.hypot(*(xy[:, None] - xy[None]).transpose(2, 0, 1)) * 1.3
    inst = Instance(
        metadata={"time_units_per_hour": 3600.0}, depot=Depot(HERE, 0.0, 28_800.0),
        customers=tuple(Customer(i, 10.0, 180.0, 0.0, 28_800.0, HERE)
                        for i in range(1, n_c + 1)),
        stations=tuple(Station(n_c + 1 + j, HERE, 22.0, price=5.0) for j in range(n_s)),
        vehicles=(Vehicle(0, 5.0, 600.0, 0.1, 0.9, 0.9, 0.3),),
        distance_m=dist, duration_s=dist / 8.0, elevation_m=None,
        elevation_delta_m=None, temperature_c=None,
    )
    vehicle, model = inst.vehicles[0], ConstantRateModel(0.15)
    stations = {s.id: s for s in inst.stations}
    problem, work = build_problem(inst, vehicle, model), make_work(n_c)
    n_charging = 0
    for seq in itertools.permutations(range(1, n_c + 1), 3):
        plan = route_for(problem, work, list(seq))
        if plan is None:
            continue
        res = evaluate_route(plan, inst, model, vehicle, stations)
        assert res.feasible
        assert res.soc_arrival[-1] >= 0.3 * 5.0 - 1e-6
        cost = sequence_cost(problem, work, np.array(seq, np.int64), 3)
        c = res.cost
        assert cost == pytest.approx(
            1000.0 + c.distance + c.energy + c.time + c.battery)
        n_charging += bool(res.charge_kwh)
    assert n_charging > 0


def test_audit_sees_a_van_that_ran_short():
    """The walk continues from the floor after a shortfall, so the logged
    charge alone never shows one."""
    inst = _line(0.0, capacity=60.0)
    short = evaluate_route([0, 1, 0], inst, RATE, inst.vehicles[0], {})
    assert short.shortfall_kwh == pytest.approx([0.0, 0.0, 26.0])
    assert min(short.soc_arrival) >= 0.0

    fleet = FleetManager()
    fleet.commit([[0, 1, 0]])
    vs = fleet.state.vehicles[0]
    vs.planned, vs.committed, vs.executed = [], [], [0, 1, 0]
    vs.log = [
        StopRecord(n, a, a, d, 0.0, soc, lack)
        for n, a, d, soc, lack in zip(
            [0, 1, 0], short.arrival_s, short.departure_s, short.soc_arrival,
            short.shortfall_kwh, strict=True)]
    with pytest.raises(AssertionError, match="charge"):
        check_run(fleet.state, inst, inst.vehicles[0])
    vs.log[-1] = replace(vs.log[-1], shortfall_kwh=0.0)
    check_run(fleet.state, inst, inst.vehicles[0])


def _planner(far_station: bool) -> Planner:
    """Van 0 has just served customer 1 and has 100 units of charge. The
    station on its way home is 100.01 away, but passing customer 2 first makes
    it 90 (fastest roads are not shortest ones). With `far_station` a second
    one is in reach, at the price of a long detour. Van 1 stands at the depot
    and would serve customer 2 in time, which van 0 cannot."""
    n = 5 if far_station else 4
    dist = np.array([
        [0.0, 600.0, 100.0, 500.0, 900.0],
        [600.0, 0.0, 50.0, 100.01, 90.0],
        [100.0, 50.0, 0.0, 40.0, 900.0],
        [500.0, 100.01, 40.0, 0.0, 900.0],
        [900.0, 90.0, 900.0, 900.0, 0.0],
    ])[:n, :n]
    inst = Instance(
        metadata={}, depot=Depot(HERE, 0.0, 1e6),
        customers=(Customer(1, 1.0, 0.0, 0.0, 1e6, HERE),
                   Customer(2, 1.0, 0.0, 0.0, 500.0, HERE)),
        stations=tuple(Station(s, HERE, 1.0, price=0.0) for s in range(3, n)),
        vehicles=(Vehicle(0, 1000.0, 10.0, 0.0, 1.0, 0.9, 0.0),),
        distance_m=dist, duration_s=dist.copy(), elevation_m=None,
        elevation_delta_m=None, temperature_c=None,
    )
    fleet = FleetManager()
    fleet.commit([[0, 1, 2, 3, 0], [0, 0]])
    van = fleet.state.vehicles[0]
    van.executed, van.planned = [0, 1], [2, 3, 0]
    van.free_at, van.soc_kwh, van.payload_kg = 600.0, 100.0, 1.0
    return Planner(
        fleet, inst, inst.vehicles[0], RATE, GAConfig(
            budget_seconds=1.0, population_size=4, offspring_per_generation=4,
            c_vehicle=0.0),
        load_dynamic_config())


def test_a_small_shortage_is_not_traded_for_a_shorter_way_home():
    """0.01 units short costs 100, the detour to the other station 390."""
    planner = _planner(far_station=True)
    assert planner.cost(0, [3, 0]) < planner.cost(0, [4, 0])
    assert planner.runs_dry(0, [3, 0]) and not planner.runs_dry(0, [4, 0])
    assert planner.way_home(0) == [4, 0]


def test_rebalance_does_not_strand_the_van_it_unloads():
    planner = _planner(far_station=False)
    tails = {0: [2, 3, 0], 1: [0]}
    assert not planner.runs_dry(0, tails[0])
    assert planner.runs_dry(0, planner.way_home(0))
    after = rebalance(planner, tails, time.perf_counter() + 5.0)
    assert not any(planner.runs_dry(vid, tail) for vid, tail in after.items())
    assert planner.customers(after[0]) == [2]
