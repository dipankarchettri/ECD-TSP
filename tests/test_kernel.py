"""The compiled route evaluator must agree with evaluate_route, and its
station placement must not lose to exhaustive search on short routes."""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from evrp.config import ObjectiveWeights
from evrp.data.benchmark import parse_schneider
from evrp.domain.entities import (
    Customer,
    Depot,
    Instance,
    LatLon,
    Station,
    Vehicle,
)
from evrp.model.energy import (
    AbstractUnitRateModel,
    ConstantRateModel,
    PhysicsModel,
)
from evrp.optimise.evaluator import evaluate_route
from evrp.optimise.kernel import (
    build_problem,
    make_work,
    route_for,
    sequence_cost,
    split_kernel,
)
from evrp.paths import project_root

SCHNEIDER = project_root() / "data/instances/benchmark/schneider"


def _schneider(name):
    inst = parse_schneider(SCHNEIDER / f"{name}.txt")
    return inst, AbstractUnitRateModel(rate=inst.metadata["energy_rate"])


def _hilly_city(seed=0, n_c=12, n_s=5):
    """Metres, seconds, terrain, prices and a warming day: every feature the
    benchmark files lack."""
    rng = np.random.default_rng(seed)
    n = 1 + n_c + n_s
    xy = rng.uniform(0, 12_000, (n, 2))
    dist = np.hypot(*(xy[:, None] - xy[None]).transpose(2, 0, 1)) * 1.3
    dur = dist / 8.0
    elev = rng.uniform(800, 950, n)
    here = LatLon(12.9, 77.6)
    customers = tuple(
        Customer(i, float(rng.uniform(10, 60)), 180.0, 0.0, 28_800.0, here)
        for i in range(1, n_c + 1)
    )
    stations = tuple(
        Station(1 + n_c + j, here, float(rng.choice([7.4, 22.0, 50.0])),
                price=float(rng.uniform(8, 20)))
        for j in range(n_s)
    )
    vehicle = Vehicle(0, 8.0, 600.0, 0.1, 0.9, 0.9, 0.1)
    inst = Instance(
        metadata={"time_units_per_hour": 3600.0}, depot=Depot(here, 0.0, 28_800.0),
        customers=customers, stations=stations, vehicles=(vehicle,),
        distance_m=dist, duration_s=dur, elevation_m=elev, elevation_delta_m=None,
        temperature_c=np.linspace(20.0, 33.0, 9),
    )
    return inst, vehicle


def _random_routes(inst, rng, n, max_len):
    ids = np.arange(1, len(inst.customers) + 1)
    due = np.array([c.tw_end for c in inst.customers])
    for _ in range(n):
        seq = rng.choice(ids, size=rng.integers(1, max_len + 1), replace=False)
        yield [int(c) for c in sorted(seq, key=lambda c: due[c - 1])]


@pytest.mark.parametrize("name", ["c103_21", "r105_21", "rc204_21", "r202C15"])
def test_every_plan_is_feasible_and_costed_like_evaluate_route(name):
    inst, model = _schneider(name)
    vehicle = inst.vehicles[0]
    stations = {s.id: s for s in inst.stations}
    obj = ObjectiveWeights()
    p = build_problem(inst, vehicle, model, c_vehicle=1000.0, objective=obj)
    w = make_work(len(inst.customers))
    with_stations = 0
    for seq in _random_routes(inst, np.random.default_rng(1), 400, 9):
        route = route_for(p, w, seq)
        if route is None:
            continue
        cost = sequence_cost(p, w, np.array(seq), len(seq))
        res = evaluate_route(route, inst, model, vehicle, stations)
        assert [n for n in route if n and n not in stations] == seq
        assert res.feasible, (route, res.violations)
        assert cost == pytest.approx(1000.0 + obj.apply(res.cost), rel=1e-9)
        with_stations += any(n in stations for n in route)
    assert with_stations > 10


@pytest.mark.parametrize("model", [ConstantRateModel(0.2), PhysicsModel()])
def test_real_units_terrain_and_a_warming_day(model):
    inst, vehicle = _hilly_city()
    stations = {s.id: s for s in inst.stations}
    obj = ObjectiveWeights(distance=0.05, energy=0.0, time=0.05, battery=1.0)
    p = build_problem(inst, vehicle, model, c_vehicle=100.0, objective=obj)
    w = make_work(len(inst.customers))
    charged = 0
    for seq in _random_routes(inst, np.random.default_rng(2), 300, 10):
        route = route_for(p, w, seq)
        if route is None:
            continue
        cost = sequence_cost(p, w, np.array(seq), len(seq))
        res = evaluate_route(route, inst, model, vehicle, stations)
        assert res.feasible, (route, res.violations)
        real = 100.0 + obj.apply(res.cost)
        if isinstance(model, ConstantRateModel):
            assert cost == pytest.approx(real, rel=1e-9)
        else:
            # Planned for the hottest hour, driven at the actual one.
            assert real <= cost + 1e-6
            assert cost == pytest.approx(real, rel=0.05)
        charged += bool(res.charge_kwh)
    assert charged > 10


@pytest.mark.parametrize("name", ["c101C5", "r104C5", "rc105C5", "c202C10"])
def test_station_choice_matches_exhaustive_search(name):
    """At most one station per gap, every station, every subset of gaps."""
    inst, model = _schneider(name)
    vehicle = inst.vehicles[0]
    stations = {s.id: s for s in inst.stations}
    obj = ObjectiveWeights(energy=0.0, time=0.0, battery=0.0)
    p = build_problem(inst, vehicle, model, c_vehicle=0.0, objective=obj)
    w = make_work(len(inst.customers))
    options = [None, *stations]
    checked = 0
    for seq in _random_routes(inst, np.random.default_rng(3), 25, 4):
        best = np.inf
        for choice in itertools.product(options, repeat=len(seq) + 1):
            if sum(c is not None for c in choice) > 3:
                continue
            route = [0]
            for st, nxt in zip(choice, [*seq, 0]):
                route += ([st] if st is not None else []) + [nxt]
            res = evaluate_route(route, inst, model, vehicle, stations)
            if res.feasible:
                best = min(best, res.cost.distance)
        got = sequence_cost(p, w, np.array(seq), len(seq))
        if np.isfinite(best):
            checked += 1
            assert got <= best * 1.001 + 1e-6, (seq, got, best)
    assert checked >= 5


def test_split_equals_brute_force_over_all_partitions():
    inst, model = _schneider("r104C5")
    p = build_problem(inst, inst.vehicles[0], model, c_vehicle=50.0)
    w = make_work(5)
    for tour in itertools.permutations(range(1, 6)):
        best = np.inf
        for cuts in itertools.product([0, 1], repeat=4):
            parts, cur = [], [tour[0]]
            for c, cut in zip(tour[1:], cuts):
                if cut:
                    parts.append(cur)
                    cur = []
                cur.append(c)
            parts.append(cur)
            best = min(best, sum(
                sequence_cost(p, w, np.array(s), len(s)) for s in parts))
        total, _ = split_kernel(p, w, np.array(tour), False, 0.0)
        assert total == pytest.approx(best) or (np.isinf(total) and np.isinf(best))


def test_relaxed_mode_prices_lateness_like_evaluate_route():
    inst, model = _schneider("r101_21")
    vehicle = inst.vehicles[0]
    stations = {s.id: s for s in inst.stations}
    p = build_problem(inst, vehicle, model, c_vehicle=0.0)
    w = make_work(len(inst.customers))
    rng = np.random.default_rng(4)
    late = 0
    for _ in range(300):
        seq = [int(c) for c in rng.choice(np.arange(1, 101), 3, replace=False)]
        route = route_for(p, w, seq, relaxed=True, omega_tw=7.0)
        if route is None:
            continue
        cost = sequence_cost(p, w, np.array(seq), 3, True, 7.0)
        res = evaluate_route(route, inst, model, vehicle, stations)
        assert res.violations["soc"] == 0.0
        assert cost == pytest.approx(
            ObjectiveWeights().apply(res.cost) + 7.0 * res.violations["time_window"])
        late += res.violations["time_window"] > 0
    assert late > 5
