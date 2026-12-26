"""Rolling-horizon state advancement (docs/05 sec 5.3-5.5, sec 5.7 check 2).

Before this, nothing ever moved a node from `planned` to `executed`, and
`FleetState.clock` never advanced -- so every re-optimisation re-solved each
vehicle's *whole* route from the depot at t=0, including customers it had
already served. The live dashboard made it visible (a re-planned van jumped
back to the depot and re-served its morning), but the same state was
feeding `run_dynamic` and therefore every dynamic experiment.

These tests pin the fixed behaviour:
  * stops whose service ended by t are executed; the current leg and any
    stop starting within the commitment horizon are committed (sec 5.4);
  * a re-plan starts from the last frozen node, at its departure time and
    state of charge, and never alters executed/committed nodes (sec 5.7
    check 2, causality);
  * an anchored sub-instance still returns to the real depot.
"""

from __future__ import annotations

import pytest

from evrp.config import GAConfig
from evrp.data.benchmark import parse_schneider
from evrp.dynamic.events import Event, EventType
from evrp.dynamic.fleet_manager import FleetManager
from evrp.dynamic.policies import build_policy
from evrp.dynamic.reoptimise import reoptimise
from evrp.dynamic.rolling import advance_fleet
from evrp.dynamic.subinstance import build_sub_instance
from evrp.ga.engine import run_ga
from evrp.model.energy import AbstractUnitRateModel
from evrp.optimise.evaluator import evaluate_route

INSTANCE_PATH = "data/instances/benchmark/schneider/c101C5.txt"


def _load():
    inst = parse_schneider(INSTANCE_PATH)
    model = AbstractUnitRateModel(rate=inst.metadata["energy_rate"])
    return inst, inst.vehicles[0], model, {s.id: s for s in inst.stations}


def _hand_route(inst) -> list[int]:
    return [0] + [c.id for c in inst.customers[:3]] + [0]


class TestEvaluateRouteStart:
    def test_default_schedule_starts_at_depot_open(self):
        inst, vehicle, model, stations = _load()
        route = _hand_route(inst)
        res = evaluate_route(route, inst, model, vehicle, stations)
        assert len(res.departure_s) == len(route)
        assert res.departure_s[0] == inst.depot.tw_start_s
        assert res.soc_arrival[0] == pytest.approx(
            vehicle.soc_init_frac * vehicle.capacity_kwh
        )

    def test_start_overrides_shift_time_and_soc(self):
        inst, vehicle, model, stations = _load()
        route = _hand_route(inst)[1:]  # start at a customer, not the depot
        start_t, start_soc = 50.0, 0.5 * vehicle.capacity_kwh
        res = evaluate_route(
            route, inst, model, vehicle, stations,
            start_time_s=start_t, start_soc_kwh=start_soc,
        )
        assert res.departure_s[0] == start_t
        assert res.soc_arrival[0] == pytest.approx(start_soc)
        assert all(b >= a for a, b in zip(res.departure_s, res.departure_s[1:]))


class TestAdvance:
    def _setup(self):
        inst, vehicle, model, stations = _load()
        route = _hand_route(inst)
        fleet = FleetManager()
        fleet.commit([route])
        sched = evaluate_route(route, inst, model, vehicle, stations)
        return inst, vehicle, model, stations, route, fleet, sched

    def test_completed_stops_become_executed_current_leg_committed(self):
        inst, vehicle, model, stations, route, fleet, sched = self._setup()
        # Mid-way along the leg from route[2] to route[3].
        t = (sched.departure_s[2] + sched.arrival_s[3]) / 2
        advance_fleet(fleet, t, inst, model, vehicle, stations, commit_horizon_s=0.0)
        vs = fleet.state.vehicles[0]
        assert vs.executed == route[:3]
        assert vs.committed == [route[3]]
        assert vs.planned == route[4:]
        assert vs.free_at == pytest.approx(sched.departure_s[2])
        assert fleet.state.clock == t

    def test_commit_horizon_freezes_upcoming_stops(self):
        inst, vehicle, model, stations, route, fleet, sched = self._setup()
        t = (sched.departure_s[1] + sched.arrival_s[2]) / 2
        horizon = sched.arrival_s[3] - t + 1.0  # reaches route[3]'s service start
        advance_fleet(
            fleet, t, inst, model, vehicle, stations, commit_horizon_s=horizon,
        )
        vs = fleet.state.vehicles[0]
        assert vs.executed == route[:2]
        assert vs.committed[:2] == route[2:4]

    def test_advancing_is_monotone(self):
        inst, vehicle, model, stations, route, fleet, sched = self._setup()
        advance_fleet(fleet, sched.departure_s[2], inst, model, vehicle, stations, 0.0)
        first = list(fleet.state.vehicles[0].executed)
        advance_fleet(fleet, sched.departure_s[1], inst, model, vehicle, stations, 0.0)
        assert fleet.state.vehicles[0].executed == first  # never shrinks
        end = sched.arrival_s[-1] + 1
        advance_fleet(fleet, end, inst, model, vehicle, stations, 0.0)
        vs = fleet.state.vehicles[0]
        assert vs.executed == route and vs.committed == [] and vs.planned == []


def test_replan_after_advance_never_touches_frozen_nodes():
    inst, vehicle, model, stations = _load()
    cfg = GAConfig(population_size=10, offspring_per_generation=15, budget_seconds=1.0)
    all_ids = sorted(c.id for c in inst.customers)
    held_out = all_ids[-1]
    sub, node_map = build_sub_instance(inst, set(all_ids) - {held_out})
    sub_stations = {s.id: s for s in sub.stations}
    routes0, *_ = run_ga(sub, vehicle, model, sub_stations, cfg, seed=3)
    routes = [node_map.translate_route(r) for r in routes0]

    fleet = FleetManager()
    fleet.commit(routes)
    # Advance to just after the first customer's service on vehicle 0.
    sched = evaluate_route(routes[0], inst, model, vehicle, stations)
    t = sched.departure_s[1] + 1e-6
    advance_fleet(fleet, t, inst, model, vehicle, stations, commit_horizon_s=0.0)
    frozen = {
        vid: vs.executed + vs.committed for vid, vs in fleet.state.vehicles.items()
    }
    assert len(frozen[0]) >= 2

    event = Event(EventType.NEW_REQUEST, t, {"customer_id": held_out})
    reoptimise(event, fleet, build_policy("P1", inst), inst, vehicle, model,
               stations, cfg, seed=3)

    seen: list[int] = []
    for vid, vs in fleet.state.vehicles.items():
        full = vs.executed + vs.committed + vs.planned
        assert full[: len(frozen[vid])] == frozen[vid], "frozen prefix changed"
        assert full[0] == 0 and full[-1] == 0
        seen += [n for n in full if 0 < n <= len(inst.customers)]
    # Every customer once; the new one is served or, if no van can still reach
    # it in time, turned down.
    assert sorted(seen + fleet.state.rejected) == all_ids


def test_anchored_sub_instance_returns_to_real_depot():
    inst, *_ = _load()
    anchor = inst.customers[0].id
    others = {c.id for c in inst.customers[1:]}
    sub, node_map = build_sub_instance(
        inst, others, depot_node_id=anchor, depot_tw_start_s=10.0,
    )
    for new_id in range(1, 1 + len(others)):
        old = node_map.new_to_old[new_id]
        assert sub.distance_m[0, new_id] == inst.distance_m[anchor, old]
        assert sub.distance_m[new_id, 0] == inst.distance_m[old, 0]
        assert sub.duration_s[new_id, 0] == inst.duration_s[old, 0]
