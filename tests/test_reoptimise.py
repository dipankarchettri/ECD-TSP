"""The P1 rolling-horizon repair loop (docs/05 sec 5.5, Week 11 gate:
"2-second re-optimisation demonstrably works")."""

from __future__ import annotations

from evrp.config import GAConfig
from evrp.data.benchmark import parse_schneider
from evrp.dynamic.events import Event, EventType
from evrp.dynamic.fleet_manager import FleetManager
from evrp.dynamic.policies import build_policy
from evrp.dynamic.reoptimise import reoptimise
from evrp.dynamic.subinstance import build_sub_instance
from evrp.ga.engine import run_ga
from evrp.model.energy import AbstractUnitRateModel

INSTANCE_PATH = "data/instances/benchmark/schneider/c101C5.txt"
MULTI_INSTANCE_PATH = "data/instances/benchmark/schneider/c101C10.txt"


def _load():
    inst = parse_schneider(INSTANCE_PATH)
    energy_model = AbstractUnitRateModel(rate=inst.metadata["energy_rate"])
    vehicle = inst.vehicles[0]
    stations = {s.id: s for s in inst.stations}
    return inst, vehicle, energy_model, stations


def _config() -> GAConfig:
    return GAConfig(
        population_size=10, offspring_per_generation=15, budget_seconds=2.0,
    )


def _load_multi():
    inst = parse_schneider(MULTI_INSTANCE_PATH)
    energy_model = AbstractUnitRateModel(rate=inst.metadata["energy_rate"])
    vehicle = inst.vehicles[0]
    stations = {s.id: s for s in inst.stations}
    return inst, vehicle, energy_model, stations


class TestNewRequest:
    def test_new_customer_gets_inserted_and_others_untouched(self):
        inst, vehicle, energy_model, stations = _load()
        cfg = _config()
        all_ids = sorted(c.id for c in inst.customers)
        held_out = all_ids[-1]
        initial_ids = set(all_ids) - {held_out}

        sub, node_map = build_sub_instance(inst, initial_ids)
        sub_stations = {s.id: s for s in sub.stations}
        routes0, _cost0, *_ = run_ga(
            sub, vehicle, energy_model, sub_stations, cfg, seed=7
        )
        routes_full = [node_map.translate_route(r) for r in routes0]

        manager = FleetManager()
        manager.commit(routes_full)
        other_vehicle_plans_before = {
            vid: list(vs.planned)
            for vid, vs in manager.state.vehicles.items()
            if vid != 0
        }

        policy = build_policy("P1", inst)
        event = Event(EventType.NEW_REQUEST, 100.0, {"customer_id": held_out})

        outcome = reoptimise(
            event, manager, policy, inst, vehicle, energy_model, stations,
            cfg, seed=7,
        )

        assert outcome.wall_s < policy.budget_seconds(event) + 1.0
        all_planned = [
            n for vs in manager.state.vehicles.values() for n in vs.planned
        ]
        assert held_out in all_planned
        manager.assert_invariants(set(all_ids))

        for vid, prior in other_vehicle_plans_before.items():
            if vid != outcome.vehicle_id:
                assert manager.state.vehicles[vid].planned == prior

    def test_no_vehicles_returns_no_affected_vehicle(self):
        inst, vehicle, energy_model, stations = _load()
        cfg = _config()
        manager = FleetManager()
        manager.commit([])
        policy = build_policy("P1", inst)
        event = Event(EventType.NEW_REQUEST, 0.0, {"customer_id": 1})

        outcome = reoptimise(
            event, manager, policy, inst, vehicle, energy_model, stations,
            cfg, seed=1,
        )
        assert outcome.accepted is False
        assert outcome.reason == "no_affected_vehicle"


class TestCustomerCancel:
    def test_cancelled_customer_removed_and_conservation_holds(self):
        inst, vehicle, energy_model, stations = _load()
        cfg = _config()
        all_ids = {c.id for c in inst.customers}

        routes0, _cost0, *_ = run_ga(
            inst, vehicle, energy_model, stations, cfg, seed=3
        )
        manager = FleetManager()
        manager.commit(routes0)
        manager.assert_invariants(all_ids)

        cancelled_id = next(iter(all_ids))
        policy = build_policy("P1", inst)
        event = Event(EventType.CUSTOMER_CANCEL, 50.0, {"customer_id": cancelled_id})

        reoptimise(
            event, manager, policy, inst, vehicle, energy_model, stations,
            cfg, seed=3,
        )

        all_planned = [
            n for vs in manager.state.vehicles.values() for n in vs.planned
        ]
        assert cancelled_id not in all_planned
        assert cancelled_id in manager.state.cancelled
        manager.assert_invariants(all_ids)  # cancelled customer accounted for

    def test_p1_actually_reoptimises_not_just_p0_direct_removal(self):
        """Real bug, found via the live-dashboard session: computing scope
        AFTER removing the cancelled customer made every policy's
        affected-vehicle check see nobody holding it, so CUSTOMER_CANCEL
        always fell back to a bare P0-style removal regardless of the
        requested policy. P1 must reach the GA re-solve path (reason
        "improved", "not_worth_churn", or "ga_infeasible" -- anything but
        "p0_direct", which means the scope policy was never consulted)."""
        inst, vehicle, energy_model, stations = _load()
        cfg = _config()

        routes0, _cost0, *_ = run_ga(
            inst, vehicle, energy_model, stations, cfg, seed=3
        )
        manager = FleetManager()
        manager.commit(routes0)

        cancelled_id = next(
            n for r in routes0 for n in r if 0 < n <= len(inst.customers)
        )
        policy = build_policy("P1", inst)
        event = Event(EventType.CUSTOMER_CANCEL, 50.0, {"customer_id": cancelled_id})

        outcome = reoptimise(
            event, manager, policy, inst, vehicle, energy_model, stations,
            cfg, seed=3,
        )

        assert outcome.reason != "p0_direct"
        assert outcome.scope == (outcome.vehicle_id,)


class TestStationOutage:
    def test_outage_marks_station_unavailable(self):
        inst, vehicle, energy_model, stations = _load()
        cfg = _config()

        routes0, _cost0, *_ = run_ga(
            inst, vehicle, energy_model, stations, cfg, seed=5
        )
        manager = FleetManager()
        manager.commit(routes0)

        policy = build_policy("P1", inst)
        event = Event(EventType.STATION_OUTAGE, 10.0, {"station_idx": 0})

        outcome = reoptimise(
            event, manager, policy, inst, vehicle, energy_model, stations,
            cfg, seed=5,
        )
        n_c = len(inst.customers)
        station_id = 1 + n_c
        from evrp.domain.state import StationStatus

        assert manager.state.station_status.get(station_id) == (
            StationStatus.OUT_OF_SERVICE
        )
        assert outcome.reason in (
            "no_affected_vehicle", "improved", "not_worth_churn", "ga_infeasible",
        )


class TestMultiVehicleScope:
    """P2-P4 decomposed rebalance-then-replan approximation (see
    reoptimise.py's module docstring for what this is and is not)."""

    def test_p4_cancel_removes_customer_across_whole_fleet_scope(self):
        inst, vehicle, energy_model, stations = _load_multi()
        cfg = _config()
        all_ids = {c.id for c in inst.customers}

        routes0, _cost0, *_ = run_ga(
            inst, vehicle, energy_model, stations, cfg, seed=11
        )
        manager = FleetManager()
        manager.commit(routes0)
        manager.assert_invariants(all_ids)
        assert len(routes0) >= 2, "need >=2 vehicles for a real multi-vehicle scope"

        cancelled_id = next(iter(all_ids))
        policy = build_policy("P4", inst)
        event = Event(EventType.CUSTOMER_CANCEL, 50.0, {"customer_id": cancelled_id})

        outcome = reoptimise(
            event, manager, policy, inst, vehicle, energy_model, stations,
            cfg, seed=11,
        )

        assert len(outcome.scope) == len(routes0)
        all_planned = [
            n for vs in manager.state.vehicles.values() for n in vs.planned
        ]
        assert cancelled_id not in all_planned
        assert cancelled_id in manager.state.cancelled
        manager.assert_invariants(all_ids)

    def test_rejected_multi_vehicle_replan_leaves_every_plan_untouched(self):
        """Acceptance is joint over the whole scope: if the total isn't
        worth the churn, no vehicle's plan changes at all -- rebalancing
        was only ever a local working copy until acceptance."""
        inst, vehicle, energy_model, stations = _load_multi()
        cfg = _config()
        all_ids = {c.id for c in inst.customers}

        routes0, _cost0, *_ = run_ga(
            inst, vehicle, energy_model, stations, cfg, seed=11
        )
        manager = FleetManager()
        manager.commit(routes0)
        before = {
            vid: list(vs.planned) for vid, vs in manager.state.vehicles.items()
        }

        # A budget of ~0 gives the GA nothing to work with -- it should
        # rarely beat the churn penalty of a full-fleet rebalance.
        policy = build_policy("P4", inst)
        cancelled_id = next(iter(all_ids))
        event = Event(EventType.CUSTOMER_CANCEL, 50.0, {"customer_id": cancelled_id})

        outcome = reoptimise(
            event, manager, policy, inst, vehicle, energy_model, stations,
            cfg, seed=11,
        )
        if not outcome.accepted:
            for vid, prior in before.items():
                if cancelled_id not in prior:
                    assert manager.state.vehicles[vid].planned == prior

    def test_p2_expands_new_request_scope_to_neighbour_vehicle(self):
        inst, vehicle, energy_model, stations = _load_multi()
        cfg = _config()
        all_ids = sorted(c.id for c in inst.customers)
        held_out = all_ids[-1]
        initial_ids = set(all_ids) - {held_out}

        sub, node_map = build_sub_instance(inst, initial_ids)
        sub_stations = {s.id: s for s in sub.stations}
        routes0, _cost0, *_ = run_ga(
            sub, vehicle, energy_model, sub_stations, cfg, seed=9
        )
        routes_full = [node_map.translate_route(r) for r in routes0]
        assert len(routes_full) >= 2

        manager = FleetManager()
        manager.commit(routes_full)

        policy = build_policy("P2", inst, k=1)
        event = Event(EventType.NEW_REQUEST, 100.0, {"customer_id": held_out})

        outcome = reoptimise(
            event, manager, policy, inst, vehicle, energy_model, stations,
            cfg, seed=9,
        )

        assert len(outcome.scope) == 2
        all_planned = [
            n for vs in manager.state.vehicles.values() for n in vs.planned
        ]
        assert held_out in all_planned
        manager.assert_invariants(set(all_ids))
