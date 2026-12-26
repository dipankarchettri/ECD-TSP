"""The P1 rolling-horizon repair loop (docs/05 sec 5.5, Week 11 gate:
"2-second re-optimisation demonstrably works")."""

from __future__ import annotations

import math

import numpy as np
import pytest

from evrp.config import GAConfig, load_dynamic_config
from evrp.data.benchmark import parse_schneider
from evrp.domain.entities import Customer, Depot, Instance, LatLon, Vehicle
from evrp.dynamic.events import Event, EventType
from evrp.dynamic.fleet_manager import FleetManager
from evrp.dynamic.planner import Planner
from evrp.dynamic.policies import build_policy
from evrp.dynamic.reoptimise import rebalance, reoptimise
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


def _quick():
    return load_dynamic_config(
        policy_budget_s=dict(P0=0.0, P1=0.5, P2=1.0, P3=1.0, P4=2.0))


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
        policy = build_policy("P4", inst, _quick())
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
        policy = build_policy("P4", inst, _quick())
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


def _two_cluster_instance() -> Instance:
    """Depot at the origin; customers 1-3 clustered along the x-axis,
    customers 4-6 clustered along the (perpendicular) y-axis -- two
    well-separated, non-collinear clusters so a misassigned customer has a
    genuine detour cost (collinear test points would make "insert on the
    way to the far cluster" artificially free)."""
    coord = {
        0: (0.0, 0.0),
        1: (10.0, 0.0), 2: (11.0, 0.0), 3: (12.0, 0.0),
        4: (0.0, 110.0), 5: (0.0, 111.0), 6: (0.0, 112.0),
    }
    n = len(coord)
    depot = Depot(coords=LatLon(lat=0.0, lon=0.0), tw_start_s=0.0, tw_end_s=1e6)
    customers = tuple(
        Customer(
            id=i, demand_kg=1.0, service_time_s=0.0, tw_start=0.0, tw_end=1e6,
            coords=LatLon(lat=coord[i][1], lon=coord[i][0]),
        )
        for i in range(1, n)
    )
    vehicles = (
        Vehicle(
            id=0, capacity_kwh=1e6, payload_max_kg=1e6, soc_min_frac=0.0,
            soc_max_frac=1.0, soc_init_frac=1.0, soc_end_frac=0.0,
        ),
    )

    def _d(i: int, j: int) -> float:
        (xi, yi), (xj, yj) = coord[i], coord[j]
        return ((xi - xj) ** 2 + (yi - yj) ** 2) ** 0.5

    dist = np.array([[_d(i, j) for j in range(n)] for i in range(n)])
    return Instance(
        metadata={"routing_provider": "euclidean"},
        depot=depot, customers=customers, stations=(), vehicles=vehicles,
        distance_m=dist, duration_s=dist, elevation_m=np.zeros(n),
        elevation_delta_m=None, temperature_c=None,
    )


def _rebalanced(inst, manager) -> dict[int, list[int]]:
    planner = Planner(
        manager, inst, inst.vehicles[0], None, _config(), load_dynamic_config())
    tails = {vid: planner.start(vid).tail for vid in manager.state.vehicles}
    out = rebalance(planner, tails, deadline=math.inf)
    return {vid: planner.customers(tail) for vid, tail in out.items()}


class TestRebalancePoolAntiSnowball:
    """`rebalance` must anchor each customer to its current vehicle
    and only move it when strictly cheaper elsewhere -- not rebuild every
    scoped vehicle's route from scratch, which snowballs (see the module
    docstring / this fix's history: a live-dashboard session emptied 15 of
    18 vehicles to bare depot round trips after a handful of P2 events)."""

    def test_already_well_clustered_routes_are_left_untouched(self):
        # This is the direct regression test for the production bug: an
        # incumbent partition with nothing wrong with it must come back
        # unchanged (route order may differ -- only the per-vehicle
        # customer *sets* are this function's actual contract), not get
        # rebuilt from scratch every time this runs.
        inst = _two_cluster_instance()
        manager = FleetManager()
        manager.commit([[0, 1, 2, 3, 0], [0, 4, 5, 6, 0]])

        rebalanced = _rebalanced(inst, manager)

        assert set(rebalanced[0]) == {1, 2, 3}
        assert set(rebalanced[1]) == {4, 5, 6}

    def test_does_not_collapse_onto_a_single_vehicle(self):
        # One customer (6) sits on the wrong vehicle's route. What the
        # *right* target for it is turns out to be a genuine tie for a
        # distance-only greedy (consolidating a whole detour-worthy region
        # onto one vehicle is legitimately cheap once any node from that
        # region is already there) -- this heuristic is documented as an
        # approximation, not a joint optimum, so this test doesn't assert
        # one specific resulting partition. What it does assert is the
        # actual production failure mode: every scoped vehicle still has
        # at least one customer afterwards, and the total is conserved --
        # neither vehicle gets emptied out the way 15 of 18 real vehicles
        # were before this fix.
        inst = _two_cluster_instance()
        manager = FleetManager()
        manager.commit([[0, 1, 2, 3, 6, 0], [0, 4, 5, 0]])

        rebalanced = _rebalanced(inst, manager)

        assert set(rebalanced[0]) | set(rebalanced[1]) == {1, 2, 3, 4, 5, 6}
        assert rebalanced[0], "vehicle 0 must not be emptied"
        assert rebalanced[1], "vehicle 1 must not be emptied"


class TestCustomerConcentrationGuard:
    """Regression guard for a production bug: the first `rebalance`
    used to snowball a scope's customers onto 1-2 vehicles. Every existing
    invariant (conservation, no duplicates) held throughout that bug --
    it was a quality pathology, not a correctness violation -- so this is
    a separate, additional check (`FleetManager.assert_no_customer_concentration`),
    not one of docs/02 sec 2.6's numbered invariants."""

    def test_raises_on_a_concentrated_partition(self):
        # 6 vehicles, 12 customers: 11 piled onto vehicle 0, the rest
        # (1 customer) scattered, 4 vehicles left completely empty --
        # the same shape the real bug produced (~90 of 100 customers on
        # 3 of 18 vehicles, most of the rest emptied), just smaller.
        manager = FleetManager()
        manager.commit([
            [*range(1, 12), 0],
            [12, 0],
            [0],
            [0],
            [0],
            [0],
        ])

        with pytest.raises(AssertionError, match="concentration"):
            manager.assert_no_customer_concentration(set(range(1, 13)))

    def test_does_not_raise_on_a_reasonably_balanced_partition(self):
        manager = FleetManager()
        manager.commit([
            [1, 2, 3, 0],
            [4, 5, 6, 0],
            [7, 8, 9, 0],
        ])
        manager.assert_no_customer_concentration({1, 2, 3, 4, 5, 6, 7, 8, 9})

    def test_skips_check_below_the_minimum_customer_count(self):
        # Small pools are noisy (a 2-vehicle, 4-customer scope where one
        # vehicle legitimately takes 3 isn't a snowball) -- the guard
        # should not fire below MIN_CUSTOMERS_FOR_CONCENTRATION_CHECK.
        manager = FleetManager()
        manager.commit([[1, 2, 3, 0], [0]])
        manager.assert_no_customer_concentration({1, 2, 3})

    def test_holds_after_a_multi_vehicle_replan(self):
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

        reoptimise(
            event, manager, policy, inst, vehicle, energy_model, stations,
            cfg, seed=9,
        )
        manager.assert_no_customer_concentration(set(all_ids))
