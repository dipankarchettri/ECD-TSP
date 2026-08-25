"""Re-optimisation scope policies (docs/05 sec 5.4 knob 2)."""

from __future__ import annotations

from evrp.data.benchmark import parse_schneider
from evrp.domain.state import FleetState, VehicleState
from evrp.dynamic.events import Event, EventType
from evrp.dynamic.policies import affected_vehicles, build_policy

INSTANCE_PATH = "data/instances/benchmark/schneider/c101C5.txt"


def _instance():
    return parse_schneider(INSTANCE_PATH)


def _two_vehicle_state(inst) -> FleetState:
    ids = sorted(c.id for c in inst.customers)
    half = len(ids) // 2 or 1
    v0 = VehicleState(vehicle_id=0, planned=[0] + ids[:half] + [0])
    v1 = VehicleState(vehicle_id=1, planned=[0] + ids[half:] + [0])
    return FleetState(clock=0.0, vehicles={0: v0, 1: v1})


class TestAffectedVehicles:
    def test_breakdown_affects_only_that_vehicle(self):
        inst = _instance()
        state = _two_vehicle_state(inst)
        event = Event(EventType.VEHICLE_BREAKDOWN, 100.0, {"vehicle_id": 1})
        assert affected_vehicles(event, state, inst) == {1}

    def test_new_request_affects_no_vehicle_directly(self):
        inst = _instance()
        state = _two_vehicle_state(inst)
        event = Event(EventType.NEW_REQUEST, 100.0, {"coords": inst.depot.coords})
        assert affected_vehicles(event, state, inst) == set()

    def test_station_outage_affects_vehicles_with_that_stop_planned(self):
        inst = _instance()
        state = _two_vehicle_state(inst)
        station_node_id = 1 + len(inst.customers)  # first station
        state.vehicles[0].planned.insert(1, station_node_id)
        event = Event(EventType.STATION_OUTAGE, 100.0, {"station_idx": 0})
        assert affected_vehicles(event, state, inst) == {0}


class TestScopePolicies:
    def test_p0_never_calls_the_ga(self):
        inst = _instance()
        state = _two_vehicle_state(inst)
        p0 = build_policy("P0", inst)
        event = Event(EventType.VEHICLE_BREAKDOWN, 100.0, {"vehicle_id": 0})
        assert p0.scope(event, state) == set()

    def test_p1_scopes_to_affected_vehicle_only(self):
        inst = _instance()
        state = _two_vehicle_state(inst)
        p1 = build_policy("P1", inst)
        event = Event(EventType.VEHICLE_BREAKDOWN, 100.0, {"vehicle_id": 1})
        assert p1.scope(event, state) == {1}

    def test_p4_scopes_to_entire_fleet(self):
        inst = _instance()
        state = _two_vehicle_state(inst)
        p4 = build_policy("P4", inst)
        event = Event(EventType.VEHICLE_BREAKDOWN, 100.0, {"vehicle_id": 0})
        assert p4.scope(event, state) == {0, 1}

    def test_p2_expands_beyond_the_affected_vehicle(self):
        inst = _instance()
        state = _two_vehicle_state(inst)
        p2 = build_policy("P2", inst, k=1)
        event = Event(EventType.VEHICLE_BREAKDOWN, 100.0, {"vehicle_id": 0})
        scope = p2.scope(event, state)
        assert 0 in scope
        assert len(scope) == 2  # affected + k=1 neighbour, only 2 vehicles exist

    def test_budget_ordering_matches_docs_05(self):
        inst = _instance()
        event = Event(EventType.VEHICLE_BREAKDOWN, 100.0, {"vehicle_id": 0})
        budgets = [
            build_policy(name, inst).budget_seconds(event)
            for name in ("P0", "P1", "P2", "P3", "P4")
        ]
        assert budgets == sorted(budgets)

    def test_freeze_horizon_default_is_fifteen_minutes(self):
        inst = _instance()
        state = _two_vehicle_state(inst)
        p1 = build_policy("P1", inst)
        assert p1.freeze_horizon(state) == 900.0
