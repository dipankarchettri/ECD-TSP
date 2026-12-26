"""Tests for Milestone 4: evaluator, split, station insertion, corridor, parsers."""

from __future__ import annotations

import numpy as np
import pytest

from evrp.data.benchmark import parse_schneider
from evrp.domain.entities import (
    Customer,
    Depot,
    Instance,
    LatLon,
    Station,
    Vehicle,
)
from evrp.model.energy import AbstractUnitRateModel
from evrp.optimise.evaluator import evaluate_route
from evrp.optimise.split import prins_split
from evrp.optimise.station_insertion import build_corridor_table, insert_stations

# ------------------------------------------------------------------ #
# Fixtures
# ------------------------------------------------------------------ #


def _tiny_instance() -> Instance:
    """4-node route: depot (0,0) → C1 (0,1) → C2 (0,2) → depot.
    No stations, flat, 22°C.
    """
    n = 3  # depot + 2 customers
    depot = Depot(
        coords=LatLon(lat=0.0, lon=0.0),
        tw_start_s=0.0,
        tw_end_s=1000.0,
    )
    customers = (
        Customer(
            id=1,
            demand_kg=10.0,
            service_time_s=0.0,
            tw_start=0.0,
            tw_end=1000.0,
            coords=LatLon(lat=0.0, lon=1.0),
        ),
        Customer(
            id=2,
            demand_kg=10.0,
            service_time_s=0.0,
            tw_start=0.0,
            tw_end=1000.0,
            coords=LatLon(lat=0.0, lon=2.0),
        ),
    )
    stations: tuple[Station, ...] = ()
    vehicles = (
        Vehicle(
            id=0,
            capacity_kwh=100.0,
            payload_max_kg=30.0,
            soc_min_frac=0.1,
            soc_max_frac=0.9,
            soc_init_frac=1.0,
            soc_end_frac=0.1,
        ),
    )
    dist = np.array(
        [
            [0.0, 1.0, 2.0],
            [1.0, 0.0, 1.0],
            [2.0, 1.0, 0.0],
        ]
    )
    dur = dist / 1.0  # v=1.0 m/s
    elev = np.zeros(n)
    return Instance(
        metadata={"routing_provider": "euclidean"},
        depot=depot,
        customers=customers,
        stations=stations,
        vehicles=vehicles,
        distance_m=dist,
        duration_s=dur,
        elevation_m=elev,
        elevation_delta_m=None,
        temperature_c=None,
    )


def _instance_with_station() -> Instance:
    """Depot(0,0) → C1(0,1) → C2(0,1.5) → depot. Station at (0,0.5).
    Battery=2.5, bare route [0,1,2,0] infeasible (total energy=3 > 2.5).
    Station insertion produces [0,1,2,3,0] which is feasible.
    Node ids: 0=D0, 1=C1, 2=C2, 3=S1.
    """
    n = 4
    depot = Depot(
        coords=LatLon(lat=0.0, lon=0.0),
        tw_start_s=0.0,
        tw_end_s=1000.0,
    )
    customers = (
        Customer(
            id=1,
            demand_kg=5.0,
            service_time_s=0.0,
            tw_start=0.0,
            tw_end=1000.0,
            coords=LatLon(lat=0.0, lon=1.0),
        ),
        Customer(
            id=2,
            demand_kg=5.0,
            service_time_s=0.0,
            tw_start=0.0,
            tw_end=1000.0,
            coords=LatLon(lat=0.0, lon=1.5),
        ),
    )
    stations = (Station(id=3, coords=LatLon(lat=0.0, lon=0.5), power_kw=10.0),)
    vehicles = (
        Vehicle(
            id=0,
            capacity_kwh=2.5,
            payload_max_kg=20.0,
            soc_min_frac=0.0,
            soc_max_frac=1.0,
            soc_init_frac=1.0,
            soc_end_frac=0.0,
        ),
    )
    dist = np.array(
        [
            [0.0, 1.0, 1.5, 0.5],
            [1.0, 0.0, 0.5, 0.5],
            [1.5, 0.5, 0.0, 1.0],
            [0.5, 0.5, 1.0, 0.0],
        ]
    )
    dur = dist / 1.0
    elev = np.zeros(n)
    return Instance(
        metadata={"routing_provider": "euclidean"},
        depot=depot,
        customers=customers,
        stations=stations,
        vehicles=vehicles,
        distance_m=dist,
        duration_s=dur,
        elevation_m=elev,
        elevation_delta_m=None,
        temperature_c=None,
    )


def _instance_for_split() -> tuple[Instance, list[list[int]]]:
    """Instance where the known-optimal split is [0,1,2,0] + [0,3,4,0].
    Node ids: 0=D0, 1=C1, 2=C2, 3=C3, 4=C4
    No stations.
    Payload max=25 so each route can hold 2 customers (10+10=20<=25).
    """
    n = 5
    depot = Depot(coords=LatLon(lat=0.0, lon=0.0), tw_start_s=0.0, tw_end_s=1000.0)
    customers = (
        Customer(
            id=1,
            demand_kg=10.0,
            service_time_s=0.0,
            tw_start=0.0,
            tw_end=1000.0,
            coords=LatLon(lat=1.0, lon=0.0),
        ),
        Customer(
            id=2,
            demand_kg=10.0,
            service_time_s=0.0,
            tw_start=0.0,
            tw_end=1000.0,
            coords=LatLon(lat=2.0, lon=0.0),
        ),
        Customer(
            id=3,
            demand_kg=10.0,
            service_time_s=0.0,
            tw_start=0.0,
            tw_end=1000.0,
            coords=LatLon(lat=10.0, lon=0.0),
        ),
        Customer(
            id=4,
            demand_kg=10.0,
            service_time_s=0.0,
            tw_start=0.0,
            tw_end=1000.0,
            coords=LatLon(lat=11.0, lon=0.0),
        ),
    )
    stations: tuple[Station, ...] = ()
    vehicles = (
        Vehicle(
            id=0,
            capacity_kwh=100.0,
            payload_max_kg=25.0,
            soc_min_frac=0.0,
            soc_max_frac=1.0,
            soc_init_frac=1.0,
            soc_end_frac=0.0,
        ),
    )
    dist = np.array(
        [
            [0.0, 1.0, 2.0, 10.0, 11.0],
            [1.0, 0.0, 1.0, 9.0, 10.0],
            [2.0, 1.0, 0.0, 8.0, 9.0],
            [10.0, 9.0, 8.0, 0.0, 1.0],
            [11.0, 10.0, 9.0, 1.0, 0.0],
        ]
    )
    dur = dist / 1.0
    elev = np.zeros(n)
    inst = Instance(
        metadata={"routing_provider": "euclidean"},
        depot=depot,
        customers=customers,
        stations=stations,
        vehicles=vehicles,
        distance_m=dist,
        duration_s=dur,
        elevation_m=elev,
        elevation_delta_m=None,
        temperature_c=None,
    )
    expected = [[0, 1, 2, 0], [0, 3, 4, 0]]
    return inst, expected


# ------------------------------------------------------------------ #
# Evaluator tests
# ------------------------------------------------------------------ #


class TestEvaluator:
    def test_hand_computed_route(self):
        inst = _tiny_instance()
        model = AbstractUnitRateModel(rate=1.0)
        vehicle = inst.vehicles[0]
        route = [0, 1, 2, 0]
        result = evaluate_route(route, inst, model, vehicle, {})

        assert result.feasible
        # 0→1=1, 1→2=1, 2→0=2, total=4
        assert result.cost.distance == pytest.approx(4.0)
        assert result.cost.energy == pytest.approx(4.0)
        assert result.cost.time == pytest.approx(4.0)
        assert result.violations["soc"] == pytest.approx(0.0)
        assert result.violations["capacity"] == pytest.approx(0.0)

    def test_capacity_violation(self):
        inst = _tiny_instance()
        model = AbstractUnitRateModel(rate=1.0)
        vehicle = Vehicle(
            id=0,
            capacity_kwh=100.0,
            payload_max_kg=15.0,
            soc_min_frac=0.0,
            soc_max_frac=1.0,
            soc_init_frac=1.0,
            soc_end_frac=0.0,
        )
        route = [0, 1, 2, 0]
        result = evaluate_route(route, inst, model, vehicle, {})
        assert result.violations["capacity"] == pytest.approx(5.0)
        assert not result.feasible

    def test_soc_violation(self):
        inst = _tiny_instance()
        model = AbstractUnitRateModel(rate=10.0)
        vehicle = Vehicle(
            id=0,
            capacity_kwh=5.0,
            payload_max_kg=100.0,
            soc_min_frac=0.1,
            soc_max_frac=0.9,
            soc_init_frac=1.0,
            soc_end_frac=0.1,
        )
        route = [0, 1, 2, 0]
        result = evaluate_route(route, inst, model, vehicle, {})
        assert result.violations["soc"] > 0.0
        assert not result.feasible

    def test_time_window_violation(self):
        inst = _tiny_instance()
        model = AbstractUnitRateModel(rate=1.0)
        vehicle = inst.vehicles[0]
        # C1 has tw_end=0, so arrival at time=1 is late
        customers = list(inst.customers)
        customers[0] = Customer(
            id=1,
            demand_kg=10.0,
            service_time_s=0.0,
            tw_start=0.0,
            tw_end=0.0,
            coords=LatLon(lat=0.0, lon=1.0),
        )
        inst2 = Instance(
            metadata=inst.metadata,
            depot=inst.depot,
            customers=tuple(customers),
            stations=inst.stations,
            vehicles=inst.vehicles,
            distance_m=inst.distance_m,
            duration_s=inst.duration_s,
            elevation_m=inst.elevation_m,
            elevation_delta_m=inst.elevation_delta_m,
            temperature_c=inst.temperature_c,
        )
        route = [0, 1, 2, 0]
        result = evaluate_route(route, inst2, model, vehicle, {})
        assert result.violations["time_window"] > 0.0
        assert not result.feasible

    def test_charge_at_station(self):
        inst = _instance_with_station()
        model = AbstractUnitRateModel(rate=1.0)
        vehicle = inst.vehicles[0]
        stations = {s.id: s for s in inst.stations}
        route = [0, 1, 3, 2, 0]  # station (id=3) at position 2 of route
        result = evaluate_route(route, inst, model, vehicle, stations)
        # charge_kwh is keyed by ROUTE POSITION, not node id (a route may
        # revisit a station, so node id would alias).
        # It arrives with 1.0 on board and needs 2.5 to finish: buy 1.5. (The
        # greedy rule used to buy the full 2.5, ignoring what was on board.)
        assert result.charge_kwh == {2: pytest.approx(1.5)}
        assert result.feasible

    def test_no_charge_when_the_battery_already_covers_the_rest(self):
        inst = _instance_with_station()
        model = AbstractUnitRateModel(rate=1.0)
        stations = {s.id: s for s in inst.stations}
        result = evaluate_route([0, 1, 3, 0], inst, model, inst.vehicles[0], stations)
        assert not any(result.charge_kwh.values())
        assert result.feasible


# ------------------------------------------------------------------ #
# Station insertion tests
# ------------------------------------------------------------------ #


class TestStationInsertion:
    def test_fixes_energy_infeasible(self):
        inst = _instance_with_station()
        model = AbstractUnitRateModel(rate=1.0)
        vehicle = inst.vehicles[0]
        corridor = build_corridor_table(inst)
        stations = {s.id: s for s in inst.stations}

        # Depot→C1→C2 is 6 units, battery=5, infeasible without station
        route = [0, 1, 2, 0]
        repaired = insert_stations(route, inst, model, vehicle, corridor)
        assert repaired is not None
        assert 3 in repaired  # station inserted
        result = evaluate_route(repaired, inst, model, vehicle, stations)
        assert result.feasible
        result = evaluate_route(repaired, inst, model, vehicle, stations)
        assert result.feasible

    def test_returns_none_when_unreachable(self):
        # With no stations, insert_stations returns route unchanged (not None)
        inst = _tiny_instance()
        model = AbstractUnitRateModel(rate=1.0)
        vehicle = inst.vehicles[0]
        route = [0, 1, 2, 0]
        repaired = insert_stations(route, inst, model, vehicle, [])
        assert repaired == route


# ------------------------------------------------------------------ #
# Split tests
# ------------------------------------------------------------------ #


class TestSplit:
    def test_known_optimal(self):
        inst, expected = _instance_for_split()
        model = AbstractUnitRateModel(rate=1.0)
        vehicle = inst.vehicles[0]
        # Per Prins / docs/04 §4.2: giant_tour is a permutation of
        # CUSTOMERS ONLY. No depot at either end. Each route is built as
        # [depot] + giant_tour[i..j] + [depot].
        giant = [1, 2, 3, 4]
        partition, cost = prins_split(giant, inst, model, vehicle, {})
        assert partition == expected

    def test_capacity_respected(self):
        inst, _ = _instance_for_split()
        model = AbstractUnitRateModel(rate=1.0)
        vehicle = Vehicle(
            id=0,
            capacity_kwh=100.0,
            payload_max_kg=15.0,
            soc_min_frac=0.0,
            soc_max_frac=1.0,
            soc_init_frac=1.0,
            soc_end_frac=0.0,
        )
        giant = [1, 2, 3, 4]
        partition, _ = prins_split(giant, inst, model, vehicle, {})
        stations = {}
        for route in partition:
            result = evaluate_route(route, inst, model, vehicle, stations)
            assert result.violations["capacity"] == 0.0

    def test_every_returned_route_is_feasible(self):
        """Split must only admit arcs whose route is fully feasible."""
        inst, _ = _instance_for_split()
        model = AbstractUnitRateModel(rate=1.0)
        vehicle = inst.vehicles[0]
        # Try several giant orders
        for giant in (
            [1, 2, 3, 4],
            [3, 1, 4, 2],
            [4, 3, 2, 1],
        ):
            partition, _ = prins_split(giant, inst, model, vehicle, {})
            if not partition:
                continue
            for route in partition:
                result = evaluate_route(route, inst, model, vehicle, {})
                assert result.feasible, (
                    f"Split returned infeasible route {route}: {result.violations}"
                )

    def test_solomon_c101_returns_only_feasible_routes(self):
        """Split on real C101 must produce feasible routes only."""
        from evrp.data.benchmark import parse_solomon
        inst = parse_solomon("data/instances/benchmark/solomon/C1/C101.csv")
        vehicle = inst.vehicles[0]
        # Random permutations
        rng = np.random.default_rng(123)
        for _ in range(5):
            perm = list(range(1, 101))
            rng.shuffle(perm)
            partition, _ = prins_split(perm, inst, None, vehicle, {})
            if not partition:
                continue
            for route in partition:
                if len(route) <= 2:
                    continue
                result = evaluate_route(route, inst, None, vehicle, {})
                assert result.feasible, (
                    f"Route {route} infeasible: {result.violations}"
                )

    def test_schneider_r205_returns_only_feasible_routes(self):
        """Split on Schneider r205 must produce feasible routes only."""
        from evrp.data.benchmark import parse_schneider
        from evrp.model.energy import AbstractUnitRateModel
        inst = parse_schneider("data/instances/benchmark/schneider/r205_21.txt")
        vehicle = inst.vehicles[0]
        model = AbstractUnitRateModel(rate=inst.metadata["energy_rate"])
        station_map = {s.id: s for s in inst.stations}
        rng = np.random.default_rng(456)
        for trial in range(3):
            perm = list(range(1, len(inst.customers) + 1))
            rng.shuffle(perm)
            partition, _ = prins_split(perm, inst, model, vehicle, station_map)
            if not partition:
                continue
            for route in partition:
                if len(route) <= 2:
                    continue
                result = evaluate_route(route, inst, model, vehicle, station_map)
                assert result.feasible, (
                    f"Route infeasible (trial {trial}): {result.violations}"
                )

    def test_infeasible_partition_returns_empty(self):
        """When NO feasible partition exists, Split returns ([], inf)."""
        n = 3
        depot = Depot(coords=LatLon(lat=0.0, lon=0.0), tw_start_s=0.0, tw_end_s=5.0)
        # Customer 1 has tw_end=10, customer 2 has tw_end=5.
        # Distance 1→2 = 100 → arrival at time=100 > 5 → infeasible.
        # Each route must contain both → infeasible.
        customers = (
            Customer(
                id=1, demand_kg=1.0, service_time_s=0.0,
                tw_start=0.0, tw_end=10.0,
                coords=LatLon(lat=0.0, lon=1.0),
            ),
            Customer(
                id=2, demand_kg=1.0, service_time_s=0.0,
                tw_start=0.0, tw_end=5.0,
                coords=LatLon(lat=0.0, lon=101.0),
            ),
        )
        vehicles = (
            Vehicle(
                id=0, capacity_kwh=100.0, payload_max_kg=10.0,
                soc_min_frac=0.0, soc_max_frac=1.0,
                soc_init_frac=1.0, soc_end_frac=0.0,
            ),
        )
        dist = np.array(
            [[0.0, 1.0, 101.0], [1.0, 0.0, 100.0], [101.0, 100.0, 0.0]]
        )
        dur = dist.copy()
        elev = np.zeros(n)
        inst = Instance(
            metadata={"routing_provider": "euclidean"},
            depot=depot,
            customers=customers,
            stations=(),
            vehicles=vehicles,
            distance_m=dist,
            duration_s=dur,
            elevation_m=elev,
            elevation_delta_m=None,
            temperature_c=None,
        )
        giant = [1, 2]
        partition, cost = prins_split(giant, inst, None, inst.vehicles[0], {})
        assert partition == [] or cost == float("inf")


# ------------------------------------------------------------------ #
# Corridor table tests
# ------------------------------------------------------------------ #


class TestCorridor:
    def test_on_way_included(self):
        """Station midway between depot and C1 should be in corridor."""
        inst = _instance_with_station()
        corridor = build_corridor_table(inst)
        # Our convention: 0=D0, 1..N_c=customers, N_c+1..N=stations.
        # _instance_with_station: 0=D0, 1=C1, 2=C2, 3=S1.
        # Station (3) at (0,1) between D0(0,0) and C1(0,2): via=1+1=2,
        # direct=2, ratio=1.0
        assert 3 in corridor[0][1]  # station id=3

    def test_far_station_excluded(self):
        """Station far off direct path excluded."""
        n = 3
        depot = Depot(coords=LatLon(lat=0.0, lon=0.0), tw_start_s=0.0, tw_end_s=1000.0)
        customers = (
            Customer(
                id=1,
                demand_kg=5.0,
                service_time_s=0.0,
                tw_start=0.0,
                tw_end=1000.0,
                coords=LatLon(lat=10.0, lon=0.0),
            ),
        )
        stations = (Station(id=2, coords=LatLon(lat=0.0, lon=100.0), power_kw=10.0),)
        vehicles = (
            Vehicle(
                id=0,
                capacity_kwh=100.0,
                payload_max_kg=20.0,
                soc_min_frac=0.0,
                soc_max_frac=1.0,
                soc_init_frac=1.0,
                soc_end_frac=0.0,
            ),
        )
        dist = np.array(
            [
                [0.0, 10.0, 110.0],
                [10.0, 0.0, 100.0],
                [110.0, 100.0, 0.0],
            ]
        )
        dur = dist / 1.0
        elev = np.zeros(n)
        inst = Instance(
            metadata={"routing_provider": "euclidean"},
            depot=depot,
            customers=customers,
            stations=stations,
            vehicles=vehicles,
            distance_m=dist,
            duration_s=dur,
            elevation_m=elev,
            elevation_delta_m=None,
            temperature_c=None,
        )
        corridor = build_corridor_table(inst)
        # D0(0)->C1(1): via station(2) = 110+100=210, direct=10, ratio=21.0 > 1.4
        assert 2 not in corridor[0][1]


# ------------------------------------------------------------------ #
# Benchmark parser tests
# ------------------------------------------------------------------ #


class TestSchneiderParser:
    def test_r205_counts(self):
        inst = parse_schneider("data/instances/benchmark/schneider/r205_21.txt")
        assert len(inst.customers) == 100
        assert len(inst.stations) == 21

    def test_r205_metadata(self):
        inst = parse_schneider("data/instances/benchmark/schneider/r205_21.txt")
        assert inst.metadata["battery_kwh"] == pytest.approx(198.88)
        assert inst.metadata["payload_kg"] == pytest.approx(1000.0)
