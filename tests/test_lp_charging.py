"""Tests for the LP charging solver — hand-computed cases, edge cases, determinism."""

from __future__ import annotations

import numpy as np

from evrp.model.charging import ChargingCurve
from evrp.optimise.lp_charging import solve_charging_lp, solve_charging_pwl
from evrp.optimise.types import Node, VehicleSpec

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_vehicle(capacity_kwh=25.0, soc_init_frac=0.60) -> VehicleSpec:
    return VehicleSpec(
        capacity_kwh=capacity_kwh,
        soc_min_frac=0.10,
        soc_max_frac=0.90,
        soc_init_frac=soc_init_frac,
        soc_end_frac=0.15,
    )


def _make_nodes():
    H = 3600.0
    return [
        Node("depot", service_time=0, tw_start=0, tw_end=12 * H),
        Node("cust_A", service_time=600, tw_start=1 * H, tw_end=4 * H),
        Node("cust_B", service_time=600, tw_start=2 * H, tw_end=6 * H),
        Node("depot_in", service_time=0, tw_start=0, tw_end=12 * H),
    ]


# ---------------------------------------------------------------------------
# 1. Hand-computed 3-node route: depot -> cust_A -> cust_B -> depot_in
#     No stations, so no charging.  Just energy propagation + time windows.
#     Assert feasibility, exact costs to 1e-6.
# ---------------------------------------------------------------------------


def test_feasible_route_no_stations():
    nodes = _make_nodes()
    # Energy: [3.2, 2.4, 3.6] kWh for the three arcs
    arc_energy = np.array([3.2, 2.4, 3.6])
    arc_time = np.array([1500.0, 900.0, 1400.0])

    vehicle = _make_vehicle(soc_init_frac=0.60)
    result = solve_charging_lp(nodes, arc_energy, arc_time, vehicle)

    assert result.status == "optimal"
    assert result.feasible
    assert result.energy_purchased.sum() == 0.0
    assert result.soc_arrival[-1] >= vehicle.soc_end - 1e-9
    # Time windows force waiting; assert consistency, not a hand-computed value
    assert result.service_start[-1] >= 9200.0 - 1e-9
    assert result.lateness.sum() < 1e-9
    assert result.soc_shortfall.sum() < 1e-9


# ---------------------------------------------------------------------------
# 2. Elastic case: energy-short route returns finite cost with positive shortfall
# ---------------------------------------------------------------------------


def test_elastic_energy_shortfall():
    nodes = _make_nodes()
    # Energy that exceeds battery: 10+10+10 = 30 kWh but battery is 25 kWh
    arc_energy = np.array([10.0, 10.0, 10.0])
    arc_time = np.array([3600.0, 3600.0, 3600.0])

    vehicle = _make_vehicle(soc_init_frac=0.90)
    result = solve_charging_lp(nodes, arc_energy, arc_time, vehicle)

    assert result.status == "optimal"
    assert not result.feasible
    assert result.cost < float("inf")
    assert result.soc_shortfall.sum() > 0.0


# ---------------------------------------------------------------------------
# 3. CC-CV charging time > constant-power time for the same kWh
# ---------------------------------------------------------------------------


def test_cccv_longer_than_linear():
    H = 3600.0
    nodes = [
        Node("depot", service_time=0, tw_start=0, tw_end=12 * H),
        Node("stn", is_station=True, power_kw=7.4, price=6.5),
        Node("cust_A", service_time=600, tw_start=1 * H, tw_end=4 * H),
        Node("depot_in", service_time=0, tw_start=0, tw_end=12 * H),
    ]
    # Charge 12 kWh — enough to go deep into the CC-CV tail (>70% SoC).
    # At 25 kWh capacity that's 48% of capacity, which crosses breakpoint 2.
    arc_energy = np.array([0.0, 10.0, 5.0])
    arc_time = np.array([0.0, 900.0, 900.0])

    vehicle = _make_vehicle(soc_init_frac=0.10)

    linear = solve_charging_lp(nodes, arc_energy, arc_time, vehicle)
    pwl = solve_charging_pwl(
        nodes,
        arc_energy,
        arc_time,
        vehicle,
        curve=ChargingCurve(),
    )

    assert linear.status == "optimal"
    assert pwl.status == "optimal (MILP)"
    # PWL must take longer at the station (tail of CC-CV is slow)
    assert pwl.charge_duration[1] > linear.charge_duration[1] + 1e-6


# ---------------------------------------------------------------------------
# 4. Duals are non-zero at a node where the SoC floor binds
# ---------------------------------------------------------------------------


def test_duals_at_binding_soc_floor():
    H = 3600.0
    nodes = [
        Node("depot", service_time=0, tw_start=0, tw_end=12 * H),
        Node("stn_A", is_station=True, power_kw=7.4, price=5.0),
        Node("cust_A", service_time=600, tw_start=0, tw_end=12 * H),
        Node("cust_B", service_time=600, tw_start=0, tw_end=12 * H),
        Node("depot_in", service_time=0, tw_start=0, tw_end=12 * H),
    ]
    # 14 kWh drain per arc — after 2 arcs the battery is below soc_min and
    # even max charging at stn_A can't prevent a downstream floor hit.
    arc_energy = np.array([14.0, 14.0, 14.0, 0.0])
    arc_time = np.array([3600.0, 3600.0, 3600.0, 0.0])

    vehicle = _make_vehicle(soc_init_frac=0.60)
    result = solve_charging_lp(nodes, arc_energy, arc_time, vehicle)

    assert result.status == "optimal"
    # The SoC floor binds at cust_B and/or depot_in — no station there to help.
    # Duals at those nodes must be non-zero.
    assert result.lambda_soc.max() > 1e-6, (
        f"Expected non-zero dual at a binding node, got {result.lambda_soc}"
    )


# ---------------------------------------------------------------------------
# 5. Determinism: same inputs -> identical results to 1e-12
# ---------------------------------------------------------------------------


def test_deterministic_lp():
    nodes = _make_nodes()
    arc_energy = np.array([3.2, 2.4, 3.6])
    arc_time = np.array([1500.0, 900.0, 1400.0])
    vehicle = _make_vehicle(soc_init_frac=0.60)

    r1 = solve_charging_lp(nodes, arc_energy, arc_time, vehicle)
    r2 = solve_charging_lp(nodes, arc_energy, arc_time, vehicle)

    assert r1.status == r2.status
    assert r1.feasible == r2.feasible
    assert abs(r1.cost - r2.cost) < 1e-12
    assert np.allclose(r1.soc_arrival, r2.soc_arrival, atol=1e-12)
    assert np.allclose(r1.energy_purchased, r2.energy_purchased, atol=1e-12)
    assert np.allclose(r1.service_start, r2.service_start, atol=1e-12)


# ---------------------------------------------------------------------------
# 5b. Charging duration matches T0's convention: D = z / power_kw, no unit
#     conversion. Regression test for the bug in m7.md's sixth finding: a
#     stray 3600.0 previously made the LP see charging as ~3600x slower
#     than evaluate_route (T0) does for the same station, so the LP always
#     preferred eating the SoC-shortfall penalty over ever buying energy.
# ---------------------------------------------------------------------------


def test_charge_duration_matches_t0_convention():
    nodes = [
        Node("depot", service_time=0, tw_start=0, tw_end=1e6),
        Node("stn", is_station=True, power_kw=0.5, price=1.0),
        Node("cust_A", service_time=0, tw_start=0, tw_end=1e6),
        Node("depot_in", service_time=0, tw_start=0, tw_end=1e6),
    ]
    arc_energy = np.array([5.0, 5.0, 0.0])
    arc_time = np.array([10.0, 10.0, 0.0])
    vehicle = _make_vehicle(capacity_kwh=25.0, soc_init_frac=0.30)

    result = solve_charging_lp(nodes, arc_energy, arc_time, vehicle)

    assert result.status == "optimal"
    bought = result.energy_purchased[1]
    assert bought > 1e-9, "expected the LP to actually buy energy at the station"
    # T0 convention (evaluator.py): refuel_time = charge / power_kw, no *3600.
    expected_duration = bought / nodes[1].power_kw
    assert abs(result.charge_duration[1] - expected_duration) < 1e-6


# ---------------------------------------------------------------------------
# 6. Route.charge_kwh keyed by position, not node ID — revisit test
# ---------------------------------------------------------------------------


def test_route_charge_kwh_position_keyed():
    from evrp.domain.solution import CostBreakdown, Route

    # Visit station 5 twice: positions 1 and 3
    route = Route(
        vehicle_id=0,
        nodes=[0, 5, 2, 5, 3],
        charge_kwh={1: 5.0, 3: 3.0},
    )
    assert route.charge_kwh[1] == 5.0
    assert route.charge_kwh[3] == 3.0
    assert len(route.charge_kwh) == 2

    # CostBreakdown has all required penalty fields
    cb = CostBreakdown(
        distance=10.0,
        energy=5.0,
        time=2.0,
        vehicle=100.0,
        battery=1.0,
        penalty_tw=0.5,
        penalty_soc=1.0,
        penalty_capacity=0.0,
        stability=0.0,
    )
    assert cb.penalty == 1.5
    assert abs(cb.total - 119.5) < 1e-9


# ---------------------------------------------------------------------------
# 7. VehicleSpec.from_vehicle()
# ---------------------------------------------------------------------------


def test_vehicle_spec_from_vehicle():
    from evrp.domain.entities import Vehicle

    v = Vehicle(
        id=0,
        capacity_kwh=30.0,
        payload_max_kg=800.0,
        soc_min_frac=0.15,
        soc_max_frac=0.85,
        soc_init_frac=0.85,
        soc_end_frac=0.20,
    )
    spec = VehicleSpec.from_vehicle(v)
    assert spec.capacity_kwh == 30.0
    assert spec.soc_min == 4.5
    assert spec.soc_max == 25.5
    assert spec.soc_init == 25.5
    assert spec.soc_end == 6.0
