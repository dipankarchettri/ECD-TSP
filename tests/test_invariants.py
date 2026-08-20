"""Route-evaluation invariants that must hold regardless of milestone."""

from __future__ import annotations

import pytest

from evrp.data.benchmark import parse_schneider
from evrp.domain.entities import Vehicle
from evrp.model.energy import AbstractUnitRateModel
from evrp.optimise.evaluator import evaluate_route
from evrp.paths import project_root


def test_placeholder():
    pass


def test_route_completion_time_respects_time_windows():
    """cost.time must equal the minimum feasible completion time for the
    route's fixed node sequence: for each node, wait until its window opens
    if arriving early, nothing more.

    Regression for a real bug: the previous D/E/L forward-time-slack
    accumulator under-counted mandatory waiting once an earlier customer's
    window had already forced a wait, silently reporting a shorter route
    duration than is physically possible. Found on c101C5, route [0,2,3,0]:
    customer 2's window [176,228] forces a wait, customer 3's window
    [744,798] forces a longer one; the true minimum completion time is
    872.08s. The buggy version reported 682.16s -- 190s too fast, feasible
    or not, cost.time feeds directly into compute_routes_cost (the GA's
    actual fitness function), so this was not just a display bug.
    """
    inst = parse_schneider(
        project_root() / "data/instances/benchmark/schneider/c101C5.txt"
    )
    r = inst.metadata["consumption_rate"]
    v = inst.metadata["velocity"]
    energy_model = AbstractUnitRateModel(rate=r / (v * 3600.0))
    raw_vehicle = inst.vehicles[0]
    vehicle = Vehicle(
        id=raw_vehicle.id,
        capacity_kwh=raw_vehicle.capacity_kwh,
        payload_max_kg=raw_vehicle.payload_max_kg,
        soc_min_frac=0.15,
        soc_max_frac=1.0,
        soc_init_frac=1.0,
        soc_end_frac=0.0,
    )
    dur = inst.duration_s

    # Hand-computed earliest-feasible schedule (ground truth, independent
    # of evaluate_route): depart depot at t=0; wait at each customer until
    # its window opens if arriving early; nothing more.
    depart = 0.0
    for cust_id, tw_start, tw_end, service in [
        (2, 176.0, 228.0, 90.0),
        (3, 744.0, 798.0, 90.0),
    ]:
        arrive = depart + float(dur[0 if cust_id == 2 else 2, cust_id])
        start = max(arrive, tw_start)
        assert start <= tw_end, "hand-computed schedule must itself be feasible"
        depart = start + service
    expected_completion = depart + float(dur[3, 0])

    result = evaluate_route([0, 2, 3, 0], inst, energy_model, vehicle, {})

    assert result.feasible
    assert result.cost.penalty_tw == 0.0
    assert result.cost.time == pytest.approx(expected_completion, rel=1e-6)
