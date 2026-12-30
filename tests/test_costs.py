"""Rupee costs (configs/costs_inr.yaml) and how they enter the objective."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from evrp.config import GAConfig, load_dynamic_config
from evrp.costs import CostItem, load_cost_items, load_costs
from evrp.data.benchmark import parse_schneider
from evrp.domain.solution import CostBreakdown
from evrp.optimise.types import CostWeights


def test_every_value_has_a_range_and_a_basis():
    items = load_cost_items()
    assert items
    for item in items.values():
        assert item.low <= item.value <= item.high
        assert item.note
    with pytest.raises(ValidationError):
        CostItem(value=3.0, low=0.0, high=1.0, basis="source", note="x")


def test_a_route_is_priced_by_hand():
    costs = load_costs(
        maintenance_per_km=0.5, driver_per_hour=72.0, depot_energy_per_kwh=4.0,
        battery_wear_per_kwh=2.0)
    # 10 km, half an hour, 2 kWh driven.
    route = CostBreakdown(distance=10_000.0, energy=2.0, time=1800.0)
    assert costs.objective.apply(route) == pytest.approx(5.0 + 36.0 + 12.0)


def test_public_charging_costs_the_difference_to_the_depot():
    costs = load_costs(public_energy_per_kwh=20.0, depot_energy_per_kwh=4.5)
    inst = costs.price_stations(
        parse_schneider("data/instances/benchmark/schneider/c101C5.txt"))
    for s in inst.stations:
        assert s.price + CostWeights().degradation == pytest.approx(15.5)


def test_vans_are_paid_for_before_the_day_only():
    costs = load_costs()
    ga = GAConfig(population_size=4, offspring_per_generation=4)
    assert costs.ga_config(ga, vans_booked=False).c_vehicle == costs.van_per_day
    assert costs.ga_config(ga, vans_booked=True).c_vehicle == 0.0
    d = costs.dynamic_config(load_dynamic_config())
    assert d.lateness_weight * 3600.0 == pytest.approx(costs.lateness_per_hour)


def test_overrides_and_typos():
    assert load_costs(driver_per_hour=0.0).objective.time == 0.0
    with pytest.raises(ValidationError):
        load_costs(driver_per_our=0.0)
