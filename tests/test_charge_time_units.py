"""Charging time must be expressed in the instance's own time unit.

`Station.power_kw` divides kWh into *hours* for a real (SI) instance, but
`duration_s` counts seconds -- so a real instance needs a factor of 3600
wherever a charge amount becomes a dwell time. The benchmark instances are
dimensionless (Schneider's refuelling rate is already in its own time
units), which is why every charging-time site used `kwh / power_kw` with no
factor (m7.md's sixth finding). Applied to Bengaluru that made a 3 kWh
charge at 60 kW take 0.05 s instead of 3 minutes.

The convention is now explicit: `Instance.time_units_per_hour`, read from
`metadata["time_units_per_hour"]`, defaulting to 1.0 so benchmark
instances (and every existing result on them) are unchanged.
"""

from __future__ import annotations

import dataclasses

import pytest

from evrp.domain.entities import Instance
from evrp.model.energy import ConstantRateModel
from evrp.optimise.evaluator import _node_from_route, evaluate_route
from evrp.paths import project_root

BENGALURU = project_root() / "data/instances/bengaluru_n100_seed42.json"


def _with_units(inst: Instance, units: float | None) -> Instance:
    meta = {k: v for k, v in inst.metadata.items() if k != "time_units_per_hour"}
    if units is not None:
        meta["time_units_per_hour"] = units
    return dataclasses.replace(inst, metadata=meta)


def _charging_route(inst: Instance) -> list[int]:
    """Depot -> farthest station -> depot. No customer, so no time window can
    hide any of the charging dwell: completion time is travel + charge."""
    station = max(inst.stations, key=lambda s: inst.distance_m[0, s.id]).id
    return [0, station, 0]


def test_default_is_dimensionless():
    inst = Instance.from_json(BENGALURU)
    assert _with_units(inst, None).time_units_per_hour == 1.0


def test_real_instance_declares_seconds():
    assert Instance.from_json(BENGALURU).time_units_per_hour == 3600.0


def test_charge_dwell_scales_with_time_units():
    inst = Instance.from_json(BENGALURU)
    route = _charging_route(inst)
    # Small battery, so the return leg needs a charge at the station.
    vehicle = dataclasses.replace(inst.vehicles[0], capacity_kwh=5.0)
    stations = {s.id: s for s in inst.stations}
    model = ConstantRateModel(0.15)

    base = evaluate_route(route, _with_units(inst, None), model, vehicle, stations)
    si = evaluate_route(route, _with_units(inst, 3600.0), model, vehicle, stations)

    kwh = base.charge_kwh[1]
    assert kwh > 0.0, "fixture route must actually charge"
    assert si.charge_kwh[1] == pytest.approx(kwh)
    power = stations[route[1]].power_kw
    assert si.cost.time - base.cost.time == pytest.approx(kwh / power * (3600.0 - 1.0))


def test_lp_node_rate_is_per_time_unit():
    inst = _with_units(Instance.from_json(BENGALURU), 3600.0)
    route = _charging_route(inst)
    stations = {s.id: s for s in inst.stations}
    nodes = _node_from_route(route, inst, stations)
    # The LP computes dwell as z / power_kw in arc-time units, so the node
    # must carry kWh per second for an SI instance.
    assert nodes[1].power_kw == pytest.approx(stations[route[1]].power_kw / 3600.0)
