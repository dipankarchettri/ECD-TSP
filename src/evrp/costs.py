"""Operating costs in rupees (configs/costs_inr.yaml) and how they enter the
model.

All electricity is bought somewhere. A van that starts the day charged is
refilled at the depot at night, so every kWh driven costs the depot rate and
battery wear, and a kWh taken at a public station costs the difference between
the two prices on top.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, model_validator

from evrp.config import DynamicConfig, GAConfig, ObjectiveWeights
from evrp.domain.entities import Instance
from evrp.optimise.types import CostWeights
from evrp.paths import project_root


class CostItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    value: float
    low: float
    high: float
    basis: str
    note: str

    @model_validator(mode="after")
    def _check(self):
        if not self.low <= self.value <= self.high:
            raise ValueError("value must lie between low and high")
        if self.basis not in ("source", "derived", "assumption"):
            raise ValueError(f"unknown basis {self.basis!r}")
        return self


class Costs(BaseModel):
    """Rupees; units are in the names."""

    model_config = ConfigDict(extra="forbid")

    maintenance_per_km: float
    driver_per_hour: float
    depot_energy_per_kwh: float
    public_energy_per_kwh: float
    battery_wear_per_kwh: float
    van_per_day: float
    unserved_per_order: float
    lateness_per_hour: float
    plan_change: float
    shortfall_per_kwh: float
    overload_per_kg: float

    @property
    def objective(self) -> ObjectiveWeights:
        """Per metre, per kWh driven, per second; station prices are rupees
        already (`price_stations`)."""
        return ObjectiveWeights(
            distance=self.maintenance_per_km / 1000.0,
            energy=self.depot_energy_per_kwh + self.battery_wear_per_kwh,
            time=self.driver_per_hour / 3600.0,
            battery=1.0,
        )

    def price_stations(self, instance: Instance) -> Instance:
        """The instance with every station at the public price, less the depot
        rate that each kWh driven already pays. The model adds its own
        CostWeights.degradation per kWh charged; wear is counted per kWh
        driven here, so that is taken off again."""
        extra = self.public_energy_per_kwh - self.depot_energy_per_kwh
        price = extra - CostWeights().degradation
        return dataclasses.replace(instance, stations=tuple(
            dataclasses.replace(s, price=price) for s in instance.stations))

    def ga_config(self, ga: GAConfig, vans_booked: bool) -> GAConfig:
        """`vans_booked`: the day has started, so a van costs nothing more."""
        return ga.model_copy(update=dict(
            objective=self.objective,
            c_vehicle=0.0 if vans_booked else self.van_per_day,
            unserved_penalty=self.unserved_per_order))

    def dynamic_config(self, dynamic: DynamicConfig) -> DynamicConfig:
        return dynamic.model_copy(update=dict(
            lateness_weight=self.lateness_per_hour / 3600.0,
            kappa_churn=self.plan_change,
            shortfall_weight=self.shortfall_per_kwh,
            overload_weight=self.overload_per_kg))


def load_cost_items(path: Path | None = None) -> dict[str, CostItem]:
    raw = yaml.safe_load(
        (path or project_root() / "configs/costs_inr.yaml").read_text())
    return {name: CostItem(**item) for name, item in raw.items()}


def load_costs(**overrides: float) -> Costs:
    """The values of configs/costs_inr.yaml, single ones overridden."""
    values = {name: item.value for name, item in load_cost_items().items()}
    return Costs(**{**values, **overrides})
