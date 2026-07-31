"""Solver-specific types — thin wrappers the LP/MILP needs, not domain concepts."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from evrp.domain.entities import Vehicle


@dataclass
class Node:
    """One stop on a route, for the LP solver."""

    name: str
    is_station: bool = False
    service_time: float = 0.0
    tw_start: float = 0.0
    tw_end: float = 1e9
    power_kw: float = 0.0
    price: float = 0.0


@dataclass
class VehicleSpec:
    """Derived from Vehicle — never constructed independently.

    The LP takes a VehicleSpec.  Call VehicleSpec.from_vehicle() to create one.
    """

    capacity_kwh: float
    soc_min_frac: float
    soc_max_frac: float
    soc_init_frac: float
    soc_end_frac: float
    payload_max_kg: float = 600.0
    mass_curb_kg: float = 1600.0

    @classmethod
    def from_vehicle(cls, v: Vehicle) -> VehicleSpec:
        return cls(
            capacity_kwh=v.capacity_kwh,
            soc_min_frac=v.soc_min_frac,
            soc_max_frac=v.soc_max_frac,
            soc_init_frac=v.soc_init_frac,
            soc_end_frac=v.soc_end_frac,
            payload_max_kg=v.payload_max_kg,
        )

    @property
    def soc_min(self) -> float:
        return self.soc_min_frac * self.capacity_kwh

    @property
    def soc_max(self) -> float:
        return self.soc_max_frac * self.capacity_kwh

    @property
    def soc_init(self) -> float:
        return self.soc_init_frac * self.capacity_kwh

    @property
    def soc_end(self) -> float:
        return self.soc_end_frac * self.capacity_kwh


@dataclass
class CostWeights:
    time: float = 0.05
    degradation: float = 0.5
    penalty_late: float = 1.0
    penalty_soc: float = 500.0


@dataclass
class LPResult:
    status: str
    cost: float
    true_cost: float
    energy_purchased: np.ndarray
    soc_arrival: np.ndarray
    service_start: np.ndarray
    charge_duration: np.ndarray
    lateness: np.ndarray
    soc_shortfall: np.ndarray
    lambda_soc: np.ndarray
    feasible: bool

    def summary(self) -> str:
        return "\n".join(
            [
                f"status            : {self.status}",
                f"feasible          : {self.feasible}",
                f"cost (with pen.)  : {self.cost:,.2f}",
                f"cost (true)       : {self.true_cost:,.2f}",
                f"energy purchased  : {self.energy_purchased.sum():.2f} kWh",
                f"total charge time : {self.charge_duration.sum() / 60:.1f} min",
                f"route end time    : {self.service_start[-1] / 3600:.2f} h",
                f"total lateness    : {self.lateness.sum() / 60:.1f} min",
                f"total SoC shortfall: {self.soc_shortfall.sum():.3f} kWh",
            ]
        )
