"""KPI field definitions — matches the parquet schema in docs/08 §8.1."""

from __future__ import annotations

from dataclasses import dataclass

KPI_FIELDS = [
    "seed",
    "instance",
    "scenario",
    "policy",
    "total_distance_m",
    "total_energy_kwh",
    "total_time_s",
    "vehicles_used",
    "unserved_count",
    "penalty_tw",
    "penalty_soc",
    "penalty_capacity",
    "stability",
    "total_cost",
    "reoptimisation_count",
    "avg_reopt_time_s",
    "max_reopt_time_s",
]


@dataclass
class KPI:
    seed: int = 0
    instance: str = ""
    scenario: str = ""
    policy: str = ""
    total_distance_m: float = 0.0
    total_energy_kwh: float = 0.0
    total_time_s: float = 0.0
    vehicles_used: int = 0
    unserved_count: int = 0
    penalty_tw: float = 0.0
    penalty_soc: float = 0.0
    penalty_capacity: float = 0.0
    stability: float = 0.0
    total_cost: float = 0.0
    reoptimisation_count: int = 0
    avg_reopt_time_s: float = 0.0
    max_reopt_time_s: float = 0.0
