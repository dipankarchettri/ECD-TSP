"""Config loading with pydantic — a typo is a startup error, not a silent default."""
from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, ValidationError


class VehicleConfig(BaseModel):
    id: int = 0
    capacity_kwh: float
    soc_min_frac: float
    soc_max_frac: float
    soc_init_frac: float
    soc_end_frac: float
    payload_max_kg: float
    mass_curb_kg: float
    rolling_resistance: float
    drag_coefficient: float
    frontal_area_m2: float
    eta_drivetrain: float
    eta_inverter: float
    eta_regen: float
    aux_power_kw: float
    hvac_kw_per_degc: float
    comfort_temp_c: float
    regen_power_max_kw: float


class CostConfig(BaseModel):
    distance: float
    energy: float
    time: float
    vehicle: float
    battery: float
    penalty_late: float
    penalty_soc: float
    penalty_capacity: float = 0.0
    stability: float = 0.0


class SolverConfig(BaseModel):
    lp_time_limit_s: float = 5.0
    charging_model: str = "linear"


class GAConfig(BaseModel):
    population_size: int
    generations: int
    crossover_rate: float = 0.8
    mutation_rate: float = 0.2
    elite_count: int = 10
    local_search_rate: float = 0.3
    seed: int = 42


class SimulatorConfig(BaseModel):
    horizon_s: float
    new_request_rate: float
    breakdown_rate: float
    station_outage_rate: float
    traffic_surge_rate: float
    service_overrun_sigma: float


class TopLevelConfig(BaseModel):
    vehicle: VehicleConfig
    cost: CostConfig
    solver: SolverConfig
    ga: GAConfig
    simulator: SimulatorConfig


def load_config(path: str | Path) -> TopLevelConfig:
    path = Path(path)
    raw = yaml.safe_load(path.read_text())
    try:
        return TopLevelConfig(**raw)
    except ValidationError as exc:
        raise SystemExit(f"Config validation error in {path}:\n{exc}") from exc
