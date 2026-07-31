"""Config loading with pydantic — a typo is a startup error, not a silent default."""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, ValidationError, model_validator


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


class BBoxConfig(BaseModel):
    """Bounding box — always stored as (min_lat, min_lon, max_lat, max_lon)."""

    min_lat: float
    min_lon: float
    max_lat: float
    max_lon: float

    @model_validator(mode="after")
    def _check_bounds(self):
        if self.min_lat >= self.max_lat:
            raise ValueError(f"min_lat ({self.min_lat}) >= max_lat ({self.max_lat})")
        if self.min_lon >= self.max_lon:
            raise ValueError(f"min_lon ({self.min_lon}) >= max_lon ({self.max_lon})")
        return self


class DataConfig(BaseModel):
    overpass_url: str = "https://overpass-api.de/api/interpreter"
    bbox: BBoxConfig
    depot_lat: float
    depot_lon: float
    n_customers: int = 100
    station_radius_km: float = 25.0
    station_source: str = "ocm"
    merge_distance_m: float = 50.0


class ElevationConfig(BaseModel):
    mode: str = "node_delta"
    dem_dir: str = "data/raw/dem"
    smoothing_window: int = 5
    gradient_clamp_frac: float = 0.12
    elevation_band_low_m: float = 500.0
    elevation_band_high_m: float = 1500.0


class InstanceConfig(BaseModel):
    output_dir: str = "data/instances"
    seed: int = 42
    horizon_s: float = 28800.0
    weather_date: str = "2025-08-01"  # ISO date for Open-Meteo archive fetch


class TopLevelConfig(BaseModel):
    vehicle: VehicleConfig
    cost: CostConfig
    solver: SolverConfig
    ga: GAConfig
    simulator: SimulatorConfig
    data: DataConfig
    elevation: ElevationConfig
    instance: InstanceConfig


def _deep_merge(base: dict, override: dict) -> dict:
    result = dict(base)
    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = value
    return result


def load_config(path: str | Path, default: str | Path | None = None) -> TopLevelConfig:
    path = Path(path)
    raw = yaml.safe_load(path.read_text())
    if default is not None:
        base = yaml.safe_load(Path(default).read_text())
        raw = _deep_merge(base, raw)
    try:
        return TopLevelConfig(**raw)
    except ValidationError as exc:
        raise SystemExit(f"Config validation error in {path}:\n{exc}") from exc
