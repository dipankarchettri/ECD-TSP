"""Config loading with pydantic — a typo is a startup error, not a silent default."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, ValidationError, model_validator

from evrp.paths import project_root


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


class ObjectiveWeights(BaseModel):
    """Weights of the variable cost terms in the GA objective (c_vehicle, the
    fixed cost per route, is separate). Applied identically by Split, local
    search and the final cost, so all three optimise the same thing."""

    distance: float = 1.0
    energy: float = 1.0
    time: float = 1.0
    battery: float = 1.0

    def apply(self, cost) -> float:
        """Weighted sum of a CostBreakdown's variable (non-penalty) terms."""
        return (
            self.distance * cost.distance + self.energy * cost.energy
            + self.time * cost.time + self.battery * cost.battery
        )


class GAConfig(BaseModel):
    """GA configuration — Milestone 5 plain GA.

    Termination is a wall-clock budget. Generations field kept as a hard
    ceiling so a hung run doesn't run forever; budget_seconds wins when
    reached first.

    `c_vehicle` is the per-vehicle cost term in fitness. For Solomon-class
    benchmarks the published objective is hierarchical (minimise vehicles
    first, then distance), so c_vehicle must be large enough that removing
    one vehicle beats any plausible distance improvement. For C101 with
    distances in the hundreds of units, c_vehicle = 1000 dominates >>100
    distance changes, giving the GA lexicographic pressure on vehicles.
    Ratio c_vehicle / max(typical distance) ≈ 1000 / 1000 ≈ 1.0 in
    dimensionless units, which is the standard trick.
    """

    population_size: int
    offspring_per_generation: int
    p_mutation: float = 0.10
    crossover_rate: float = 0.85
    tournament_size: int = 3
    elite_count: int = 1
    budget_seconds: float = 60.0
    restart_threshold: int = 2000
    max_generations: int = 100_000
    seed: int = 42
    c_vehicle: float = 1000.0
    objective: ObjectiveWeights = ObjectiveWeights()
    # Fleet-size cap. None: as many routes as pay off. With a cap, customers
    # that do not fit are left out at `unserved_penalty` each (elastic, like
    # every other constraint), which must exceed any detour worth making.
    max_vehicles: int | None = None
    unserved_penalty: float = 10_000.0
    # Route elimination (evrp.ga.fleet): exact route evaluations spent per
    # generation on trying to serve everyone with one route fewer. 0 = off.
    fleet_reduction_evals: int = 0
    # Share of offspring made by ruin-and-recreate of one parent instead of
    # crossover, removing up to ruin_max_customers. Needs local search.
    p_ruin: float = 0.0
    ruin_max_customers: int = 15
    ruin_max_evals: int = 300
    nn_seed_fraction: float = 0.25
    # Milestone 6: local search
    use_local_search: bool = False
    p_ls: float = 0.20
    # Exact route evaluations one local-search call may spend (a cap: most
    # calls reach a local optimum well before it).
    ls_max_evals: int = 20_000
    ls_neighbours: int = 20
    ls_time_share_warn: float = 0.50
    # Milestone 6: biased fitness
    use_biased_fitness: bool = False
    n_elite: int = 8
    n_close: int = 5
    # Milestone 6: sub-populations and adaptive penalties
    use_subpops_and_adaptive: bool = False
    target_feasible_frac: float = 0.20
    omega_cap: float = 500.0
    omega_tw: float = 1.0
    omega_soc: float = 500.0
    omega_min: float = 1.0
    omega_max: float = 10000.0
    penalty_adapt_interval: int = 100
    # Milestone 7: evaluation cascade
    cascade_tier: str = "t0"        # "t0" | "t1" | "t2"
    t2_interval: int = 10           # re-score elites at T2 every N gens
    # Milestone 7: dual-guided station insertion, docs/04 sec 4.7. Repairs a
    # route that is SoC-infeasible after the default min-detour insertion by
    # using LP duals (lambda_soc) to find where a station helps most, instead
    # of picking the nearest reachable one. Off by default: min-detour is
    # cheaper and dual-guided repair needs a solved LP per attempt.
    use_dual_guided_repair: bool = False


class DynamicConfig(BaseModel):
    """The dynamic layer's parameters. No defaults here: configs/dynamic.yaml
    holds and explains every value."""

    model_config = ConfigDict(extra="forbid")

    commit_horizon_s: float
    wait_first: bool
    policy_budget_s: dict[str, float]
    p2_neighbours: int
    p3_radius_km: float
    rebalance_share: float
    min_vehicle_budget_s: float
    kappa_churn: float
    lateness_weight: float
    shortfall_weight: float
    overload_weight: float
    outage_duration_s: float
    partial_breakdown_speed: float
    partial_breakdown_s: float
    surge_area_share: float
    replan_lateness_s: float
    replan_solver: Literal["decomposed", "joint"]
    joint_mean_removed: int
    joint_max_string: int
    joint_start_temperature: float
    joint_end_temperature: float
    joint_rounds: int
    joint_station_candidates: int
    joint_exact_trials: int
    must_serve_price: float


def load_dynamic_config(**overrides) -> DynamicConfig:
    """configs/dynamic.yaml, with single keys overridden."""
    raw = yaml.safe_load((project_root() / "configs/dynamic.yaml").read_text())
    return DynamicConfig(**{**raw, **overrides})


class SimulatorConfig(BaseModel):
    horizon_s: float
    # docs/05 sec 5.4 knob 1: stops reached within this long of an event are
    # frozen, on top of the current leg (always frozen).
    commit_horizon_s: float = 900.0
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
    city: str = "bengaluru"
    # OpenStreetMap extract (.osm.pbf) to take customers and OSM chargers from
    # instead of asking Overpass.
    osm_extract: str | None = None
    osrm_url: str = "http://localhost:5000"
    # Where the maps know few chargers: assume more at fuel stations of the
    # extract, drawn at random, until there are this many.
    fill_stations_to: int = 0
    fill_power_kw: float = 30.0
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
    elevation: ElevationConfig = ElevationConfig()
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
