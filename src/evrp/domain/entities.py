"""Problem entities: Customer, Station, Vehicle, Arc."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class LatLon:
    """Geographic coordinate."""
    lat: float
    lon: float


@dataclass
class Customer:
    """A demand node."""
    id: int
    demand_kg: float
    service_time_s: float
    tw_start: float
    tw_end: float
    coords: LatLon


@dataclass
class Station:
    """A charging station node."""
    id: int
    coords: LatLon
    power_kw: float


@dataclass
class Vehicle:
    """Vehicle specification — the source of truth for capacity and SoC parameters."""
    id: int
    capacity_kwh: float
    payload_max_kg: float
    soc_min_frac: float
    soc_max_frac: float
    soc_init_frac: float
    soc_end_frac: float


# Arc is a lightweight view over the adjacency matrices on the instance.
# The evaluation hot path uses np.ndarray matrices directly (docs/07 §7.1,
# correction #5). Arc is only for API boundaries and readability.
@dataclass
class Arc:
    """One directed arc between two node IDs."""
    from_node: int
    to_node: int
    distance_m: float
    duration_s: float
    elevation_delta_m: float
