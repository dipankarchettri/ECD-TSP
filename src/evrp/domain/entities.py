"""Problem entities: LatLon, Customer, Station, Vehicle, Depot, Instance."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class LatLon:
    """Geographic coordinate."""
    lat: float
    lon: float


@dataclass(frozen=True)
class Customer:
    """A demand node."""
    id: int
    demand_kg: float
    service_time_s: float
    tw_start: float
    tw_end: float
    coords: LatLon


@dataclass(frozen=True)
class Station:
    """A charging station node."""
    id: int
    coords: LatLon
    power_kw: float


@dataclass(frozen=True)
class Vehicle:
    """Vehicle specification — the source of truth for capacity and SoC parameters."""
    id: int
    capacity_kwh: float
    payload_max_kg: float
    soc_min_frac: float
    soc_max_frac: float
    soc_init_frac: float
    soc_end_frac: float


@dataclass(frozen=True)
class Arc:
    """One directed arc between two node IDs."""
    from_node: int
    to_node: int
    distance_m: float
    duration_s: float
    elevation_delta_m: float


@dataclass(frozen=True)
class Depot:
    """Single depot — always node 0."""
    coords: LatLon
    tw_start_s: float
    tw_end_s: float


# ------------------------------------------------------------------ #
# Instance — eq=False because it contains ndarrays.
# Use the explicit equals() method for comparisons.
# ------------------------------------------------------------------ #

@dataclass(eq=False)
class Instance:
    """A complete problem instance.

    Node indexing: depot=0, customers 1..N_c, stations N_c+1..N-1.
    All (N,N) matrices are indexed by node ID.

    elevation_m is always present (N-vector, per-node elevation).
    elevation_delta_m is only present in profile mode (N×N, signed arc deltas).
    """
    metadata: dict
    depot: Depot
    customers: tuple[Customer, ...]
    stations: tuple[Station, ...]
    vehicles: tuple[Vehicle, ...]
    distance_m: np.ndarray
    duration_s: np.ndarray
    elevation_m: np.ndarray
    elevation_delta_m: np.ndarray | None
    temperature_c: np.ndarray | None
    temperature_start_hour: int | None = None

    def __post_init__(self):
        n = 1 + len(self.customers) + len(self.stations)
        assert self.distance_m.shape == (n, n), (
            f"distance_m shape {self.distance_m.shape} != ({n},{n})"
        )
        assert self.duration_s.shape == (n, n)
        assert len(self.elevation_m) == n
        if self.elevation_delta_m is not None:
            assert self.elevation_delta_m.shape == (n, n)
        # Freeze arrays — instance is conceptually immutable
        self.distance_m.flags.writeable = False
        self.duration_s.flags.writeable = False
        self.elevation_m.flags.writeable = False
        if self.elevation_delta_m is not None:
            self.elevation_delta_m.flags.writeable = False
        if self.temperature_c is not None:
            self.temperature_c.flags.writeable = False

    # ------------------------------------------------------------------ #
    # Equality — np.ndarray __eq__ returns element-wise, not bool.
    # ------------------------------------------------------------------ #

    def equals(self, other: object) -> bool:
        if not isinstance(other, Instance):
            return NotImplemented
        if self.metadata != other.metadata:
            return False
        if self.depot != other.depot:
            return False
        if self.customers != other.customers:
            return False
        if self.stations != other.stations:
            return False
        if self.vehicles != other.vehicles:
            return False
        if not np.array_equal(self.distance_m, other.distance_m):
            return False
        if not np.array_equal(self.duration_s, other.duration_s):
            return False
        if not np.array_equal(self.elevation_m, other.elevation_m):
            return False
        if self.elevation_delta_m is None or other.elevation_delta_m is None:
            if self.elevation_delta_m is not other.elevation_delta_m:
                return False
        elif not np.array_equal(self.elevation_delta_m, other.elevation_delta_m):
            return False
        if self.temperature_c is None or other.temperature_c is None:
            if self.temperature_c is not other.temperature_c:
                return False
        elif not np.array_equal(self.temperature_c, other.temperature_c):
            return False
        return True

    # ------------------------------------------------------------------ #
    # Serialization — JSON for entities, .npz sidecar for arrays.
    # ------------------------------------------------------------------ #

    def to_json(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        stem = path.stem
        sidecar = path.with_suffix(".npz")

        payload = {
            "metadata": self.metadata,
            "depot": _depot_to_dict(self.depot),
            "customers": [_customer_to_dict(c) for c in self.customers],
            "stations": [_station_to_dict(s) for s in self.stations],
            "vehicles": [_vehicle_to_dict(v) for v in self.vehicles],
            "__array_file__": sidecar.name,
        }
        path.write_text(json.dumps(payload, indent=2))

        save = {}
        for name, arr in [
            ("distance_m", self.distance_m),
            ("duration_s", self.duration_s),
            ("elevation_m", self.elevation_m),
            ("elevation_delta_m", self.elevation_delta_m),
            ("temperature_c", self.temperature_c),
        ]:
            if arr is not None:
                save[name] = arr
        np.savez_compressed(sidecar, **save)
        return path

    @classmethod
    def from_json(cls, path: str | Path) -> Instance:
        path = Path(path)
        payload = json.loads(path.read_text())
        sidecar_name = payload["__array_file__"]
        npz_path = path.with_name(sidecar_name)
        data = np.load(npz_path)

        depot = _depot_from_dict(payload["depot"])
        customers = tuple(_customer_from_dict(c) for c in payload["customers"])
        stations = tuple(_station_from_dict(s) for s in payload["stations"])
        vehicles = tuple(_vehicle_from_dict(v) for v in payload["vehicles"])

        n = 1 + len(customers) + len(stations)
        assert data["distance_m"].shape == (n, n), (
            f"distance_m shape mismatch: {data['distance_m'].shape} vs ({n},{n})"
        )

        def _arr(name):
            return data.get(name)

        return cls(
            metadata=payload["metadata"],
            depot=depot,
            customers=customers,
            stations=stations,
            vehicles=vehicles,
            distance_m=data["distance_m"].copy(),
            duration_s=data["duration_s"].copy(),
            elevation_m=data["elevation_m"].copy(),
            elevation_delta_m=_arr("elevation_delta_m"),
            temperature_c=_arr("temperature_c"),
            temperature_start_hour=payload["metadata"].get("temperature_start_hour"),
        )

    def save_filename(self) -> str:
        """Encode degraded-mode flags in filename so approximations are visible."""
        parts = [f"n{len(self.customers)}"]
        src = self.metadata.get("station_source", "unknown")
        prov = self.metadata.get("routing_provider", "unknown")
        if prov != "osrm":
            parts.append(prov)
        if self.metadata.get("elevation_mode") == "none":
            parts.append("noelev")
        parts.append(f"seed{self.metadata.get('seed', '?')}")
        bbox = self.metadata.get("bbox", {})
        city = bbox.get("name", "instance")
        return f"{city}_{'_'.join(parts)}.json"


# ------------------------------------------------------------------ #
# Dict helpers — entities <-> plain dicts for JSON serialization.
# ------------------------------------------------------------------ #


def _latlon_to_dict(ll: LatLon) -> dict:
    return {"lat": ll.lat, "lon": ll.lon}


def _latlon_from_dict(d: dict) -> LatLon:
    return LatLon(d["lat"], d["lon"])


def _depot_to_dict(d: Depot) -> dict:
    return {"coords": _latlon_to_dict(d.coords), "tw_start_s": d.tw_start_s, "tw_end_s": d.tw_end_s}


def _depot_from_dict(d: dict) -> Depot:
    return Depot(coords=_latlon_from_dict(d["coords"]), tw_start_s=d["tw_start_s"], tw_end_s=d["tw_end_s"])


def _customer_to_dict(c: Customer) -> dict:
    return {
        "id": c.id,
        "demand_kg": c.demand_kg,
        "service_time_s": c.service_time_s,
        "tw_start": c.tw_start,
        "tw_end": c.tw_end,
        "coords": _latlon_to_dict(c.coords),
    }


def _customer_from_dict(d: dict) -> Customer:
    return Customer(
        id=d["id"],
        demand_kg=d["demand_kg"],
        service_time_s=d["service_time_s"],
        tw_start=d["tw_start"],
        tw_end=d["tw_end"],
        coords=_latlon_from_dict(d["coords"]),
    )


def _station_to_dict(s: Station) -> dict:
    return {"id": s.id, "coords": _latlon_to_dict(s.coords), "power_kw": s.power_kw}


def _station_from_dict(d: dict) -> Station:
    return Station(id=d["id"], coords=_latlon_from_dict(d["coords"]), power_kw=d["power_kw"])


def _vehicle_to_dict(v: Vehicle) -> dict:
    return {
        "id": v.id,
        "capacity_kwh": v.capacity_kwh,
        "payload_max_kg": v.payload_max_kg,
        "soc_min_frac": v.soc_min_frac,
        "soc_max_frac": v.soc_max_frac,
        "soc_init_frac": v.soc_init_frac,
        "soc_end_frac": v.soc_end_frac,
    }


def _vehicle_from_dict(d: dict) -> Vehicle:
    return Vehicle(
        id=d["id"],
        capacity_kwh=d["capacity_kwh"],
        payload_max_kg=d["payload_max_kg"],
        soc_min_frac=d["soc_min_frac"],
        soc_max_frac=d["soc_max_frac"],
        soc_init_frac=d["soc_init_frac"],
        soc_end_frac=d["soc_end_frac"],
    )
