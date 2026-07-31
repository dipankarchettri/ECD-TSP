"""Matrix and geometry cache on disk.

Cache key = hash of ordered coordinate list + provider/profile + version.
Order matters: [A,B,C] and [C,B,A] produce different keys.
Sidecar JSON stores the coordinate list for collision detection on load.
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
from pathlib import Path

import numpy as np

from evrp.paths import data_cache_dir

logger = logging.getLogger(__name__)

CACHE_VERSION = "v6"

_MATRICES_DIR = "matrices"
_GEOMETRY_DIR = "geometry"


def _data_cache_dir() -> Path:
    return data_cache_dir()


def _make_key(coords: list, provider_profile: str) -> str:
    rounded = [(round(c.lat, 6), round(c.lon, 6)) for c in coords]
    payload = json.dumps(
        {"coords": rounded, "provider": provider_profile}, separators=(",", ":")
    )
    h = hashlib.sha256(payload.encode()).hexdigest()[:16]
    return f"{provider_profile}/{h}_{CACHE_VERSION}"


def _matrix_path(key: str) -> Path:
    safe = key.replace("/", "_")
    return _data_cache_dir() / _MATRICES_DIR / f"{safe}.npz"


def _sidecar_path(key: str) -> Path:
    safe = key.replace("/", "_")
    return _data_cache_dir() / _MATRICES_DIR / f"{safe}.json"


def _geometry_path(lat1: float, lon1: float, lat2: float, lon2: float) -> Path:
    name = f"{lat1:.6f}_{lon1:.6f}_{lat2:.6f}_{lon2:.6f}.json"
    return _data_cache_dir() / _GEOMETRY_DIR / name


class MatrixCache:
    """Wide-format matrix cache with sidecar verification."""

    def __init__(self) -> None:
        (_data_cache_dir() / _MATRICES_DIR).mkdir(parents=True, exist_ok=True)
        (_data_cache_dir() / _GEOMETRY_DIR).mkdir(parents=True, exist_ok=True)

    def make_key(self, coords: list, provider_profile: str) -> str:
        return _make_key(coords, provider_profile)

    def get(self, key: str, coords: list) -> tuple[np.ndarray, np.ndarray] | None:
        """Return (distance, duration) or None. Verifies coords match sidecar."""
        npz_path = _matrix_path(key)
        sidecar_path = _sidecar_path(key)
        if not npz_path.exists() or not sidecar_path.exists():
            return None
        try:
            with npz_path.open("rb") as fh:
                data = np.load(fh)
                distance = data["distance"].copy()
                duration = data["duration"].copy()
            sidecar = json.loads(sidecar_path.read_text())
            stored = [
                (round(c[0], 6), round(c[1], 6)) for c in sidecar["coords"]
            ]
            expected = [(round(c.lat, 6), round(c.lon, 6)) for c in coords]
            if stored != expected:
                raise ValueError(
                    f"Cache coords mismatch for key {key}. "
                    f"Stored {stored}, expected {expected}. "
                    "Bump CACHE_VERSION or clear the cache."
                )
            return distance, duration
        except ValueError:
            raise
        except (OSError, ValueError) as exc:
            logger.warning("Cache read error for %s: %s", key, exc)
            return None

    def put(
        self,
        key: str,
        distance: np.ndarray,
        duration: np.ndarray,
        coords: list,
    ) -> None:
        if distance.shape != duration.shape:
            raise ValueError("distance and duration must have the same shape")
        sidecar = {
            "coords": [(c.lat, c.lon) for c in coords],
            "provider": key.split("/")[0],
            "version": CACHE_VERSION,
            "timestamp": time.time(),
        }
        np.savez_compressed(_matrix_path(key), distance=distance, duration=duration)
        _sidecar_path(key).write_text(json.dumps(sidecar, indent=2))

    def get_geometry(self, a, b) -> dict | None:
        path = _geometry_path(a.lat, a.lon, b.lat, b.lon)
        if not path.exists():
            return None
        return json.loads(path.read_text())

    def put_geometry(self, a, b, geojson: dict) -> None:
        _geometry_path(a.lat, a.lon, b.lat, b.lon).write_text(json.dumps(geojson))

    def clear(self) -> None:
        for f in (_data_cache_dir() / _MATRICES_DIR).iterdir():
            f.unlink()
        for f in (_data_cache_dir() / _GEOMETRY_DIR).iterdir():
            f.unlink()
