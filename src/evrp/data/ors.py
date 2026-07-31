"""OpenRouteService routing provider.

Requires ORS_API_KEY env var. Logs every call to data/raw/api_calls.log.
Caps locations per call at 3,500 (ORS server limit).
"""
from __future__ import annotations

import logging
import os
import time
from pathlib import Path

import numpy as np
import requests

from evrp.data.cache import MatrixCache
from evrp.domain.entities import LatLon
from evrp.domain.interfaces import Geometry, RoutingProvider

logger = logging.getLogger(__name__)

_DEFAULT_URL = os.environ.get("ORS_BASE_URL", "https://api.heigit.org")
_MAX_LOCATIONS_PER_CALL = 3_500
_API_LOG = (
    Path(__file__).resolve().parent.parent.parent / "data" / "raw" / "api_calls.log"
)


class ORSProvider(RoutingProvider):
    """Matrix and route queries against OpenRouteService."""

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str = _DEFAULT_URL,
    ) -> None:
        self.api_key = api_key or os.environ.get("ORS_API_KEY", "")
        if not self.api_key:
            raise OSError(
                "ORS_API_KEY not set. "
                "Get one free at openrouteservice.org/dev/#/signup"
            )
        self.base_url = base_url.rstrip("/")
        self._cache = MatrixCache()
        self._provider_key = "ors/driving-car"

    # ------------------------------------------------------------------ #
    # matrix
    # ------------------------------------------------------------------ #

    def matrix(self, coords: list[LatLon]) -> tuple:
        key = self._cache.make_key(coords, self._provider_key)
        cached = self._cache.get(key, coords)
        if cached is not None:
            return cached

        n = len(coords)
        pair_count = n * n
        if pair_count > _MAX_LOCATIONS_PER_CALL:
            raise ValueError(
                f"ORS matrix would create {pair_count} pairs, "
                f"exceeding {_MAX_LOCATIONS_PER_CALL}/call limit. "
                "Reduce the instance or split the request."
            )

        url = f"{self.base_url}/v2/matrix/driving-car"
        body = {
            "coordinates": [[c.lon, c.lat] for c in coords],
            "metrics": ["distance", "duration"],
        }
        headers = {"Authorization": self.api_key, "Content-Type": "application/json"}

        self._log_call("POST", url, pair_count)
        resp = requests.post(url, json=body, headers=headers, timeout=60)
        self._log_response(resp.status_code)
        resp.raise_for_status()
        data = resp.json()

        dist = np.array(data["distances"], dtype=float)
        dur = np.array(data["durations"], dtype=float)
        dist = np.where(np.isnan(dist), np.inf, dist)
        dur = np.where(np.isnan(dur), np.inf, dur)

        self._cache.put(key, dist, dur, coords)
        return dist, dur

    # ------------------------------------------------------------------ #
    # path
    # ------------------------------------------------------------------ #

    def path(self, a: LatLon, b: LatLon) -> Geometry:
        cached = self._cache.get_geometry(a, b)
        if cached is not None:
            return Geometry(points=[(p[1], p[0]) for p in cached["coordinates"]])

        url = f"{self.base_url}/v2/directions/driving-car/geojson"
        body = {
            "coordinates": [[a.lon, a.lat], [b.lon, b.lat]],
            "elevation": False,
        }
        headers = {"Authorization": self.api_key, "Content-Type": "application/json"}

        self._log_call("POST", url, 1)
        resp = requests.post(url, json=body, headers=headers, timeout=30)
        self._log_response(resp.status_code)
        resp.raise_for_status()
        data = resp.json()
        coords = data["features"][0]["geometry"]["coordinates"]
        self._cache.put_geometry(a, b, {"coordinates": coords})
        return Geometry(points=[(lat, lon) for lon, lat in coords])

    # ------------------------------------------------------------------ #
    # call logging
    # ------------------------------------------------------------------ #

    def _log_call(self, method: str, url: str, locations: int) -> None:
        _API_LOG.parent.mkdir(parents=True, exist_ok=True)
        ts = time.strftime("%Y-%m-%dT%H:%M:%S")
        _API_LOG.open("a").write(f"{ts} {method} {url} locations={locations}\n")

    def _log_response(self, status: int) -> None:
        _API_LOG.open("a").write(f"  -> {status}\n")
