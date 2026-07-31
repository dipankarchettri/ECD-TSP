"""OSRM routing provider.

Connects to a local OSRM backend. Matrix requests chunk above max_table_size.
Null distances become inf with a warning. Snap distances >200 m get a warning.
"""

from __future__ import annotations

import logging

import numpy as np
import requests

from evrp.data.cache import MatrixCache
from evrp.domain.entities import LatLon
from evrp.domain.interfaces import Geometry, RoutingProvider

logger = logging.getLogger(__name__)

_DEFAULT_URL = "http://localhost:5000"
_DEFAULT_MAX_TABLE_SIZE = 100
_SNAP_WARN_M = 200.0
_REQUEST_TIMEOUT_S = 30
_DEFAULT_PROFILE = "driving"
_DEFAULT_PROFILE = "driving"


class OSRMProvider(RoutingProvider):
    """Table and route queries against a local OSRM backend."""

    def __init__(
        self,
        base_url: str = _DEFAULT_URL,
        max_table_size: int = _DEFAULT_MAX_TABLE_SIZE,
        profile: str = _DEFAULT_PROFILE,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.max_table_size = max_table_size
        self.profile = profile
        self._cache = MatrixCache()
        self._provider_key = f"osrm/{profile}"

    # ------------------------------------------------------------------ #
    # matrix
    # ------------------------------------------------------------------ #

    def matrix(self, coords: list[LatLon]) -> tuple[np.ndarray, np.ndarray]:
        key = self._cache.make_key(coords, self._provider_key)
        cached = self._cache.get(key, coords)
        if cached is not None:
            return cached

        n = len(coords)
        if n <= self.max_table_size:
            logger.info("OSRM matrix %dx%d: single call", n, n)
            dist, dur, snaps = self._table_all(coords)
        else:
            B = self.max_table_size // 2
            while B >= 1:
                try:
                    logger.info("OSRM matrix %dx%d: chunking (block=%d)", n, n, B)
                    dist, dur, snaps = self._table_chunked(coords, B)
                    break
                except _TooBigError:
                    B = B // 2
                    logger.info("OSRM TooBig, retrying with block=%d", B)

        self._warn_snaps(snaps)
        self._cache.put(key, dist, dur, coords)
        return dist, dur

    def _table_all(self, coords: list[LatLon]) -> tuple:
        coord_str = ";".join(f"{c.lon},{c.lat}" for c in coords)
        url = (
            f"{self.base_url}/table/v1/{self.profile}/{coord_str}"
            f"?annotations=duration,distance"
        )
        resp = requests.get(url, timeout=_REQUEST_TIMEOUT_S)
        resp.raise_for_status()
        return _parse_table(resp.json(), len(coords))

    def _table_chunked(self, coords: list[LatLon], block_size: int) -> tuple:
        n = len(coords)
        dist = np.zeros((n, n))
        dur = np.zeros((n, n))
        all_snaps: list[float] = []

        for si in range(0, n, block_size):
            src_block = coords[si : si + block_size]
            for di in range(0, n, block_size):
                dst_block = coords[di : di + block_size]
                d, du, snaps = self._table_block(src_block, dst_block)
                all_snaps.extend(snaps)
                dist[si : si + len(src_block), di : di + len(dst_block)] = d
                dur[si : si + len(src_block), di : di + len(dst_block)] = du

        return dist, dur, all_snaps

    def _table_block(self, src: list[LatLon], dst: list[LatLon]) -> tuple:
        combined = src + dst
        coord_str = ";".join(f"{c.lon},{c.lat}" for c in combined)
        src_idx = ";".join(str(i) for i in range(len(src)))
        dst_idx = ";".join(str(i + len(src)) for i in range(len(dst)))
        url = (
            f"{self.base_url}/table/v1/{self.profile}/{coord_str}"
            f"?annotations=duration,distance&sources={src_idx}&destinations={dst_idx}"
        )
        resp = requests.get(url, timeout=_REQUEST_TIMEOUT_S)
        if resp.status_code == 400 and "TooBig" in resp.text:
            # Halve block size and retry — caller re-splits
            raise _TooBigError(resp.text)
        resp.raise_for_status()
        return _parse_table(resp.json(), len(src), len(dst))

    # ------------------------------------------------------------------ #
    # path
    # ------------------------------------------------------------------ #

    def path(self, a: LatLon, b: LatLon) -> Geometry:
        cached = self._cache.get_geometry(a, b)
        if cached is not None:
            return Geometry(points=[(p[1], p[0]) for p in cached["coordinates"]])

        url = (
            f"{self.base_url}/route/v1/{self.profile}/"
            f"{a.lon},{a.lat};{b.lon},{b.lat}"
            f"?overview=full&geometries=geojson"
        )
        resp = requests.get(url, timeout=_REQUEST_TIMEOUT_S)
        resp.raise_for_status()
        data = resp.json()
        coords = data["routes"][0]["geometry"]["coordinates"]
        self._cache.put_geometry(a, b, {"coordinates": coords})
        return Geometry(points=[(lat, lon) for lon, lat in coords])

    # ------------------------------------------------------------------ #
    # snap warnings
    # ------------------------------------------------------------------ #

    def _warn_snaps(self, snaps: list[float]) -> None:
        if not snaps:
            return
        far = [s for s in snaps if s > _SNAP_WARN_M]
        if far:
            logger.warning(
                "OSRM snap >%.0f m for %d/%d locations (max %.1f m)",
                _SNAP_WARN_M,
                len(far),
                len(snaps),
                max(far),
            )


# ------------------------------------------------------------------ #
# Helpers
# ------------------------------------------------------------------ #


class _TooBigError(Exception):
    pass


def _parse_table(data: dict, n_src: int, n_dst: int | None = None) -> tuple:
    """Return (distance, duration, snap_distances) from OSRM /table JSON."""
    if n_dst is None:
        n_dst = n_src
    raw_dist = data.get("distances", [])
    raw_dur = data.get("durations", [])
    snaps = data.get("snap_distances", [[]] * n_src)
    flat_snaps = [s for row in snaps for s in (row if row else [0.0])]

    dist = np.full((n_src, n_dst), np.inf)
    dur = np.full((n_src, n_dst), np.inf)
    null_count = 0

    for i in range(n_src):
        for j in range(n_dst):
            d_val = (
                raw_dist[i][j] if i < len(raw_dist) and j < len(raw_dist[i]) else None
            )
            t_val = raw_dur[i][j] if i < len(raw_dur) and j < len(raw_dur[i]) else None
            if d_val is None or t_val is None:
                null_count += 1
            else:
                dist[i, j] = d_val
                dur[i, j] = t_val

    if null_count:
        logger.warning(
            "OSRM returned null for %d/%d pairs — set to inf", null_count, n_src * n_dst
        )

    return dist, dur, flat_snaps
