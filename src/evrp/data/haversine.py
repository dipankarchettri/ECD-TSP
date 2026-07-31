"""Great-circle routing provider. Self-contained, no network, for tests and fallback."""

from __future__ import annotations

import math

import numpy as np

from evrp.domain.entities import LatLon
from evrp.domain.interfaces import Geometry


class HaversineProvider:
    """Straight-line distance with configurable detour factor and fixed speed."""

    def __init__(self, detour_factor: float = 1.3, speed_mps: float = 13.9) -> None:
        self.detour_factor = detour_factor
        self.speed_mps = speed_mps

    def matrix(self, coords: list[LatLon]) -> tuple[np.ndarray, np.ndarray]:
        n = len(coords)
        d = np.zeros((n, n))
        t = np.zeros((n, n))
        for i in range(n):
            for j in range(n):
                if i != j:
                    d[i, j] = self._hav(coords[i], coords[j]) * self.detour_factor
                    t[i, j] = d[i, j] / self.speed_mps
        return d, t

    def path(self, a: LatLon, b: LatLon) -> Geometry:
        return Geometry(points=[a, b])

    @staticmethod
    def _hav(a: LatLon, b: LatLon) -> float:
        R = 6_371_000.0
        dlat = math.radians(b.lat - a.lat)
        dlon = math.radians(b.lon - a.lon)
        h = (
            math.sin(dlat / 2) ** 2
            + math.cos(math.radians(a.lat))
            * math.cos(math.radians(b.lat))
            * math.sin(dlon / 2) ** 2
        )
        return 2 * R * math.asin(math.sqrt(h))
