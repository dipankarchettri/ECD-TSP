"""Routing provider stubs."""
from __future__ import annotations

import numpy as np


class HaversineProvider:
    """Fallback: straight-line distances. For tests only."""

    def matrix(self, coords):
        n = len(coords)
        d = np.zeros((n, n))
        t = np.zeros((n, n))
        for i in range(n):
            for j in range(n):
                if i != j:
                    d[i, j] = self._hav(coords[i], coords[j])
                    t[i, j] = d[i, j] / 13.9  # ~50 km/h
        return d, t

    @staticmethod
    def _hav(a, b):
        import math
        R = 6_371_000
        dlat = math.radians(b.lat - a.lat)
        dlon = math.radians(b.lon - a.lon)
        x = math.sin(dlat/2)**2 + math.cos(math.radians(a.lat)) * math.cos(math.radians(b.lat)) * math.sin(dlon/2)**2
        return 2 * R * math.asin(math.sqrt(x))

    def path(self, a, b):
        from evrp.domain.interfaces import Geometry
        return Geometry(points=[a, b])


class OSRMProvider:
    def matrix(self, coords):
        raise NotImplementedError("OSRM not yet connected")

    def path(self, a, b):
        raise NotImplementedError


class ORSProvider:
    def matrix(self, coords):
        raise NotImplementedError("ORS not yet connected")

    def path(self, a, b):
        raise NotImplementedError
