"""Shared OSRM road-geometry proxy, disk-cached.

Factored out of server.py's `/route/geometry` endpoint so the live
session runner (api/live/session.py) can fetch the same real, cached
polylines without an HTTP round trip back into its own server.
"""

from __future__ import annotations

import hashlib
import json
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CACHE_DIR = Path(__file__).resolve().parent / ".cache" / "osrm"
OSRM_BASE_URL = "http://127.0.0.1:5000"


class OSRMError(RuntimeError):
    pass


def fetch_route_geometry(
    pairs: list[tuple[float, float]], osrm_base_url: str = OSRM_BASE_URL
) -> dict:
    """Real road geometry (GeoJSON coordinates) for an ordered list of
    (lon, lat) pairs, proxying the local OSRM instance. Disk-cached on the
    rounded coordinate key so repeated calls (e.g. re-fetching a vehicle's
    route after a re-optimisation changes only its tail) cost nothing for
    the unchanged legs.
    """
    if len(pairs) < 2:
        raise OSRMError("need at least 2 coordinates")

    key = ";".join(f"{lon:.5f},{lat:.5f}" for lon, lat in pairs)
    cache_path = CACHE_DIR / f"{hashlib.sha256(key.encode()).hexdigest()[:16]}.json"
    cache_path.parent.mkdir(parents=True, exist_ok=True)

    if cache_path.exists():
        try:
            return json.loads(cache_path.read_text())
        except Exception:
            cache_path.unlink(missing_ok=True)

    coords_str = ";".join(f"{lon},{lat}" for lon, lat in pairs)
    url = (
        f"{osrm_base_url}/route/v1/driving/{coords_str}"
        "?overview=full&geometries=geojson"
    )
    try:
        with urllib.request.urlopen(url, timeout=10) as resp:
            data = json.loads(resp.read().decode())
    except Exception as exc:
        raise OSRMError(f"OSRM request failed: {exc}") from exc

    routes = data.get("routes", [])
    if not routes:
        raise OSRMError("OSRM returned no routes")

    payload = {
        "coordinates": routes[0]["geometry"]["coordinates"],
        "distance_m": routes[0].get("distance"),
        "duration_s": routes[0].get("duration"),
    }
    try:
        cache_path.write_text(json.dumps(payload))
    except Exception:
        pass
    return payload
