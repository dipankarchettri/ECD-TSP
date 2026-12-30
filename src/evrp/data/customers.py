"""Customer locations from real OSM POIs via Overpass.

Samples demand nodes inside a bounding box from shops, restaurants, offices,
and cafes.  Deterministic given a seed from rng.make_rng().  Validates ~n
candidates (not all 17904) for snap distance and minimum separation.
"""

from __future__ import annotations

import json
import logging
import time

import requests

from evrp.domain.entities import Customer, LatLon
from evrp.paths import data_raw_dir
from evrp.rng import make_rng

logger = logging.getLogger(__name__)

_OVERPASS_URL_DEFAULT = "https://overpass-api.de/api/interpreter"
_RAW_DIR = data_raw_dir()
_UA = "evrp-dynamic/1.0"
_RETRY_STATUSES = {429, 504}
_RETRY_BACKOFF_S = 2.0

# Module-level session for connection reuse (keep-alive across OSRM calls).
_HTTP_SESSION = requests.Session()

# Hard cap: raise if any operation would issue more than this many OSRM calls.
_OSRM_CALL_LIMIT = 500

POI_TAGS = [
    'node["shop"]({bbox});',
    'node["amenity"="restaurant"]({bbox});',
    'node["amenity"="cafe"]({bbox});',
    'node["office"]({bbox});',
]

# Solomon-style time window proportions.
TW_CLASSES = {
    "C": (0.0, 900.0, 1800.0),
    "R": (0.0, 7200.0, 7200.0),
    "RC": (0.0, 3600.0, 5400.0),
}
TW_CLASS_WEIGHTS = {"C": 0.3, "R": 0.4, "RC": 0.3}


def _hav(a: LatLon, b: LatLon) -> float:
    from math import asin, cos, radians, sin, sqrt

    R = 6_371_000.0
    d_lat = radians(b.lat - a.lat)
    d_lon = radians(b.lon - a.lon)
    la, lb = radians(a.lat), radians(b.lat)
    h = sin(d_lat / 2) ** 2 + cos(la) * cos(lb) * sin(d_lon / 2) ** 2
    return R * 2 * asin(sqrt(h))


def _snap(
    lat: float,
    lon: float,
    osrm_base: str = "http://localhost:5000",
) -> float:
    """Snap a coordinate to the OSRM road network.

    Returns snap distance in metres.
    """
    url = f"{osrm_base}/nearest/v1/driving/{lon},{lat}?number=1"
    resp = _HTTP_SESSION.get(url, timeout=10)
    resp.raise_for_status()
    waypoint = resp.json()["waypoints"][0]
    return waypoint.get("distance", 0.0)


def _make_overpass_query(bbox_str: str) -> str:
    tag_queries = "\n".join(t.format(bbox=bbox_str) for t in POI_TAGS)
    return f"[out:json][timeout:60];\n({tag_queries});\nout body;"


def _query_overpass(bbox_str: str, url: str) -> list[dict]:
    query = _make_overpass_query(bbox_str)
    last_exc = None
    for attempt in range(4):
        try:
            resp = requests.post(
                url,
                data=query,
                headers={"User-Agent": _UA, "Accept": "application/json"},
                timeout=90,
            )
            if resp.status_code in _RETRY_STATUSES:
                wait = _RETRY_BACKOFF_S * (2**attempt)
                logger.warning("Overpass %d, retrying in %.1fs", resp.status_code, wait)
                time.sleep(wait)
                continue
            resp.raise_for_status()
            return resp.json()["elements"]
        except requests.RequestException as exc:
            last_exc = exc
            if attempt < 3:
                time.sleep(_RETRY_BACKOFF_S * (2**attempt))
    raise RuntimeError(
        f"Overpass query failed after 4 attempts: {last_exc}"
    ) from last_exc


def sample_customers(
    bbox_str: str,
    n: int,
    seed: int,
    overpass_url: str = _OVERPASS_URL_DEFAULT,
    osrm_base: str = "http://localhost:5000",
    min_separation_m: float = 100.0,
    retry_cap: int = 10,
    elements: list[dict] | None = None,
) -> tuple[list[Customer], dict]:
    """Return (customers, stats) from OSM POIs inside a bounding box.

    Deterministic: pre-shuffles candidate indices with the seed, then walks
    through them — same seed → same customer set regardless of rejections.

    Parameters
    ----------
    bbox_str : str
        Overpass-format bbox: "south,west,north,east".
    n : int
        Target number of customers.
    seed : int
        Base seed for reproducibility.
    overpass_url : str
        Overpass API endpoint.
    osrm_base : str
        OSRM base URL for snap validation.
    min_separation_m : float
        Minimum distance between accepted customers.
    retry_cap : int
        Max replacement attempts per rejected candidate.
    elements : list[dict] | None
        POIs already at hand (osm_extract.read_nodes) instead of Overpass.
    """
    # Raw response caching.
    cache_key = f"{bbox_str.replace(',', '_')}_{n}"
    cache_path = _RAW_DIR / f"overpass_pois_{cache_key}.json"
    if elements is not None:
        pass
    elif cache_path.exists():
        elements = json.loads(cache_path.read_text())["elements"]
    else:
        _RAW_DIR.mkdir(parents=True, exist_ok=True)
        elements = _query_overpass(bbox_str, overpass_url)
        cache_path.write_text(
            json.dumps(
                {
                    "source": "Overpass API",
                    "fetched_on": __import__("datetime").date.today().isoformat(),
                    "bbox": bbox_str,
                    "elements": elements,
                },
                indent=2,
            )
        )

    # Deduplicate and extract candidates.
    seen_ids: set[int] = set()
    candidates: list[tuple[LatLon, str]] = []
    for el in elements:
        if el.get("type") != "node":
            continue
        nid = el["id"]
        if nid in seen_ids:
            continue
        seen_ids.add(nid)
        lat, lon = el["lat"], el["lon"]
        tags = el.get("tags") or {}
        poi_type = tags.get("shop", tags.get("amenity", tags.get("office", "unknown")))
        candidates.append((LatLon(lat, lon), poi_type))

    logger.info("POI candidates: %d, targeting %d customers", len(candidates), n)

    stats = {
        "fetched": len(candidates),
        "snap_rejected": 0,
        "sep_rejected": 0,
        "draws_used": 0,
        "kept": 0,
        "osrm_calls": 0,
    }

    rng = make_rng(seed, "customers", 0)
    rng2 = make_rng(seed, "customers", 1)

    # Pre-shuffle candidate indices deterministically.
    idxs = list(range(len(candidates)))
    rng.shuffle(idxs)

    accepted: list[LatLon] = []
    pool_pos = 0  # next unvisited index in idxs

    def _next_candidate():
        nonlocal pool_pos
        if pool_pos >= len(idxs):
            return None
        idx = idxs[pool_pos]
        pool_pos += 1
        return candidates[idx]

    for slot in range(n):
        ll, ptype = None, None
        for attempt in range(1 + retry_cap):
            cand = _next_candidate()
            if cand is None:
                break
            ll, ptype = cand

            # Hard cap: abort if OSRM call count exceeds limit.
            if stats["osrm_calls"] >= _OSRM_CALL_LIMIT:
                raise RuntimeError(
                    f"OSRM call limit ({_OSRM_CALL_LIMIT}) reached after "
                    f"{stats['osrm_calls']} calls. Accepted {len(accepted)}/{n} "
                    f"customers. Reduce n, relax validation, or increase limit."
                )

            # Snap validation — catch only expected failure modes.
            try:
                snap_m = _snap(ll.lat, ll.lon, osrm_base)
                stats["osrm_calls"] += 1
            except (requests.RequestException, KeyError, ValueError) as exc:
                logger.debug("Snap failed for (%f, %f): %s", ll.lat, ll.lon, exc)
                stats["snap_rejected"] += 1
                stats["draws_used"] += 1
                ll = None
                continue

            if snap_m > 200.0:
                stats["snap_rejected"] += 1
                stats["draws_used"] += 1
                ll = None
                continue

            # Separation check against already-accepted customers.
            too_close = any(_hav(ll, a) < min_separation_m for a in accepted)
            if too_close:
                stats["sep_rejected"] += 1
                stats["draws_used"] += 1
                ll = None
                continue

            # Accepted.
            break

        if ll is not None:
            accepted.append(ll)

    stats["kept"] = len(accepted)

    # Assign Solomon-style time windows and demands (deterministic stream).
    tw_class_names = list(TW_CLASS_WEIGHTS.keys())
    tw_probs = list(TW_CLASS_WEIGHTS.values())
    customers = []
    for idx2, ll in enumerate(accepted):
        cls_name = rng2.choice(tw_class_names, p=tw_probs)
        tw_start, tw_width, tw_dur = TW_CLASSES[cls_name]
        tw_start = tw_start + rng2.uniform(0, 7200)
        tw = tw_start + rng2.uniform(tw_width, tw_dur)
        customers.append(
            Customer(
                id=idx2 + 1,
                demand_kg=float(rng2.uniform(5.0, 150.0)),
                service_time_s=float(rng2.uniform(120.0, 600.0)),
                tw_start=tw_start,
                tw_end=min(tw, 28800.0),
                coords=ll,
            )
        )

    logger.info(
        "Sampled %d customers (%d snap rejected, %d sep rejected, %d draws)",
        stats["kept"],
        stats["snap_rejected"],
        stats["sep_rejected"],
        stats["draws_used"],
    )
    return customers, stats
