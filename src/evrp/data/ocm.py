"""EV charging stations — Open Charge Map + OSM Overpass + merge.

Three source modes:
    ocm      — Open Charge Map API only
    osm      — OSM Overpass only (amenity=charging_station)
    merged   — both sources, deduplicated on proximity (prefer OCM metadata)

API key is read from the OCM_API_KEY environment variable only.
Raw API responses are cached to data/raw/ and never overwritten.
"""

from __future__ import annotations

import json
import logging
import os
import time
from collections import Counter
from datetime import date

import requests

from evrp.domain.entities import LatLon, Station
from evrp.paths import data_raw_dir

logger = logging.getLogger(__name__)

_OCM_BASE = "https://api.openchargemap.io/v3/poi/"
_UA = "evrp-dynamic/1.0"

_RAW_DIR = data_raw_dir()
_RETRY_BACKOFF_S = 2.0
_OVERPASS_URL_DEFAULT = "https://overpass-api.de/api/interpreter"

CONNECTOR_WHITELIST = {2: "CHAdeMO", 25: "Type 2", 33: "CCS", 1036: "Type 2 (tethered)"}
STATUS_OPERATIONAL = {50}
USAGE_PUBLIC = {1, 4, 5, 7}
IMPUTE_AC_KW = 7.4
IMPUTE_DC_KW = 50.0


# ------------------------------------------------------------------ #
# OCM
# ------------------------------------------------------------------ #


def _fetch_ocm(
    lat: float, lon: float, radius_km: float, max_results: int = 500
) -> list[dict]:
    key = os.environ.get("OCM_API_KEY", "")
    if not key:
        raise OSError(
            "OCM_API_KEY not set in environment. Get a free key at openchargemap.org"
        )

    params = {
        "output": "json",
        "latitude": lat,
        "longitude": lon,
        "distance": radius_km,
        "distanceunit": "KM",
        "maxresults": max_results,
        "compact": "false",
        "verbose": "false",
        "key": key,
    }
    resp = requests.get(
        _OCM_BASE, params=params, headers={"User-Agent": _UA}, timeout=60
    )
    resp.raise_for_status()
    return resp.json()


def _parse_ocm(pois: list[dict]) -> tuple[list[dict], dict]:
    stations, stats = [], Counter()
    for poi in pois:
        stats["fetched"] += 1
        addr = poi.get("AddressInfo") or {}
        lat, lon = addr.get("Latitude"), addr.get("Longitude")
        if lat is None or lon is None:
            stats["dropped_no_coords"] += 1
            continue
        if poi.get("StatusTypeID") not in STATUS_OPERATIONAL:
            stats["dropped_not_operational"] += 1
            continue
        if poi.get("UsageTypeID") not in USAGE_PUBLIC:
            stats["dropped_not_public"] += 1
            continue

        conns, imputed = [], False
        for c in poi.get("Connections") or []:
            ctype = c.get("ConnectionTypeID")
            if ctype not in CONNECTOR_WHITELIST:
                continue
            kw = c.get("PowerKW")
            if not kw:
                is_dc = (c.get("CurrentTypeID") == 30) or ctype in (2, 33)
                kw = IMPUTE_DC_KW if is_dc else IMPUTE_AC_KW
                imputed = True
            conns.append(
                {
                    "type": CONNECTOR_WHITELIST[ctype],
                    "power_kw": float(kw),
                    "quantity": int(c.get("Quantity") or 1),
                }
            )
        if not conns:
            stats["dropped_no_usable_connector"] += 1
            continue

        stats["kept"] += 1
        if imputed:
            stats["power_imputed"] += 1

        stations.append(
            {
                "source": "ocm",
                "id": poi.get("ID"),
                "name": addr.get("Title"),
                "lat": lat,
                "lon": lon,
                "operator_id": poi.get("OperatorID"),
                "connections": conns,
                "max_power_kw": max(c["power_kw"] for c in conns),
                "n_bays": sum(c["quantity"] for c in conns),
            }
        )
    return stations, dict(stats)


# ------------------------------------------------------------------ #
# OSM Overpass
# ------------------------------------------------------------------ #


def _fetch_osm(
    bbox_str: str, max_results: int = 1000, url: str = _OVERPASS_URL_DEFAULT
) -> list[dict]:
    query = (
        "[out:json][timeout:60];"
        f'node["amenity"="charging_station"]({bbox_str});'
        "out body;"
    )
    last_exc = None
    for attempt in range(4):
        try:
            resp = requests.post(
                url, data=query, headers={"User-Agent": _UA}, timeout=90
            )
            if resp.status_code in (429, 504):
                wait = _RETRY_BACKOFF_S * (2**attempt)
                logger.warning("Overpass %d, retrying in %.1fs", resp.status_code, wait)
                time.sleep(wait)
                continue
            resp.raise_for_status()
            return resp.json()["elements"][:max_results]
        except requests.RequestException as exc:
            last_exc = exc
            if attempt < 3:
                time.sleep(_RETRY_BACKOFF_S * (2**attempt))
    raise RuntimeError(f"OSM Overpass query failed: {last_exc}") from last_exc


def _parse_osm(nodes: list[dict]) -> list[dict]:
    stations = []
    for el in nodes:
        if el.get("type") != "node":
            continue
        lat, lon = el.get("lat"), el.get("lon")
        if lat is None or lon is None:
            continue
        tags = el.get("tags") or {}
        # Extract power from socket:*:output tags, fallback to capacity or default.
        power_kw = None
        for key in (
            "socket:type2:output",
            "socket:type2_cable:output",
            "socket:type2_combo:output",
            "socket:chademo:output",
        ):
            val = tags.get(key)
            if val:
                try:
                    power_kw = float(val.replace("kW", "").strip())
                except (ValueError, AttributeError):
                    pass
                if power_kw:
                    break
        if power_kw is None:
            # OSM's "capacity" tag is bay/socket count, not power rating --
            # it was being read here as a power fallback, and its missing
            # default of 0.0 survived as a genuine station power_kw=0.0
            # (a division-by-zero waiting to happen at charge time)
            # instead of triggering the imputation rule below, since 0.0
            # is not None. 31 of 180 stations in the Bengaluru instance
            # (17%, well above the metadata's reported 12.2% imputation
            # fraction) had this exact defect, found running the physics
            # energy model against this instance for the first time.
            power_kw = IMPUTE_AC_KW
        stations.append(
            {
                "source": "osm",
                "id": el.get("id"),
                "name": tags.get("name"),
                "lat": lat,
                "lon": lon,
                "operator_id": None,
                "connections": [{"type": "OSM", "power_kw": power_kw, "quantity": 1}],
                "max_power_kw": power_kw,
                "n_bays": int(tags.get("capacity", 1)),
            }
        )
    return stations


# ------------------------------------------------------------------ #
# Merge
# ------------------------------------------------------------------ #


def _hav(a: LatLon, b: LatLon) -> float:
    from math import asin, cos, radians, sin, sqrt

    R = 6_371_000.0
    d_lat = radians(b.lat - a.lat)
    d_lon = radians(b.lon - a.lon)
    la, lb = radians(a.lat), radians(b.lat)
    h = sin(d_lat / 2) ** 2 + cos(la) * cos(lb) * sin(d_lon / 2) ** 2
    return R * 2 * asin(sqrt(h))


def merge_stations(
    raw_ocm: list[dict],
    raw_osm: list[dict],
    merge_distance_m: float = 50.0,
) -> tuple[list[dict], dict]:
    """Merge OCM and OSM station lists on proximity. OCM metadata preferred."""
    # Sort: OCM first (preferred).
    combined = sorted(raw_ocm + raw_osm, key=lambda s: 0 if s["source"] == "ocm" else 1)

    merged: list[dict] = []
    assigned: set[int] = set()
    counts = {"ocm": 0, "osm": 0, "osm_dropped_overlap": 0}

    for i, station in enumerate(combined):
        if i in assigned:
            continue
        ll = LatLon(station["lat"], station["lon"])
        # Check against already-merged stations.
        partner_idx = None
        for j, existing in enumerate(merged):
            dist = _hav(ll, LatLon(existing["lat"], existing["lon"]))
            if dist <= merge_distance_m:
                partner_idx = j
                break
        if partner_idx is not None:
            # OSM dropped; OCM metadata kept.
            assigned.add(i)
            if station["source"] == "osm":
                counts["osm_dropped_overlap"] += 1
            continue
        merged.append(station)
        assigned.add(i)
        counts[station["source"]] += 1

    return merged, counts


# ------------------------------------------------------------------ #
# Public API
# ------------------------------------------------------------------ #


def fetch_stations(
    source: str = "ocm",
    lat: float | None = None,
    lon: float | None = None,
    radius_km: float = 25.0,
    bbox_str: str = "",
    max_results: int = 500,
    merge_distance_m: float = 50.0,
    cache: bool = True,
    osm_elements: list[dict] | None = None,
) -> tuple[list[Station], dict]:
    """Fetch charging stations.

    Parameters
    ----------
    source : str
        "ocm", "osm", or "merged".
    lat, lon : float | None
        Centre for OCM radius query.
    radius_km : float
        OCM query radius.
    bbox_str : str
        Overpass bbox "south,west,north,east" for OSM.
    max_results : int
        Max stations to return.
    merge_distance_m : float
        Proximity threshold for merging (meters).
    cache : bool
        Cache raw API responses to data/raw/.
    osm_elements : list[dict] | None
        OSM chargers already at hand (osm_extract.read_nodes) instead of Overpass.

    Returns
    -------
    stations : list[Station]
    meta : dict with source counts and imputation stats.
    """
    if source not in ("ocm", "osm", "merged"):
        raise ValueError(f"source must be 'ocm', 'osm', or 'merged', got '{source}'")

    ocm_raw, osm_raw, meta = [], [], {}

    if source in ("ocm", "merged"):
        if lat is None or lon is None:
            raise ValueError("lat/lon required for OCM source")
        today = date.today().isoformat()
        cache_path = (
            _RAW_DIR / f"ocm_{lat}_{lon}_{radius_km}km_{max_results}_{today}.json"
        )
        if cache and cache_path.exists():
            payload = json.loads(cache_path.read_text())
            cached_q = payload.get("metadata", {}).get("query", {})
            if (
                cached_q.get("lat") == lat
                and cached_q.get("lon") == lon
                and cached_q.get("radius_km") == radius_km
                and cached_q.get("max_results") == max_results
            ):
                logger.info("Using cached OCM response: %s", cache_path)
                ocm_raw = payload["stations"]
            else:
                raise FileExistsError(
                    f"Cache file {cache_path.name} has different query params "
                    f"({cached_q}) than requested "
                    f"({lat}, {lon}, {radius_km}, {max_results}). "
                    f"Delete it manually to re-fetch with new params."
                )
        else:
            pois = _fetch_ocm(lat, lon, radius_km, max_results)
            ocm_raw, ocm_stats = _parse_ocm(pois)
            _RAW_DIR.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(
                json.dumps(
                    {
                        "metadata": {
                            "source": "Open Charge Map API v3",
                            "fetched_on": today,
                            "query": {
                                "lat": lat,
                                "lon": lon,
                                "radius_km": radius_km,
                                "max_results": max_results,
                            },
                            "counts": ocm_stats,
                        },
                        "stations": ocm_raw,
                    },
                    indent=2,
                )
            )

    if source in ("osm", "merged") and osm_elements is not None:
        osm_raw = _parse_osm(osm_elements)
    elif source in ("osm", "merged"):
        if not bbox_str:
            raise ValueError("bbox_str required for OSM source")
        today = date.today().isoformat()
        cache_path = _RAW_DIR / f"osm_{hash(bbox_str)}_{today}.json"
        if cache and cache_path.exists():
            payload = json.loads(cache_path.read_text())
            if payload.get("metadata", {}).get("bbox") == bbox_str:
                logger.info("Using cached OSM response: %s", cache_path)
                osm_raw = payload["stations"]
            else:
                raise FileExistsError(
                    f"Cache file {cache_path.name} has different bbox than requested. "
                    f"Delete it manually to re-fetch."
                )
        else:
            nodes = _fetch_osm(bbox_str, max_results)
            osm_raw = _parse_osm(nodes)
            _RAW_DIR.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(
                json.dumps(
                    {
                        "metadata": {
                            "source": "OSM Overpass",
                            "fetched_on": today,
                            "bbox": bbox_str,
                        },
                        "stations": osm_raw,
                    },
                    indent=2,
                )
            )

    if source == "merged":
        merged, counts = merge_stations(ocm_raw, osm_raw, merge_distance_m)
    elif source == "ocm":
        merged = ocm_raw
        counts = {"ocm": len(ocm_raw), "osm": 0, "osm_dropped_overlap": 0}
    else:
        merged = osm_raw
        counts = {"ocm": 0, "osm": len(osm_raw), "osm_dropped_overlap": 0}

    # Re-ID contiguously.
    for idx, s in enumerate(merged):
        s["id"] = idx + 1

    stations = [
        Station(
            id=s["id"], coords=LatLon(s["lat"], s["lon"]), power_kw=s["max_power_kw"]
        )
        for s in merged
    ]

    n_imputed = sum(
        1
        for s in merged
        for c in s.get("connections", [])
        if c.get("power_kw") in (IMPUTE_AC_KW, IMPUTE_DC_KW)
    )
    n_kept = len(merged)
    imputation_frac = n_imputed / n_kept if n_kept else 0.0

    meta = {
        "source": source,
        "counts": {**counts, "total": len(stations)},
        "overlap": counts["osm_dropped_overlap"] if source == "merged" else 0,
        "imputation_frac": imputation_frac,
        "imputation_rule": (
            f"missing PowerKW -> {IMPUTE_AC_KW} kW (AC) / {IMPUTE_DC_KW} kW (DC)"
        ),
        "fetched_on": date.today().isoformat(),
    }

    logger.info(
        "Fetched %d stations (ocm=%d, osm=%d, overlap=%d)",
        len(stations),
        counts["ocm"],
        counts["osm"],
        meta["overlap"],
    )
    if imputation_frac > 0:
        logger.info("Imputed %.1f%% of station power ratings", imputation_frac * 100)

    return stations, meta
