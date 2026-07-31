"""
Fetch real EV charging infrastructure from Open Charge Map.

    python ocm_fetch.py --lat 12.9716 --lon 77.5946 --radius 25 \
        --out ../data/raw/stations_blr.json

Open Charge Map asks callers not to repeat identical queries and to throttle.
So: pull ONCE, write a date-stamped file, and never call the API again during
experiments.  The output file is your immutable raw data artefact.

Get a free key at openchargemap.org -> sign in -> profile menu -> "My Apps".
Set it as OCM_API_KEY in your environment.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from datetime import date
from pathlib import Path

import requests

BASE = "https://api.openchargemap.io/v3/poi/"
UA = "EVRP-academic-project/1.0 (dissertation research; contact: you@university.edu)"

# ConnectionTypeIDs relevant to a light commercial EV in most markets.
CONNECTOR_WHITELIST = {
    2: "CHAdeMO",
    25: "Type 2 (socket)",
    33: "CCS (Type 2)",
    1036: "Type 2 (tethered)",
}
STATUS_OPERATIONAL = {50}          # "Operational"
USAGE_PUBLIC = {1, 4, 5, 7}        # public / public-membership / pay-at-location

# Imputation defaults when PowerKW is missing — REPORT the imputed fraction.
IMPUTE_AC_KW = 7.4
IMPUTE_DC_KW = 50.0


def fetch(lat: float, lon: float, radius_km: float, key: str, max_results: int = 500):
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
    r = requests.get(BASE, params=params, headers={"User-Agent": UA}, timeout=60)
    r.raise_for_status()
    return r.json()


def parse(pois: list[dict]) -> tuple[list[dict], dict]:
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
            conns.append({
                "type": CONNECTOR_WHITELIST[ctype],
                "power_kw": float(kw),
                "quantity": int(c.get("Quantity") or 1),
            })
        if not conns:
            stats["dropped_no_usable_connector"] += 1
            continue

        stats["kept"] += 1
        if imputed:
            stats["power_imputed"] += 1

        stations.append({
            "id": poi.get("ID"),
            "name": addr.get("Title"),
            "lat": lat,
            "lon": lon,
            "operator_id": poi.get("OperatorID"),
            "connections": conns,
            "max_power_kw": max(c["power_kw"] for c in conns),
            "n_bays": sum(c["quantity"] for c in conns),
        })
    return stations, dict(stats)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--lat", type=float, required=True)
    ap.add_argument("--lon", type=float, required=True)
    ap.add_argument("--radius", type=float, default=25.0, help="km")
    ap.add_argument("--max-results", type=int, default=500)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    key = os.environ.get("OCM_API_KEY")
    if not key:
        print("ERROR: set OCM_API_KEY (free, from openchargemap.org)", file=sys.stderr)
        return 1

    if args.out.exists():
        print(f"{args.out} already exists — refusing to overwrite raw data.")
        print("Raw API responses are immutable artefacts. Delete it if you really mean to.")
        return 1

    raw = fetch(args.lat, args.lon, args.radius, key, args.max_results)
    stations, stats = parse(raw)

    payload = {
        "metadata": {
            "source": "Open Charge Map API v3",
            "fetched_on": date.today().isoformat(),
            "query": {"lat": args.lat, "lon": args.lon, "radius_km": args.radius},
            "filters": {
                "connectors": sorted(CONNECTOR_WHITELIST.values()),
                "status": "operational only",
                "usage": "public only",
            },
            "imputation": {
                "rule": f"missing PowerKW -> {IMPUTE_AC_KW} kW (AC) / {IMPUTE_DC_KW} kW (DC)",
                "n_imputed": stats.get("power_imputed", 0),
            },
            "counts": stats,
        },
        "stations": stations,
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2))

    print(f"wrote {len(stations)} stations to {args.out}")
    for k, v in stats.items():
        print(f"  {k:32s} {v}")
    if stations:
        kws = sorted(s["max_power_kw"] for s in stations)
        print(f"  power (kW) min/median/max        {kws[0]:.1f} / "
              f"{kws[len(kws)//2]:.1f} / {kws[-1]:.1f}")
        frac = stats.get("power_imputed", 0) / max(1, stats.get("kept", 1))
        print(f"\n  REPORT THIS IN YOUR THESIS: {frac:.1%} of retained stations "
              "had imputed power ratings.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
