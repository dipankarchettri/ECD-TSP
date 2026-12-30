"""Points of interest from a local OpenStreetMap extract (osmium-tool).

The same elements Overpass would return, but from a file with a known date:
no network, no rate limits, and the same instance every time.
"""

from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path

SHOPS = ("n/shop", "n/office", "n/amenity=restaurant,cafe")
FUEL = ("n/amenity=fuel",)
CHARGERS = ("n/amenity=charging_station",)


def read_nodes(extract: Path, filters: tuple[str, ...]) -> list[dict]:
    """Nodes matching any of the osmium tag filters, as Overpass elements,
    ordered by id."""
    if not extract.exists():
        raise FileNotFoundError(f"{extract}: see scripts/setup_osrm.sh")
    with tempfile.TemporaryDirectory() as tmp:
        kept = Path(tmp) / "kept.osm.pbf"
        subprocess.run(
            ["osmium", "tags-filter", str(extract), *filters, "-o", str(kept),
             "--no-progress"], check=True, timeout=300)
        lines = subprocess.run(
            ["osmium", "export", str(kept), "-f", "geojsonseq",
             "-x", "print_record_separator=false", "--add-unique-id=type_id",
             "--geometry-types=point", "--no-progress"],
            check=True, timeout=300, capture_output=True, text=True).stdout
    elements = []
    for line in filter(None, lines.splitlines()):
        f = json.loads(line)
        if not f["id"].startswith("n"):
            continue
        lon, lat = f["geometry"]["coordinates"]
        elements.append(dict(
            type="node", id=int(f["id"][1:]), lat=lat, lon=lon, tags=f["properties"]))
    return sorted(elements, key=lambda e: e["id"])


__all__ = ["CHARGERS", "FUEL", "SHOPS", "read_nodes"]
