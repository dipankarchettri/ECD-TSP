"""Build an instance from a config file and render a folium map.

Usage:
    python scripts/build_instance.py configs/bengaluru.yaml
    python scripts/build_instance.py configs/bengaluru.yaml \
        --provider haversine --no-elevation
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from evrp.data.instance_builder import build_instance, save_instance
from evrp.paths import data_instances_dir
from evrp.viz.map_plot import render_map

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)


def main() -> int:
    ap = argparse.ArgumentParser(description="Build an EVRP instance and render a map.")
    ap.add_argument("config", type=Path, help="Path to YAML config file")
    ap.add_argument(
        "--provider",
        choices=["osrm", "haversine"],
        default="osrm",
        help="Routing provider (haversine = explicit opt-in, no OSRM)",
    )
    ap.add_argument(
        "--no-elevation",
        action="store_true",
        help="Skip elevation computation (explicit opt-in)",
    )
    args = ap.parse_args()

    instance = build_instance(
        args.config,
        provider=args.provider,
        elevation=not args.no_elevation,
    )
    out_dir = data_instances_dir()
    path = save_instance(instance, out_dir)
    logger.info("Instance filename: %s", path.name)

    html_path = path.parent / f"{path.stem}_map.html"
    render_map(instance, html_path)
    logger.info("Map: %s", html_path)

    print(f"Instance:  {path}")
    print(f"Map:       {html_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
