#!/usr/bin/env python3
"""Static EVRP solver — run an experiment config from the command line."""
from __future__ import annotations

import sys

from evrp.config import load_config


def main() -> int:
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True, help="path to experiment YAML")
    args = p.parse_args()
    cfg = load_config(args.config)
    print(f"Loaded config from {args.config}")
    print(f"  vehicle: {cfg.vehicle.capacity_kwh} kWh")
    print(f"  GA: pop={cfg.ga.population_size}, gen={cfg.ga.generations}")
    print("Static solver not yet implemented.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
