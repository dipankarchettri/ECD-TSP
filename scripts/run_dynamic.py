#!/usr/bin/env python3
"""Dynamic EVRP simulator — run a dynamic experiment from the command line."""

from __future__ import annotations

import sys


def main() -> int:
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True, help="path to experiment YAML")
    args = p.parse_args()
    print(f"Loaded config from {args.config}")
    print("Dynamic simulator not yet implemented.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
