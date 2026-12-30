"""Derive a variant of an instance: other battery, longer or shorter windows.

Customers, stations, matrices and all other limits stay those of the base
instance; the matrix file is copied byte for byte and the JSON records where
the variant came from. Refuses to overwrite an existing instance.

    python scripts/make_variant.py --base data/instances/bengaluru_n100_seed42.json \
        --suffix cap5 --capacity-kwh 5
    python scripts/make_variant.py --base ... --suffix wide --window-factor 2
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from evrp.domain.entities import Instance


def make_variant(
    base: Path, suffix: str, capacity_kwh: float | None = None,
    window_factor: float | None = None,
) -> Path:
    """window_factor: windows open when they did and last this much longer, at
    most until the depot closes."""
    if capacity_kwh is None and window_factor is None:
        raise ValueError("nothing to change")
    data = json.loads(base.read_text())
    out_json = base.with_name(f"{base.stem}_{suffix}.json")
    array_file = data.get("__array_file__")
    out_npz = base.with_name(f"{base.stem}_{suffix}.npz") if array_file else None
    for p in (out_json, out_npz):
        if p is not None and p.exists():
            raise FileExistsError(f"{p} already exists; not overwriting")

    changes = dict(data["metadata"].get("variant", {}))
    if capacity_kwh is not None:
        changes["capacity_kwh"] = capacity_kwh
        for v in data["vehicles"]:
            v["capacity_kwh"] = capacity_kwh
    if window_factor is not None:
        changes["window_factor"] = window_factor
        for c in data["customers"]:
            width = window_factor * (c["tw_end"] - c["tw_start"])
            c["tw_end"] = min(c["tw_start"] + width, data["depot"]["tw_end_s"])
    data["metadata"]["derived_from"] = base.name
    data["metadata"]["variant"] = changes

    if array_file:
        shutil.copyfile(base.with_name(array_file), out_npz)
        data["__array_file__"] = out_npz.name
    out_json.write_text(json.dumps(data, indent=2))

    Instance.from_json(out_json)  # must load cleanly, or the variant is useless
    return out_json


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--base", type=Path, required=True)
    ap.add_argument("--suffix", required=True)
    ap.add_argument("--capacity-kwh", type=float)
    ap.add_argument("--window-factor", type=float)
    args = ap.parse_args()
    print(make_variant(
        args.base, args.suffix, args.capacity_kwh, args.window_factor))


if __name__ == "__main__":
    main()
