"""Derive a battery-capacity variant of an existing instance.

Same customers, stations, matrices and vehicle limits as the base instance;
only every vehicle's `capacity_kwh` changes. This is how
`bengaluru_n100_seed42_lowcap` was made (10 kWh), done reproducibly: the
matrix `.npz` is copied byte-for-byte and the JSON records where it came
from. Refuses to overwrite an existing instance -- fail loudly instead.

Usage:
    python scripts/make_battery_variant.py \
        --base data/instances/bengaluru_n100_seed42.json \
        --capacity-kwh 6 --suffix cap6
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from evrp.domain.entities import Instance


def make_variant(base: Path, capacity_kwh: float, suffix: str) -> Path:
    data = json.loads(base.read_text())
    out_json = base.with_name(f"{base.stem}_{suffix}.json")
    array_file = data.get("__array_file__")
    out_npz = base.with_name(f"{base.stem}_{suffix}.npz") if array_file else None
    for p in (out_json, out_npz):
        if p is not None and p.exists():
            raise FileExistsError(f"{p} already exists; not overwriting")

    for v in data["vehicles"]:
        v["capacity_kwh"] = capacity_kwh
    data["metadata"]["derived_from"] = base.name
    data["metadata"]["variant"] = {"capacity_kwh": capacity_kwh}

    if array_file:
        shutil.copyfile(base.with_name(array_file), out_npz)
        data["__array_file__"] = out_npz.name
    out_json.write_text(json.dumps(data, indent=2))

    Instance.from_json(out_json)  # must load cleanly, or the variant is useless
    return out_json


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--base", type=Path, required=True)
    ap.add_argument("--capacity-kwh", type=float, required=True)
    ap.add_argument("--suffix", required=True)
    args = ap.parse_args()
    print(make_variant(args.base, args.capacity_kwh, args.suffix))


if __name__ == "__main__":
    main()
