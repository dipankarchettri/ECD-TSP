"""Tables of the re-planning experiment (docs/11 sec 11.6).

    python scripts/analyse_replanning.py results/<name>.parquet
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from evrp.analysis.replanning import (
    DAY,
    compare_with_p0,
    decompose,
    mean_interval,
    paired_costs,
    share_interval,
)
from evrp.rng import make_rng


def load(path: Path) -> pd.DataFrame:
    """A finished table, or the .jsonl of a run still going."""
    if path.suffix == ".jsonl":
        return pd.DataFrame(json.loads(x) for x in path.read_text().splitlines())
    return pd.read_parquet(path)


def report(df: pd.DataFrame, title: str) -> None:
    rng = make_rng(1, f"bootstrap:{title}")
    costs = paired_costs(df)
    print(f"\n== {title}: {len(costs)} days, P0 costs {costs['P0'].mean():.0f} a day")
    parts = decompose(costs)
    for name in parts:
        mean, low, high = mean_interval(parts[name], rng)
        line = f"{name:12s} {mean:7.1f}  [{low:.1f}, {high:.1f}]"
        if name != "loss" and parts["loss"].sum() > 0:
            share, s_low, s_high = share_interval(parts[name], parts["loss"], rng)
            line += f"   {share:6.1%} of the loss  [{s_low:.1%}, {s_high:.1%}]"
        print(line)
    print(compare_with_p0(costs, rng).round(3).to_string())
    kept = df[df["day"] == "disrupted"].set_index(DAY).loc[costs.index]
    print(kept.groupby("policy")[[
        "n_events", "n_kept", "n_moved", "n_van_changes", "n_rejected", "n_unserved",
        "lateness", "charged_kwh", "wall_mean_s", "wall_max_s",
    ]].mean().round(2).to_string())
    placebo = paired_costs(df, "placebo")
    for name in placebo.columns.drop("P0"):
        mean, low, high = mean_interval(placebo["P0"] - placebo[name], rng)
        print(f"placebo gain {name:8s} {mean:6.1f}  [{low:.1f}, {high:.1f}]")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("table", type=Path)
    ap.add_argument("--by", nargs="*", default=["instance", "intensity"])
    args = ap.parse_args()
    pd.set_option("display.width", 200)
    df = load(args.table)
    failed = df[df["error"].notna()]
    print(f"{len(failed)} failed runs")
    print(failed[[*DAY, "day", "policy", "error"]].to_string() if len(failed) else "")
    report(df, "all")
    for column in args.by:
        for value, part in df.groupby(column):
            report(part, f"{column} = {value}")


if __name__ == "__main__":
    main()
