"""E4 dynamic results (docs/08 sec E4): policy x intensity x instance x seed.

    python scripts/run_e4.py --config configs/experiment/e4_dynamic.yaml

One job is one day: an (instance, intensity, seed) with one initial plan that
every policy then has to defend against the same disruptions. Each run checks
itself (evrp.dynamic.kpi.check_run): no customer lost, no time travel, no
empty battery, no overload. Resumable: finished days are skipped.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import statistics
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
import yaml

from evrp.analysis.stats import friedman, holm, vargha_delaney, wilcoxon
from evrp.paths import project_root

ROOT = project_root()
DAY = ["instance", "intensity", "seed"]


def _responses(outcomes: list) -> dict:
    replans = [o for o in outcomes if o.old_cost is not None]
    walls = [o.wall_s for o in replans]
    return dict(
        n_events=len(outcomes), n_replans=len(replans),
        n_improved=sum(o.accepted for o in replans),
        wall_mean_s=statistics.fmean(walls) if walls else 0.0,
        wall_max_s=max(walls, default=0.0),
        churn_assign=statistics.fmean(
            [o.churn["assign"] for o in replans if o.accepted] or [0.0]),
        churn_time_s=statistics.fmean(
            [o.churn["time"] for o in replans if o.accepted] or [0.0]),
    )


def run_day(path: str, intensity: str, seed: int, cfg: dict) -> list[dict]:
    from evrp.config import GAConfig, load_dynamic_config
    from evrp.domain.entities import Instance
    from evrp.dynamic.engine import initial_plan, run_dynamic
    from evrp.model.energy import ConstantRateModel

    inst = Instance.from_json(ROOT / path)
    model = ConstantRateModel(cfg["constant_rate_kwh_per_km"])
    vehicle = inst.vehicles[0]
    ga = GAConfig(**cfg["ga"])
    rows = []
    with contextlib.redirect_stdout(io.StringIO()):
        plan = initial_plan(inst, vehicle, model, ga, seed, cfg["held_out_fraction"])
        for name, policy in cfg["policies"].items():
            row = dict(
                instance=Path(path).stem, intensity=intensity, seed=seed, policy=name,
                error=None)
            try:
                routes, cost, _g, _e, diag = run_dynamic(
                    inst, vehicle, model, {s.id: s for s in inst.stations}, ga,
                    seed=seed, policy_name=policy["scope"], plan=plan,
                    dynamic=load_dynamic_config(**policy.get("dynamic", {})),
                    **cfg["intensities"][intensity])
                parts = diag["cost_breakdown"]
                row |= dict(
                    cost=cost, routes=routes,
                    **{f"cost_{k}": getattr(parts, k) for k in (
                        "distance", "energy", "time", "vehicle", "battery",
                        "penalty_tw", "penalty_unserved")},
                    **diag["kpi"], **_responses(diag["reoptimise_outcomes"]))
            except Exception as exc:  # one bad run must not end the batch
                row["error"] = f"{type(exc).__name__}: {exc}"
            rows.append(row)
    return rows


def summarise(df: pd.DataFrame, cfg: dict) -> None:
    """Cost of each policy relative to P0 on the same day, with paired tests."""
    ok = df[df["error"].isna()]
    cost = ok.pivot_table(index=DAY, columns="policy", values="cost")[
        list(cfg["policies"])].dropna()
    print(f"\n{len(cost)} complete days. Mean per day:")
    complete = ok.set_index(DAY).loc[cost.index]
    print(complete.groupby("policy", sort=False)[[
        "cost", "distance", "lateness", "n_late", "n_rejected", "n_unserved",
        "n_stranded", "wall_mean_s", "wall_max_s", "churn_assign",
    ]].mean().round(2).to_string())
    saving = 100 * (1 - cost.div(cost["P0"], axis=0))
    print("\nCost saved against P0, percent of P0's cost on the same day:")
    print(saving.describe().T[["mean", "min", "50%", "max"]].round(2).to_string())
    tests = {p: wilcoxon(cost[p], cost["P0"]) for p in cost if p != "P0"}
    adjusted = holm({p: t.p_value for p, t in tests.items()})
    for p in tests:
        print(f"{p:8s} vs P0: Holm-adjusted p = {adjusted[p]:.4f}, "
              f"P(cheaper) = {1 - vargha_delaney(cost[p], cost['P0']):.2f}")
    print(friedman(cost))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", type=Path, required=True)
    cfg = yaml.safe_load(ap.parse_args().config.read_text())
    jsonl = ROOT / f"{cfg['output']}.jsonl"
    jsonl.parent.mkdir(exist_ok=True)
    rows = (
        [json.loads(x) for x in jsonl.read_text().splitlines()]
        if jsonl.exists() else []
    )
    done = {(r["instance"], r["intensity"], r["seed"]) for r in rows}
    todo = [
        (path, level, seed) for seed in cfg["seeds"] for path in cfg["instances"]
        for level in cfg["intensities"] if (Path(path).stem, level, seed) not in done
    ]
    print(f"{len(todo)} days to do, {len(done)} done", flush=True)

    os.environ["OMP_NUM_THREADS"] = "1"
    start = time.perf_counter()
    with jsonl.open("a") as f, ProcessPoolExecutor(cfg["workers"]) as pool:
        futures = [pool.submit(run_day, *day, cfg) for day in todo]
        for i, future in enumerate(as_completed(futures), 1):
            new = future.result()
            rows += new
            f.write("".join(json.dumps(r) + "\n" for r in new))
            f.flush()
            for r in new:
                if r["error"]:
                    print("PROBLEM", r["instance"], r["intensity"], r["seed"],
                          r["policy"], r["error"], flush=True)
            rate = (time.perf_counter() - start) / i
            print(f"{i}/{len(todo)}, {rate * (len(todo) - i) / 3600:.1f} h left",
                  flush=True)

    df = pd.DataFrame(rows)
    df.drop(columns="routes").to_parquet(ROOT / f"{cfg['output']}.parquet", index=False)
    summarise(df, cfg)


if __name__ == "__main__":
    main()
