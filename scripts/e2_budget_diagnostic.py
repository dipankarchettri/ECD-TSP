"""Diagnostic: does a longer GA budget shrink the E2 large-instance gap?

Motivation: the full E2 run (scripts/run_e2_full.py, 92 instances x 30
seeds, 60s budget) found large (100-customer) instances at 60-124% mean
gap to best-known, dominated by vehicle-count inflation. The pilot that
originally produced this config flagged 60s as short for this instance
size and suggested trying 120s+ before assuming the gap is structural.

This script re-runs one instance per Schneider family (c103_21, r205_21,
rc101_21 -- the same three the earlier RQ1/E2 pilots used, for
continuity) at 5 seeds each, at budgets 120s and 300s, and reports
gap/vehicle-count next to the existing 60s baseline already in
results/e2_full_results.parquet for the same (instance, seed) pairs.
Not a full re-run of the 92-instance grid -- a bounded, cheap check of
whether the gap is mostly "hasn't converged yet" or something more
structural (e.g. stuck at a bad vehicle count regardless of budget).
"""

from __future__ import annotations

import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import pandas as pd
import yaml

from evrp.paths import project_root

ROOT = project_root()
CONFIG_PATH = ROOT / "configs/experiment/e2_static_pilot.yaml"
SCHNEIDER_DIR = ROOT / "data/instances/benchmark/schneider"
BEST_KNOWN_PATH = ROOT / "data/instances/benchmark/best_known.yaml"
OUT_JSONL = ROOT / "results" / "e2_budget_diagnostic.jsonl"
OUT_PARQUET = ROOT / "results" / "e2_budget_diagnostic.parquet"

INSTANCES = ["c103_21", "r205_21", "rc101_21"]
SEEDS = [1, 2, 3, 4, 5]
BUDGETS = [120, 300]
N_WORKERS = os.cpu_count() or 4


def _best_known(name: str) -> tuple[float | None, int | None]:
    data = yaml.safe_load(BEST_KNOWN_PATH.read_text())
    entry = data.get("schneider", {}).get(name)
    if entry is None:
        return None, None
    return entry.get("objective"), entry.get("vehicles")


def _run_one(name: str, seed: int, budget: int) -> dict:
    import time as _time

    from evrp.config import GAConfig
    from evrp.data.benchmark import parse_schneider
    from evrp.ga.engine import run_ga
    from evrp.model.energy import AbstractUnitRateModel

    try:
        cfg_dict = yaml.safe_load(CONFIG_PATH.read_text())
        cfg_dict["budget_seconds"] = budget
        cfg = GAConfig(**cfg_dict)
        inst = parse_schneider(SCHNEIDER_DIR / f"{name}.txt")
        energy_model = AbstractUnitRateModel(rate=inst.metadata["energy_rate"])
        vehicle = inst.vehicles[0]
        stations = {s.id: s for s in inst.stations}
        bk_obj, bk_veh = _best_known(name)

        t0 = _time.perf_counter()
        routes, cost, gens, evals, _diag = run_ga(
            inst, vehicle, energy_model, stations, cfg, seed=seed
        )
        wall = _time.perf_counter() - t0

        total_distance = sum(
            float(inst.distance_m[route[k], route[k + 1]])
            for route in routes
            for k in range(len(route) - 1)
        )
        n_vehicles = len(routes)
        gap_distance = (
            100.0 * (total_distance - bk_obj) / bk_obj if bk_obj else None
        )
        gap_vehicles = (
            100.0 * (n_vehicles - bk_veh) / bk_veh if bk_veh else None
        )
        return dict(
            instance=name, seed=seed, budget=budget, ok=True, error=None,
            cost=cost, distance=total_distance, n_vehicles=n_vehicles,
            generations=gens, evals=evals, wall_s=wall,
            best_known=bk_obj, best_known_vehicles=bk_veh,
            gap_distance_pct=gap_distance, gap_vehicles_pct=gap_vehicles,
        )
    except Exception as exc:  # noqa: BLE001
        return dict(
            instance=name, seed=seed, budget=budget, ok=False,
            error=f"{type(exc).__name__}: {exc}",
            cost=None, distance=None, n_vehicles=None, generations=None,
            evals=None, wall_s=None, best_known=None, best_known_vehicles=None,
            gap_distance_pct=None, gap_vehicles_pct=None,
        )


def main():
    jobs = [
        (name, seed, budget)
        for name in INSTANCES
        for seed in SEEDS
        for budget in BUDGETS
    ]
    print(f"{len(jobs)} jobs, {N_WORKERS} workers", flush=True)

    OUT_JSONL.parent.mkdir(exist_ok=True)
    t_start = time.perf_counter()
    n_done = 0

    with OUT_JSONL.open("w") as out_f:
        with ProcessPoolExecutor(max_workers=N_WORKERS) as pool:
            futures = {
                pool.submit(_run_one, name, seed, budget): (name, seed, budget)
                for name, seed, budget in jobs
            }
            for fut in as_completed(futures):
                name, seed, budget = futures[fut]
                row = fut.result()
                out_f.write(json.dumps(row) + "\n")
                out_f.flush()
                n_done += 1
                elapsed = time.perf_counter() - t_start
                status = "OK" if row["ok"] else f"FAILED ({row['error']})"
                print(
                    f"[{n_done}/{len(jobs)}] {name} seed={seed} budget={budget}s: "
                    f"{status} elapsed={elapsed:.0f}s",
                    flush=True,
                )

    rows = [json.loads(line) for line in OUT_JSONL.read_text().splitlines() if line.strip()]
    df = pd.DataFrame(rows)
    df.to_parquet(OUT_PARQUET, index=False)
    print(f"\nWrote {len(df)} rows to {OUT_PARQUET}")

    print("\n--- Summary by instance x budget ---\n")
    ok = df[df["ok"]]
    for name in INSTANCES:
        for budget in BUDGETS:
            sub = ok[(ok["instance"] == name) & (ok["budget"] == budget)]
            if sub.empty:
                print(f"{name} budget={budget}s: NO SUCCESSFUL RUNS")
                continue
            print(
                f"{name} budget={budget}s (n={len(sub)}): "
                f"distance={sub['distance'].mean():.2f}+-{sub['distance'].std():.2f} "
                f"n_vehicles={sub['n_vehicles'].mean():.2f}+-{sub['n_vehicles'].std():.2f} "
                f"gap_pct={sub['gap_distance_pct'].mean():.2f}+-{sub['gap_distance_pct'].std():.2f}"
            )


if __name__ == "__main__":
    main()
