"""Validate the irace-tuned config against the untuned baseline (docs/08 E1).

Runs both configs on all 80 held-out TEST instances (the 92 Schneider
instances minus the 12 in configs/irace/instances-train.txt), 10 seeds
each, at the real 60s reporting budget -- not the 20s tuning-proxy budget
used during the irace race itself. 80 x 10 x 2 = 1600 runs.

Parallelised across (config_name, instance, seed) tuples with a process
pool, resumable via JSONL checkpointing -- same pattern as run_e2_full.py.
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
BASE_CONFIG_PATH = ROOT / "configs/experiment/e2_static_pilot.yaml"
TUNED_OVERRIDES_PATH = ROOT / "results/irace/best_config.yaml"
SCHNEIDER_DIR = ROOT / "data/instances/benchmark/schneider"
BEST_KNOWN_PATH = ROOT / "data/instances/benchmark/best_known.yaml"
TRAIN_INSTANCES_PATH = ROOT / "configs/irace/instances-train.txt"
RESULTS_JSONL = ROOT / "results" / "irace_validation_results.jsonl"
RESULTS_PARQUET = ROOT / "results" / "irace_validation_results.parquet"

REAL_BUDGET_S = 60.0
SEEDS = list(range(1, 11))  # 10 seeds, scoped down from the 30 used for E2
N_WORKERS = os.cpu_count() or 4


def _test_instance_names() -> list[str]:
    all_names = sorted(
        p.stem for p in SCHNEIDER_DIR.glob("*.txt") if p.stem != "readme"
    )
    train_lines = TRAIN_INSTANCES_PATH.read_text().splitlines()
    train = {line.strip() for line in train_lines if line.strip()}
    return [n for n in all_names if n not in train]


def _best_known(name: str) -> tuple[float | None, int | None]:
    data = yaml.safe_load(BEST_KNOWN_PATH.read_text())
    entry = data.get("schneider", {}).get(name)
    if entry is None:
        return None, None
    return entry.get("objective"), entry.get("vehicles")


def _run_one(config_name: str, name: str, seed: int) -> dict:
    import time as _time

    from evrp.config import GAConfig
    from evrp.data.benchmark import parse_schneider
    from evrp.ga.engine import run_ga
    from evrp.model.energy import AbstractUnitRateModel

    try:
        base = yaml.safe_load(BASE_CONFIG_PATH.read_text())
        if config_name == "tuned":
            overrides = yaml.safe_load(TUNED_OVERRIDES_PATH.read_text())
            base = dict(base)
            base.update(overrides)
        cfg_dict = dict(base)
        cfg_dict["budget_seconds"] = REAL_BUDGET_S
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
            config=config_name, instance=name, seed=seed, ok=True, error=None,
            cost=cost, distance=total_distance, n_vehicles=n_vehicles,
            generations=gens, evals=evals, wall_s=wall,
            best_known=bk_obj, best_known_vehicles=bk_veh,
            gap_distance_pct=gap_distance, gap_vehicles_pct=gap_vehicles,
        )
    except Exception as exc:  # noqa: BLE001
        return dict(
            config=config_name, instance=name, seed=seed, ok=False,
            error=f"{type(exc).__name__}: {exc}",
            cost=None, distance=None, n_vehicles=None, generations=None,
            evals=None, wall_s=None, best_known=None, best_known_vehicles=None,
            gap_distance_pct=None, gap_vehicles_pct=None,
        )


def _completed_pairs() -> set[tuple[str, str, int]]:
    if not RESULTS_JSONL.exists():
        return set()
    pairs = set()
    with RESULTS_JSONL.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            pairs.add((row["config"], row["instance"], row["seed"]))
    return pairs


def main():
    names = _test_instance_names()
    assert len(names) == 80, f"expected 80 held-out test instances, found {len(names)}"

    all_jobs = [
        (config_name, name, seed)
        for config_name in ("baseline", "tuned")
        for name in names
        for seed in SEEDS
    ]
    done = _completed_pairs()
    todo = [j for j in all_jobs if j not in done]

    print(
        f"{len(all_jobs)} total jobs, {len(done)} already done, "
        f"{len(todo)} remaining. {N_WORKERS} workers.",
        flush=True,
    )

    RESULTS_JSONL.parent.mkdir(exist_ok=True)
    t_start = time.perf_counter()
    n_completed_this_run = 0

    with RESULTS_JSONL.open("a") as out_f:
        with ProcessPoolExecutor(max_workers=N_WORKERS) as pool:
            futures = {
                pool.submit(_run_one, config_name, name, seed): (
                    config_name, name, seed
                )
                for config_name, name, seed in todo
            }
            for fut in as_completed(futures):
                config_name, name, seed = futures[fut]
                row = fut.result()
                out_f.write(json.dumps(row) + "\n")
                out_f.flush()
                n_completed_this_run += 1
                elapsed = time.perf_counter() - t_start
                rate = n_completed_this_run / elapsed if elapsed > 0 else 0.0
                remaining = len(todo) - n_completed_this_run
                eta_s = remaining / rate if rate > 0 else float("nan")
                status = "OK" if row["ok"] else f"FAILED ({row['error']})"
                print(
                    f"[{n_completed_this_run}/{len(todo)}] {config_name}/{name} "
                    f"seed={seed}: {status} elapsed={elapsed:.0f}s eta={eta_s:.0f}s",
                    flush=True,
                )

    all_rows = [
        json.loads(line)
        for line in RESULTS_JSONL.read_text().splitlines()
        if line.strip()
    ]
    df = pd.DataFrame(all_rows)
    df.to_parquet(RESULTS_PARQUET, index=False)
    print(f"\nWrote {len(df)} total rows to {RESULTS_PARQUET}")

    n_failed = (~df["ok"]).sum()
    if n_failed:
        print(f"\n{n_failed} runs failed:")
        for _, r in df[~df["ok"]].iterrows():
            print(f"  {r['config']}/{r['instance']} seed={r['seed']}: {r['error']}")

    print("\n--- Summary: baseline vs tuned, mean gap % ---\n")
    ok = df[df["ok"]]
    for config_name in ("baseline", "tuned"):
        sub = ok[ok["config"] == config_name]
        print(
            f"{config_name}: mean_gap={sub['gap_distance_pct'].mean():.2f}% "
            f"median_gap={sub['gap_distance_pct'].median():.2f}% n={len(sub)}"
        )


if __name__ == "__main__":
    main()
