"""Validate irace round-2's tuned config against the untuned baseline.

Only runs the "tuned_v2" config (results/irace/best_config_v2.yaml) on
all 80 held-out TEST instances, 10 seeds each, at the real 60s budget --
baseline's numbers at this same budget already exist in
results/irace_validation_results.parquet (from round 1's validation) and
are reused rather than re-run. 80 x 10 = 800 runs.

Same resumable JSONL-checkpoint pattern as run_irace_validation.py.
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
TUNED_V2_OVERRIDES_PATH = ROOT / "results/irace/best_config_v2.yaml"
SCHNEIDER_DIR = ROOT / "data/instances/benchmark/schneider"
BEST_KNOWN_PATH = ROOT / "data/instances/benchmark/best_known.yaml"
TRAIN_INSTANCES_PATH = ROOT / "configs/irace/instances-train.txt"
RESULTS_JSONL = ROOT / "results" / "irace_validation_v2_results.jsonl"
RESULTS_PARQUET = ROOT / "results" / "irace_validation_v2_results.parquet"

REAL_BUDGET_S = 60.0
SEEDS = list(range(1, 11))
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


def _run_one(name: str, seed: int) -> dict:
    import time as _time

    from evrp.config import GAConfig
    from evrp.data.benchmark import parse_schneider
    from evrp.ga.engine import run_ga
    from evrp.model.energy import AbstractUnitRateModel

    try:
        base = yaml.safe_load(BASE_CONFIG_PATH.read_text())
        overrides = yaml.safe_load(TUNED_V2_OVERRIDES_PATH.read_text())
        cfg_dict = dict(base)
        cfg_dict.update(overrides)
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
            config="tuned_v2", instance=name, seed=seed, ok=True, error=None,
            cost=cost, distance=total_distance, n_vehicles=n_vehicles,
            generations=gens, evals=evals, wall_s=wall,
            best_known=bk_obj, best_known_vehicles=bk_veh,
            gap_distance_pct=gap_distance, gap_vehicles_pct=gap_vehicles,
        )
    except Exception as exc:  # noqa: BLE001
        return dict(
            config="tuned_v2", instance=name, seed=seed, ok=False,
            error=f"{type(exc).__name__}: {exc}",
            cost=None, distance=None, n_vehicles=None, generations=None,
            evals=None, wall_s=None, best_known=None, best_known_vehicles=None,
            gap_distance_pct=None, gap_vehicles_pct=None,
        )


def _completed_pairs() -> set[tuple[str, int]]:
    if not RESULTS_JSONL.exists():
        return set()
    pairs = set()
    with RESULTS_JSONL.open() as f:
        for line in f:
            line = line.strip()
            if line:
                row = json.loads(line)
                pairs.add((row["instance"], row["seed"]))
    return pairs


def main():
    names = _test_instance_names()
    assert len(names) == 80

    all_jobs = [(name, seed) for name in names for seed in SEEDS]
    done = _completed_pairs()
    todo = [j for j in all_jobs if j not in done]

    print(
        f"{len(all_jobs)} total jobs, {len(done)} already done, "
        f"{len(todo)} remaining. {N_WORKERS} workers.",
        flush=True,
    )

    RESULTS_JSONL.parent.mkdir(exist_ok=True)
    t_start = time.perf_counter()
    n_done = 0

    with RESULTS_JSONL.open("a") as out_f:
        with ProcessPoolExecutor(max_workers=N_WORKERS) as pool:
            futures = {
                pool.submit(_run_one, name, seed): (name, seed)
                for name, seed in todo
            }
            for fut in as_completed(futures):
                name, seed = futures[fut]
                row = fut.result()
                out_f.write(json.dumps(row) + "\n")
                out_f.flush()
                n_done += 1
                elapsed = time.perf_counter() - t_start
                rate = n_done / elapsed if elapsed > 0 else 0.0
                remaining = len(todo) - n_done
                eta_s = remaining / rate if rate > 0 else float("nan")
                status = "OK" if row["ok"] else f"FAILED ({row['error']})"
                print(
                    f"[{n_done}/{len(todo)}] tuned_v2/{name} seed={seed}: "
                    f"{status} elapsed={elapsed:.0f}s eta={eta_s:.0f}s",
                    flush=True,
                )

    rows = [
        json.loads(line) for line in RESULTS_JSONL.read_text().splitlines()
        if line.strip()
    ]
    df = pd.DataFrame(rows)
    df.to_parquet(RESULTS_PARQUET, index=False)
    print(f"\nWrote {len(df)} rows to {RESULTS_PARQUET}")

    n_failed = (~df["ok"]).sum()
    if n_failed:
        print(f"\n{n_failed} runs failed:")
        for _, r in df[~df["ok"]].iterrows():
            print(f"  {r['instance']} seed={r['seed']}: {r['error']}")

    ok = df[df["ok"]]
    print(
        f"\ntuned_v2: mean_gap={ok['gap_distance_pct'].mean():.2f}% "
        f"median_gap={ok['gap_distance_pct'].median():.2f}% n={len(ok)}"
    )


if __name__ == "__main__":
    main()
