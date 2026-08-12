#!/usr/bin/env python3
"""Experiment 1: p_ls and biased fitness comparison.
Tests whether +bf was starved of generations at p_ls=0.20.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import pandas as pd
import yaml

from evrp.config import GAConfig, load_config
from evrp.data.benchmark import parse_solomon
from evrp.ga.engine import run_ga
from evrp.optimise.evaluator import evaluate_route
from evrp.paths import project_root


def _make_configs() -> dict[str, GAConfig]:
    root = project_root()
    default_path = root / "configs/default.yaml"
    ga_path = root / "configs/ga.yaml"
    base_raw = yaml.safe_load(default_path.read_text())
    ga_raw = yaml.safe_load(ga_path.read_text())
    merged = {**base_raw.get("ga", {}), **ga_raw}

    def make(**overrides):
        raw = dict(merged)
        raw.update(overrides)
        return GAConfig(**raw)

    return {
        "+ls_p20": make(use_local_search=True, p_ls=0.20, use_biased_fitness=False, use_subpops_and_adaptive=False),
        "+ls_p05": make(use_local_search=True, p_ls=0.05, use_biased_fitness=False, use_subpops_and_adaptive=False),
        "+bf_p05": make(use_local_search=True, p_ls=0.05, use_biased_fitness=True, n_elite=8, n_close=5, use_subpops_and_adaptive=False),
    }


def _best_known(instance_name: str):
    root = project_root()
    path = root / "data/instances/benchmark/best_known.yaml"
    data = yaml.safe_load(path.read_text())
    for source_key in ("schneider", "solomon"):
        entry = data.get(source_key, {}).get(instance_name)
        if entry is not None:
            obj = entry.get("objective")
            v = entry.get("vehicles")
            if obj is not None:
                return float(obj), int(v) if v is not None else None
    return None, None


def main() -> int:
    p = argparse.ArgumentParser(description="Experiment 1: p_ls and biased fitness")
    p.add_argument("--instance", default="data/instances/benchmark/solomon/C1/C101.csv")
    p.add_argument("--seeds", default="1,2,3")
    p.add_argument("--budget", type=float, default=60.0)
    args = p.parse_args()

    instance_path = Path(args.instance)
    if not instance_path.exists():
        print(f"Instance not found: {instance_path}", file=sys.stderr)
        return 1

    instance = parse_solomon(instance_path)
    instance_name = instance.metadata.get("instance_name", instance_path.stem)
    vehicle = instance.vehicles[0]
    stations = {s.id: s for s in instance.stations}
    energy_model = None

    bk_dist, bk_veh = _best_known(instance_name)
    configs = _make_configs()
    seeds = [int(s) for s in args.seeds.split(",")]

    print(f"Instance: {instance_name} ({len(instance.customers)} customers)")
    print(f"Best-known: {bk_dist} distance, {bk_veh} vehicles")
    print(f"Configs x Seeds: {len(configs)} x {len(seeds)} = {len(configs) * len(seeds)} runs\n")

    rows = []
    for config_name, config in configs.items():
        config = config.model_copy(update={"budget_seconds": args.budget})
        for seed in seeds:
            t0 = time.perf_counter()
            try:
                routes, cost, gens, n_evals, diag = run_ga(
                    instance, vehicle, energy_model, stations, config, seed=seed
                )
            except Exception as exc:
                print(f"  FAILED {config_name} seed={seed}: {exc}", file=sys.stderr)
                continue
            wall = time.perf_counter() - t0

            total_distance = 0.0
            total_tw = 0.0
            total_cap = 0.0
            for route in routes:
                if len(route) <= 2:
                    continue
                result = evaluate_route(route, instance, energy_model, vehicle, stations)
                total_distance += result.cost.distance
                total_tw += result.violations["time_window"]
                total_cap += result.violations["capacity"]

            n_routes = len(routes)
            is_feasible = total_tw == 0.0 and total_cap == 0.0
            gap = ((total_distance - bk_dist) / bk_dist * 100) if (bk_dist and is_feasible) else None

            rows.append({
                "config": config_name,
                "seed": seed,
                "n_vehicles": n_routes,
                "total_distance": total_distance,
                "gap_pct": gap,
                "generations": gens,
                "n_evaluations": n_evals,
                "evals_per_sec": n_evals / wall if wall > 0 else 0,
                "wall_time_s": wall,
                "ls_time_share": diag.get("ls_time_share"),
                "feasible_fraction_avg": (
                    sum(diag.get("feasible_fractions", [])) / len(diag["feasible_fractions"])
                    if diag.get("feasible_fractions") else None
                ),
                "ls_vs_re_split_cost": None,
                "feasible": is_feasible,
            })

    df = pd.DataFrame(rows)
    results_dir = project_root() / "results"
    results_dir.mkdir(exist_ok=True)
    out_path = results_dir / "exp1_p_ls.parquet"
    df.to_parquet(out_path, index=False)

    print("\n## Experiment 1: p_ls and biased fitness (C101, 60s, 3 seeds)\n")
    summary = (
        df.groupby("config")
        .agg(
            n_vehicles_mean=("n_vehicles", "mean"),
            n_vehicles_std=("n_vehicles", "std"),
            distance_mean=("total_distance", "mean"),
            gap_mean=("gap_pct", "mean"),
            gap_std=("gap_pct", "std"),
            generations_mean=("generations", "mean"),
            generations_std=("generations", "std"),
            evals_per_sec_mean=("evals_per_sec", "mean"),
            ls_time_share_mean=("ls_time_share", "mean"),
            ff_avg_mean=("feasible_fraction_avg", "mean"),
        )
        .round(2)
    )
    try:
        print(summary.to_markdown())
    except ImportError:
        print(summary.to_string())

    print("\nPer-seed detail:")
    print(df[["config", "seed", "n_vehicles", "total_distance", "gap_pct", "generations", "evals_per_sec", "ls_time_share"]].to_string(index=False))
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
