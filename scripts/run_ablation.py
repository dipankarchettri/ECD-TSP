#!/usr/bin/env python3
"""Milestone 6 ablation runner: 4 configs x 5 seeds on Solomon C101.

Configurations (incremental):
    baseline       plain GA (M5)
    +ls            + local search
    +bf            + biased fitness (on top of +ls)
    +ap            + sub-populations & adaptive penalties (on top of +ls +bf)

Outputs: printed markdown table + results/ablation_m6.parquet
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import pandas as pd
import yaml

from evrp.config import GAConfig, load_config
from evrp.data.benchmark import parse_solomon
from evrp.ga.engine import run_ga
from evrp.model.energy import AbstractUnitRateModel
from evrp.optimise.evaluator import evaluate_route
from evrp.optimise.split import prins_split
from evrp.paths import project_root


def _make_configs() -> dict[str, GAConfig]:
    """Four ablation configs built from ga.yaml defaults."""
    root = project_root()
    default_path = root / "configs/default.yaml"
    ga_path = root / "configs/ga.yaml"

    base_raw = yaml.safe_load(default_path.read_text())
    ga_raw = yaml.safe_load(ga_path.read_text())
    merged = {**base_raw.get("ga", {}), **ga_raw}

    def make(**overrides) -> GAConfig:
        raw = dict(merged)
        raw.update(overrides)
        return GAConfig(**raw)

    return {
        "baseline": make(
            use_local_search=False,
            use_biased_fitness=False,
            use_subpops_and_adaptive=False,
        ),
        "+ls": make(
            use_local_search=True,
            p_ls=0.20,
            use_biased_fitness=False,
            use_subpops_and_adaptive=False,
        ),
        "+bf": make(
            use_local_search=True,
            p_ls=0.20,
            use_biased_fitness=True,
            n_elite=8,
            n_close=5,
            use_subpops_and_adaptive=False,
        ),
        "+ap": make(
            use_local_search=True,
            p_ls=0.20,
            use_biased_fitness=True,
            n_elite=8,
            n_close=5,
            use_subpops_and_adaptive=True,
            target_feasible_frac=0.40,
            omega_cap=500.0,
            omega_tw=10.0,
            omega_soc=500.0,
            omega_min=0.01,
            omega_max=10000.0,
            penalty_adapt_interval=25,
        ),
    }


def _best_known(instance_name: str) -> tuple[float | None, int | None]:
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
    p = argparse.ArgumentParser(description="M6 ablation runner")
    p.add_argument("--instance", default="data/instances/benchmark/solomon/C1/C101.csv")
    p.add_argument("--seeds", default="1,2,3,4,5")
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
    energy_model = None  # Solomon: no energy

    bk_dist, bk_veh = _best_known(instance_name)
    configs = _make_configs()
    seeds = [int(s) for s in args.seeds.split(",")]

    print(f"Instance: {instance_name} ({len(instance.customers)} customers)")
    print(f"Best-known: {bk_dist} distance, {bk_veh} vehicles")
    print(f"Configs x Seeds: {len(configs)} x {len(seeds)} = {len(configs) * len(seeds)} runs\n")

    rows: list[dict] = []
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

            # Per-route stats
            total_distance = 0.0
            total_tw = 0.0
            total_cap = 0.0
            feasible_routes = 0
            for route in routes:
                if len(route) <= 2:
                    continue
                result = evaluate_route(route, instance, energy_model, vehicle, stations)
                total_distance += result.cost.distance
                total_tw += result.violations["time_window"]
                total_cap += result.violations["capacity"]
                if result.feasible:
                    feasible_routes += 1

            n_routes = len(routes)
            is_feasible = total_tw == 0.0 and total_cap == 0.0
            gap = ((total_distance - bk_dist) / bk_dist * 100) if (bk_dist and is_feasible) else None

            # LS cost vs re-split cost
            ls_vs_split = None
            if "+ls" in config_name or "+bf" in config_name or "+ap" in config_name:
                try:
                    all_genes = []
                    for r in routes:
                        for node in r:
                            if node != 0:
                                all_genes.append(node)
                    if all_genes:
                        re_split_routes, re_split_cost = prins_split(
                            all_genes, instance, energy_model, vehicle, stations
                        )
                        # Recompute cost with c_vehicle
                        re_split_total = config.c_vehicle * len(re_split_routes)
                        for r in re_split_routes:
                            res = evaluate_route(r, instance, energy_model, vehicle, stations)
                            re_split_total += res.cost.distance + res.cost.energy + res.cost.time + res.cost.penalty
                        ls_vs_split = cost - re_split_total
                except Exception:
                    pass

            row = {
                "config": config_name,
                "seed": seed,
                "n_vehicles": n_routes,
                "total_distance": total_distance,
                "gap_pct": gap,
                "n_evaluations": n_evals,
                "evals_per_sec": n_evals / wall if wall > 0 else 0,
                "wall_time_s": wall,
                "generations": gens,
                "ls_time_share": diag.get("ls_time_share"),
                "feasible_fraction_avg": (
                    sum(diag.get("feasible_fractions", [])) / len(diag["feasible_fractions"])
                    if diag.get("feasible_fractions") else None
                ),
                "pool_feasible_final": diag.get("pool_feasible_sizes", [None])[-1] if diag.get("pool_feasible_sizes") else None,
                "pool_infeasible_final": diag.get("pool_infeasible_sizes", [None])[-1] if diag.get("pool_infeasible_sizes") else None,
                "omega_tw_final": diag.get("omega_tw_final"),
                "omega_tw_min": min(diag.get("omega_tw_trajectory", [])) if diag.get("omega_tw_trajectory") else None,
                "omega_tw_max": max(diag.get("omega_tw_trajectory", [])) if diag.get("omega_tw_trajectory") else None,
                "ls_vs_re_split_cost": ls_vs_split,
                "feasible": is_feasible,
                "adapt_events": diag.get("adapt_events", []),
            }
            rows.append(row)

    df = pd.DataFrame(rows)
    results_dir = project_root() / "results"
    results_dir.mkdir(exist_ok=True)
    out_path = results_dir / "ablation_m6.parquet"
    df.to_parquet(out_path, index=False)
    print(f"\nResults written to {out_path}")

    # Summary table
    n_seeds_run = len(df["seed"].unique())
    print(f"\n## Ablation summary (C101, 60s, mean over {n_seeds_run} seeds)\n")
    summary = (
        df.groupby("config")
        .agg(
            n_vehicles_mean=("n_vehicles", "mean"),
            n_vehicles_std=("n_vehicles", "std"),
            generations_mean=("generations", "mean"),
            generations_std=("generations", "std"),
            distance_mean=("total_distance", "mean"),
            gap_mean=("gap_pct", "mean"),
            gap_std=("gap_pct", "std"),
            evals_per_sec_mean=("evals_per_sec", "mean"),
            ls_time_share_mean=("ls_time_share", "mean"),
            ff_avg_mean=("feasible_fraction_avg", "mean"),
            pool_feas_final_mean=("pool_feasible_final", "mean"),
            pool_infeas_final_mean=("pool_infeasible_final", "mean"),
            omega_tw_final_mean=("omega_tw_final", "mean"),
            ls_vs_split_mean=("ls_vs_re_split_cost", "mean"),
        )
        .round(2)
    )
    try:
        print(summary.to_markdown())
    except ImportError:
        print(summary.to_string())

    # Per-seed detail for ls_vs_split
    if "ls_vs_re_split_cost" in df.columns:
        ls_detail = df[df["ls_vs_re_split_cost"].notna()][
            ["config", "seed", "ls_vs_re_split_cost"]
        ]
        if not ls_detail.empty:
            print("\n## LS gain vs re-Split (negative = LS improved over re-encode)\n")
            try:
                print(ls_detail.to_markdown(index=False))
            except ImportError:
                print(ls_detail.to_string(index=False))

    # +ap omega_tw trajectory
    ap_rows = df[df["config"] == "+ap"]
    if not ap_rows.empty:
        print("\n## +ap omega_tw trajectory per seed\n")
        for _, row in ap_rows.iterrows():
            print(f"  seed={row['seed']}: final={row['omega_tw_final']:.1f}, "
                  f"min={row['omega_tw_min']:.1f}, max={row['omega_tw_max']:.1f}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
