#!/usr/bin/env python3
"""Static EVRP solver — run GA on a benchmark instance from the command line.

Usage:
    python scripts/run_static.py \
        --instance data/instances/benchmark/solomon/C1/C101.csv \
        --config configs/ga.yaml \
        --seed 42

Outputs KPI row to results/<run_id>.parquet and prints breakdown + gap to
best-known where best_known.yaml has a value.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from evrp.config import GAConfig
from evrp.data.benchmark import parse_schneider, parse_solomon
from evrp.ga.engine import run_ga
from evrp.model.energy import AbstractUnitRateModel
from evrp.optimise.evaluator import evaluate_route
from evrp.paths import project_root


def _load_instance(path: Path):
    """Dispatch by file extension: Schneider benchmark files are .txt,
    Solomon files are .csv. Previously both branches called parse_solomon
    unconditionally -- Schneider files were silently mis-parsed with the
    wrong format (no energy_rate/station metadata at all), and this
    script's run_ga call also still unpacked the pre-M6 4-tuple return
    (routes, cost, generations, n_evaluations) where run_ga has returned
    a 5-tuple (...+ diagnostics) since local search/biased fitness/
    adaptive penalties were added -- this script would have crashed on
    the very first call. Both fixed together while resurrecting it for
    M8 (see m7.md).
    """
    if path.suffix == ".txt":
        return parse_schneider(path)
    return parse_solomon(path)


def _best_known(instance_name: str) -> float | None:
    """Read best-known distance from data/instances/benchmark/best_known.yaml."""
    root = project_root()
    path = root / "data/instances/benchmark/best_known.yaml"
    data = yaml.safe_load(path.read_text())
    for source_key in ("schneider", "solomon"):
        entry = data.get(source_key, {}).get(instance_name)
        if entry is not None:
            obj = entry.get("objective")
            if obj is not None:
                return float(obj)
    return None


def _best_known_vehicles(instance_name: str) -> int | None:
    """Read best-known vehicle count from best_known.yaml."""
    root = project_root()
    path = root / "data/instances/benchmark/best_known.yaml"
    data = yaml.safe_load(path.read_text())
    for source_key in ("schneider", "solomon"):
        entry = data.get(source_key, {}).get(instance_name)
        if entry is not None:
            v = entry.get("vehicles")
            if v is not None:
                return int(v)
    return None


def main() -> int:
    p = argparse.ArgumentParser(description="Static EVRP solver (GA)")
    p.add_argument("--instance", required=True, help="Path to instance CSV")
    p.add_argument("--config", required=True, help="Path to GA config YAML")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--c-vehicle", type=float, default=None,
                   help="Override cost.vehicle for this run")
    args = p.parse_args()

    instance_path = Path(args.instance)
    if not instance_path.exists():
        print(f"Instance not found: {instance_path}", file=sys.stderr)
        return 1

    # Load config
    ga_cfg_raw = yaml.safe_load(Path(args.config).read_text())
    # Also load top-level default for other keys
    default_raw = yaml.safe_load(
        (project_root() / "configs/default.yaml").read_text()
    )
    # Merge: ga_cfg_raw overrides default_raw["ga"]
    merged_ga = {**default_raw.get("ga", {}), **ga_cfg_raw}
    config = GAConfig(**merged_ga)
    if args.c_vehicle is not None:
        config = config.model_copy(update={"c_vehicle": args.c_vehicle})

    # Load instance
    instance = _load_instance(instance_path)
    instance_name = instance.metadata.get("instance_name", instance_path.stem)
    vehicle = instance.vehicles[0]
    stations = {s.id: s for s in instance.stations}

    # Energy model: None for no-energy instances (Solomon), else rate from metadata
    rate = instance.metadata.get("energy_rate")
    if rate is None:
        energy_model = None
    else:
        energy_model = AbstractUnitRateModel(rate=rate)

    print(f"Instance: {instance_name}")
    print(f"  Customers: {len(instance.customers)}, Stations: {len(instance.stations)}")
    print(f"  Energy model: {energy_model}")
    print(f"  Config: pop={config.population_size}, lam={config.offspring_per_generation}, "
          f"p_mut={config.p_mutation}, budget={config.budget_seconds}s")
    print(f"  Seed: {args.seed}")
    print()

    t0 = time.perf_counter()
    routes, best_cost, generations, n_evals, diagnostics = run_ga(
        instance, vehicle, energy_model, stations, config, seed=args.seed
    )
    wall = time.perf_counter() - t0

    print(f"Best cost (distance + penalty): {best_cost:.4f}")
    print(f"Generations: {generations}, Evaluations: {n_evals}")
    print(f"Evaluations/sec: {n_evals / wall:.1f}")
    print(f"Routes: {len(routes)}")

    # Compute per-route stats and aggregate feasibility
    total_distance = 0.0
    total_tw_violation = 0.0
    total_cap_violation = 0.0
    total_soc_violation = 0.0
    total_charging_cost = 0.0
    feasible_routes = 0
    violating_customers: set[int] = set()
    for route in routes:
        if len(route) <= 2:
            continue
        result = evaluate_route(route, instance, energy_model, vehicle, stations)
        total_distance += result.cost.distance
        total_tw_violation += result.violations["time_window"]
        total_cap_violation += result.violations["capacity"]
        # SoC violations were previously ignored entirely here -- a route
        # with a real energy shortfall would have been reported feasible
        # as long as TW/capacity were clean, the same "tier-agnostic
        # feasibility" gap fixed elsewhere in the GA engine this session
        # (m7.md).
        total_soc_violation += result.violations["soc"]
        total_charging_cost += result.cost.battery
        if result.feasible:
            feasible_routes += 1
        else:
            # Customers contributing to a violation — heuristic: all in route
            for node in route:
                if node != 0:
                    violating_customers.add(node)

    n_vehicles_used = len(routes)
    is_feasible = (
        total_tw_violation == 0.0
        and total_cap_violation == 0.0
        and total_soc_violation == 0.0
    )

    print(f"\nFeasible: {is_feasible}")
    print(f"Total distance: {total_distance:.4f}")
    print(f"Vehicles used: {n_vehicles_used}")
    print(f"Routes feasible: {feasible_routes}/{len([r for r in routes if len(r) > 2])}")
    print(f"TW violation total: {total_tw_violation:.4f} s")
    print(f"Capacity violation total: {total_cap_violation:.4f} kg")
    print(f"SoC violation total: {total_soc_violation:.4f} kWh")
    print(f"Charging cost: {total_charging_cost:.4f}")
    print(f"Customers on violating routes: {len(violating_customers)}")

    bk = _best_known(instance_name)
    bk_vehicles = _best_known_vehicles(instance_name)
    gap_distance: float | None = None
    gap_vehicles: float | None = None
    if bk is not None:
        if is_feasible:
            gap_distance = (total_distance - bk) / bk * 100
            print(f"\nBest-known: {bk:.4f} distance, {bk_vehicles} vehicles")
            print(f"Gap (distance): {gap_distance:.2f}%")
        else:
            print(f"\nBest-known: {bk:.4f} distance, {bk_vehicles} vehicles")
            print("Gap: NOT REPORTED — solution is infeasible.")
    else:
        print("\nNo best-known recorded in best_known.yaml")

    if bk_vehicles is not None and is_feasible:
        gap_vehicles = (n_vehicles_used - bk_vehicles) / bk_vehicles * 100
        print(f"Gap (vehicles): {gap_vehicles:.2f}% ({n_vehicles_used} vs {bk_vehicles})")

    # Write KPI row
    root = project_root()
    results_dir = root / "results"
    results_dir.mkdir(exist_ok=True)
    run_id = (
        f"{instance_name}_{config.population_size}pop_{config.budget_seconds}s_"
        f"seed{args.seed}"
    )
    row = {
        "run_id": run_id,
        "instance": instance_name,
        "seed": args.seed,
        "population_size": config.population_size,
        "offspring_per_generation": config.offspring_per_generation,
        "p_mutation": config.p_mutation,
        "budget_seconds": config.budget_seconds,
        "feasible": is_feasible,
        "total_distance": total_distance,
        "n_vehicles_used": n_vehicles_used,
        "tw_violation_total": total_tw_violation,
        "cap_violation_total": total_cap_violation,
        "soc_violation_total": total_soc_violation,
        "charging_cost": total_charging_cost,
        "n_violating_customers": len(violating_customers),
        "best_known_distance": bk,
        "best_known_vehicles": bk_vehicles,
        "gap_distance_pct": gap_distance,
        "gap_vehicles_pct": gap_vehicles,
        "generations": generations,
        "n_evaluations": n_evals,
        "evals_per_sec": n_evals / wall,
        "wall_time_s": wall,
    }
    df = pd.DataFrame([row])
    out = results_dir / f"{run_id}.parquet"
    df.to_parquet(out, index=False)
    print(f"\nResults written to {out}")

    return 0


if __name__ == "__main__":
    sys.exit(main())