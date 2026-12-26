"""E3 / RQ1: what is the LP charging layer worth? (docs/08 sec E3)

    python scripts/run_e3.py --config configs/experiment/e3_charging.yaml

"fixed" rows charge the same routes by four rules. "loop" rows compare the GA
with the LP inside against without, at the same time budget; both final plans
are then charged by the LP, so they are measured alike. Resumable.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
import yaml

from evrp.analysis.stats import wilcoxon
from evrp.paths import project_root

ROOT = project_root()
RULES = {"full": "full", "greedy": "greedy", "idle": "idle", "lp": None}
TOL = 1e-6


def _charge(routes: list[list[int]], rule: str, inst, model) -> dict:
    """Totals over one plan charged by one rule. `charging_cost` is what the
    LP minimises: energy bought x (price + wear) + time weight x return time."""
    from evrp.optimise.evaluator import (
        _build_arc_arrays,
        _node_from_route,
        evaluate_route,
    )
    from evrp.optimise.lp_charging import solve_charging_lp
    from evrp.optimise.types import CostWeights, VehicleSpec

    weights, vehicle = CostWeights(), inst.vehicles[0]
    stations = {s.id: s for s in inst.stations}
    out = dict(kwh=0.0, energy_cost=0.0, route_time=0.0, lateness=0.0,
               shortfall=0.0, runtime_s=0.0)
    for route in routes:
        start = time.perf_counter()
        if rule == "lp":
            energy, travel = _build_arc_arrays(route, inst, model)
            res = solve_charging_lp(
                _node_from_route(route, inst, stations), energy, travel,
                VehicleSpec.from_vehicle(vehicle), start_time=inst.depot.tw_start_s)
            bought = {i: float(z) for i, z in enumerate(res.energy_purchased)}
            back = float(res.service_start[-1])
            late, short = float(res.lateness.sum()), float(res.soc_shortfall.sum())
        else:
            res = evaluate_route(
                route, inst, model, vehicle, stations, charge_policy=RULES[rule])
            bought = res.charge_kwh
            back = res.arrival_s[-1]
            late, short = res.violations["time_window"], res.violations["soc"]
        out["runtime_s"] += time.perf_counter() - start
        for pos, kwh in bought.items():
            if route[pos] in stations:
                out["kwh"] += kwh
                out["energy_cost"] += kwh * (
                    stations[route[pos]].price + weights.degradation)
        out["route_time"] += back - inst.depot.tw_start_s
        out["lateness"] += late
        out["shortfall"] += short
    out["charging_cost"] = out["energy_cost"] + weights.time * out["route_time"]
    out["feasible"] = out["lateness"] < TOL and out["shortfall"] < TOL
    return out


def run_one(path: str, seed: int, cfg: dict) -> list[dict]:
    from evrp.config import GAConfig
    from evrp.data.benchmark import parse_schneider
    from evrp.domain.entities import Instance
    from evrp.ga.engine import run_ga
    from evrp.model.energy import AbstractUnitRateModel, ConstantRateModel

    if path.endswith(".txt"):
        inst = parse_schneider(ROOT / path)
        model = AbstractUnitRateModel(rate=inst.metadata["energy_rate"])
    else:
        inst = Instance.from_json(ROOT / path)
        model = ConstantRateModel(cfg["constant_rate_kwh_per_km"])
    stations = {s.id: s for s in inst.stations}
    rows = []
    for tier in ("t0", "t1"):
        ga = GAConfig(**cfg["ga"], cascade_tier=tier)
        with contextlib.redirect_stdout(io.StringIO()):
            routes, cost, gens, evals, diag = run_ga(
                inst, inst.vehicles[0], model, stations, ga, seed=seed)
        key = dict(instance=Path(path).stem, seed=seed)
        plan = dict(
            n_vehicles=len(routes), ga_cost=cost, generations=gens,
            solver_feasible=diag["feasible"],
            distance=sum(float(inst.distance_m[a, b]) for r in routes
                         for a, b in zip(r, r[1:], strict=False)),
            n_stops=sum(n in stations for r in routes for n in r))
        if tier == "t0":
            rows += [
                key | plan | dict(part="fixed", variant=rule)
                | _charge(routes, rule, inst, model) for rule in RULES]
        rows.append(
            key | plan | dict(part="loop", variant=tier)
            | _charge(routes, "lp", inst, model))
    return rows


def summarise(df: pd.DataFrame) -> None:
    fixed = df[df["part"] == "fixed"]
    print("\nSame routes, four charging rules (mean over plans):")
    print(fixed.groupby("variant", sort=False)[[
        "kwh", "energy_cost", "route_time", "charging_cost", "feasible", "runtime_s",
    ]].mean().round(4).to_string())
    key = ["instance", "seed"]
    ok = fixed.pivot_table(index=key, columns="variant", values="feasible").all(axis=1)
    cost = fixed.pivot_table(index=key, columns="variant", values="charging_cost")
    print("\nLP saving on plans where the other rule is feasible too, percent:")
    for rule in ("full", "greedy", "idle"):
        both = fixed[fixed["variant"] == rule].set_index(key)["feasible"].astype(bool)
        c = cost[both.reindex(cost.index)]
        saving = 100 * (1 - c["lp"] / c[rule])
        print(f"  vs {rule:7s} n={len(c)} mean={saving.mean():.2f} "
              f"max={saving.max():.2f}")
    print(f"  ({int(ok.sum())} of {len(ok)} plans feasible under every rule)")

    loop = df[df["part"] == "loop"].copy()
    loop["objective"] = loop["distance"] + loop["energy_cost"] + loop["route_time"]
    print("\nLP inside the GA (t1) against without (t0), same time budget:")
    print(loop.groupby("variant")[[
        "n_vehicles", "objective", "distance", "energy_cost", "route_time",
        "generations", "feasible",
    ]].mean().round(2).to_string())
    for col in ("n_vehicles", "objective"):
        wide = loop.pivot_table(index="instance", columns="variant", values=col)
        print(col, wilcoxon(wide["t1"], wide["t0"]))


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
    done = {(r["instance"], r["seed"]) for r in rows}
    todo = [(p, s) for s in cfg["seeds"] for p in cfg["instances"]
            if (Path(p).stem, s) not in done]
    print(f"{len(todo)} plans to do, {len(done)} done", flush=True)
    os.environ["OMP_NUM_THREADS"] = "1"
    with jsonl.open("a") as f, ProcessPoolExecutor(cfg["workers"]) as pool:
        futures = [pool.submit(run_one, p, s, cfg) for p, s in todo]
        for i, future in enumerate(as_completed(futures), 1):
            new = future.result()
            rows += new
            f.write("".join(json.dumps(r) + "\n" for r in new))
            f.flush()
            print(f"{i}/{len(todo)}", flush=True)
    df = pd.DataFrame(rows)
    df.to_parquet(ROOT / f"{cfg['output']}.parquet", index=False)
    summarise(df)


if __name__ == "__main__":
    main()
