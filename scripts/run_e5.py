"""E5 / RQ3: does the energy model matter? (docs/08 sec E5)

    python scripts/run_e5.py --config configs/experiment/e5_energy_model.yaml

Plans the day with each energy model, then drives every plan under the full
physics model with exactly the charges the plan decided on. Resumable.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from evrp.analysis.stats import friedman
from evrp.paths import project_root

ROOT = project_root()
TOL = 1e-6


def _calibrated_rate(inst, physics, cfg: dict) -> float:
    """Constant rate that agrees with the physics model over all arcs between
    the depot and customers, at the temperature charging is planned for."""
    from evrp.domain.entities import Arc
    from evrp.model.energy import calibrate_constant_rate
    from evrp.optimise.evaluator import planning_temperature_c

    nodes = [0, *(c.id for c in inst.customers)]
    if inst.elevation_delta_m is not None:
        climb = inst.elevation_delta_m
    else:
        climb = np.subtract.outer(inst.elevation_m, inst.elevation_m).T
    arcs = [
        Arc(a, b, float(inst.distance_m[a, b]), float(inst.duration_s[a, b]),
            float(climb[a, b]))
        for a in nodes for b in nodes if a != b]
    return calibrate_constant_rate(
        physics, arcs, cfg["calibration_payload_kg"],
        planning_temperature_c(inst, physics))


def run_one(path: str, seed: int, cfg: dict) -> list[dict]:
    from evrp.config import GAConfig
    from evrp.domain.entities import Instance
    from evrp.ga.engine import run_ga
    from evrp.model.energy import ConstantRateModel, PhysicsModel
    from evrp.optimise.evaluator import evaluate_route

    inst = Instance.from_json(ROOT / path)
    vehicle, stations = inst.vehicles[0], {s.id: s for s in inst.stations}
    physics = PhysicsModel()
    rate = _calibrated_rate(inst, physics, cfg)
    flat = replace(
        inst, elevation_m=np.zeros(len(inst.distance_m)), elevation_delta_m=None)
    planners = {
        "textbook": (ConstantRateModel(cfg["textbook_rate_kwh_per_km"]), inst),
        "calibrated": (ConstantRateModel(rate), inst),
        "physics-flat": (physics, replace(flat, temperature_c=None)),
        "physics-elevation": (physics, replace(inst, temperature_c=None)),
        "physics-full": (physics, inst),
    }
    floor = vehicle.soc_min_frac * vehicle.capacity_kwh
    rows, edges = [], {}
    for name, (model, seen) in planners.items():
        with contextlib.redirect_stdout(io.StringIO()):
            routes, cost, *_, diag = run_ga(
                seen, vehicle, model, stations, GAConfig(**cfg["ga"]), seed=seed)
        row = dict(
            instance=Path(path).stem, seed=seed, planner=name, rate=rate,
            planned_cost=cost, solver_feasible=diag["feasible"],
            n_vehicles=len(routes), planned_kwh=0.0, realised_kwh=0.0,
            distance=0.0, charged_kwh=0.0, lateness=0.0, n_below_reserve=0,
            n_stranded=0, n_stops=0)
        for route in routes:
            plan = evaluate_route(route, seen, model, vehicle, stations)
            stops = [i for i, n in enumerate(route) if n in stations]
            real = evaluate_route(
                route, inst, physics, vehicle, stations,
                fixed_charge_kwh={i: plan.charge_kwh.get(i, 0.0) for i in stops})
            # Missing energy adds up: the walk goes on from the floor each
            # time. Below the reserve is a broken rule, below zero a tow.
            *on_road, at_home = real.shortfall_kwh
            missing = sum(on_road) + max(0.0, at_home - vehicle.home_reserve_kwh)
            row["planned_kwh"] += plan.cost.energy
            row["realised_kwh"] += real.cost.energy
            row["distance"] += real.cost.distance
            row["charged_kwh"] += sum(real.charge_kwh.values())
            row["lateness"] += real.violations["time_window"]
            row["n_below_reserve"] += max(real.shortfall_kwh) > TOL
            row["n_stranded"] += missing > floor + TOL
            row["n_stops"] += len(stops)
        edges[name] = {(a, b) for r in routes for a, b in zip(r, r[1:], strict=False)}
        rows.append(row)
    for row in rows:
        mine, best = edges[row["planner"]], edges["physics-full"]
        row["edges_differ"] = len(mine ^ best) / (len(mine) + len(best))
    return rows


def summarise(df: pd.DataFrame) -> None:
    df["energy_error_pct"] = 100 * (df["planned_kwh"] / df["realised_kwh"] - 1)
    for name, g in df.groupby("instance"):
        print(f"\n{name}: calibrated rate {g['rate'].iloc[0]:.4f} kWh/km. "
              "Mean per plan:")
        print(g.groupby("planner", sort=False)[[
            "n_vehicles", "distance", "planned_kwh", "realised_kwh",
            "energy_error_pct", "n_stops", "n_below_reserve", "n_stranded",
            "edges_differ",
        ]].mean().round(3).to_string())
        print(friedman(g.pivot_table(
            index="seed", columns="planner", values="realised_kwh")))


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
    print(f"{len(todo)} days to do, {len(done)} done", flush=True)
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
