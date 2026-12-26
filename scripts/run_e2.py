"""E2 static results (docs/08 sec E2): every Schneider instance x 30 seeds.

    python scripts/run_e2.py --config configs/experiment/e2_static.yaml

Each row stores the routes, the charges and the verdict of an independent
checker (`evrp.analysis.verify`, which shares no code with the solver), so
results can be re-examined without re-running. Resumable: rows are appended
to a JSONL file and finished (instance, seed) pairs are skipped.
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

from evrp.paths import project_root

ROOT = project_root()


def run_one(name: str, seed: int, cfg: dict) -> dict:
    from evrp.analysis.verify import verify
    from evrp.config import GAConfig
    from evrp.data.benchmark import parse_schneider
    from evrp.ga.engine import run_ga
    from evrp.model.energy import AbstractUnitRateModel
    from evrp.optimise.evaluator import evaluate_route

    row = dict(instance=name, seed=seed, ok=False, error=None)
    try:
        path = ROOT / cfg["instance_dir"] / f"{name}.txt"
        inst = parse_schneider(path)
        model = AbstractUnitRateModel(rate=inst.metadata["energy_rate"])
        vehicle = inst.vehicles[0]
        stations = {s.id: s for s in inst.stations}
        ga = GAConfig(**cfg["ga"])
        if not name.endswith("_21"):
            ga.budget_seconds = cfg["small_budget_seconds"]
        with contextlib.redirect_stdout(io.StringIO()):
            routes, cost, gens, evals, diag = run_ga(
                inst, vehicle, model, stations, ga, seed=seed)
        charges = [
            evaluate_route(r, inst, model, vehicle, stations).charge_kwh
            for r in routes
        ]
        problems, distance = verify(path, routes, charges)
        row.update(
            ok=True, cost=cost, distance=distance, n_vehicles=len(routes),
            solver_feasible=diag["feasible"], verified=not problems,
            problems=problems, generations=gens, evals=evals,
            wall_s=diag["wall_time"], routes=routes,
            charges=[{str(k): v for k, v in c.items()} for c in charges],
            convergence=diag["convergence"],
        )
    except Exception as exc:  # one bad run must not end the batch
        row["error"] = f"{type(exc).__name__}: {exc}"
    return row


def summarise(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """One row per instance: median and best over seeds against the published
    fleet size and best-known distance."""
    known = yaml.safe_load((ROOT / cfg["best_known"]).read_text())["schneider"]
    fleet = yaml.safe_load((ROOT / cfg["reference_fleet"]).read_text())
    out = []
    for name, g in df[df["ok"] & df["verified"]].groupby("instance"):
        best = g.sort_values(["n_vehicles", "distance"]).iloc[0]
        bks = known[name]["objective"]
        ref = fleet.get(name, {}).get("vehicles")
        out.append(dict(
            instance=name, runs=len(g),
            vehicles_mean=g["n_vehicles"].mean(), vehicles_best=best["n_vehicles"],
            vehicles_published=ref,
            distance_mean=g["distance"].mean(), distance_best=best["distance"],
            best_known=bks, gap_mean_pct=100 * (g["distance"].mean() / bks - 1),
            gap_best_pct=100 * (best["distance"] / bks - 1),
            training=name in cfg["training_instances"],
        ))
    return pd.DataFrame(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", type=Path, required=True)
    cfg = yaml.safe_load(ap.parse_args().config.read_text())
    names = sorted(
        p.stem for p in (ROOT / cfg["instance_dir"]).glob("*.txt")
        if p.stem != "readme"
    )
    jsonl = ROOT / f"{cfg['output']}.jsonl"
    jsonl.parent.mkdir(exist_ok=True)
    rows = (
        [json.loads(x) for x in jsonl.read_text().splitlines()]
        if jsonl.exists() else []
    )
    done = {(r["instance"], r["seed"]) for r in rows}
    # Seed by seed, so an interrupted run still covers every instance.
    todo = [(n, s) for s in cfg["seeds"] for n in names if (n, s) not in done]
    print(f"{len(todo)} runs to do, {len(done)} done", flush=True)

    os.environ["OMP_NUM_THREADS"] = "1"
    start = time.perf_counter()
    with jsonl.open("a") as f, ProcessPoolExecutor(cfg["workers"]) as pool:
        futures = [pool.submit(run_one, n, s, cfg) for n, s in todo]
        for i, future in enumerate(as_completed(futures), 1):
            row = future.result()
            rows.append(row)
            f.write(json.dumps(row) + "\n")
            f.flush()
            if not (row["ok"] and row["verified"]):
                print("PROBLEM", row["instance"], row["seed"],
                      row["error"] or row["problems"], flush=True)
            if i % 50 == 0:
                rate = (time.perf_counter() - start) / i
                print(f"{i}/{len(todo)}, {rate * (len(todo) - i) / 3600:.1f} h left",
                      flush=True)

    df = pd.DataFrame(rows)
    df.drop(columns=["routes", "charges", "convergence", "problems"]).to_parquet(
        ROOT / f"{cfg['output']}.parquet", index=False)
    table = summarise(df, cfg)
    table.to_parquet(ROOT / f"{cfg['output']}_summary.parquet", index=False)
    print(table.to_string(float_format="%.2f"))


if __name__ == "__main__":
    main()
