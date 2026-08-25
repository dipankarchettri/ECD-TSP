"""Extend the Week 7 MILP baseline past 5-customer instances (docs/07 sec
7.3): all 24 Schneider 10-/15-customer instances, 300s time budget each.

Uses the just-fixed solve_milp_exact (src/evrp/optimise/milp_exact.py),
which now extracts a real feasible incumbent on timeout instead of
discarding it as a false "infeasible" whenever scipy's res.success stays
False (true for every time-limited run, proven-optimal or not).

For each instance: records whether MILP proved optimality or only found a
best incumbent (with its MIP gap), and compares against the GA's existing
E2 result (already computed at 30 seeds, 60s budget, in
results/e2_full_results.parquet) for that same instance -- reusing that
data rather than re-running the GA.

Parallelised across instances (each solve_milp_exact call is one process);
resumable via JSONL checkpoint, same pattern as run_e2_full.py.
"""

from __future__ import annotations

import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import pandas as pd

from evrp.paths import project_root

ROOT = project_root()
SCHNEIDER_DIR = ROOT / "data/instances/benchmark/schneider"
RESULTS_JSONL = ROOT / "results" / "milp_c10_c15_results.jsonl"
RESULTS_PARQUET = ROOT / "results" / "milp_c10_c15_results.parquet"

TIME_LIMIT_S = 300.0
N_WORKERS = os.cpu_count() or 4

INSTANCES = [
    "c101C10", "c104C10", "c202C10", "c205C10",
    "r102C10", "r103C10", "r201C10", "r203C10",
    "rc102C10", "rc108C10", "rc201C10", "rc205C10",
    "c103C15", "c106C15", "c202C15", "c208C15",
    "r102C15", "r105C15", "r202C15", "r209C15",
    "rc103C15", "rc108C15", "rc202C15", "rc204C15",
]


def _run_one(name: str) -> dict:
    import time as _time

    from evrp.data.benchmark import parse_schneider
    from evrp.model.energy import AbstractUnitRateModel
    from evrp.optimise.milp_exact import solve_milp_exact

    try:
        inst = parse_schneider(SCHNEIDER_DIR / f"{name}.txt")
        energy_model = AbstractUnitRateModel(rate=inst.metadata["energy_rate"])
        vehicle = inst.vehicles[0]

        t0 = _time.perf_counter()
        routes, cost, diag = solve_milp_exact(
            inst, energy_model, vehicle, time_limit_s=TIME_LIMIT_S
        )
        wall = _time.perf_counter() - t0

        return dict(
            instance=name, ok=True, error=None,
            solver_status=diag.solver_status, feasible=diag.feasible,
            mip_gap=diag.gap, cost=cost, n_vehicles=len(routes),
            wall_s=wall,
        )
    except Exception as exc:  # noqa: BLE001
        return dict(
            instance=name, ok=False, error=f"{type(exc).__name__}: {exc}",
            solver_status=None, feasible=None, mip_gap=None,
            cost=None, n_vehicles=None, wall_s=None,
        )


def _completed() -> set[str]:
    if not RESULTS_JSONL.exists():
        return set()
    done = set()
    with RESULTS_JSONL.open() as f:
        for line in f:
            line = line.strip()
            if line:
                done.add(json.loads(line)["instance"])
    return done


def main():
    assert len(INSTANCES) == 24
    done = _completed()
    todo = [n for n in INSTANCES if n not in done]
    print(
        f"{len(INSTANCES)} total, {len(done)} already done, "
        f"{len(todo)} remaining. {N_WORKERS} workers, {TIME_LIMIT_S}s each.",
        flush=True,
    )

    RESULTS_JSONL.parent.mkdir(exist_ok=True)
    t_start = time.perf_counter()
    n_done = 0

    with RESULTS_JSONL.open("a") as out_f:
        with ProcessPoolExecutor(max_workers=min(N_WORKERS, len(todo) or 1)) as pool:
            futures = {pool.submit(_run_one, n): n for n in todo}
            for fut in as_completed(futures):
                name = futures[fut]
                row = fut.result()
                out_f.write(json.dumps(row) + "\n")
                out_f.flush()
                n_done += 1
                elapsed = time.perf_counter() - t_start
                status = "OK" if row["ok"] else f"FAILED ({row['error']})"
                print(
                    f"[{n_done}/{len(todo)}] {name}: {status} "
                    f"solver_status={row.get('solver_status')} "
                    f"gap={row.get('mip_gap')} elapsed={elapsed:.0f}s",
                    flush=True,
                )

    rows = [
        json.loads(line) for line in RESULTS_JSONL.read_text().splitlines()
        if line.strip()
    ]
    df = pd.DataFrame(rows)
    df.to_parquet(RESULTS_PARQUET, index=False)
    print(f"\nWrote {len(df)} rows to {RESULTS_PARQUET}")
    cols = ["instance", "solver_status", "feasible", "mip_gap", "cost", "n_vehicles"]
    print(df[cols])


if __name__ == "__main__":
    main()
