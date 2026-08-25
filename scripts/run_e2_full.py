"""M8 static results, full E2 spec (docs/07 sec 7.3 week 8; docs/08 sec E2).

92 Schneider instances (36 small + 56 large) x 30 seeds = 2760 runs. The
pilot (scripts/run_e2_static_pilot.py) scoped this down to 3 large
instances x 5 seeds because best_known.yaml only had 10/56 large
references and no small ones; that gap is now closed (m7.md/the session
that added Yu, Anh & Chen 2023's Table A1-A7 data) so the full spec is
reportable.

Config: configs/experiment/e2_static_pilot.yaml, use_local_search only.
This is the one configuration that was never the worst option on any of
the three pilot-tested instances (m7.md's thirty-first finding) -- the
full M6 feature set (biased fitness + adaptive penalties/sub-populations)
is not used here because its own tuning (chosen against Solomon C101) was
shown not to transfer cleanly to Schneider-large scale.

Parallelized across (instance, seed) pairs with a process pool sized to
the machine's core count, since 2760 x 60s serial is ~46 core-hours.
Resumable: results are appended to a JSONL file as each run completes, and
on restart, already-completed (instance, seed) pairs are skipped. Meant to
run for several hours as a background job -- run with nohup and check the
JSONL's line count / the log to monitor progress; do not wrap in a short
`timeout`.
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
RESULTS_JSONL = ROOT / "results" / "e2_full_results.jsonl"
RESULTS_PARQUET = ROOT / "results" / "e2_full_results.parquet"

SEEDS = list(range(1, 31))  # 30 seeds, docs/08 sec E2
N_WORKERS = os.cpu_count() or 4


def _all_instance_names() -> list[str]:
    """All 92 Schneider instances: 56 large (name_21.txt) + 36 small (nameCn.txt)."""
    names = sorted(p.stem for p in SCHNEIDER_DIR.glob("*.txt") if p.stem != "readme")
    return names


def _best_known(name: str) -> tuple[float | None, int | None]:
    data = yaml.safe_load(BEST_KNOWN_PATH.read_text())
    entry = data.get("schneider", {}).get(name)
    if entry is None:
        return None, None
    return entry.get("objective"), entry.get("vehicles")


def _run_one(name: str, seed: int) -> dict:
    """Runs in a worker process: parse instance, run GA, return a result row.

    Imports are local to this function so each worker process does its own
    (cheap) import rather than relying on fork-inherited state, and so a
    single instance's parse/GA failure can be caught and reported as a row
    rather than killing the whole pool.
    """
    import time as _time

    from evrp.config import GAConfig
    from evrp.data.benchmark import parse_schneider
    from evrp.ga.engine import run_ga
    from evrp.model.energy import AbstractUnitRateModel

    try:
        cfg_dict = yaml.safe_load(CONFIG_PATH.read_text())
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
            instance=name, seed=seed, ok=True, error=None,
            cost=cost, distance=total_distance, n_vehicles=n_vehicles,
            generations=gens, evals=evals, wall_s=wall,
            best_known=bk_obj, best_known_vehicles=bk_veh,
            gap_distance_pct=gap_distance, gap_vehicles_pct=gap_vehicles,
        )
    except Exception as exc:  # noqa: BLE001 -- must not kill the batch
        return dict(
            instance=name, seed=seed, ok=False, error=f"{type(exc).__name__}: {exc}",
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
            if not line:
                continue
            row = json.loads(line)
            pairs.add((row["instance"], row["seed"]))
    return pairs


def main():
    names = _all_instance_names()
    assert len(names) == 92, f"expected 92 Schneider instances, found {len(names)}"

    all_pairs = [(name, seed) for name in names for seed in SEEDS]
    done = _completed_pairs()
    todo = [p for p in all_pairs if p not in done]

    print(
        f"{len(all_pairs)} total (instance, seed) pairs, "
        f"{len(done)} already done, {len(todo)} remaining. "
        f"{N_WORKERS} workers.",
        flush=True,
    )

    RESULTS_JSONL.parent.mkdir(exist_ok=True)
    t_start = time.perf_counter()
    n_completed_this_run = 0

    with RESULTS_JSONL.open("a") as out_f:
        with ProcessPoolExecutor(max_workers=N_WORKERS) as pool:
            futures = {
                pool.submit(_run_one, name, seed): (name, seed) for name, seed in todo
            }
            for fut in as_completed(futures):
                name, seed = futures[fut]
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
                    f"[{n_completed_this_run}/{len(todo)}] {name} seed={seed}: "
                    f"{status} elapsed={elapsed:.0f}s eta={eta_s:.0f}s",
                    flush=True,
                )

    # Rebuild the parquet snapshot from the full JSONL (not just this run's rows)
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
        print(f"\n{n_failed} runs failed (see 'error' column / {RESULTS_JSONL}):")
        for _, r in df[~df["ok"]].iterrows():
            print(f"  {r['instance']} seed={r['seed']}: {r['error']}")

    print("\n--- Per-instance summary (mean +- std over seeds), ok rows only ---\n")
    ok = df[df["ok"]]
    for name in names:
        sub = ok[ok["instance"] == name]
        if sub.empty:
            print(f"{name}: NO SUCCESSFUL RUNS")
            continue
        bk_obj, bk_veh = _best_known(name)
        line = (
            f"{name} (best_known={bk_obj}, {bk_veh} veh, n={len(sub)}/{len(SEEDS)}): "
            f"distance={sub['distance'].mean():.2f}+-{sub['distance'].std():.2f} "
            f"n_vehicles={sub['n_vehicles'].mean():.2f}+-{sub['n_vehicles'].std():.2f}"
        )
        if bk_obj:
            line += (
                f" gap_pct={sub['gap_distance_pct'].mean():.2f}"
                f"+-{sub['gap_distance_pct'].std():.2f}"
            )
        print(line)


if __name__ == "__main__":
    main()
