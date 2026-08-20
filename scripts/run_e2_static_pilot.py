"""M8 static results pilot (docs/07 sec 7.3 week 8; docs/08 sec E2).

Full E2 spec is 56 large Schneider instances x 30 seeds -- not feasible in
one interactive session (same situation RQ1 and the M7 gate faced).
Scoped pilot: one instance per Schneider family (C/R/RC), chosen from the
10 large instances with a best-known reference populated in
data/instances/benchmark/best_known.yaml (see m7.md's station-duplication
and best-known-sourcing findings) -- otherwise "gap to best-known" has
nothing to report against.

Config: configs/experiment/e2_static_pilot.yaml, use_local_search only
(matches RQ1's proven-fast settings; use_biased_fitness and
use_subpops_and_adaptive are NOT enabled here -- see that file's own
comment and m7.md's twenty-ninth finding for why: relaxed mode disables
a key pruning path in Split's DP and was ~800x slower per call on a
100-customer instance in isolated testing, never having been tested at
this scale before this pilot).
"""

from __future__ import annotations

import time

import yaml

from evrp.config import GAConfig
from evrp.data.benchmark import parse_schneider
from evrp.domain.entities import Vehicle
from evrp.ga.engine import run_ga
from evrp.model.energy import AbstractUnitRateModel
from evrp.paths import project_root

ROOT = project_root()
# One per Schneider family, chosen from the 10 large instances with a
# best-known reference (r205_21 is the one verified-literature value;
# c103_21/rc101_21 are the fuvidani/e-vrptw upper bounds -- see
# best_known.yaml's source field for each).
INSTANCES = ["c103_21", "r205_21", "rc101_21"]
SEEDS = [1, 2, 3, 4, 5]
CONFIG_PATH = ROOT / "configs/experiment/e2_static_pilot.yaml"


def _instance(name: str):
    inst = parse_schneider(ROOT / f"data/instances/benchmark/schneider/{name}.txt")
    energy_model = AbstractUnitRateModel(rate=inst.metadata["energy_rate"])
    vehicle = inst.vehicles[0]
    stations = {s.id: s for s in inst.stations}
    return inst, energy_model, vehicle, stations


def _best_known(name: str) -> tuple[float | None, int | None, str | None]:
    data = yaml.safe_load((ROOT / "data/instances/benchmark/best_known.yaml").read_text())
    entry = data.get("schneider", {}).get(name)
    if entry is None:
        return None, None, None
    return entry.get("objective"), entry.get("vehicles"), entry.get("source")


def main():
    cfg_dict = yaml.safe_load(CONFIG_PATH.read_text())
    cfg = GAConfig(**cfg_dict)

    rows = []
    for name in INSTANCES:
        inst, energy_model, vehicle, stations = _instance(name)
        bk_obj, bk_veh, bk_source = _best_known(name)
        for seed in SEEDS:
            t0 = time.perf_counter()
            routes, cost, gens, evals, diag = run_ga(
                inst, vehicle, energy_model, stations, cfg, seed=seed
            )
            wall = time.perf_counter() - t0

            # Recompute distance-only total (matches best_known.yaml's
            # convention: pure route distance, not the full GA cost with
            # c_vehicle/energy/time/penalty folded in) for a fair gap.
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
            rows.append(dict(
                instance=name, seed=seed, cost=cost, distance=total_distance,
                n_vehicles=n_vehicles, generations=gens, evals=evals,
                wall_s=wall, best_known=bk_obj, best_known_vehicles=bk_veh,
                gap_distance_pct=gap_distance, gap_vehicles_pct=gap_vehicles,
            ))
            print(
                f"{name} seed={seed}: distance={total_distance:.2f} "
                f"n_vehicles={n_vehicles} gens={gens} wall={wall:.1f}s "
                f"gap_dist={gap_distance:.2f}%" if gap_distance is not None
                else f"{name} seed={seed}: distance={total_distance:.2f} "
                     f"n_vehicles={n_vehicles} gens={gens} wall={wall:.1f}s "
                     f"(no best-known)",
                flush=True,
            )

    import pandas as pd
    df = pd.DataFrame(rows)
    out = ROOT / "results" / "e2_static_pilot.parquet"
    out.parent.mkdir(exist_ok=True)
    df.to_parquet(out, index=False)
    print(f"\nWrote {len(df)} rows to {out}")

    print("\n--- Per-instance summary (mean +- std over seeds) ---\n")
    for name in INSTANCES:
        sub = df[df["instance"] == name]
        bk_obj, bk_veh, bk_source = _best_known(name)
        print(f"{name} (best-known={bk_obj}, {bk_veh} veh, source={bk_source})")
        print(
            f"  distance: {sub['distance'].mean():.2f} +- {sub['distance'].std():.2f}"
        )
        print(
            f"  n_vehicles: {sub['n_vehicles'].mean():.2f} +- {sub['n_vehicles'].std():.2f}"
        )
        if bk_obj:
            print(
                f"  gap_distance_pct: {sub['gap_distance_pct'].mean():.2f}% "
                f"+- {sub['gap_distance_pct'].std():.2f}%"
            )


if __name__ == "__main__":
    main()
