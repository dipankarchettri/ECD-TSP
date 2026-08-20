"""Re-verify the M7 gate (docs/07 sec 7.3) under the corrected energy
calibration and all of this session's fixes.

The original 90.0% (9/10) result (m7.md) was computed with
`rate = consumption_rate / (velocity * 3600.0)` -- the same 3600x
under-calibration bug found and fixed everywhere else this session
(RQ1, insert_stations, etc). This script redoes the same methodology
(solve MILP on the 12 C5-scale instances, 60s limit; GA vs MILP on the
ones that solve, 2 seeds, 10s budget, local search on) with the correct
`inst.metadata["energy_rate"]`.
"""

from __future__ import annotations

import time

import yaml

from evrp.config import GAConfig
from evrp.data.benchmark import parse_schneider
from evrp.domain.entities import Vehicle
from evrp.ga.engine import run_ga
from evrp.model.energy import AbstractUnitRateModel
from evrp.optimise.milp_exact import solve_milp_exact
from evrp.paths import project_root

ROOT = project_root()
INSTANCES = [
    "c101C5", "c103C5", "c206C5", "c208C5",
    "r104C5", "r105C5", "r202C5", "r203C5",
    "rc105C5", "rc108C5", "rc204C5", "rc208C5",
]
SEEDS = [1, 42]
MILP_TIME_LIMIT_S = 60.0
GA_BUDGET_S = 10.0
# Default omega_tw=1.0 makes lateness cheap enough that the MILP will
# happily accept e.g. 58s of lateness on one customer rather than dispatch
# an extra vehicle (extra vehicle costs c_vehicle=1000, way more than a
# few tens of currency units of lateness) -- a perfectly rational choice
# under the elastic-slack objective, but it answers a *different*
# question than what the GA is solving (the GA enforces hard TW
# feasibility; "feasible" never means "a little late"). Confirmed on
# r104C5: raising omega_tw to 100 already flips the MILP to a genuinely
# feasible 2-vehicle solution (m7.md's twenty-seventh finding) -- 2000
# here for headroom on other instances too, verified not to change any
# already-feasible instance's cost (their lateness was already 0).
MILP_OMEGA_TW = 2000.0
# c103C5's true optimum needs to revisit one physical station -- the
# un-duplicated MILP baseline cannot represent that at all (m7.md's
# twenty-first/twenty-sixth findings). beta=2 only for this one instance
# (known to need it, ~14s to solve); applying it to every instance would
# needlessly slow down the ones that don't need it.
STATION_DUPLICATION = {"c103C5": 2}


def _instance(name: str):
    inst = parse_schneider(ROOT / f"data/instances/benchmark/schneider/{name}.txt")
    energy_model = AbstractUnitRateModel(rate=inst.metadata["energy_rate"])
    raw_vehicle = inst.vehicles[0]
    vehicle = Vehicle(
        id=raw_vehicle.id,
        capacity_kwh=raw_vehicle.capacity_kwh,
        payload_max_kg=raw_vehicle.payload_max_kg,
        soc_min_frac=0.0,
        soc_max_frac=1.0,
        soc_init_frac=1.0,
        soc_end_frac=0.0,
    )
    return inst, energy_model, vehicle


def main():
    milp_rows = []
    for name in INSTANCES:
        inst, energy_model, vehicle = _instance(name)
        t0 = time.perf_counter()
        routes, cost, diag = solve_milp_exact(
            inst, energy_model, vehicle, time_limit_s=MILP_TIME_LIMIT_S,
            omega_tw=MILP_OMEGA_TW,
            station_duplication_beta=STATION_DUPLICATION.get(name, 1),
        )
        elapsed = time.perf_counter() - t0
        milp_rows.append((name, diag.solver_status, diag.gap, cost, routes, diag.feasible))
        print(
            f"{name}: status={diag.solver_status} gap={diag.gap:.4f} "
            f"cost={cost if cost is not None else float('nan'):.3f} "
            f"feasible={diag.feasible} "
            f"time={elapsed:.1f}s routes={routes}",
            flush=True,
        )

    print("\n--- GA vs MILP on solved instances ---\n", flush=True)
    matches = 0
    total = 0
    cfg_dict = yaml.safe_load((ROOT / "configs/ga.yaml").read_text())
    cfg_dict["budget_seconds"] = GA_BUDGET_S
    cfg_dict["use_local_search"] = True
    cfg = GAConfig(**cfg_dict)

    for name, status, gap, milp_cost, milp_routes, milp_feasible in milp_rows:
        if status != "optimal" and not (status.startswith("best_solution") or gap <= 1e-3):
            print(f"{name}: MILP did not solve (status={status}) -- skipped", flush=True)
            continue
        if not milp_feasible:
            # solver_status == "optimal" only means HiGHS proved optimality
            # of the relaxation WITH elastic slacks -- not that the route
            # is actually feasible. Comparing the GA (which enforces real
            # feasibility) against a softly-violated "optimum" measures
            # nothing meaningful (m7.md's twenty-fifth finding, found on
            # r104C5: MILP's "1593.16" bakes in 57.79s of unpenalized-
            # enough lateness that the GA cannot ethically be compared
            # against). Skip rather than silently reporting a bogus gap.
            print(f"{name}: MILP's own solution is not feasible (elastic slack absorbed a real violation) -- skipped, not a valid gate comparison", flush=True)
            continue
        if milp_cost is None:
            print(f"{name}: MILP found no incumbent -- skipped", flush=True)
            continue

        inst, energy_model, vehicle = _instance(name)
        stations = {s.id: s for s in inst.stations}
        best_ga = None
        for seed in SEEDS:
            _, ga_cost, _, _, _ = run_ga(
                inst, vehicle, energy_model, stations, cfg, seed=seed
            )
            best_ga = ga_cost if best_ga is None else min(best_ga, ga_cost)

        gap_pct = 100.0 * (best_ga - milp_cost) / milp_cost
        match = abs(best_ga - milp_cost) / milp_cost < 1e-3
        matches += int(match)
        total += 1
        print(
            f"{name}: MILP={milp_cost:.3f} GA_best={best_ga:.3f} "
            f"gap={gap_pct:.3f}% match={match}",
            flush=True,
        )

    print(f"\nGATE RESULT: {matches}/{total} = {100.0 * matches / total:.1f}%", flush=True)


if __name__ == "__main__":
    main()
