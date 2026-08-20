"""RQ1 supplementary pilot: same as run_rq1.py but with battery capacity
reduced to force real charging need.

The base pilot (run_rq1.py) found zero charging across all 6 instances --
Schneider's default battery (77.75 kWh) is generous enough that GA-optimized
short routes never need a station stop, so A0/A1/A2/A3 are indistinguishable.
This variant scales capacity_kwh down so charging actually has to happen,
to get a signal on whether the charging policy matters at all.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).parent))
from run_rq1 import (  # noqa: E402
    INSTANCES, SEEDS, WEIGHTS,
    _customers_only, _eval_a0_a1, _eval_a2, _eval_a3,
)
from evrp.config import GAConfig
from evrp.data.benchmark import parse_schneider
from evrp.domain.entities import Vehicle
from evrp.ga.engine import run_ga
from evrp.model.energy import AbstractUnitRateModel
from evrp.optimise.station_insertion import build_corridor_table
from evrp.paths import project_root

ROOT = project_root()
BATTERY_SCALE = 0.10
GA_BUDGET_S = 8.0


def _load_constrained(name: str):
    inst = parse_schneider(ROOT / f"data/instances/benchmark/schneider/{name}.txt")
    rate = inst.metadata["consumption_rate"]
    velocity = inst.metadata["velocity"]
    energy_model = AbstractUnitRateModel(rate=rate / (velocity * 3600.0))
    raw_vehicle = inst.vehicles[0]
    vehicle = Vehicle(
        id=raw_vehicle.id,
        capacity_kwh=raw_vehicle.capacity_kwh * BATTERY_SCALE,
        payload_max_kg=raw_vehicle.payload_max_kg,
        soc_min_frac=0.15, soc_max_frac=1.0,
        soc_init_frac=1.0, soc_end_frac=0.0,
    )
    stations = {s.id: s for s in inst.stations}
    return inst, energy_model, vehicle, stations


def _reference_routes(inst, energy_model, vehicle, stations, seed: int):
    cfg_dict = yaml.safe_load((ROOT / "configs/ga.yaml").read_text())
    cfg_dict["budget_seconds"] = GA_BUDGET_S
    cfg_dict["use_local_search"] = True
    cfg = GAConfig(**cfg_dict)
    routes, cost, gens, evals, diag = run_ga(inst, vehicle, energy_model, stations, cfg, seed=seed)
    return routes


def main():
    c_vehicle = 1000.0
    rows = []

    for inst_name in INSTANCES:
        inst, energy_model, vehicle, stations = _load_constrained(inst_name)
        if not inst.stations:
            continue
        corridor = build_corridor_table(inst)

        for seed in SEEDS:
            routes = _reference_routes(inst, energy_model, vehicle, stations, seed)
            n_vehicles = len(routes)

            for config_name, eval_fn in [
                ("A0_full_recharge", lambda rc: _eval_a0_a1(rc, inst, energy_model, vehicle, stations, corridor, "full")),
                ("A1_greedy", lambda rc: _eval_a0_a1(rc, inst, energy_model, vehicle, stations, corridor, "greedy")),
                ("A2_cheapest_station", lambda rc: _eval_a2(rc, inst, energy_model, vehicle, stations, corridor)),
                ("A3_lp_optimal", lambda rc: _eval_a3(rc, inst, energy_model, vehicle, stations, corridor)),
            ]:
                total_cost = c_vehicle * n_vehicles
                total_charging_cost = 0.0
                total_charging_time = 0.0
                total_runtime = 0.0
                any_infeasible = False
                for route in routes:
                    route_customers = _customers_only(route, stations)
                    r = eval_fn(route_customers)
                    if r is None:
                        any_infeasible = True
                        continue
                    total_cost += r["distance"] + r["energy"] + r["time"]
                    total_charging_cost += r["charging_cost"]
                    total_charging_time += r["charging_time_s"]
                    total_runtime += r["runtime_s"]
                    any_infeasible = any_infeasible or not r["feasible"]

                rows.append(dict(
                    instance=inst_name, seed=seed, config=config_name,
                    n_vehicles=n_vehicles, total_cost=total_cost,
                    charging_cost=total_charging_cost, charging_time_s=total_charging_time,
                    runtime_s=total_runtime, any_infeasible=any_infeasible,
                ))
                print(f"{inst_name} seed={seed} {config_name}: cost={total_cost:.2f} "
                      f"charge_cost={total_charging_cost:.4f} charge_time={total_charging_time:.1f}s "
                      f"runtime={total_runtime*1000:.3f}ms any_infeasible={any_infeasible}", flush=True)

    df = pd.DataFrame(rows)
    out_path = ROOT / "results" / "rq1_pilot_constrained.parquet"
    out_path.parent.mkdir(exist_ok=True)
    df.to_parquet(out_path)
    print(f"\nWrote {len(df)} rows to {out_path}")


if __name__ == "__main__":
    main()
