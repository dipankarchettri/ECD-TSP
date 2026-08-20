"""RQ1 pilot (docs/08 sec 8.2, E3): does the LP charging layer help?

Scoped-down pilot of the full E3 spec (4 configs x 30 seeds x 56 large
instances = 6720 runs, not feasible in this session). This runs 4 configs
x N seeds x M instances instead, holding routing fixed per (instance, seed)
and varying only the charging policy, so the comparison isolates the
charging decision the way E3 intends without needing 4 independent GA
searches. See m7.md for the full scope-reduction rationale.

Configs
-------
A0 : full recharge always            (min-detour placement, charge_policy="full")
A1 : greedy, charge only what's needed (min-detour placement, charge_policy="greedy")
A2 : greedy + cheapest-station preference (cheapest-price placement, charge_policy="greedy")
A3 : LP-optimal partial recharging   (min-detour placement, LP charge amounts)
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import yaml

from evrp.config import GAConfig
from evrp.data.benchmark import parse_schneider
from evrp.domain.entities import Vehicle
from evrp.ga.engine import run_ga
from evrp.model.energy import AbstractUnitRateModel
from evrp.optimise.evaluator import _build_arc_arrays, _node_from_route, evaluate_route
from evrp.optimise.lp_charging import solve_charging_lp
from evrp.optimise.split import prins_split
from evrp.optimise.station_insertion import build_corridor_table, insert_stations
from evrp.optimise.types import CostWeights, VehicleSpec
from evrp.paths import project_root

ROOT = project_root()
INSTANCES = ["c101_21", "r101_21", "rc101_21"]
SEEDS = [1, 2]
GA_BUDGET_S = 45.0
WEIGHTS = CostWeights()


def _load(name: str):
    inst = parse_schneider(ROOT / f"data/instances/benchmark/schneider/{name}.txt")
    # energy_rate comes straight from parse_schneider's own energy_model
    # (src/evrp/data/benchmark.py: _benchmark_energy_model(r) -> rate=r,
    # no unit conversion -- Schneider's own convention, verified against
    # the parser directly. An earlier version of this script copied
    # `rate = consumption_rate / (velocity * 3600.0)` from a pre-existing
    # scratch script (measure_t0_t1_gap.py), which under-scales energy
    # consumption by ~3600x whenever velocity ~= 1 (as in these files) --
    # see m7.md for the full story. That made every route in this pilot
    # look absurdly energy-rich; this is the fix.
    energy_model = AbstractUnitRateModel(rate=inst.metadata["energy_rate"])
    # Use the parser's own default vehicle (soc_min_frac=0.0) rather than an
    # arbitrary override. At the corrected energy scale a single customer
    # visit can already use ~98% of the battery on these instances -- a
    # nonzero floor here would make even single-customer routes infeasible
    # for no reason tied to the actual benchmark's intent.
    vehicle = inst.vehicles[0]
    stations = {s.id: s for s in inst.stations}
    return inst, energy_model, vehicle, stations


def _reference_routes(inst, energy_model, vehicle, stations, seed: int):
    """One GA run (standard T0 settings) to get a fixed routing structure."""
    cfg_dict = yaml.safe_load((ROOT / "configs/ga.yaml").read_text())
    cfg_dict["budget_seconds"] = GA_BUDGET_S
    cfg_dict["use_local_search"] = True
    cfg = GAConfig(**cfg_dict)
    routes, cost, gens, evals, diag = run_ga(inst, vehicle, energy_model, stations, cfg, seed=seed)
    return routes


def _customers_only(route: list[int], stations: dict) -> list[int]:
    return [n for n in route if n != 0 and n not in stations]


def _charging_cost_kwh(charge_kwh: dict[int, float], route: list[int], stations: dict) -> tuple[float, float]:
    """Returns (charging cost in currency, total charging time in seconds)."""
    cost = 0.0
    time_s = 0.0
    for pos, kwh in charge_kwh.items():
        node = route[pos]
        sta = stations[node]
        cost += kwh * (sta.price + WEIGHTS.degradation)
        time_s += kwh / sta.power_kw
    return cost, time_s


def _eval_a0_a1(route_customers, inst, energy_model, vehicle, stations, corridor, charge_policy):
    if not stations:
        repaired = [0] + route_customers + [0]
    else:
        seg = [0] + route_customers + [0]
        repaired = insert_stations(seg, inst, energy_model, vehicle, corridor, scorer="min_detour")
        if repaired is None:
            return None
    t0 = time.perf_counter()
    result = evaluate_route(repaired, inst, energy_model, vehicle, stations, charge_policy=charge_policy)
    elapsed = time.perf_counter() - t0
    charge_cost, charge_time = _charging_cost_kwh(result.charge_kwh, repaired, stations)
    return {
        "route": repaired, "distance": result.cost.distance, "energy": result.cost.energy,
        "time": result.cost.time, "feasible": result.feasible,
        "violations": result.violations,
        "charging_cost": charge_cost, "charging_time_s": charge_time, "runtime_s": elapsed,
    }


def _eval_a2(route_customers, inst, energy_model, vehicle, stations, corridor):
    if not stations:
        repaired = [0] + route_customers + [0]
    else:
        seg = [0] + route_customers + [0]
        repaired = insert_stations(seg, inst, energy_model, vehicle, corridor, scorer="cheapest")
        if repaired is None:
            return None
    t0 = time.perf_counter()
    result = evaluate_route(repaired, inst, energy_model, vehicle, stations, charge_policy="greedy")
    elapsed = time.perf_counter() - t0
    charge_cost, charge_time = _charging_cost_kwh(result.charge_kwh, repaired, stations)
    return {
        "route": repaired, "distance": result.cost.distance, "energy": result.cost.energy,
        "time": result.cost.time, "feasible": result.feasible,
        "violations": result.violations,
        "charging_cost": charge_cost, "charging_time_s": charge_time, "runtime_s": elapsed,
    }


def _eval_a3(route_customers, inst, energy_model, vehicle, stations, corridor):
    """LP-optimal: same min-detour station PLACEMENT as A1, LP-optimal charge amounts."""
    if not stations:
        repaired = [0] + route_customers + [0]
    else:
        seg = [0] + route_customers + [0]
        repaired = insert_stations(seg, inst, energy_model, vehicle, corridor, scorer="min_detour")
        if repaired is None:
            return None
    vspec = VehicleSpec.from_vehicle(vehicle)
    nodes = _node_from_route(repaired, inst, stations)
    arc_energy, arc_time = _build_arc_arrays(repaired, inst, energy_model)
    t0 = time.perf_counter()
    lp_result = solve_charging_lp(nodes, arc_energy, arc_time, vspec)
    elapsed = time.perf_counter() - t0
    # lp_result.feasible=False does NOT mean "unsolvable" -- the LP's
    # elastic slacks (lateness, soc_shortfall) mean it always returns a
    # finite cost by design (see evaluator.py's _lp_to_evaluation, which
    # treats this identically: extract the slack, price it, never bail).
    # Early-returning None here was wrong -- it charged every soft
    # (priced) violation as if the route were completely unfixable.
    dist = sum(inst.distance_m[repaired[k], repaired[k + 1]] for k in range(len(repaired) - 1))
    charge_cost = 0.0
    charge_time = 0.0
    for i, nid in enumerate(repaired):
        if nid in stations and lp_result.energy_purchased[i] > 1e-9:
            sta = stations[nid]
            kwh = float(lp_result.energy_purchased[i])
            charge_cost += kwh * (sta.price + WEIGHTS.degradation)
            charge_time += kwh / sta.power_kw
    violations = {
        "time_window": float(lp_result.lateness.sum()),
        "soc": float(lp_result.soc_shortfall.sum()),
        "capacity": 0.0,
    }
    return {
        "route": repaired, "distance": float(dist), "energy": float(arc_energy.sum()),
        "time": float(lp_result.service_start[-1] - lp_result.service_start[0]),
        "feasible": violations["time_window"] == 0.0 and violations["soc"] == 0.0,
        "violations": violations,
        "charging_cost": charge_cost, "charging_time_s": charge_time, "runtime_s": elapsed,
    }


OMEGA_CAP = 500.0
OMEGA_TW = 1.0
OMEGA_SOC = 500.0
UNFIXABLE_PENALTY = 1e6  # flat, consistent across all 4 configs


def main():
    c_vehicle = 1000.0
    rows = []

    for inst_name in INSTANCES:
        inst, energy_model, vehicle, stations = _load(inst_name)
        corridor = build_corridor_table(inst) if inst.stations else None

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
                all_feasible = True
                for route in routes:
                    route_customers = _customers_only(route, stations)
                    r = eval_fn(route_customers)
                    if r is None:
                        # No candidate could make this route work at all
                        # under this config -- a real, worse-than-any-soft-
                        # violation outcome. Must cost *something* consistent
                        # across all 4 configs, not silently contribute zero
                        # (which would make a config that fails outright look
                        # artificially cheap next to one that merely
                        # penalizes a soft violation).
                        total_cost += UNFIXABLE_PENALTY
                        all_feasible = False
                        continue
                    total_cost += r["distance"] + r["energy"] + r["time"]
                    v = r["violations"]
                    total_cost += (
                        OMEGA_CAP * v["capacity"]
                        + OMEGA_TW * v["time_window"]
                        + OMEGA_SOC * v["soc"]
                    )
                    total_charging_cost += r["charging_cost"]
                    total_charging_time += r["charging_time_s"]
                    total_runtime += r["runtime_s"]
                    all_feasible = all_feasible and r["feasible"]

                rows.append(dict(
                    instance=inst_name, seed=seed, config=config_name,
                    n_vehicles=n_vehicles, total_cost=total_cost,
                    charging_cost=total_charging_cost, charging_time_s=total_charging_time,
                    runtime_s=total_runtime, feasible=all_feasible,
                ))
                print(f"{inst_name} seed={seed} {config_name}: cost={total_cost:.2f} "
                      f"charge_cost={total_charging_cost:.4f} charge_time={total_charging_time:.1f}s "
                      f"runtime={total_runtime*1000:.3f}ms feasible={all_feasible}", flush=True)

    import pandas as pd
    df = pd.DataFrame(rows)
    out_path = ROOT / "results" / "rq1_pilot.parquet"
    out_path.parent.mkdir(exist_ok=True)
    df.to_parquet(out_path)
    print(f"\nWrote {len(df)} rows to {out_path}")


if __name__ == "__main__":
    main()
