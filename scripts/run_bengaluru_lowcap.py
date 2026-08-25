"""Bengaluru RQ3, low-capacity variant: does station selection actually
exercise, and does it differ between energy models?

Same design as run_bengaluru_rq3.py (same instance, same 5 seeds, same
60s budget, same const-vs-physics comparison) but with vehicle
capacity_kwh reduced from 25.0 to 10.0 (usable 8 kWh vs. 20 kWh), so
routes genuinely need to stop and charge rather than never approaching
the SoC floor (confirmed via a feasibility check: worst single customer
round-trip is ~7.56 kWh, safely below the new 8 kWh usable band, so no
customer becomes newly unreachable -- verified with
_check_feasibility before this experiment was run at full scale).

Adds station-usage tracking on top of the original RQ3 metrics: how many
station stops per run, which physical stations get used, and whether the
two energy models pick different stations for the same seed.
"""

from __future__ import annotations

import dataclasses
import json
import time

from evrp.config import GAConfig
from evrp.domain.entities import Instance
from evrp.ga.engine import run_ga
from evrp.model.energy import ConstantRateModel, PhysicsModel
from evrp.optimise.evaluator import evaluate_route
from evrp.paths import project_root

ROOT = project_root()
INSTANCE_PATH = ROOT / "data/instances/bengaluru_n100_seed42.json"
RESULTS_PATH = ROOT / "results" / "bengaluru_lowcap_results.json"

SEEDS = [1, 2, 3, 4, 5]
BUDGET_S = 60.0
LOW_CAPACITY_KWH = 10.0


def _config() -> GAConfig:
    return GAConfig(
        population_size=25,
        offspring_per_generation=40,
        budget_seconds=BUDGET_S,
        use_local_search=True,
        p_ls=0.20,
    )


def _route_edges(routes: list[list[int]]) -> set[tuple[int, int]]:
    return {
        (route[k], route[k + 1])
        for route in routes
        for k in range(len(route) - 1)
    }


def _broken_pairs_distance(routes_a, routes_b) -> float:
    ea, eb = _route_edges(routes_a), _route_edges(routes_b)
    denom = max(len(ea), 1)
    return len(ea.symmetric_difference(eb)) / denom


def _station_stops(routes: list[list[int]], n_customers: int) -> list[int]:
    return [n for r in routes for n in r if n > n_customers]


def main():
    inst = Instance.from_json(INSTANCE_PATH)
    base_vehicle = inst.vehicles[0]
    vehicle = dataclasses.replace(base_vehicle, capacity_kwh=LOW_CAPACITY_KWH)
    stations = {s.id: s for s in inst.stations}
    n_customers = len(inst.customers)
    cfg = _config()

    usable_kwh = LOW_CAPACITY_KWH * (vehicle.soc_max_frac - vehicle.soc_min_frac)
    print(
        f"Vehicle capacity: {LOW_CAPACITY_KWH} kWh (usable {usable_kwh:.1f} kWh), "
        f"down from {base_vehicle.capacity_kwh} kWh baseline",
        flush=True,
    )

    const_model = ConstantRateModel(0.15)
    physics_model = PhysicsModel()

    rows = []
    for seed in SEEDS:
        print(f"--- seed {seed} ---", flush=True)

        t0 = time.perf_counter()
        routes_const, cost_const, *_ = run_ga(
            inst, vehicle, const_model, stations, cfg, seed=seed
        )
        wall_const = time.perf_counter() - t0
        stops_const = _station_stops(routes_const, n_customers)
        print(
            f"  constant-rate: cost={cost_const:.2f} vehicles={len(routes_const)} "
            f"station_stops={len(stops_const)} stations={sorted(set(stops_const))} "
            f"wall={wall_const:.1f}s",
            flush=True,
        )

        t0 = time.perf_counter()
        routes_phys, cost_phys, *_ = run_ga(
            inst, vehicle, physics_model, stations, cfg, seed=seed
        )
        wall_phys = time.perf_counter() - t0
        stops_phys = _station_stops(routes_phys, n_customers)
        print(
            f"  physics:       cost={cost_phys:.2f} vehicles={len(routes_phys)} "
            f"station_stops={len(stops_phys)} stations={sorted(set(stops_phys))} "
            f"wall={wall_phys:.1f}s",
            flush=True,
        )

        # Cross-check: re-evaluate the constant-rate-optimised routes
        # under the physics model.
        realised_energy = 0.0
        realised_infeasible_routes = 0
        for route in routes_const:
            result = evaluate_route(
                route, inst, physics_model, vehicle, stations,
                charge_policy="greedy",
            )
            realised_energy += result.cost.energy
            if not result.feasible:
                realised_infeasible_routes += 1

        planned_energy_const = sum(
            evaluate_route(
                r, inst, const_model, vehicle, stations, charge_policy="greedy"
            ).cost.energy
            for r in routes_const
        )

        bpd = _broken_pairs_distance(routes_const, routes_phys)
        common_stations = set(stops_const) & set(stops_phys)

        rows.append(dict(
            seed=seed,
            cost_const=cost_const, n_vehicles_const=len(routes_const),
            cost_phys=cost_phys, n_vehicles_phys=len(routes_phys),
            planned_energy_const_kwh=planned_energy_const,
            realised_energy_under_physics_kwh=realised_energy,
            realised_infeasible_routes=realised_infeasible_routes,
            route_broken_pairs_distance=bpd,
            n_station_stops_const=len(stops_const),
            n_station_stops_phys=len(stops_phys),
            stations_used_const=sorted(set(stops_const)),
            stations_used_phys=sorted(set(stops_phys)),
            n_stations_in_common=len(common_stations),
        ))

    RESULTS_PATH.write_text(json.dumps(rows, indent=2))
    print(f"\nWrote {len(rows)} rows to {RESULTS_PATH}")

    total_stops_const = sum(r["n_station_stops_const"] for r in rows)
    total_stops_phys = sum(r["n_station_stops_phys"] for r in rows)
    total_infeasible = sum(r["realised_infeasible_routes"] for r in rows)
    mean_bpd = sum(r["route_broken_pairs_distance"] for r in rows) / len(rows)

    print(
        f"Total station stops -- const: {total_stops_const}, "
        f"physics: {total_stops_phys}"
    )
    print(f"Mean route broken-pairs distance (const vs physics): {mean_bpd:.3f}")
    print(f"Total stranding-risk routes (infeasible under physics): {total_infeasible}")
    for r in rows:
        print(
            f"  seed {r['seed']}: const stations {r['stations_used_const']}, "
            f"physics stations {r['stations_used_phys']}, "
            f"in common: {r['n_stations_in_common']}"
        )


if __name__ == "__main__":
    main()
