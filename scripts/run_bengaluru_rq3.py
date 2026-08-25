"""RQ3 (docs/08 sec E5): does a physics-based energy model change routing
decisions relative to the constant-rate assumption, on a real instance?

Runs the GA on the real Bengaluru instance (100 customers, 180 real OCM/OSM
stations, real elevation and hourly temperature) under two energy models:
ConstantRateModel(0.15 kWh/km, the literature-standard assumption) and
PhysicsModel (elevation- and temperature-aware). Same seeds for both, so
route differences are attributable to the energy model, not RNG variance.

No best-known reference exists for this instance (it is not a benchmark),
so this reports absolute results and the E5-specific cross-check: the
realised energy cost of the constant-rate-optimised route, re-evaluated
under the physics model -- the number that actually answers "what does
planning with the naive model cost you in reality."
"""

from __future__ import annotations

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
RESULTS_PATH = ROOT / "results" / "bengaluru_rq3_results.json"

SEEDS = [1, 2, 3, 4, 5]
BUDGET_S = 60.0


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


def main():
    inst = Instance.from_json(INSTANCE_PATH)
    vehicle = inst.vehicles[0]
    stations = {s.id: s for s in inst.stations}
    cfg = _config()

    const_model = ConstantRateModel(0.15)
    physics_model = PhysicsModel()

    rows = []
    for seed in SEEDS:
        print(f"--- seed {seed} ---", flush=True)

        t0 = time.perf_counter()
        routes_const, cost_const, gens_c, evals_c, _ = run_ga(
            inst, vehicle, const_model, stations, cfg, seed=seed
        )
        wall_const = time.perf_counter() - t0
        print(
            f"  constant-rate: cost={cost_const:.2f} "
            f"vehicles={len(routes_const)} wall={wall_const:.1f}s",
            flush=True,
        )

        t0 = time.perf_counter()
        routes_phys, cost_phys, gens_p, evals_p, _ = run_ga(
            inst, vehicle, physics_model, stations, cfg, seed=seed
        )
        wall_phys = time.perf_counter() - t0
        print(
            f"  physics:       cost={cost_phys:.2f} "
            f"vehicles={len(routes_phys)} wall={wall_phys:.1f}s",
            flush=True,
        )

        # The E5 cross-check: re-evaluate the constant-rate-optimised
        # routes under the physics model -- this is the "what does the
        # naive model actually cost you" number.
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

        rows.append(dict(
            seed=seed,
            cost_const=cost_const, n_vehicles_const=len(routes_const),
            cost_phys=cost_phys, n_vehicles_phys=len(routes_phys),
            planned_energy_const_kwh=planned_energy_const,
            realised_energy_under_physics_kwh=realised_energy,
            realised_infeasible_routes=realised_infeasible_routes,
            n_routes_const=len(routes_const),
            route_broken_pairs_distance=bpd,
        ))

    RESULTS_PATH.write_text(json.dumps(rows, indent=2))
    print(f"\nWrote {len(rows)} rows to {RESULTS_PATH}")

    mean_bpd = sum(r["route_broken_pairs_distance"] for r in rows) / len(rows)
    mean_underestimate_pct = sum(
        100.0 * (r["realised_energy_under_physics_kwh"] - r["planned_energy_const_kwh"])
        / r["planned_energy_const_kwh"]
        for r in rows
    ) / len(rows)
    total_infeasible = sum(r["realised_infeasible_routes"] for r in rows)
    print(f"Mean route broken-pairs distance (const vs physics): {mean_bpd:.3f}")
    print(
        f"Mean energy under-estimate from planning with constant-rate "
        f"(realised under physics vs planned): {mean_underestimate_pct:+.1f}%"
    )
    print(f"Total stranding-risk routes (infeasible under physics): {total_infeasible}")


if __name__ == "__main__":
    main()
