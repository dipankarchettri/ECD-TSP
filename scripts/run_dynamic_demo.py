"""Demonstration of the Week 11 P1 rolling-horizon repair loop
(docs/05 sec 5.5) on the real Bengaluru instance with the physics energy
model.

10% of customers are held out of the initial static solve and released
as NEW_REQUEST disruptions over the 8-hour horizon (docs/01 sec 1.2's
"only C_0 subset of C known at t=0" dynamic model); each is inserted via
a scoped, warm-started re-optimisation of just its nearest vehicle
(P1), accepted only if the improvement beats the acceptance test's churn
penalty. Reports every event's outcome and the wall-clock time each
re-optimisation took, to make the "2-second re-optimisation demonstrably
works" gate (docs/07 Week 11) concrete on real data rather than a toy
instance.
"""

from __future__ import annotations

import sys
import time

from evrp.config import GAConfig
from evrp.domain.entities import Instance
from evrp.dynamic.engine import run_dynamic
from evrp.model.energy import PhysicsModel
from evrp.paths import project_root

ROOT = project_root()
INSTANCE_PATH = ROOT / "data/instances/bengaluru_n100_seed42.json"
SEED = 1
STATIC_BUDGET_S = 60.0
NEW_REQUEST_RATE_PER_HOUR = 3.0  # docs/05 sec 5.2's "medium" rate


def _config() -> GAConfig:
    return GAConfig(
        population_size=25,
        offspring_per_generation=40,
        budget_seconds=STATIC_BUDGET_S,
        use_local_search=True,
        p_ls=0.20,
    )


def main():
    policy_name = sys.argv[1] if len(sys.argv) > 1 else "P1"

    inst = Instance.from_json(INSTANCE_PATH)
    vehicle = inst.vehicles[0]
    stations = {s.id: s for s in inst.stations}
    energy_model = PhysicsModel()
    cfg = _config()

    print(
        f"Bengaluru instance: {len(inst.customers)} customers, "
        f"{len(inst.stations)} stations, horizon={inst.metadata['horizon_s']/3600:.0f}h"
    )
    print(
        f"Holding out 10% of customers from the initial static solve, "
        f"releasing them as NEW_REQUEST events at {NEW_REQUEST_RATE_PER_HOUR}/h "
        f"(policy={policy_name}, seed={SEED})\n"
    )

    t0 = time.perf_counter()
    routes, cost, _gens, _evals, diagnostics = run_dynamic(
        inst, vehicle, energy_model, stations, cfg, seed=SEED,
        disruption_rate=NEW_REQUEST_RATE_PER_HOUR, policy_name=policy_name,
        held_out_fraction=0.1,
    )
    wall_total = time.perf_counter() - t0

    outcomes = diagnostics["reoptimise_outcomes"]
    held_out = diagnostics["held_out_customer_ids"]
    print(f"Held-out customer ids (released over the horizon): {held_out}")
    print(f"{len(outcomes)} disruption event(s) dispatched:\n")

    accepted = 0
    for o in outcomes:
        status = "ACCEPT" if o.accepted else "reject"
        if o.accepted and o.reason != "p0_direct":
            accepted += 1
        churn_str = ""
        if o.churn is not None:
            churn_str = (
                f" churn_edges={o.churn['edges']:.3f} "
                f"churn_time={o.churn['time']:.1f}s"
            )
        cost_str = ""
        if o.old_cost is not None and o.new_cost is not None:
            cost_str = f" old={o.old_cost:.1f} new={o.new_cost:.1f}"
        scope_str = f" scope={list(o.scope)}" if len(o.scope) > 1 else ""
        print(
            f"  t={o.event.time/3600:.2f}h {o.event.type:16s} "
            f"vehicle={o.vehicle_id} [{status:6s}] reason={o.reason:16s} "
            f"wall={o.wall_s:.3f}s{cost_str}{churn_str}{scope_str}"
        )

    print(f"\nAccepted (GA-improved) re-optimisations: {accepted}/{len(outcomes)}")
    max_wall = max((o.wall_s for o in outcomes), default=0.0)
    print(f"Slowest single re-optimisation: {max_wall:.3f}s")
    print(f"Final fleet: {len(routes)} vehicles, total cost={cost:.2f}")
    print(f"Total wall time (static solve + all re-optimisations): {wall_total:.1f}s")

    customer_ids = {c.id for c in inst.customers}
    visited = [n for route in routes for n in route if n in customer_ids]
    ok = sorted(visited) == sorted(customer_ids)
    print(f"Conservation check (every customer served exactly once): {'OK' if ok else 'FAILED'}")


if __name__ == "__main__":
    main()
