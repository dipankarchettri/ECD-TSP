"""Dynamic engine orchestrator.

Wires: initial static GA solve -> FleetManager.commit -> Simulator.run()
dispatching pre-generated events to `reoptimise()` -> final routes/cost.

At disruption_rate=0.0, this is exactly the dod=0 static-equivalence path:
Simulator.run() has nothing to dispatch and returns immediately, matching
run_ga byte-for-byte (.claude/rules/dynamic.md's degenerate-case gate).

At disruption_rate>0.0, `reoptimise()` handles NEW_REQUEST, CUSTOMER_CANCEL
and STATION_OUTAGE under any scope (P0-P4) -- P2-P4's multi-vehicle scope
is a decomposed rebalance-then-replan approximation, not a joint solve,
see reoptimise.py's module docstring. VEHICLE_BREAKDOWN and TRAFFIC_SURGE
are still not handled. This engine only ever generates NEW_REQUEST events
(`disruption_rate` is that event's hourly rate), released from a held-out
subset of customers not given to the initial static solve -- docs/01 sec
1.2's "at t=0 only a subset C_0 subset of C is known" dynamic-instance
model. Requesting other event types currently requires calling
`reoptimise` directly.
"""

from __future__ import annotations

from evrp.config import GAConfig
from evrp.domain.entities import Instance, Vehicle
from evrp.dynamic.events import (
    DisruptionRates,
    Event,
    EventType,
    generate_disruption_stream,
)
from evrp.dynamic.fleet_manager import FleetManager
from evrp.dynamic.policies import build_policy
from evrp.dynamic.simulator import Simulator
from evrp.dynamic.subinstance import build_sub_instance
from evrp.ga.engine import run_ga
from evrp.model.energy import EnergyModel
from evrp.optimise.evaluator import compute_routes_cost
from evrp.rng import make_rng


def run_dynamic(
    instance: Instance,
    vehicle: Vehicle,
    energy_model: EnergyModel | None,
    stations: dict[int, object],
    config: GAConfig,
    seed: int = 42,
    disruption_rate: float = 0.0,
    policy_name: str = "P1",
    held_out_fraction: float = 0.1,
) -> tuple[list[list[int]], float, int, int, dict]:
    """Run the dynamic engine. Returns the same tuple shape as run_ga.

    At disruption_rate=0.0 this must reproduce run_ga's result exactly
    (the dod=0 validation invariant, .claude/rules/dynamic.md).
    """
    if disruption_rate == 0.0:
        routes, cost, generations, evaluations, diagnostics = run_ga(
            instance, vehicle, energy_model, stations, config, seed=seed
        )

        manager = FleetManager()
        manager.commit(routes)
        customer_ids = {c.id for c in instance.customers}
        manager.assert_invariants(customer_ids)

        sim = Simulator(horizon_s=instance.metadata.get("horizon_s", 0.0))
        sim.run()

        return routes, cost, generations, evaluations, diagnostics

    all_ids = sorted(c.id for c in instance.customers)
    n_hold = max(1, round(held_out_fraction * len(all_ids)))
    rng_hold = make_rng(seed, "dynamic:held_out")
    held_out = set(
        rng_hold.choice(all_ids, size=n_hold, replace=False).tolist()
    )
    initial_ids = [i for i in all_ids if i not in held_out]

    sub0, node_map0 = build_sub_instance(instance, set(initial_ids))
    sub0_stations = {s.id: s for s in sub0.stations}
    routes0, _cost0, generations, evaluations, diagnostics = run_ga(
        sub0, vehicle, energy_model, sub0_stations, config, seed=seed
    )
    routes_full = [node_map0.translate_route(r) for r in routes0]

    manager = FleetManager()
    manager.commit(routes_full)
    manager.assert_invariants(set(initial_ids))

    rates = DisruptionRates(new_request=disruption_rate)
    horizon_s = instance.metadata.get("horizon_s", 36000.0)
    events = generate_disruption_stream(
        rates, horizon_s=horizon_s, rng=make_rng(seed, "dynamic:events"),
        n_vehicles=len(routes_full),
    )

    held_out_order = list(held_out)
    make_rng(seed, "dynamic:assign").shuffle(held_out_order)
    pool = iter(held_out_order)
    resolved_events: list[Event] = []
    for e in events:
        if e.type == EventType.NEW_REQUEST:
            cid = next(pool, None)
            if cid is None:
                continue  # more NEW_REQUEST events than held-out customers
            e = Event(e.type, e.time, {"customer_id": cid})
        resolved_events.append(e)

    policy = build_policy(policy_name, instance)
    sim = Simulator(
        horizon_s=horizon_s, fleet=manager, policy=policy, instance=instance,
        vehicle=vehicle, energy_model=energy_model, stations=stations,
        config=config, seed=seed,
    )
    for e in resolved_events:
        sim.schedule(e)
    sim.run()

    manager.assert_invariants(set(all_ids))

    final_routes = [
        vs.executed + vs.committed + vs.planned
        for vs in manager.state.vehicles.values()
    ]
    final_cost = compute_routes_cost(
        final_routes, instance, {s.id: s for s in instance.stations},
        energy_model, vehicle, c_vehicle=config.c_vehicle,
    )
    diagnostics = dict(diagnostics)
    diagnostics["reoptimise_outcomes"] = sim.outcomes
    diagnostics["held_out_customer_ids"] = sorted(held_out)

    return final_routes, final_cost, generations, evaluations, diagnostics
