"""Dynamic engine orchestrator.

Wires: initial static GA solve -> FleetManager.commit -> Simulator.run()
dispatching pre-generated events to `reoptimise()` -> figures computed from
what the vehicles did (evrp.dynamic.kpi).

With every rate at 0 this is exactly the dod=0 static-equivalence path: the
plan of run_ga is returned unchanged (docs/05 sec 5.7).

The event stream fixes times and types; `resolve_events` then attaches the
state-dependent parts, once, so that every policy faces the same day:
NEW_REQUEST releases a customer held out of the initial solve (docs/01 sec
1.2's "at t=0 only a subset C_0 of C is known") whose window a van leaving
the depot could still meet -- an order that is already hopeless when it comes
in would only measure the generator; CUSTOMER_CANCEL draws from the customers
in the initial plan whose window has not opened yet, so a customer released
later is never cancelled;
TRAFFIC_SURGE covers the locations nearest to a random customer. To compare
policies on one plan too, solve once with `initial_plan` and pass the result.
"""

from __future__ import annotations

import numpy as np

from evrp.config import DynamicConfig, GAConfig, load_dynamic_config
from evrp.domain.entities import Instance, Vehicle
from evrp.dynamic.events import (
    DisruptionRates,
    Event,
    EventType,
    generate_disruption_stream,
)
from evrp.dynamic.fleet_manager import FleetManager
from evrp.dynamic.kpi import check_run, executed_cost, recovery_cost
from evrp.dynamic.policies import build_policy
from evrp.dynamic.simulator import Simulator
from evrp.dynamic.subinstance import build_sub_instance
from evrp.ga.engine import run_ga
from evrp.model.energy import EnergyModel
from evrp.rng import make_rng


def initial_plan(
    instance: Instance,
    vehicle: Vehicle,
    energy_model: EnergyModel | None,
    config: GAConfig,
    seed: int,
    held_out_fraction: float,
) -> tuple[list[list[int]], list[int], tuple]:
    """Hold out some customers and plan the day for the others. Returns
    (routes, held-out ids, run_ga's generations/evaluations/diagnostics)."""
    all_ids = sorted(c.id for c in instance.customers)
    n_hold = max(1, round(held_out_fraction * len(all_ids)))
    held_out = make_rng(seed, "dynamic:held_out").choice(
        all_ids, size=n_hold, replace=False).tolist()
    sub, nodes = build_sub_instance(instance, set(all_ids) - set(held_out))
    routes, _cost, *stats = run_ga(
        sub, vehicle, energy_model, {s.id: s for s in sub.stations}, config, seed=seed)
    return [nodes.translate_route(r) for r in routes], sorted(held_out), tuple(stats)


def event_horizon(instance: Instance) -> float:
    """Until when disruptions are generated. Nothing that happens after the
    last customer's window has closed can matter."""
    return min(
        instance.metadata.get("horizon_s", 36000.0),
        max(c.tw_end for c in instance.customers))


def resolve_events(
    events: list[Event],
    instance: Instance,
    held_out: list[int],
    surge_area_share: float,
    seed: int,
) -> list[Event]:
    """Attach customers and areas to a raw event stream (module docstring).
    Events with nobody left to concern are dropped."""
    requests = sorted(held_out)
    make_rng(seed, "dynamic:assign").shuffle(requests)
    cancels = sorted({c.id for c in instance.customers} - set(held_out))
    make_rng(seed, "dynamic:cancel").shuffle(cancels)
    rng_area = make_rng(seed, "dynamic:area")

    resolved = []
    for e in events:
        if e.type == EventType.NEW_REQUEST:
            cid = next((
                c for c in requests
                if e.time + instance.duration_s[0, c]
                <= instance.customers_by_id(c).tw_end), None)
            if cid is None:
                continue
            requests.remove(cid)
            e = Event(e.type, e.time, {**e.payload, "customer_id": cid})
        elif e.type == EventType.CUSTOMER_CANCEL:
            cid = next((
                c for c in cancels
                if instance.customers_by_id(c).tw_start > e.time), None)
            if cid is None:
                continue
            cancels.remove(cid)
            e = Event(e.type, e.time, {**e.payload, "customer_id": cid})
        elif e.type == EventType.TRAFFIC_SURGE:
            centre = int(rng_area.integers(1, len(instance.customers) + 1))
            size = max(1, round(surge_area_share * len(instance.distance_m)))
            area = np.argsort(instance.distance_m[centre], kind="stable")[:size]
            e = Event(e.type, e.time, {**e.payload, "nodes": sorted(area.tolist())})
        resolved.append(e)
    return resolved


def day_events(
    rates: DisruptionRates, instance: Instance, held_out: list[int], n_vans: int,
    surge_area_share: float, seed: int,
) -> list[Event]:
    """One day's disruptions, resolved: the same for every policy."""
    return resolve_events(
        generate_disruption_stream(
            rates, horizon_s=event_horizon(instance),
            rng=make_rng(seed, "dynamic:events"),
            n_vehicles=n_vans, n_stations=len(instance.stations)),
        instance, held_out, surge_area_share, seed)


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
    customer_cancel_rate: float = 0.0,
    station_outage_rate: float = 0.0,
    breakdown_rate: float = 0.0,
    traffic_surge_rate: float = 0.0,
    dynamic: DynamicConfig | None = None,
    plan: tuple[list[list[int]], list[int], tuple] | None = None,
    events: list[Event] | None = None,
) -> tuple[list[list[int]], float, int, int, dict]:
    """Run the dynamic engine. Returns the same tuple shape as run_ga: the
    routes as driven, their cost, and diagnostics with the cost's parts
    (`cost_breakdown`) and the day's figures (`kpi`).

    disruption_rate is the rate of new orders; all rates are per hour. With
    every rate at 0 this must reproduce run_ga's result exactly (the dod=0
    validation invariant, docs/05 sec 5.7).

    plan: a result of `initial_plan` to start from instead of solving here.
    events: a day's resolved events (`day_events`) instead of drawing them
    from the rates.
    """
    rates = DisruptionRates(
        new_request=disruption_rate,
        breakdown=breakdown_rate,
        station_outage=station_outage_rate,
        traffic_surge=traffic_surge_rate,
        customer_cancel=customer_cancel_rate,
    )
    everyone = {c.id for c in instance.customers}
    manager = FleetManager()
    if events is None and rates == DisruptionRates():
        result = run_ga(instance, vehicle, energy_model, stations, config, seed=seed)
        manager.commit(result[0])
        manager.assert_invariants(everyone)
        Simulator(horizon_s=instance.metadata.get("horizon_s", 0.0)).run()
        return result

    dynamic = dynamic or load_dynamic_config()
    routes, held_out, (generations, evaluations, diagnostics) = plan or initial_plan(
        instance, vehicle, energy_model, config, seed, held_out_fraction)
    manager.commit(routes)
    # Pending until released, so that a customer released late, or never, is
    # still accounted for by invariant 2.
    manager.state.pending_requests.extend(held_out)
    manager.assert_invariants(everyone)

    horizon_s = event_horizon(instance)
    if events is None:
        events = day_events(
            rates, instance, held_out, len(routes), dynamic.surge_area_share, seed)

    sim = Simulator(
        horizon_s=horizon_s, fleet=manager,
        policy=build_policy(policy_name, instance, dynamic), instance=instance,
        vehicle=vehicle, energy_model=energy_model, stations=stations,
        config=config, seed=seed, dynamic=dynamic,
    )
    for e in events:
        sim.schedule(e)
    sim.run()

    state = manager.state
    manager.assert_invariants(everyone)
    check_run(state, instance, vehicle)
    cost, kpi = executed_cost(state, instance, config, dynamic)
    diagnostics = {
        **diagnostics,
        "cost_breakdown": cost,
        "kpi": kpi,
        "recovery_cost": recovery_cost(state, instance, config),
        "reoptimise_outcomes": sim.outcomes,
        "held_out_customer_ids": held_out,
        "cancelled_customer_ids": sorted(state.cancelled),
        "rejected_customer_ids": sorted(state.rejected),
        "unserved_customer_ids": sorted(state.unserved),
        "unreleased_customer_ids": sorted(state.pending_requests),
    }
    final_routes = [vs.executed for vs in state.vehicles.values()]
    return final_routes, cost.total, generations, evaluations, diagnostics
