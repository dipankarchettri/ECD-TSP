"""The re-optimisation procedure (docs/05 sec 5.5), P1-scope only.

Implements the single-affected-vehicle case: NEW_REQUEST, CUSTOMER_CANCEL,
and STATION_OUTAGE all naturally resolve to exactly one vehicle's own route
under P0/P1 (docs/05 sec 5.4's `affected()` table), which is exactly the
case `evrp.dynamic.subinstance.build_sub_instance`'s `depot_node_id`
override already supports (docs/05 sec 5.5: the vehicle's last executed
node stands in for its current position).

**P2-P4 (multi-vehicle scope) are not implemented.** Those policies choose
*several* vehicles, each with its own current position, SoC and free time
-- `build_sub_instance` only overrides a single depot node, so a genuine
multi-vehicle sub-instance needs an Instance/Split extension for
heterogeneous per-vehicle start conditions. Flagged as a deferred feature
in CLAUDE.md; calling `reoptimise` with a scope of size > 1 raises
`NotImplementedError` rather than silently mis-scoping the sub-instance.

VEHICLE_BREAKDOWN (total) and TRAFFIC_SURGE are not handled here either:
a total breakdown's orphaned customers must go to some *other* vehicle
(inherently multi-vehicle, same gap as P2-P4); a traffic surge requires
mutating the duration matrix for affected arcs (docs/05 sec 5.4), which
this milestone does not implement. Both raise `NotImplementedError`.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

from evrp.config import GAConfig
from evrp.domain.entities import Instance, Vehicle
from evrp.dynamic.events import Event, EventType
from evrp.dynamic.fleet_manager import FleetManager
from evrp.dynamic.stability import churn
from evrp.dynamic.subinstance import build_sub_instance
from evrp.dynamic.warmstart import build_seed_population
from evrp.ga.engine import run_ga
from evrp.model.energy import EnergyModel
from evrp.optimise.evaluator import compute_routes_cost
from evrp.rng import make_rng

KAPPA_CHURN = 1000.0  # weight on churn_edges in the acceptance test, docs/05 sec 5.5


@dataclass
class ReoptimiseOutcome:
    event: Event
    vehicle_id: int | None
    accepted: bool
    reason: str
    wall_s: float
    churn: dict[str, float] | None = None
    old_cost: float | None = None
    new_cost: float | None = None


def _apply_event_to_state(
    event: Event, fleet: FleetManager, instance: Instance
) -> tuple[int | None, int | None]:
    """Mutate `fleet`'s state for the event; return (vehicle_id, station_id)
    -- station_id only set for STATION_OUTAGE (excluded from the sub-instance).
    """
    if event.type == EventType.NEW_REQUEST:
        customer_id = event.payload["customer_id"]
        from evrp.dynamic.policies import _nearest_vehicle_to_request

        vid = _nearest_vehicle_to_request(event, fleet.snapshot(), instance)
        if vid is None:
            return None, None
        fleet.add_pending_request(customer_id)
        fleet.assign_pending_request(vid, customer_id)
        return vid, None

    if event.type == EventType.CUSTOMER_CANCEL:
        customer_id = event.payload["customer_id"]
        vid = fleet.cancel_customer(customer_id)
        return vid, None

    if event.type == EventType.STATION_OUTAGE:
        n_c = len(instance.customers)
        station_id = 1 + n_c + event.payload["station_idx"]
        affected = fleet.apply_station_outage(station_id)
        vid = next(iter(affected), None)
        if len(affected) > 1:
            raise NotImplementedError(
                "STATION_OUTAGE affecting multiple vehicles needs P2+ "
                "multi-vehicle scope -- not implemented, see module docstring."
            )
        return vid, station_id

    if event.type in (EventType.VEHICLE_BREAKDOWN, EventType.TRAFFIC_SURGE):
        raise NotImplementedError(
            f"{event.type} is not implemented (requires multi-vehicle scope "
            "or duration-matrix mutation) -- see reoptimise.py's docstring."
        )

    raise NotImplementedError(f"unhandled event type: {event.type!r}")


def reoptimise(
    event: Event,
    fleet: FleetManager,
    policy,
    instance: Instance,
    vehicle: Vehicle,
    energy_model: EnergyModel | None,
    stations: dict[int, object],
    config: GAConfig,
    seed: int,
) -> ReoptimiseOutcome:
    """Re-optimise the single vehicle affected by `event` (docs/05 sec 5.5).

    Returns without touching the fleet state if the policy's scope is empty
    (P0 -- direct insertion already performed by `_apply_event_to_state`,
    no GA call) or if the improvement-net-of-churn acceptance test fails.
    """
    t0 = time.perf_counter()
    state = fleet.snapshot()

    vehicle_id, excluded_station_id = _apply_event_to_state(event, fleet, instance)
    if vehicle_id is None:
        return ReoptimiseOutcome(
            event=event, vehicle_id=None, accepted=False,
            reason="no_affected_vehicle", wall_s=time.perf_counter() - t0,
        )

    scope = policy.scope(event, fleet.snapshot())
    if not scope:
        # P0: the direct insertion/removal above *is* the whole response.
        return ReoptimiseOutcome(
            event=event, vehicle_id=vehicle_id, accepted=True,
            reason="p0_direct", wall_s=time.perf_counter() - t0,
        )
    if len(scope) > 1:
        raise NotImplementedError(
            f"scope {scope} spans {len(scope)} vehicles -- P2-P4 "
            "multi-vehicle re-optimisation is not implemented, see "
            "reoptimise.py's module docstring."
        )
    vid = next(iter(scope))

    vs = fleet.snapshot().vehicles[vid]
    old_planned = list(vs.planned)
    old_cost = compute_routes_cost(
        [old_planned], instance, {s.id: s for s in instance.stations},
        energy_model, vehicle, c_vehicle=config.c_vehicle,
    )

    depot_node_id = vs.executed[-1] if vs.executed else 0
    scope_customer_ids = {n for n in old_planned if 0 < n <= len(instance.customers)}
    sub_instance, node_map = build_sub_instance(
        instance,
        scope_customer_ids,
        excluded_station_ids=(
            {excluded_station_id} if excluded_station_id is not None else None
        ),
        depot_node_id=depot_node_id,
        depot_tw_start_s=state.clock,
    )
    sub_stations = {s.id: s for s in sub_instance.stations}
    all_customer_ids = [c.id for c in sub_instance.customers]

    incumbent_order = [
        node_map.old_to_new[n]
        for n in old_planned
        if n in scope_customer_ids
    ]

    rng = make_rng(seed, f"reoptimise:{event.type}:{event.time}")
    seed_population = build_seed_population(
        incumbent_order, all_customer_ids, sub_instance, vehicle,
        energy_model, rng, mu=config.population_size,
    )

    budget = policy.budget_seconds(event)
    sub_config = config.model_copy(update={"budget_seconds": budget})
    routes_new, _cost_new_ga, _gens, _evals, _diag = run_ga(
        sub_instance, vehicle, energy_model, sub_stations, sub_config,
        seed=seed, seed_population=seed_population,
    )

    if not routes_new:
        return ReoptimiseOutcome(
            event=event, vehicle_id=vid, accepted=False, reason="ga_infeasible",
            wall_s=time.perf_counter() - t0, old_cost=old_cost,
        )

    # Split is unconstrained-fleet (deferred feature, CLAUDE.md's "Hard
    # fleet-size cap"): it may decide 2+ routes are cheaper even though
    # this scope has exactly one real vehicle. Concatenate back into a
    # single route (drop the extra depot visits) rather than silently
    # fabricating vehicles the scope doesn't have -- a real but bounded
    # sub-optimality at any route-boundary this introduces, not a
    # correctness bug. new_cost below is recomputed on this concatenated
    # single route, not the (possibly multi-route) GA-reported cost.
    translated_routes = [node_map.translate_route(r) for r in routes_new]
    new_planned = translated_routes[0] if len(translated_routes) == 1 else (
        [n for r in translated_routes for n in r if n != 0] + [0]
    )
    new_cost = compute_routes_cost(
        [new_planned], instance, {s.id: s for s in instance.stations},
        energy_model, vehicle, c_vehicle=config.c_vehicle,
    )

    churn_metrics = churn(instance, [old_planned], [new_planned], scope_customer_ids)
    accept = new_cost + KAPPA_CHURN * churn_metrics["edges"] < old_cost

    if accept:
        fleet.replace_vehicle_plan(vid, new_planned)
        return ReoptimiseOutcome(
            event=event, vehicle_id=vid, accepted=True, reason="improved",
            wall_s=time.perf_counter() - t0, churn=churn_metrics,
            old_cost=old_cost, new_cost=new_cost,
        )
    return ReoptimiseOutcome(
        event=event, vehicle_id=vid, accepted=False, reason="not_worth_churn",
        wall_s=time.perf_counter() - t0, churn=churn_metrics,
        old_cost=old_cost, new_cost=new_cost,
    )
