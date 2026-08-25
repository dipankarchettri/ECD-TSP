"""The re-optimisation procedure (docs/05 sec 5.5).

**Single-vehicle scope (P0/P1).** NEW_REQUEST, CUSTOMER_CANCEL, and
STATION_OUTAGE (when it affects exactly one vehicle) resolve to one
vehicle's own route, which is exactly the case
`evrp.dynamic.subinstance.build_sub_instance`'s `depot_node_id` override
supports (the vehicle's last executed node stands in for its current
position).

**Multi-vehicle scope (P2-P4) -- decomposed approximation, not a joint
solve.** docs/05's own pseudocode builds one SubInstance across several
vehicles, each with a different current position/SoC/time, and solves it
jointly -- but `Split` encodes a single giant tour split into
interchangeable, identical-start segments; it has no notion of "this
segment belongs to vehicle k, which starts elsewhere." Giving it one would
mean a per-vehicle-identity dimension in the DP, i.e. a heterogeneous-fleet
VRP variant for the replan window -- and heterogeneous fleet is explicitly
out of scope (docs/01 sec 1.3). Decision (explicit user call, see
CLAUDE.md's deferred-features note): approximate P2-P4 as (1) a single
greedy cheapest-insertion rebalance of every scoped vehicle's pooled
customers across those same vehicles, using only real distances -- this is
what actually captures "orphans/neighbours get reshuffled" -- followed by
(2) an *independent* single-vehicle GA re-solve per vehicle (the same
mechanism P1 uses, one per scoped vehicle, sharing the policy's total
budget), then (3) one joint accept/reject test over the whole scope's
total cost and total churn, so a rejected multi-vehicle replan leaves
every vehicle's plan exactly as it was (rebalancing was only ever applied
to local working copies until acceptance). This is a real approximation,
not a joint optimum: customers can only move vehicle-to-vehicle in the
initial greedy rebalance, never mid-GA.

VEHICLE_BREAKDOWN (total) and TRAFFIC_SURGE are still not handled: a total
breakdown's orphans now *can* flow through the same rebalance-then-replan
path above (they're just customers pooled from a now-vehicleless route),
but wiring the vehicle's BROKEN status and its own route's disposal is
not implemented this session; TRAFFIC_SURGE needs duration-matrix
mutation, which isn't implemented either. Both raise `NotImplementedError`.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

from evrp.config import GAConfig
from evrp.domain.entities import Instance, Vehicle
from evrp.dynamic.events import Event, EventType
from evrp.dynamic.fleet_manager import FleetManager
from evrp.dynamic.stability import churn
from evrp.dynamic.subinstance import build_sub_instance
from evrp.dynamic.warmstart import _cheapest_insertion_position, build_seed_population
from evrp.ga.engine import run_ga
from evrp.model.energy import EnergyModel
from evrp.optimise.evaluator import compute_routes_cost
from evrp.rng import make_rng

KAPPA_CHURN = 1000.0  # weight on churn_edges in the acceptance test, docs/05 sec 5.5
MIN_PER_VEHICLE_BUDGET_S = 0.2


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
    scope: tuple[int, ...] = ()


def _apply_event_to_state(
    event: Event, fleet: FleetManager, instance: Instance
) -> tuple[int | None, int | None]:
    """Mutate or peek `fleet`'s state for the event; return
    (vehicle_id, station_id) -- station_id only set for STATION_OUTAGE
    (excluded from the sub-instance). `vehicle_id` is the *initially*
    affected vehicle used to anchor scope selection (docs/05 sec 5.4's
    `_base_scope`); P2-P4 may then expand the scope to include others.

    CUSTOMER_CANCEL is a peek, not a mutation, here: actually removing the
    customer happens in `reoptimise()` only after `policy.scope()` has run
    -- every scope policy other than P4 determines "affected" by checking
    which vehicle currently has the customer planned
    (`policies.affected_vehicles`), so removing it first would make every
    policy see nobody holding it and silently collapse to a P0-style
    direct removal regardless of the requested policy (a real bug this
    ordering fixes -- found running the live-dashboard session, confirmed
    by inspecting `reoptimise_outcome` messages: CUSTOMER_CANCEL events
    always reported `reason="p0_direct"` under P1, even though P1 should
    attempt a real single-vehicle re-solve).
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
        vid = fleet.find_vehicle_with_customer(customer_id)
        return vid, None

    if event.type == EventType.STATION_OUTAGE:
        n_c = len(instance.customers)
        station_id = 1 + n_c + event.payload["station_idx"]
        affected = fleet.apply_station_outage(station_id)
        vid = next(iter(affected), None)
        return vid, station_id

    if event.type in (EventType.VEHICLE_BREAKDOWN, EventType.TRAFFIC_SURGE):
        raise NotImplementedError(
            f"{event.type} is not implemented (breakdown vehicle disposal / "
            "duration-matrix mutation) -- see reoptimise.py's docstring."
        )

    raise NotImplementedError(f"unhandled event type: {event.type!r}")


def _replan_one_vehicle(
    vid: int,
    depot_node_id: int,
    depot_tw_start_s: float,
    customer_ids: set[int],
    incumbent_order_full_ids: list[int],
    instance: Instance,
    vehicle: Vehicle,
    energy_model: EnergyModel | None,
    config: GAConfig,
    seed: int,
    budget_s: float,
    excluded_station_id: int | None,
    event: Event,
) -> tuple[list[int], float] | None:
    """Re-solve one vehicle's route over `customer_ids`, anchored at
    `depot_node_id`. Returns (new_planned, new_cost) in full-instance node
    ids, or None if the GA found no feasible routing.

    A vehicle with zero remaining customers is a trivial round trip back to
    the depot, not an infeasibility -- handled directly, no GA call.
    """
    if not customer_ids:
        new_planned = [depot_node_id, 0]
        new_cost = compute_routes_cost(
            [new_planned], instance, {s.id: s for s in instance.stations},
            energy_model, vehicle, c_vehicle=config.c_vehicle,
        )
        return new_planned, new_cost

    sub_instance, node_map = build_sub_instance(
        instance,
        customer_ids,
        excluded_station_ids=(
            {excluded_station_id} if excluded_station_id is not None else None
        ),
        depot_node_id=depot_node_id,
        depot_tw_start_s=depot_tw_start_s,
    )
    sub_stations = {s.id: s for s in sub_instance.stations}
    all_customer_ids = [c.id for c in sub_instance.customers]

    incumbent_order = [
        node_map.old_to_new[n] for n in incumbent_order_full_ids if n in customer_ids
    ]

    rng = make_rng(seed, f"reoptimise:{vid}:{event.type}:{event.time}")
    seed_population = build_seed_population(
        incumbent_order, all_customer_ids, sub_instance, vehicle,
        energy_model, rng, mu=config.population_size,
    )

    sub_config = config.model_copy(update={"budget_seconds": budget_s})
    routes_new, _cost, _gens, _evals, _diag = run_ga(
        sub_instance, vehicle, energy_model, sub_stations, sub_config,
        seed=seed, seed_population=seed_population,
    )
    if not routes_new:
        return None

    # Split is unconstrained-fleet (deferred feature, CLAUDE.md's "Hard
    # fleet-size cap"): it may decide 2+ routes are cheaper even though
    # this scope has exactly one real vehicle. Concatenate back into a
    # single route (drop the extra depot visits) rather than silently
    # fabricating vehicles the scope doesn't have.
    translated_routes = [node_map.translate_route(r) for r in routes_new]
    new_planned = translated_routes[0] if len(translated_routes) == 1 else (
        [n for r in translated_routes for n in r if n != 0] + [0]
    )
    new_cost = compute_routes_cost(
        [new_planned], instance, {s.id: s for s in instance.stations},
        energy_model, vehicle, c_vehicle=config.c_vehicle,
    )
    return new_planned, new_cost


def _insertion_delta(
    order: list[int], new_id: int, pos: int, instance: Instance
) -> float:
    dist = instance.distance_m
    nodes = [0, *order, 0]
    a, b = nodes[pos], nodes[pos + 1]
    return float(dist[a, new_id]) + float(dist[new_id, b]) - float(dist[a, b])


def _rebalance_pool(
    scope: list[int], fleet: FleetManager, instance: Instance
) -> dict[int, list[int]]:
    """Greedy cheapest-insertion rebalance of every scoped vehicle's pooled
    customers across those same vehicles (docs/05 sec 5.4's "orphans
    redistributed within the scope" / "k spatially closest" intent,
    approximated without a joint multi-vehicle solve -- see module
    docstring). Distance-only, deterministic given the pool's sorted order.
    """
    n_customers = len(instance.customers)
    state = fleet.snapshot()
    pool: list[int] = []
    for vid in scope:
        for n in state.vehicles[vid].planned:
            if 0 < n <= n_customers:
                pool.append(n)

    routes: dict[int, list[int]] = {vid: [] for vid in scope}
    for cid in sorted(pool):
        best_vid, best_pos, best_delta = scope[0], 0, math.inf
        for vid in scope:
            pos = _cheapest_insertion_position(routes[vid], cid, instance)
            delta = _insertion_delta(routes[vid], cid, pos, instance)
            if delta < best_delta:
                best_vid, best_pos, best_delta = vid, pos, delta
        routes[best_vid].insert(best_pos, cid)
    return routes


def _reoptimise_multi(
    event: Event,
    fleet: FleetManager,
    scope: set[int],
    instance: Instance,
    vehicle: Vehicle,
    energy_model: EnergyModel | None,
    config: GAConfig,
    seed: int,
    budget_total: float,
    excluded_station_id: int | None,
    t0: float,
) -> ReoptimiseOutcome:
    scope_list = sorted(scope)
    state = fleet.snapshot()
    old_planned = {vid: list(state.vehicles[vid].planned) for vid in scope_list}
    old_cost_total = sum(
        compute_routes_cost(
            [old_planned[vid]], instance, {s.id: s for s in instance.stations},
            energy_model, vehicle, c_vehicle=config.c_vehicle,
        )
        for vid in scope_list
    )

    rebalanced = _rebalance_pool(scope_list, fleet, instance)
    per_vehicle_budget = max(budget_total / len(scope_list), MIN_PER_VEHICLE_BUDGET_S)

    new_planned: dict[int, list[int]] = {}
    for vid in scope_list:
        vs = state.vehicles[vid]
        depot_node_id = vs.executed[-1] if vs.executed else 0
        result = _replan_one_vehicle(
            vid, depot_node_id, state.clock, set(rebalanced[vid]),
            rebalanced[vid], instance, vehicle, energy_model, config, seed,
            per_vehicle_budget, excluded_station_id, event,
        )
        if result is None:
            return ReoptimiseOutcome(
                event=event, vehicle_id=vid, accepted=False,
                reason="ga_infeasible", wall_s=time.perf_counter() - t0,
                old_cost=old_cost_total, scope=tuple(scope_list),
            )
        new_planned[vid], _ = result

    new_cost_total = sum(
        compute_routes_cost(
            [new_planned[vid]], instance, {s.id: s for s in instance.stations},
            energy_model, vehicle, c_vehicle=config.c_vehicle,
        )
        for vid in scope_list
    )
    scope_customer_ids = {
        n for vid in scope_list for n in old_planned[vid]
        if 0 < n <= len(instance.customers)
    }
    churn_metrics = churn(
        instance,
        [old_planned[vid] for vid in scope_list],
        [new_planned[vid] for vid in scope_list],
        scope_customer_ids,
    )
    accept = new_cost_total + KAPPA_CHURN * churn_metrics["edges"] < old_cost_total

    if accept:
        for vid in scope_list:
            fleet.replace_vehicle_plan(vid, new_planned[vid])
        return ReoptimiseOutcome(
            event=event, vehicle_id=scope_list[0], accepted=True, reason="improved",
            wall_s=time.perf_counter() - t0, churn=churn_metrics,
            old_cost=old_cost_total, new_cost=new_cost_total, scope=tuple(scope_list),
        )
    return ReoptimiseOutcome(
        event=event, vehicle_id=scope_list[0], accepted=False, reason="not_worth_churn",
        wall_s=time.perf_counter() - t0, churn=churn_metrics,
        old_cost=old_cost_total, new_cost=new_cost_total, scope=tuple(scope_list),
    )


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
    """Re-optimise the vehicle(s) affected by `event` (docs/05 sec 5.5).

    Scope size 0 (P0): the direct insertion/removal already performed by
    `_apply_event_to_state` *is* the whole response, no GA call.
    Scope size 1 (P1): single-vehicle re-solve (exact, not an approximation).
    Scope size >1 (P2-P4): decomposed rebalance-then-replan approximation,
    see module docstring.
    """
    t0 = time.perf_counter()

    vehicle_id, excluded_station_id = _apply_event_to_state(event, fleet, instance)
    if vehicle_id is None:
        return ReoptimiseOutcome(
            event=event, vehicle_id=None, accepted=False,
            reason="no_affected_vehicle", wall_s=time.perf_counter() - t0,
        )

    scope = policy.scope(event, fleet.snapshot())

    if event.type == EventType.CUSTOMER_CANCEL:
        # Only now, after scope is resolved against the pre-removal state
        # (see _apply_event_to_state's docstring): actually remove it.
        fleet.cancel_customer(event.payload["customer_id"])

    if not scope:
        return ReoptimiseOutcome(
            event=event, vehicle_id=vehicle_id, accepted=True,
            reason="p0_direct", wall_s=time.perf_counter() - t0,
        )

    budget_total = policy.budget_seconds(event)
    if len(scope) > 1:
        return _reoptimise_multi(
            event, fleet, scope, instance, vehicle, energy_model, config,
            seed, budget_total, excluded_station_id, t0,
        )

    vid = next(iter(scope))
    state = fleet.snapshot()
    vs = state.vehicles[vid]
    old_planned = list(vs.planned)
    old_cost = compute_routes_cost(
        [old_planned], instance, {s.id: s for s in instance.stations},
        energy_model, vehicle, c_vehicle=config.c_vehicle,
    )

    depot_node_id = vs.executed[-1] if vs.executed else 0
    scope_customer_ids = {n for n in old_planned if 0 < n <= len(instance.customers)}
    result = _replan_one_vehicle(
        vid, depot_node_id, state.clock, scope_customer_ids, old_planned,
        instance, vehicle, energy_model, config, seed, budget_total,
        excluded_station_id, event,
    )
    if result is None:
        return ReoptimiseOutcome(
            event=event, vehicle_id=vid, accepted=False, reason="ga_infeasible",
            wall_s=time.perf_counter() - t0, old_cost=old_cost, scope=(vid,),
        )
    new_planned, new_cost = result

    churn_metrics = churn(instance, [old_planned], [new_planned], scope_customer_ids)
    accept = new_cost + KAPPA_CHURN * churn_metrics["edges"] < old_cost

    if accept:
        fleet.replace_vehicle_plan(vid, new_planned)
        return ReoptimiseOutcome(
            event=event, vehicle_id=vid, accepted=True, reason="improved",
            wall_s=time.perf_counter() - t0, churn=churn_metrics,
            old_cost=old_cost, new_cost=new_cost, scope=(vid,),
        )
    return ReoptimiseOutcome(
        event=event, vehicle_id=vid, accepted=False, reason="not_worth_churn",
        wall_s=time.perf_counter() - t0, churn=churn_metrics,
        old_cost=old_cost, new_cost=new_cost, scope=(vid,),
    )
