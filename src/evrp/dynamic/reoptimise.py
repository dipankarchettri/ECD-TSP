"""The response to one disruption (docs/05 sec 5.4-5.5).

Two stages, the first the same for every policy:

1. **Direct response.** The plan is made workable again at once: a new order
   goes to the vehicle that can take it at the least extra cost without
   making anyone late, or is rejected; a cancelled one is removed; charging
   stops at a closed station are placed elsewhere or wait for it to reopen;
   the customers of a broken-down vehicle are handed to others, late if need
   be. This stage alone is policy P0.
2. **Re-optimisation** over the policy's scope, within its time budget. The
   result replaces the direct response only if it is better by more than the
   cost of changing the plan (churn), so a rejected re-plan leaves a plan
   that already accounts for the event.

**Multi-vehicle scope (P2-P4) is a decomposed approximation, not a joint
solve.** `Split` divides one giant tour into interchangeable segments that
all start alike; vehicles on the road each have their own place, time,
charge and load, which would be a heterogeneous fleet (out of scope, docs/01
sec 1.3). So (1) customers are moved greedily between the scoped vehicles
while that lowers the true cost, (2) each vehicle's own sequence is re-solved
by the GA, and (3) the whole scope is accepted or rejected together.
Customers can change vehicle in (1) only.

With `replan_solver: joint` (configs/dynamic.yaml) stage 2 instead searches
over all scoped vans together, each from its own place, time, charge and load
(evrp.dynamic.joint), and customers can change vehicle throughout. A new order
that the direct response would turn down is then first offered to that search.

SERVICE_OVERRUN is not handled (docs/05 sec 5.1 samples it per visit, not as
an event).
"""

from __future__ import annotations

import time
from dataclasses import dataclass

from evrp import clock
from evrp.config import DynamicConfig, GAConfig, load_dynamic_config
from evrp.domain.conditions import Slowdown
from evrp.domain.entities import Instance, Vehicle
from evrp.domain.state import VehicleStatus
from evrp.dynamic.events import Event, EventType
from evrp.dynamic.fleet_manager import FleetManager
from evrp.dynamic.joint import Plan, improve_plan
from evrp.dynamic.planner import TOL, Planner
from evrp.dynamic.rolling import stop_vehicle, walk_plan
from evrp.dynamic.stability import churn
from evrp.dynamic.warmstart import build_seed_population
from evrp.ga.engine import run_ga
from evrp.model.energy import EnergyModel
from evrp.rng import make_rng


@dataclass
class ReoptimiseOutcome:
    event: Event
    vehicle_id: int | None
    # Whether the event led to a change that was kept: the re-plan for
    # policies that re-optimise, the direct response for P0.
    accepted: bool
    reason: str
    wall_s: float
    churn: dict[str, float] | None = None
    old_cost: float | None = None
    new_cost: float | None = None
    scope: tuple[int, ...] = ()
    n_generations: int = 0
    n_evaluations: int = 0
    # Every vehicle whose plan or timing the event changed, kept re-plan or not.
    changed: tuple[int, ...] = ()
    rejected: tuple[int, ...] = ()  # new orders turned down
    unserved: tuple[int, ...] = ()  # promised customers nobody can reach
    n_moved: int = 0  # customers a kept re-plan gave to another van


# --------------------------------------------------------------------- #
# Stage 1: direct response
# --------------------------------------------------------------------- #


@dataclass
class _Response:
    affected: set[int]  # vehicles the event concerns: the policy's anchor
    rejected: tuple[int, ...] = ()


def _hand_over(planner: Planner, orphans: list[int]) -> set[int]:
    """Find another vehicle for each customer, the most urgent first."""
    state, takers = planner.fleet.state, set()
    by_deadline = sorted(
        orphans, key=lambda c: (planner.instance.customers_by_id(c).tw_end, c))
    for cid in by_deadline:
        vid = planner.place(cid, must=True)
        if vid is None:
            state.unserved.append(cid)
        else:
            takers.add(vid)
    return takers


def _repair(planner: Planner, vid: int) -> set[int]:
    """Make one vehicle's plan workable again after conditions changed.
    Returns every vehicle whose plan changed."""
    state = planner.fleet.state
    vs = state.vehicles[vid]

    def best() -> tuple[tuple[bool, float], list[int]]:
        tail = planner.start(vid).tail
        options = [tail, planner.best_tail(vid, planner.stops(vid, tail))]
        return min((planner.rank(vid, t), t) for t in options)

    before = list(vs.planned)
    rank, tail = best()
    # A station the vehicle is already committed to has closed: wait for it to
    # reopen, or drive on without charging there.
    if vs.committed_charge:
        _route, res = walk_plan(
            vs, state, planner.instance, planner.energy_model, planner.vehicle,
            planner.stations)
        planned_charge = dict(vs.committed_charge)
        for k in planned_charge:
            arrival = res.arrival_s[k + 1]
            closed = state.conditions.usable_from(vs.committed[k], arrival) > arrival
            if closed and arrival >= state.clock:
                vs.committed_charge = {**vs.committed_charge, k: 0.0}
        if vs.committed_charge != planned_charge:
            planner.forget(vid)
            skip_rank, skip_tail = best()
            if skip_rank < rank:
                tail = skip_tail
            else:
                vs.committed_charge = planned_charge
                planner.forget(vid)

    # Out of reach of any charger with everyone on board: leave customers out,
    # the one that helps most first, until the rest can be driven.
    dropped: list[int] = []
    while planner.runs_dry(vid, tail):
        seq = planner.stops(vid, tail)
        if not seq:
            state.stranded.append(vid)
            tail = []
            break
        without = [
            (planner.cost(vid, t), c, t) for c in planner.customers(seq)
            for t in [planner.best_tail(vid, [x for x in seq if x != c])]]
        _cost, c, tail = min(without)
        dropped.append(c)
    planner.install(vid, tail)
    changed = {vid} if vs.planned != before else set()
    return changed | _hand_over(planner, dropped)


def _respond(event: Event, planner: Planner) -> _Response:
    fleet, instance = planner.fleet, planner.instance
    state, now = fleet.state, max(event.time, planner.fleet.state.clock)
    kind, load = event.type, event.payload

    if kind == EventType.NEW_REQUEST:
        cid = load["customer_id"]
        if cid in state.pending_requests:
            state.pending_requests.remove(cid)
        if not planner.active:
            state.pending_requests.append(cid)
            return _Response(set())
        vid = planner.place(cid, must=False)
        if vid is None:
            state.rejected.append(cid)
            return _Response(set(), rejected=(cid,))
        return _Response({vid})

    if kind == EventType.CUSTOMER_CANCEL:
        cid = load["customer_id"]
        if cid in state.unserved:
            state.unserved.remove(cid)
            state.cancelled.append(cid)
            return _Response(set())
        vid = fleet.cancel_customer(cid)
        if vid is None:  # served, or too close to call off
            return _Response(set())
        planner.forget(vid)
        kept = planner.start(vid).tail
        fresh = planner.best_tail(vid, planner.stops(vid, kept))
        planner.install(vid, min((kept, fresh), key=lambda t: planner.rank(vid, t)))
        return _Response({vid})

    if kind == EventType.STATION_OUTAGE:
        sid = 1 + planner.n_customers + load["station_idx"]
        until = now + load.get("duration_s", planner.dynamic.outage_duration_s)
        affected = fleet.apply_station_outage(sid, now, until)
        planner.forget()
        changed = set()
        for vid in sorted(affected):
            changed |= _repair(planner, vid)
        return _Response(affected | changed)

    if kind == EventType.VEHICLE_BREAKDOWN:
        vid = load["vehicle_id"]
        vs = state.vehicles.get(vid)
        if vs is None or vid not in planner.active:
            return _Response(set())
        if load.get("severity") == "total":
            orphans = stop_vehicle(
                vs, state, instance, planner.energy_model, planner.vehicle,
                planner.stations)
            planner.forget(vid)
            return _Response({vid} | _hand_over(planner, orphans))
        until = now + load.get("duration_s", planner.dynamic.partial_breakdown_s)
        slow = Slowdown(
            now, until, 1.0 / planner.dynamic.partial_breakdown_speed, vehicle_id=vid)
        state.conditions = state.conditions.slow_down(slow)
        planner.forget(vid)
        return _Response({vid} | _repair(planner, vid))

    if kind == EventType.TRAFFIC_SURGE:
        nodes = load.get("nodes")
        before = {
            v: planner.evaluate(v, planner.start(v).tail).cost.penalty_tw
            for v in planner.active}
        state.conditions = state.conditions.slow_down(Slowdown(
            now, now + load["duration_s"], load["multiplier"],
            None if nodes is None else frozenset(nodes)))
        planner.forget()
        # Only where it makes someone late: re-planning on every jam would
        # thrash (docs/05 sec 5.5).
        affected = {
            v for v, late in before.items()
            if planner.evaluate(v, planner.start(v).tail).cost.penalty_tw
            > late + planner.dynamic.replan_lateness_s}
        for vid in sorted(affected):
            affected = affected | _repair(planner, vid)
        return _Response(affected)

    if kind == EventType.REVIEW:  # nothing happened: re-plan all the same
        vid = load["vehicle_id"]
        return _Response({vid} & set(planner.active))

    raise NotImplementedError(f"unhandled event type: {kind!r}")


# --------------------------------------------------------------------- #
# Stage 2: re-optimisation of the scope
# --------------------------------------------------------------------- #


def rebalance(
    planner: Planner, tails: dict[int, list[int]], deadline: float,
) -> dict[int, list[int]]:
    """Move customers between these vehicles, one at a time, while a move
    lowers the cost of the plan as evaluated (windows, charge, load and the
    vehicles' own starts included). A move that would leave the giving vehicle
    unable to reach a charger or the depot is not made. Stops at a local
    optimum or at `deadline` (evrp.clock)."""
    tails = {vid: list(t) for vid, t in tails.items()}
    moved = True
    while moved:
        moved = False
        for home in sorted(tails):
            for cid in planner.customers(tails[home]):
                if clock.now() >= deadline:
                    return tails
                rest = planner.best_tail(
                    home, [c for c in planner.stops(home, tails[home]) if c != cid])
                if planner.runs_dry(home, rest):
                    continue
                gain = planner.cost(home, tails[home]) - planner.cost(home, rest)
                best = None
                for vid in tails:
                    if vid == home:
                        continue
                    found = planner.insertion(vid, cid, tails[vid], must=True)
                    if found and (best is None or found[0] < best[0]):
                        best = (*found, vid)
                if best is not None and best[0] < gain - TOL:
                    tails[home], tails[best[2]] = rest, best[1]
                    moved = True
    return tails


def _resolve_sequence(
    planner: Planner, vid: int, tail: list[int], budget_s: float, seed: int,
    event: Event,
) -> tuple[list[int], int, int]:
    """GA re-solve of one vehicle's own customers, warm-started from `tail`.
    Returns (tail, generations, evaluations); never worse than `tail`."""
    seq = planner.customers(tail)
    if len(seq) < 2 or 0 in planner.stops(vid, tail):
        return tail, 0, 0  # `run_ga` with one van knows a single trip only
    # Someone already bound to be late may be served as late as now, not later.
    res = planner.evaluate(vid, tail)
    late = {n: a + TOL for n, a in zip(tail, res.arrival_s[1:], strict=True)}
    sub, nodes, vehicle, model = planner.sub_problem(vid, frozenset(seq), late)
    config = planner.config.model_copy(update=dict(
        budget_seconds=budget_s, max_vehicles=1, fleet_reduction_evals=0))
    seeds = build_seed_population(
        [nodes.old_to_new[c] for c in seq], [c.id for c in sub.customers], sub,
        vehicle, model, make_rng(seed, f"reoptimise:{vid}:{event.type}:{event.time}"),
        mu=config.population_size)
    routes, _cost, gens, evals, diag = run_ga(
        sub, vehicle, model, {s.id: s for s in sub.stations}, config, seed=seed,
        seed_population=seeds)
    if len(routes) != 1 or diag["unserved"]:
        return tail, gens, evals
    new = [nodes.new_to_old[n] for n in routes[0][1:-1]] + [0]
    return min((tail, new), key=lambda t: planner.rank(vid, t)), gens, evals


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
    dynamic: DynamicConfig | None = None,
) -> ReoptimiseOutcome:
    """Respond to `event` (see module docstring). The caller advances the
    fleet to the event's time first (evrp.dynamic.rolling.advance_fleet)."""
    t0, t0_wall = clock.now(), time.perf_counter()
    dynamic = dynamic or load_dynamic_config()
    state = fleet.state
    planner = Planner(fleet, instance, vehicle, energy_model, config, dynamic)
    plans_before = {vid: list(vs.planned) for vid, vs in state.vehicles.items()}
    unserved_before = set(state.unserved)

    response = _respond(event, planner)

    def outcome(vid, accepted, reason, **extra) -> ReoptimiseOutcome:
        moved = {
            v for v, plan in plans_before.items() if state.vehicles[v].planned != plan}
        return ReoptimiseOutcome(
            event=event, vehicle_id=vid, accepted=accepted, reason=reason,
            wall_s=time.perf_counter() - t0_wall,
            changed=tuple(sorted(moved | response.affected)),
            rejected=response.rejected,
            unserved=tuple(sorted(set(state.unserved) - unserved_before)), **extra)

    joint = dynamic.replan_solver == "joint"
    offered = response.rejected if joint else ()
    if response.rejected and not offered:
        return outcome(None, False, "rejected_request")
    if not response.affected and not offered:
        return outcome(None, False, "no_affected_vehicle")
    # Nobody took a turned-down order, so who is nearest comes from the event.
    concerned = policy.scope(event, state, response.affected or None)
    first = event.payload.get("vehicle_id", min(response.affected, default=None))

    scope = sorted(set(concerned) & set(planner.active))
    if not scope and offered:
        return outcome(None, False, "rejected_request")
    if not scope:
        return outcome(first, True, "p0_direct")
    if first is None or state.vehicles[first].status == VehicleStatus.BROKEN:
        first = scope[0]

    old = {vid: planner.start(vid).tail for vid in scope}
    refusal = config.unserved_penalty
    old_cost = sum(planner.cost(vid, t) for vid, t in old.items()) + (
        refusal * len(offered))
    budget = policy.budget_seconds(event)
    gens = evals = 0
    left_out: tuple[int, ...] = ()
    if joint:
        found, gens = improve_plan(
            planner, Plan(old, offered), {c: refusal for c in offered},
            max(0.0, budget - (clock.now() - t0)),
            make_rng(seed, f"joint:{event.type}:{event.time}"))
        solved, left_out = found.tails, found.left_out
    else:
        new = old
        if len(scope) > 1:
            new = rebalance(planner, old, t0 + dynamic.rebalance_share * budget)
        per_vehicle = max(
            (budget - (clock.now() - t0)) / len(scope),
            dynamic.min_vehicle_budget_s)
        solved = {}
        for vid in scope:
            solved[vid], g, e = _resolve_sequence(
                planner, vid, new[vid], per_vehicle, seed, event)
            gens, evals = gens + g, evals + e

    new_cost = sum(planner.cost(vid, t) for vid, t in solved.items()) + (
        refusal * len(left_out))
    changes = churn(
        instance, [old[v] for v in scope], [solved[v] for v in scope],
        {c for t in old.values() for c in planner.customers(t)})
    accept = new_cost + dynamic.kappa_churn * changes["edges"] < old_cost
    n_moved = 0
    if accept:
        for vid in scope:
            planner.install(vid, solved[vid])
            n_moved += len(
                set(planner.customers(solved[vid])) - set(planner.customers(old[vid])))
        taken = set(offered) - set(left_out)
        n_moved -= len(taken)
        state.rejected = [c for c in state.rejected if c not in taken]
        response.rejected = tuple(left_out)
    return outcome(
        first, accept, "improved" if accept else "not_worth_churn",
        churn=changes, old_cost=old_cost, new_cost=new_cost, scope=tuple(scope),
        n_generations=gens, n_evaluations=evals, n_moved=n_moved)
