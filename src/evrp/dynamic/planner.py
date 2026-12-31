"""Costing and re-planning vehicles that are already on the road.

`Planner` answers, for one moment of the day, the questions every response to
a disruption needs: what does this vehicle's remaining route cost, how is a
customer sequence best driven from where the vehicle is now, and which
vehicle can take one more customer for the least money. Each vehicle keeps
its own start (place, time, charge, load); station stops are placed by the
same compiled evaluator the static solver uses (optimise/kernel.py).

The kernel plans with base travel times, except for the next leg, which uses
the conditions in force. Every candidate is then costed by `evaluate_route`
under the true conditions, and only that cost decides.
"""

from __future__ import annotations

import dataclasses
import itertools
from collections.abc import Iterable

import numpy as np

from evrp.config import DynamicConfig, GAConfig
from evrp.domain.entities import Instance, Vehicle
from evrp.domain.state import VehicleStatus
from evrp.dynamic.fleet_manager import FleetManager
from evrp.dynamic.rolling import PlanStart, plan_start
from evrp.dynamic.subinstance import NodeIdMap, build_sub_instance
from evrp.model.energy import EnergyModel, PhysicsModel
from evrp.optimise.evaluator import EvaluationResult, evaluate_route
from evrp.optimise.kernel import (
    Problem,
    anchored,
    build_problem,
    make_work,
    routes_for,
)

TOL = 1e-6
FAR = 1e12  # later than any deadline


def _loaded(model: EnergyModel | None, payload_kg: float) -> EnergyModel | None:
    """The model of a vehicle that already carries `payload_kg`: a sub-problem
    starts counting load from zero."""
    if payload_kg == 0.0 or not isinstance(model, PhysicsModel):
        return model
    return PhysicsModel(params=dataclasses.replace(
        model.params, mass_curb_kg=model.params.mass_curb_kg + payload_kg))


class Planner:
    def __init__(
        self,
        fleet: FleetManager,
        instance: Instance,
        vehicle: Vehicle,
        energy_model: EnergyModel | None,
        config: GAConfig,
        dynamic: DynamicConfig,
    ):
        self.fleet = fleet
        self.instance = instance
        self.vehicle = vehicle
        self.energy_model = energy_model
        self.config = config
        self.dynamic = dynamic
        self.stations = {s.id: s for s in instance.stations}
        self.n_customers = len(instance.customers)
        self._starts: dict[int, PlanStart] = {}
        self._base = build_problem(
            instance, vehicle, energy_model, 0.0, config.objective)
        self._work = make_work(2 * self.n_customers)  # room for depot stops
        self._problems: dict[tuple[int, bool], Problem] = {}

    # ------------------------------------------------------------------ #
    # State
    # ------------------------------------------------------------------ #

    @property
    def active(self) -> list[int]:
        """Vehicles that can still be given work."""
        state = self.fleet.state
        return [
            vid for vid, vs in state.vehicles.items()
            if vs.status != VehicleStatus.BROKEN and vid not in state.stranded
        ]

    def start(self, vid: int) -> PlanStart:
        if vid not in self._starts:
            self._starts[vid] = plan_start(
                self.fleet.state.vehicles[vid], self.fleet.state, self.instance,
                self.energy_model, self.vehicle, self.stations)
        return self._starts[vid]

    def forget(self, vid: int | None = None) -> None:
        """Drop what was derived from state that has since changed."""
        if vid is None:
            self._starts.clear()
            self._problems.clear()
        else:
            self._starts.pop(vid, None)
            self._problems = {k: v for k, v in self._problems.items() if k[0] != vid}

    def install(self, vid: int, tail: list[int]) -> None:
        self.fleet.replace_vehicle_plan(vid, self.start(vid).keep + tail)
        self._starts[vid] = dataclasses.replace(self.start(vid), tail=list(tail))

    def customers(self, tail: Iterable[int]) -> list[int]:
        return [n for n in tail if 0 < n <= self.n_customers]

    def stops(self, vid: int, tail: Iterable[int]) -> list[int]:
        """The customers of `tail` in order, and 0 wherever the van has to
        unload at the depot in between. Depot stops it can do without go."""
        trips: list[list[int]] = [[]]
        for n in tail:
            if n == 0:
                trips.append([])
            elif n <= self.n_customers:
                trips[-1].append(n)
        out: list[int] = []
        aboard = self.start(vid).payload_kg
        for k, trip in enumerate(trips):
            load = sum(self.instance.customers_by_id(n).demand_kg for n in trip)
            if k and trip and aboard + load > self.vehicle.payload_max_kg + TOL:
                out.append(0)
                aboard = 0.0
            out += trip
            aboard += load
        return out

    # ------------------------------------------------------------------ #
    # Cost
    # ------------------------------------------------------------------ #

    def evaluate(self, vid: int, tail: list[int]) -> EvaluationResult:
        s = self.start(vid)
        return evaluate_route(
            [s.anchor, *tail], self.instance, self.energy_model, self.vehicle,
            self.stations, start_time_s=s.depart_s, start_soc_kwh=s.soc_kwh,
            start_payload_kg=s.payload_kg,
            conditions=self.fleet.state.conditions.for_vehicle(vid),
        )

    def cost(self, vid: int, tail: list[int]) -> float:
        """Cost of driving `tail`, lateness and shortfalls included, those of
        the frozen stretch before it too."""
        return self._price(vid, tail, self.evaluate(vid, tail))

    def _price(self, vid: int, tail: list[int], res: EvaluationResult) -> float:
        d, c, s = self.dynamic, res.cost, self.start(vid)
        total = (
            self.config.objective.apply(c)
            + d.lateness_weight * (c.penalty_tw + s.late_s)
            + d.shortfall_weight * (c.penalty_soc + s.short_kwh)
            + d.overload_weight * c.penalty_capacity
        )
        if self.unused(vid):
            # A van that never serves anyone costs nothing (kpi.executed_cost).
            return total + self.config.c_vehicle if self.customers(tail) else 0.0
        return total

    def unused(self, vid: int) -> bool:
        """Whether the van has served nobody and is not about to."""
        vs = self.fleet.state.vehicles[vid]
        return not self.customers(vs.executed + vs.committed)

    def cost_ahead(self, vid: int, tail: list[int]) -> float:
        """`cost` without what the frozen stretch has already lost."""
        d, s = self.dynamic, self.start(vid)
        return self.cost(vid, tail) - (
            d.lateness_weight * s.late_s + d.shortfall_weight * s.short_kwh)

    def sunk(self, vids: Iterable[int]) -> float:
        """Driver time up to the start of the vans' re-plannable parts: a cost
        is counted from the start of the day, whatever is decided now."""
        return self.config.objective.time * sum(self.start(v).depart_s for v in vids)

    def runs_dry(self, vid: int, tail: list[int]) -> bool:
        """Whether the charge falls below the floor on the way. Coming home on
        the end reserve is what the reserve is for: priced, but allowed."""
        return self._dry(tail, self.evaluate(vid, tail))

    def _dry(self, tail: list[int], res: EvaluationResult) -> bool:
        reserve = self.vehicle.home_reserve_kwh
        return any(
            short > TOL + (reserve if node == 0 else 0.0)
            for node, short in zip(tail, res.shortfall_kwh[1:], strict=True))

    def rank(self, vid: int, tail: list[int]) -> tuple[bool, float]:
        """What to choose between remaining routes by: one that can be driven
        comes before any that runs dry, the frozen stretch before it included,
        and only then the cost. As a price alone, a small enough shortage was
        worth a shorter route."""
        res = self.evaluate(vid, tail)
        dry = self.start(vid).short_kwh > TOL or self._dry(tail, res)
        return dry, self._price(vid, tail, res)

    def until_breakdown(
        self, vid: int, tail: list[int], until: float,
    ) -> tuple[list[int], bool, float]:
        """`tail` for a van that is known to break down for good at `until`:
        (what it drives, whether it cannot, cost). As in `stop_vehicle` and
        `kpi.recovery_cost`, a stop it has reached by then is finished, and the
        way home from its last stop is paid for if it is not back."""
        if not self.customers(tail):
            return tail, *self.rank(vid, tail)
        if self.evaluate(vid, tail).arrival_s[-1] <= until:
            return tail, *self.rank(vid, tail)
        last = max(k for k, n in enumerate(tail) if 0 < n <= self.n_customers)
        out = tail[: last + 1]
        dry, cost = self.rank(vid, out)
        w, inst = self.config.objective, self.instance
        cost += (w.distance * float(inst.distance_m[out[-1], 0])
                 + w.time * float(inst.duration_s[out[-1], 0]))
        return out, dry or self.evaluate(vid, out).arrival_s[-1] > until, cost

    # ------------------------------------------------------------------ #
    # Station placement for given customer sequences
    # ------------------------------------------------------------------ #

    def sub_problem(
        self, vid: int, ids: frozenset[int], deadlines: dict[int, float] | None = None,
    ) -> tuple[Instance, NodeIdMap, Vehicle, EnergyModel | None]:
        """One vehicle's remaining day as a static instance over `ids`.
        `deadlines` moves windows' ends later (0 is the depot), never earlier."""
        s = self.start(vid)
        cond = self.fleet.state.conditions.for_vehicle(vid)
        sub, nodes = build_sub_instance(
            self.instance, set(ids), depot_node_id=s.anchor,
            depot_tw_start_s=s.depart_s)
        # Node 0 is the anchor on the way out and the real depot on the way in.
        duration = sub.duration_s.copy()
        for new, old in nodes.new_to_old.items():
            if new or s.anchor:
                duration[0, new] = cond.travel_time(
                    s.anchor, old if new else 0, s.depart_s, float(duration[0, new]))
        late = deadlines or {}
        sub = dataclasses.replace(
            sub,
            duration_s=duration,
            depot=dataclasses.replace(
                sub.depot, tw_end_s=max(sub.depot.tw_end_s, late.get(0, 0.0))),
            customers=tuple(
                dataclasses.replace(c, tw_end=max(
                    c.tw_end, late.get(nodes.new_to_old[c.id], 0.0)))
                for c in sub.customers),
            stations=tuple(
                dataclasses.replace(st, tw_start_s=max(
                    st.tw_start_s,
                    cond.usable_from(nodes.new_to_old[st.id], s.depart_s)))
                for st in sub.stations),
        )
        vehicle = dataclasses.replace(
            self.vehicle, soc_init_frac=s.soc_kwh / self.vehicle.capacity_kwh,
            payload_max_kg=self.vehicle.payload_max_kg - s.payload_kg)
        return sub, nodes, vehicle, _loaded(self.energy_model, s.payload_kg)

    def tails(
        self, vid: int, seqs: list[list[int]], late_allowed: bool = False,
    ) -> list[list[int] | None]:
        """For each customer sequence: the remaining route with stations put
        in, or None if it cannot be driven."""
        if not any(seqs):
            return [None] * len(seqs)
        key = (vid, late_allowed)
        if key not in self._problems:
            self._problems[key] = self.anchored_problem(vid, late_allowed)
        routes = routes_for(self._problems[key], self._work, seqs)
        return [None if r is None else r[1:] for r in routes]

    def anchored_problem(
        self, vid: int, late_allowed: bool, durations: np.ndarray | None = None,
    ) -> Problem:
        """The compiled problem of one van's remaining day. `durations`:
        travel times to plan with instead of the usual ones."""
        s, base = self.start(vid), self._base
        if durations is not None:
            base = base._replace(dur=durations)
        cond = self.fleet.state.conditions.for_vehicle(vid)
        tw_start = base.tw_start.copy()
        for sid in cond.closures:
            tw_start[sid] = max(tw_start[sid], cond.usable_from(sid, s.depart_s))
        first_leg = self._base.dur[s.anchor]
        if cond.slowdowns:
            first_leg = np.array([
                cond.travel_time(s.anchor, n, s.depart_s, float(d))
                for n, d in enumerate(first_leg)])
        return anchored(
            base, list(self.stations), s.anchor, s.depart_s,
            s.soc_kwh - self.vehicle.soc_min_frac * self.vehicle.capacity_kwh,
            s.payload_kg, first_leg, tw_start,
            np.full_like(base.tw_end, FAR) if late_allowed else base.tw_end)

    def way_home(self, vid: int) -> list[int]:
        """Remaining route of a vehicle with no customers left."""
        if self.start(vid).anchor == 0:
            return [] if not self.start(vid).keep else [0]
        options = [[0], *([sid, 0] for sid in self.stations
                          if sid != self.start(vid).anchor)]
        return min(options, key=lambda tail: self.rank(vid, tail))

    def best_tail(self, vid: int, seq: list[int]) -> list[int]:
        """Cheapest known way to serve `seq` in order. It may be late, or not
        drivable at all when nothing is; `rank` tells."""
        seq = self.stops(vid, seq)
        if not seq:
            return self.way_home(vid)
        options = [self.tails(vid, [seq], late)[0] for late in (False, True)]
        options = [t for t in options if t] + [[*seq, 0]]
        return min(options, key=lambda tail: self.rank(vid, tail))

    # ------------------------------------------------------------------ #
    # Insertion
    # ------------------------------------------------------------------ #

    def insertion(
        self, vid: int, cid: int, tail: list[int], must: bool,
    ) -> tuple[float, list[int]] | None:
        """Cheapest place for `cid` in one vehicle's remaining route: (extra
        cost, new tail). Nobody may be served later than their window because
        of it, unless `must`: a promise already made is kept late rather than
        dropped. If the load is too much, the van may unload at the depot right
        before or after `cid`. None if it does not fit."""
        seq = self.stops(vid, tail)
        before = self.evaluate(vid, tail)
        base = self._price(vid, tail, before)
        cuts = [(seq[:k], seq[k:]) for k in range(len(seq) + 1)]
        plain = [[*a, cid, *b] for a, b in cuts]
        unloading = [
            s for a, b in cuts for s in ([*a, 0, cid, *b], [*a, cid, 0, *b])
            if s == self.stops(vid, s)]  # only where the load asks for it
        best = None
        for late_allowed, seqs in itertools.product((False, True), (plain, unloading)):
            if best or late_allowed and not (must or before.cost.penalty_tw > 0.0):
                break
            for new in self.tails(vid, seqs, late_allowed):
                if new is None:
                    continue
                res = self.evaluate(vid, new)
                if (
                    res.cost.penalty_soc > before.cost.penalty_soc + TOL
                    or res.cost.penalty_capacity > TOL
                    or (not must and res.cost.penalty_tw > before.cost.penalty_tw + TOL)
                ):
                    continue
                delta = self._price(vid, new, res) - base
                if best is None or delta < best[0]:
                    best = delta, new
        return best

    def place(self, cid: int, must: bool, exclude: Iterable[int] = ()) -> int | None:
        """Give `cid` to the vehicle that can take it at the least extra cost.
        Returns the vehicle, or None if no vehicle can."""
        best = None
        for vid in self.active:
            if vid in exclude:
                continue
            found = self.insertion(vid, cid, self.start(vid).tail, must)
            if found and (best is None or found[0] < best[0]):
                best = (*found, vid)
        if best is None:
            return None
        self.install(best[2], best[1])
        return best[2]
