"""Fleet state manager — the executed/committed/planned invariants
(.claude/rules/dynamic.md, docs/02 sec 2.6).

Invariants 1 and 2 are checked on every commit. Invariant 3 (SoC bounds on
the executed prefix) still requires the simulator to actually execute
arcs (position/SoC interpolation, docs/05 sec 5.3), which remains future
work. Invariant 4 (committed nodes immutable across a re-optimisation) is
enforced structurally now: `replace_vehicle_plan` only ever overwrites
one vehicle's `planned` list, never its `executed`/`committed` prefix or
any other vehicle's state -- see docs/05 sec 5.5's single-vehicle P1
re-optimisation loop in `evrp.dynamic.reoptimise`.
"""

from __future__ import annotations

from evrp.domain.state import FleetState, StationStatus, VehicleState, VehicleStatus

# Regression guard for the customer-concentration pathology found running
# the live dashboard: a bug in `_rebalance_pool`'s cheapest-insertion
# rebalance (evrp.dynamic.reoptimise) snowballed nearly all of a fleet's
# customers onto 1-2 vehicles over repeated re-optimisations, while the
# rest were emptied to bare depot round trips. Every existing invariant
# still held throughout (conservation, no duplicates) because the bug was
# a quality pathology, not a correctness violation -- it went unnoticed by
# automated checks and was only caught by a human looking at a live map.
# `MAX_VEHICLE_LOAD_RATIO` is deliberately generous (a real depot can
# legitimately cluster many nearby customers onto one vehicle) -- it is
# meant to catch near-total concentration, not ordinary load imbalance.
MAX_VEHICLE_LOAD_RATIO = 4.0
MIN_CUSTOMERS_FOR_CONCENTRATION_CHECK = 6


class FleetManager:
    def __init__(self):
        self.state = FleetState(clock=0.0)
        self._previous_planned: dict[int, list[int]] | None = None
        self._previous_executed: dict[int, list[int]] = {}

    def snapshot(self) -> FleetState:
        return self.state

    def commit(self, routes: list[list[int]]) -> None:
        """Install `routes` (one per vehicle, depot-to-depot) as the plan.

        Every vehicle starts idle with an empty executed/committed prefix
        and its full route as `planned`. Only used for the *initial*
        static plan -- a mid-horizon re-optimisation must use
        `replace_vehicle_plan` instead, or it would wipe every other
        vehicle's executed/committed prefix (invariant 4 violation).
        """
        vehicles: dict[int, VehicleState] = {}
        for vid, route in enumerate(routes):
            vehicles[vid] = VehicleState(
                vehicle_id=vid,
                status=VehicleStatus.IDLE,
                executed=[],
                committed=[],
                planned=list(route),
            )
        self.state = FleetState(clock=self.state.clock, vehicles=vehicles)

    def replace_vehicle_plan(self, vehicle_id: int, new_planned: list[int]) -> None:
        """Overwrite one vehicle's `planned` list in place.

        Leaves every other vehicle, and this vehicle's own executed/committed
        prefix, untouched -- the mechanism that makes invariant 4 hold by
        construction rather than by convention.
        """
        self.state.vehicles[vehicle_id].planned = list(new_planned)

    def add_pending_request(self, customer_id: int) -> None:
        self.state.pending_requests.append(customer_id)

    def assign_pending_request(self, vehicle_id: int, customer_id: int) -> None:
        """Move a pending customer into a vehicle's plan, just before its
        final return to the depot (node id 0)."""
        vs = self.state.vehicles[vehicle_id]
        planned = list(vs.planned)
        if planned and planned[-1] == 0:
            planned.insert(-1, customer_id)
        else:
            # Nothing left to re-plan (the return to the depot is already
            # executed or committed): a fresh trip out and back.
            planned.extend([customer_id, 0])
        vs.planned = planned
        if customer_id in self.state.pending_requests:
            self.state.pending_requests.remove(customer_id)

    def find_vehicle_with_customer(self, customer_id: int) -> int | None:
        """Peek (no mutation): which vehicle currently has `customer_id`
        planned, or None. Used to resolve a CUSTOMER_CANCEL event's scope
        *before* the customer is actually removed -- removing it first
        would make every scope policy's `affected_vehicles` check see no
        one holding that customer, collapsing every policy to P0 for this
        event type (a real bug this method fixes)."""
        for vid, vs in self.state.vehicles.items():
            if customer_id in vs.planned:
                return vid
        return None

    def cancel_customer(self, customer_id: int) -> int | None:
        """Remove `customer_id` from whichever vehicle currently has it
        planned. Returns that vehicle's id, or None if it was not found in
        any planned list (already executed/committed -- too late to cancel,
        left in place rather than silently dropped from history)."""
        for vid, vs in self.state.vehicles.items():
            if customer_id in vs.planned:
                vs.planned = [n for n in vs.planned if n != customer_id]
                self.state.cancelled.append(customer_id)
                return vid
        return None

    def apply_station_outage(self, station_id: int) -> set[int]:
        """Mark a station OUT_OF_SERVICE; return vehicles with a planned
        stop there."""
        self.state.station_status[station_id] = StationStatus.OUT_OF_SERVICE
        return {
            vid
            for vid, vs in self.state.vehicles.items()
            if station_id in vs.planned
        }

    def assert_invariants(self, customer_ids: set[int]) -> None:
        """Invariants 1-2 of docs/02 sec 2.6, given the customer id set.

        1. executed is a prefix of the previous plan and never shrinks.
        2. Every customer is in exactly one of: some vehicle's
           executed/committed/planned, pending_requests, or unserved.
        """
        for vid, vs in self.state.vehicles.items():
            # Compare against the executed list itself, not a membership
            # count over the previous full route: the depot appears there
            # twice (start and end), which made that count trip as soon as
            # anything was actually executed -- latent until the rolling
            # horizon (evrp.dynamic.rolling) started advancing `executed`.
            prior = self._previous_executed.get(vid, [])
            if vs.executed[: len(prior)] != prior:
                raise AssertionError(
                    f"vehicle {vid}: executed prefix shrank or changed across "
                    f"commit ({prior} -> {vs.executed})"
                )

        seen: dict[int, int] = {}
        for vs in self.state.vehicles.values():
            for node in vs.executed + vs.committed + vs.planned:
                if node in customer_ids:
                    seen[node] = seen.get(node, 0) + 1
        pending_ids = {
            r["id"] if isinstance(r, dict) else r
            for r in self.state.pending_requests
        }
        accounted_for = pending_ids | set(self.state.cancelled)
        missing = customer_ids - seen.keys() - accounted_for
        duplicated = {node for node, count in seen.items() if count > 1}
        if missing:
            raise AssertionError(f"customers missing from every vehicle: {missing}")
        if duplicated:
            raise AssertionError(
                f"customers assigned to more than one vehicle: {duplicated}"
            )

        self._previous_planned = {
            vid: list(vs.executed + vs.committed + vs.planned)
            for vid, vs in self.state.vehicles.items()
        }
        self._previous_executed = {
            vid: list(vs.executed) for vid, vs in self.state.vehicles.items()
        }

    def assert_no_customer_concentration(self, customer_ids: set[int]) -> None:
        """Regression guard: no single vehicle should hold a wildly
        disproportionate share of the fleet's customers (see module-level
        comment on `MAX_VEHICLE_LOAD_RATIO` for why this exists).

        Not one of docs/02 sec 2.6's numbered invariants -- those are
        about correctness (every customer served exactly once), and the
        bug this guards against didn't violate any of them. This is a
        quality/plausibility check: call it after any re-optimisation
        that can move customers between vehicles (the P2-P4 decomposed
        rebalance), not after every single-vehicle P1 event.
        """
        counts = {
            vid: sum(
                1 for n in vs.executed + vs.committed + vs.planned
                if n in customer_ids
            )
            for vid, vs in self.state.vehicles.items()
        }
        total = sum(counts.values())
        if total < MIN_CUSTOMERS_FOR_CONCENTRATION_CHECK or not counts:
            return

        fair_share = total / len(counts)
        limit = fair_share * MAX_VEHICLE_LOAD_RATIO
        offenders = {vid: n for vid, n in counts.items() if n > limit}
        if offenders:
            raise AssertionError(
                f"customer concentration: {offenders} vehicle(s) hold far "
                f"more than a fair share ({fair_share:.1f} customers/vehicle "
                f"x {MAX_VEHICLE_LOAD_RATIO:g} = {limit:.1f} limit) of "
                f"{total} total customers across {len(counts)} vehicles -- "
                "likely the rebalance-pool snowball pathology, not a "
                "legitimate routing decision"
            )
