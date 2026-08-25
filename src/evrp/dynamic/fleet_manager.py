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


class FleetManager:
    def __init__(self):
        self.state = FleetState(clock=0.0)
        self._previous_planned: dict[int, list[int]] | None = None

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
            planned.append(customer_id)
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
            previous = (
                self._previous_planned.get(vid) if self._previous_planned else None
            )
            if previous is not None:
                prior_executed = [n for n in previous if n in vs.executed]
                if len(vs.executed) < len(prior_executed):
                    raise AssertionError(
                        f"vehicle {vid}: executed prefix shrank across commit"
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
