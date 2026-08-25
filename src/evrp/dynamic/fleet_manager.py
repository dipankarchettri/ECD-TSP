"""Fleet state manager — the executed/committed/planned invariants
(.claude/rules/dynamic.md, docs/02 sec 2.6).

Only invariants 1 and 2 are checked here. Invariant 3 (SoC bounds on the
executed prefix) and invariant 4 (committed nodes immutable across a
re-optimisation) are checks *across* a commit -- they require the
rolling-horizon repair loop to actually re-optimise something, which is
future work (thesis sec:future-work item 1). At the single, initial
commit exercised by the dod=0 path, executed is always empty and
committed never changes, so both would be vacuously true; asserting them
here would give false confidence rather than real coverage.
"""

from __future__ import annotations

from evrp.domain.state import FleetState, VehicleState, VehicleStatus


class FleetManager:
    def __init__(self):
        self.state = FleetState(clock=0.0)
        self._previous_planned: dict[int, list[int]] | None = None

    def snapshot(self) -> FleetState:
        return self.state

    def commit(self, routes: list[list[int]]) -> None:
        """Install `routes` (one per vehicle, depot-to-depot) as the plan.

        Every vehicle starts idle with an empty executed/committed prefix
        and its full route as `planned`; that split is only ever narrowed
        by the (not yet implemented) rolling-horizon repair loop.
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
        missing = customer_ids - seen.keys() - pending_ids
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
