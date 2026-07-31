"""Re-optimisation scope policies. Stub."""

from __future__ import annotations

from evrp.domain.interfaces import FleetState, ReoptimisationPolicy


class PolicyP0(ReoptimisationPolicy):
    def scope(self, event, state: FleetState) -> set[int]:
        raise NotImplementedError

    def freeze_horizon(self, state: FleetState) -> float:
        raise NotImplementedError

    def budget_seconds(self, event) -> float:
        raise NotImplementedError


# P1..P4 follow the same pattern


POLICIES = {
    "P0": PolicyP0(),
}
