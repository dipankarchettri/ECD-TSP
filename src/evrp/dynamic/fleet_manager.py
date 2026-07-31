"""Fleet state manager. Stub — the invariants from docs/02 §2.6 go here."""

from __future__ import annotations

from evrp.domain.state import FleetState


class FleetManager:
    def __init__(self):
        self.state = FleetState(clock=0.0)

    def snapshot(self) -> FleetState:
        return self.state

    def commit(self, new_state: FleetState):
        raise NotImplementedError("Fleet manager not yet implemented")

    def assert_invariants(self):
        """Assert the four invariants from docs/02 §2.6."""
        raise NotImplementedError("Invariant checks not yet implemented")
