"""T0/T1/T2 evaluator cascade — central abstraction of the optimisation layer.

Stub for Milestone 1.  Full implementation in later milestones.
"""

from __future__ import annotations

from enum import IntEnum
from typing import Protocol

from evrp.domain.interfaces import Context, Evaluation


class Tier(IntEnum):
    T0_GREEDY = 0
    T1_LINEAR_LP = 1
    T2_SOS2_MILP = 2


class Evaluator(Protocol):
    def evaluate(self, routes: list[list[int]], ctx: Context) -> list[Evaluation]:
        """Run station insertion + LP.  Returns cost, feasibility, duals."""


class EvaluationCascade:
    """Placeholder — raises until the GA layer is built."""

    def evaluate(self, routes: list[list[int]], ctx: Context) -> list[Evaluation]:
        raise NotImplementedError("Evaluator cascade not yet implemented")
