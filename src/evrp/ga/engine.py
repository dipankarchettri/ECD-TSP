"""GA main loop. Stub."""

from __future__ import annotations

from evrp.optimise.evaluator import EvaluationCascade


class GAEngine:
    def __init__(self, pop_size: int, generations: int, evaluator: EvaluationCascade):
        self.pop_size = pop_size
        self.generations = generations
        self.evaluator = evaluator

    def run(self) -> None:
        raise NotImplementedError("GA engine not yet implemented")
