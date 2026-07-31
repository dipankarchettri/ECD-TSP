"""GA population management — biased fitness, diversity. Stub."""

from __future__ import annotations


class Population:
    def __init__(self, size: int):
        self.size = size
        self.individuals: list = []

    def evolve(self):
        raise NotImplementedError("Population not yet implemented")
