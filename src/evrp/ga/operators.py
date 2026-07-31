"""GA operators — OX, mutations. Stub."""

from __future__ import annotations


def order_crossover(parent_a: list[int], parent_b: list[int], rng) -> list[int]:
    raise NotImplementedError("OX not yet implemented")


def swap_mutation(chromosome: list[int], rate: float, rng) -> list[int]:
    raise NotImplementedError("Mutation not yet implemented")
