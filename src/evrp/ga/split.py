"""Split: optimal partition of a giant tour into routes. Stub."""

from __future__ import annotations

from evrp.domain.interfaces import Context
from evrp.optimise.types import CostWeights


def split(giant_tour: list[int], ctx: Context, weights: CostWeights) -> list[list[int]]:
    raise NotImplementedError("Split not yet implemented")
