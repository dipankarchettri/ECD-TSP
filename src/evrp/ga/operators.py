"""GA operators — OX crossover and three mutation operators.

Per docs/04 §4.4:
- Default crossover: OX (order crossover)
- PMX explicitly excluded (preserves positions, not edges)
- Mutations: swap, Or-opt shift (segment 1-3), inversion

Mutations resample if they produce an identical tour (e.g. inversion of a
2-element segment, or swap picking the same index twice). Returns the
original unchanged if retry cap is hit.
"""

from __future__ import annotations

import numpy as np

from evrp.ga.chromosome import Chromosome

# ------------------------------------------------------------------ #
# Crossover
# ------------------------------------------------------------------ #


def order_crossover(
    parent_a: Chromosome,
    parent_b: Chromosome,
    rng: np.random.Generator,
) -> Chromosome:
    """Order crossover (OX).

    Pick a < b (inclusive). Child[a..b] inherits from parent_a. Remaining
    positions filled from parent_b in parent_b's order, skipping any gene
    already placed by the crossover segment.

    Always returns a valid permutation — no repair needed.
    """
    n = len(parent_a)
    assert n == len(parent_b), "OX requires equal-length parents"
    assert n >= 2, "Cannot crossover a chromosome with fewer than 2 genes"

    a, b = sorted(rng.integers(0, n, size=2))

    # Build child: place parent_a's segment first, mark occupied
    child_genes: list[int | None] = [None] * n
    child_genes[a : b + 1] = list(parent_a.genes[a : b + 1])
    occupied = set(parent_a.genes[a : b + 1])

    # Fill empty slots from parent_b in order
    write_pos = 0
    for gene in parent_b.genes:
        if gene in occupied:
            continue
        while child_genes[write_pos] is not None:
            write_pos += 1
        child_genes[write_pos] = gene
        write_pos += 1

    assert None not in child_genes, "OX produced incomplete chromosome"
    assert sorted(child_genes) == list(range(1, n + 1)), (
        "OX produced invalid permutation"
    )
    assert len(set(child_genes)) == n, "OX produced duplicate genes"

    return Chromosome(genes=child_genes)


# ------------------------------------------------------------------ #
# Mutations — each returns a changed copy. Caller checks if changed.
# ------------------------------------------------------------------ #


def _swap(chrom: Chromosome, rng: np.random.Generator) -> Chromosome:
    """Swap two random genes."""
    n = len(chrom)
    genes = list(chrom.genes)
    i, j = sorted(rng.integers(0, n, size=2))
    genes[i], genes[j] = genes[j], genes[i]
    return Chromosome(genes=genes)


def _or_opt_shift(
    chrom: Chromosome, rng: np.random.Generator
) -> Chromosome:
    """Or-opt: move a segment of 1–3 consecutive genes to a new position."""
    n = len(chrom)
    genes = list(chrom.genes)
    seg_len = int(rng.integers(1, 4))  # 1, 2, or 3
    if seg_len > n:
        seg_len = n
    start = int(rng.integers(0, n - seg_len + 1))
    segment = genes[start : start + seg_len]
    remaining = genes[:start] + genes[start + seg_len :]
    pos = int(rng.integers(0, len(remaining) + 1))
    new_genes = remaining[:pos] + segment + remaining[pos:]
    return Chromosome(genes=new_genes)


def _inversion(chrom: Chromosome, rng: np.random.Generator) -> Chromosome:
    """Inversion: reverse a random sub-sequence of length >= 2."""
    n = len(chrom)
    genes = list(chrom.genes)
    i, j = sorted(rng.integers(0, n, size=2))
    if i == j:
        j = min(i + 1, n - 1)
    genes[i : j + 1] = reversed(genes[i : j + 1])
    return Chromosome(genes=genes)


_MUTATORS = [_swap, _or_opt_shift, _inversion]


def mutate(
    chrom: Chromosome,
    rate: float,
    rng: np.random.Generator,
) -> Chromosome:
    """Apply a single mutation with probability `rate`.

    Chooses uniformly from swap, Or-opt shift, inversion.
    Resamples if mutation produces an identical tour. Returns the original
    unchanged if the retry cap is hit.
    """
    if rng.random() > rate:
        return chrom.copy()

    for _ in range(20):
        mutator = rng.choice(_MUTATORS)
        child = mutator(chrom, rng)
        if child.genes != chrom.genes:
            return child

    return chrom.copy()


__all__ = ["order_crossover", "mutate"]
