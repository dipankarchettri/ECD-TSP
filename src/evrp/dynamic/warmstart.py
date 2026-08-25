"""Warm-start seed population for rolling-horizon repair (docs/04 sec 4.9).

seed_population = [
    incumbent_plan_restricted_to_scope,             # x1  -- the current plan
    *[perturb(incumbent, strength=k/mu) for k ...], # xmu/2 -- ruin-and-recreate
    *[greedy_insertion_random_order() for ...],     # xmu/2 -- fresh diversity
]

"Incumbent" here is the previous plan's customer order patched with any
customer ids missing from it (e.g. a NEW_REQUEST just inserted into scope)
via cheapest insertion -- the raw incumbent is not, in general, a full
permutation of the sub-instance's customers, and a `Chromosome` must be one.
Perturbation follows docs/04 sec 4.9 exactly: remove ceil(0.15*n) random
customers and reinsert greedily (cheapest position by distance). Fresh
diversity reuses `Chromosome.nearest_neighbour`, the same time-window-aware
greedy construction already used to seed the static GA's initial population,
rather than a second bespoke greedy-insertion implementation.
"""

from __future__ import annotations

import math

import numpy as np

from evrp.domain.entities import Instance, Vehicle
from evrp.ga.chromosome import Chromosome
from evrp.model.energy import EnergyModel


def _cheapest_insertion_position(
    order: list[int], new_id: int, instance: Instance
) -> int:
    """Position (0..len(order)) to insert `new_id` into `order` that adds
    the least distance, walking depot -> order[0] -> ... -> order[-1] -> depot.

    Distance-only (T0-level) heuristic -- this only builds a GA seed, not a
    final answer, so it deliberately does not run the full energy/TW-aware
    evaluator per candidate position (that would cost O(n) evaluations per
    insertion, defeating the purpose of a cheap warm-start).
    """
    dist = instance.distance_m
    nodes = [0, *order, 0]
    best_pos, best_delta = 0, math.inf
    for i in range(len(nodes) - 1):
        a, b = nodes[i], nodes[i + 1]
        delta = (
            float(dist[a, new_id]) + float(dist[new_id, b]) - float(dist[a, b])
        )
        if delta < best_delta:
            best_pos, best_delta = i, delta
    return best_pos


def _patch_with_missing(
    order: list[int], all_customer_ids: list[int], instance: Instance
) -> list[int]:
    """Insert any customer id present in `all_customer_ids` but absent from
    `order` (e.g. a just-added NEW_REQUEST) at its cheapest position."""
    missing = [c for c in all_customer_ids if c not in order]
    patched = [c for c in order if c in all_customer_ids]
    for new_id in missing:
        pos = _cheapest_insertion_position(patched, new_id, instance)
        patched.insert(pos, new_id)
    return patched


def ruin_and_recreate(
    genes: list[int],
    instance: Instance,
    rng: np.random.Generator,
    ruin_frac: float = 0.15,
) -> list[int]:
    """Remove ceil(ruin_frac * n) random customers, reinsert greedily."""
    n = len(genes)
    if n == 0:
        return []
    k = max(1, math.ceil(ruin_frac * n))
    k = min(k, n)
    removed_idx = set(rng.choice(n, size=k, replace=False).tolist())
    kept = [g for i, g in enumerate(genes) if i not in removed_idx]
    removed = [g for i, g in enumerate(genes) if i in removed_idx]
    rng.shuffle(removed)
    for new_id in removed:
        pos = _cheapest_insertion_position(kept, new_id, instance)
        kept.insert(pos, new_id)
    return kept


def build_seed_population(
    incumbent_order: list[int],
    all_customer_ids: list[int],
    instance: Instance,
    vehicle: Vehicle,
    energy_model: EnergyModel | None,
    rng: np.random.Generator,
    mu: int,
) -> list[Chromosome]:
    """Build the mu-individual seed population of docs/04 sec 4.9.

    incumbent_order: the previous plan's customer sequence restricted to
        this scope (sub-instance ids), possibly missing a just-added
        customer -- patched here, not by the caller.
    all_customer_ids: every customer id the sub-instance must cover
        (`Chromosome`'s permutation invariant).
    """
    if mu <= 0 or not all_customer_ids:
        return []

    patched_incumbent = _patch_with_missing(
        incumbent_order, all_customer_ids, instance
    )
    seeds = [Chromosome(genes=patched_incumbent)]

    n_perturb = (mu - 1) // 2
    n_fresh = mu - 1 - n_perturb

    for i in range(n_perturb):
        variant = ruin_and_recreate(
            patched_incumbent, instance, rng, ruin_frac=0.15
        )
        seeds.append(Chromosome(genes=variant))

    n_customers = len(all_customer_ids)
    for i in range(n_fresh):
        start = all_customer_ids[i % n_customers]
        chrom = Chromosome.nearest_neighbour(
            instance, vehicle, energy_model, rng, start_customer=start
        )
        seeds.append(chrom)

    return seeds[:mu]
