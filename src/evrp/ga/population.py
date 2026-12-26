"""GA population — two sub-populations (feasible/infeasible) with biased
fitness via broken-pairs distance.

Biased fitness per docs/04 sec 4.3:
    BF(i) = rank_cost(i) + (1 - n_elite/mu) * rank_diversity(i)

rank_diversity uses broken-pairs distance:
    d_BP(A, B) = |adj(A) XOR adj(B)| / n
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from evrp.config import GAConfig, ObjectiveWeights
from evrp.ga.chromosome import Chromosome
from evrp.optimise.evaluator import EvaluationResult


@dataclass
class Individual:
    """Evaluated chromosome with its decoded routes."""
    chromosome: Chromosome
    evaluation: EvaluationResult | tuple[EvaluationResult, int]
    n_vehicles: int = 0
    config: GAConfig | None = None
    routes: list[list[int]] | None = None
    # Biased-fitness terms, recomputed once per generation
    rank_cost: int | None = None
    rank_diversity: int | None = None
    biased_fitness: float | None = None

    def __post_init__(self) -> None:
        if isinstance(self.evaluation, tuple):
            self.evaluation, tuple_n = self.evaluation
            if self.n_vehicles == 0:
                self.n_vehicles = tuple_n

    @property
    def feasible(self) -> bool:
        return self.evaluation.feasible

    @property
    def cost(self) -> float:
        """Same formula as compute_routes_cost, from the stored evaluation."""
        cb = self.evaluation.cost
        c = self.config
        if c is None:
            return ObjectiveWeights().apply(cb) + cb.penalty
        return c.c_vehicle * self.n_vehicles + c.objective.apply(cb) + cb.penalty

    def __lt__(self, other: Individual) -> bool:
        return self.cost < other.cost

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Individual):
            return NotImplemented
        return self.chromosome == other.chromosome

    def __repr__(self) -> str:
        return (
            f"Individual(fitness={self.cost:.2f}, "
            f"vehicles={self.n_vehicles}, "
            f"feasible={self.evaluation.feasible})"
        )


def _broken_pairs_distance(genes_a: list[int], genes_b: list[int]) -> float:
    """Broken-pairs distance between two giant tours."""
    n = len(genes_a)
    if n == 0:
        return 0.0
    adj_a: set[tuple[int, int]] = set()
    adj_b: set[tuple[int, int]] = set()
    for i in range(n):
        adj_a.add((genes_a[i], genes_a[(i + 1) % n]))
        adj_b.add((genes_b[i], genes_b[(i + 1) % n]))
    sym_diff = adj_a.symmetric_difference(adj_b)
    return len(sym_diff) / n


def mean_pairwise_bpd(population: list[Individual]) -> float:
    """Mean broken-pairs distance across all pairs in population."""
    n = len(population)
    if n < 2:
        return 0.0
    total = 0.0
    pairs = 0
    for i in range(n):
        for j in range(i + 1, n):
            total += _broken_pairs_distance(
                population[i].chromosome.genes,
                population[j].chromosome.genes,
            )
            pairs += 1
    return total / pairs if pairs else 0.0


def decoded_solution_hash(individual: Individual) -> frozenset[tuple[int, ...]]:
    """Hash of decoded routes (order-independent)."""
    return frozenset(tuple(r) for r in individual.routes or [] if len(r) > 2)


def distinct_decoded_solutions(population: list[Individual]) -> int:
    """Count of distinct decoded solutions (by route sets)."""
    hashes = set()
    for ind in population:
        h = decoded_solution_hash(ind)
        if h:
            hashes.add(h)
    return len(hashes)


def _distance_matrix(pool: list[Individual]) -> np.ndarray:
    """Broken-pairs distance between all tours: the share of customers whose
    successor differs. Infinite on the diagonal."""
    n = len(pool)
    if n == 0:
        return np.zeros((0, 0))
    genes = np.array([i.chromosome.genes for i in pool])
    succ = np.empty_like(genes)
    np.put_along_axis(succ, genes - 1, np.roll(genes, -1, axis=1), axis=1)
    d = (succ[:, None, :] != succ[None, :, :]).mean(axis=2)
    np.fill_diagonal(d, np.inf)
    return d


def _set_biased_fitness(
    pool: list[Individual], d: np.ndarray, n_elite: int, n_close: int,
) -> None:
    """BF = rank_cost + (1 - n_elite/mu) * rank_diversity. `pool` is kept
    sorted by cost, so rank_cost is the position."""
    mu = len(pool)
    if mu == 0:
        return
    if mu == 1:
        closeness = np.zeros(1)
    else:
        k = min(n_close, mu - 1)
        closeness = np.sort(d, axis=1)[:, :k].mean(axis=1)
    rank_div = np.empty(mu, int)
    rank_div[np.argsort(-closeness, kind="stable")] = np.arange(1, mu + 1)
    weight = max(0.0, 1.0 - n_elite / mu)
    for i, ind in enumerate(pool):
        ind.rank_cost, ind.rank_diversity = i + 1, int(rank_div[i])
        ind.biased_fitness = ind.rank_cost + weight * ind.rank_diversity


class BiasedFitnessPopulation:
    """Two sorted sub-populations (feasible / infeasible) with BPD biased fitness."""

    def __init__(self, max_size: int) -> None:
        self.max_size = max_size
        self.feasible: list[Individual] = []
        self.infeasible: list[Individual] = []
        self._seen: set[tuple[int, ...]] = set()

    def insert(self, ind: Individual, evict: bool = True) -> bool:
        """Add unless its giant tour is already present. With `evict`, the
        costliest individual leaves when the population is over max_size;
        biased-fitness runs pass False and call `select_survivors` instead."""
        genes = tuple(ind.chromosome.genes)
        if genes in self._seen:
            return False
        self._seen.add(genes)
        pool = self.feasible if ind.feasible else self.infeasible
        pool.append(ind)
        pool.sort(key=lambda i: i.cost)
        while evict and len(self) > self.max_size:
            pools = [p for p in (self.feasible, self.infeasible) if p]
            self._remove(max(pools, key=lambda p: p[-1].cost), -1)
        return True

    def _remove(self, pool: list[Individual], index: int) -> None:
        gone = pool.pop(index)
        self._seen.discard(tuple(gone.chromosome.genes))

    def tournament_select_mixed(self, k: int, rng: np.random.Generator) -> Individual:
        """Tournament over both pools, by biased fitness where it is known
        (docs/04 sec 4.8), by cost otherwise."""
        combined = self.feasible + self.infeasible
        if not combined:
            raise ValueError("Cannot select from empty population")
        idx = rng.integers(0, len(combined), size=min(k, len(combined)))
        picks = [combined[i] for i in idx]
        if all(i.biased_fitness is not None for i in picks):
            return min(picks, key=lambda i: (i.biased_fitness, i.cost))
        return min(picks)

    def recompute_biased_fitness(self, n_elite: int, n_close: int) -> None:
        for pool in (self.feasible, self.infeasible):
            _set_biased_fitness(pool, _distance_matrix(pool), n_elite, n_close)

    def select_survivors(self, mu: int, n_elite: int, n_close: int) -> None:
        """Trim each pool to mu: clones first, then worst biased fitness,
        re-ranking after every removal (docs/04 sec 4.3)."""
        for pool in (self.feasible, self.infeasible):
            d = _distance_matrix(pool)
            while len(pool) > mu:
                _set_biased_fitness(pool, d, n_elite, n_close)
                clone = d.min(axis=1) == 0.0
                worst = max(
                    range(1, len(pool)),  # never the pool's best
                    key=lambda i: (clone[i], pool[i].biased_fitness),
                )
                self._remove(pool, worst)
                d = np.delete(np.delete(d, worst, 0), worst, 1)
            _set_biased_fitness(pool, d, n_elite, n_close)

    @property
    def best(self) -> Individual | None:
        if self.feasible:
            return self.feasible[0]
        if self.infeasible:
            return self.infeasible[0]
        return None

    @property
    def feasible_fraction(self) -> float:
        total = len(self.feasible) + len(self.infeasible)
        if total == 0:
            return 0.0
        return len(self.feasible) / total

    def __len__(self) -> int:
        return len(self.feasible) + len(self.infeasible)

    def __iter__(self):
        yield from self.feasible
        yield from self.infeasible


Population = BiasedFitnessPopulation  # backward-compat alias


__all__ = ["BiasedFitnessPopulation", "Individual", "Population"]
