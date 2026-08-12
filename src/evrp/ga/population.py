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

from evrp.config import GAConfig
from evrp.domain.entities import Instance, Station, Vehicle
from evrp.ga.chromosome import Chromosome
from evrp.model.energy import EnergyModel
from evrp.optimise.evaluator import EvaluationResult


@dataclass
class Individual:
    """Evaluated chromosome with cached routes and cost."""
    chromosome: Chromosome
    evaluation: EvaluationResult | tuple[EvaluationResult, int]
    n_vehicles: int = 0
    config: GAConfig | None = None
    # Context needed for the shared cost function (set when routes are cached)
    instance: Instance | None = None
    vehicle: Vehicle | None = None
    energy_model: EnergyModel | None = None
    station_map: dict[int, Station] | None = None
    cached_routes: list[list[int]] | None = None
    cached_routes_cost: float | None = None
    # Broken-pairs distance metrics (computed per-generation, stored here)
    bpd_avg: float | None = None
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
        if self.cached_routes is not None and self.cached_routes_cost is not None:
            return self.cached_routes_cost
        # Shared formula — same as compute_routes_cost but uses cached
        # evaluation result.  Identical terms, identical ranking.
        cb = self.evaluation.cost
        c = self.config
        if c is not None:
            return (
                c.c_vehicle * self.n_vehicles
                + cb.distance + cb.energy + cb.time + cb.penalty
            )
        return cb.distance + cb.energy + cb.time + cb.penalty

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
    if individual.cached_routes is not None:
        routes = individual.cached_routes
    else:
        # We don't have instance/vehicle here, so only use cached routes
        return frozenset()
    return frozenset(tuple(r) for r in routes if len(r) > 2)


def distinct_decoded_solutions(population: list[Individual]) -> int:
    """Count of distinct decoded solutions (by route sets)."""
    hashes = set()
    for ind in population:
        h = decoded_solution_hash(ind)
        if h:
            hashes.add(h)
    return len(hashes)


class BiasedFitnessPopulation:
    """Two sorted sub-populations (feasible / infeasible) with BPD biased fitness."""

    def __init__(self, max_size: int) -> None:
        self.max_size = max_size
        self.feasible: list[Individual] = []
        self.infeasible: list[Individual] = []
        self._seen: set[tuple[int, ...]] = set()

    def insert(self, ind: Individual) -> bool:
        genes = tuple(ind.chromosome.genes)
        if genes in self._seen:
            return False
        self._seen.add(genes)
        pool = self.feasible if ind.feasible else self.infeasible
        pool.append(ind)
        pool.sort(key=lambda i: i.cost)
        total = len(self.feasible) + len(self.infeasible)
        while total > self.max_size:
            # Find individual with worst BF across both pools
            worst_ind = None
            worst_bf = -1.0
            worst_pool = None
            for p, name in (
                (self.feasible, "feasible"),
                (self.infeasible, "infeasible"),
            ):
                if p:
                    candidate = p[-1]
                    bf = (candidate.biased_fitness
                          if candidate.biased_fitness is not None
                          else candidate.cost)
                    if bf > worst_bf:
                        worst_bf = bf
                        worst_ind = candidate
                        worst_pool = p
            if worst_ind is not None:
                worst_pool.remove(worst_ind)
                self._seen.discard(tuple(worst_ind.chromosome.genes))
            total -= 1
        return True

    def tournament_select(
        self, pool_name: str, k: int, rng: np.random.Generator,
    ) -> Individual:
        """Select from named pool: 'feasible', 'infeasible', or 'merged'."""
        if pool_name == "merged":
            combined = self.feasible + self.infeasible
            if not combined:
                raise ValueError("Cannot select from empty population")
            actual_k = min(k, len(combined))
            idx = rng.integers(0, len(combined), size=actual_k)
            return min(combined[i] for i in idx)
        pool = self.feasible if pool_name == "feasible" else self.infeasible
        if not pool:
            # Fallback: draw from the other pool so reproduction never stalls
            other = self.infeasible if pool_name == "feasible" else self.feasible
            if not other:
                raise ValueError("Both sub-populations empty")
            actual_k = min(k, len(other))
            idx = rng.integers(0, len(other), size=actual_k)
            return min(other[i] for i in idx)
        actual_k = min(k, len(pool))
        idx = rng.integers(0, len(pool), size=actual_k)
        return min(pool[i] for i in idx)

    def tournament_select_mixed(self, k: int, rng: np.random.Generator) -> Individual:
        """Draw from both pools in proportion to their size."""
        combined = self.feasible + self.infeasible
        if not combined:
            raise ValueError("Cannot select from empty population")
        actual_k = min(k, len(combined))
        idx = rng.integers(0, len(combined), size=actual_k)
        return min(combined[i] for i in idx)

    def recompute_biased_fitness(
        self, n_elite: int, n_close: int,
    ) -> None:
        """Recompute biased fitness from current ranks."""
        for pool in (self.feasible, self.infeasible):
            if not pool:
                continue
            mu = len(pool)
            # Sort by cost for rank_cost
            by_cost = sorted(pool, key=lambda i: i.cost)
            for rank, ind in enumerate(by_cost, 1):
                ind.rank_cost = rank
            # Precompute BPD matrix
            genes_list = [ind.chromosome.genes for ind in pool]
            bpd_matrix = np.zeros((mu, mu))
            for a in range(mu):
                for b in range(a + 1, mu):
                    d = _broken_pairs_distance(genes_list[a], genes_list[b])
                    bpd_matrix[a, b] = d
                    bpd_matrix[b, a] = d
            # Compute avg BPD to n_close nearest neighbours
            for i, ind in enumerate(pool):
                row = bpd_matrix[i]
                # Exclude self (distance 0)
                sorted_idx = np.argsort(row)
                nbr_idx = [j for j in sorted_idx if j != i][:n_close]
                if nbr_idx:
                    ind.bpd_avg = float(np.mean([row[j] for j in nbr_idx]))
                else:
                    ind.bpd_avg = 0.0
            # Rank by diversity (1 = most diverse, i.e., highest avg BPD)
            by_div = sorted(pool, key=lambda i: i.bpd_avg, reverse=True)
            for rank, ind in enumerate(by_div, 1):
                ind.rank_diversity = rank
            # BF = rank_cost + (1 - n_elite/mu) * rank_diversity
            for ind in pool:
                weight = 1.0 - n_elite / mu
                ind.biased_fitness = ind.rank_cost + weight * ind.rank_diversity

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
