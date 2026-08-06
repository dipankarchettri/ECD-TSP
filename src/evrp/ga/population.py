"""GA population — container with insertion, tournament selection, best tracking.

M6 will add biased fitness (broken-pairs distance). This version uses cost-
weighted fitness per the configurable coefficients. The field exists already
so M6 just swaps the calculation.
"""

from __future__ import annotations

import numpy as np

from evrp.config import GAConfig
from evrp.ga.chromosome import Chromosome
from evrp.optimise.evaluator import EvaluationResult


class Individual:
    """One evaluated chromosome with its evaluation result."""

    def __init__(
        self,
        chromosome: Chromosome,
        evaluation: EvaluationResult | tuple[EvaluationResult, int],
        n_vehicles: int = 0,
        config: GAConfig | None = None,
    ) -> None:
        # Engine code passes (eval_result, n_vehicles) tuple; tests pass
        # bare EvaluationResult.  Normalise both forms.
        if isinstance(evaluation, tuple):
            self.evaluation, tuple_n_vehicles = evaluation
            if n_vehicles == 0:
                n_vehicles = tuple_n_vehicles
        else:
            self.evaluation = evaluation
        self.chromosome = chromosome
        self.n_vehicles = n_vehicles
        self.config = config
        self.fitness = self._compute_fitness()

    def _compute_fitness(self) -> float:
        c = self.config
        if c is not None:
            cb = self.evaluation.cost
            return (
                c.c_vehicle * self.n_vehicles
                + cb.distance
                + cb.energy
                + cb.time
                + cb.penalty
            )
        return self.evaluation.cost.distance + self.evaluation.cost.penalty

    def __lt__(self, other: Individual) -> bool:
        return self.fitness < other.fitness

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Individual):
            return NotImplemented
        return self.chromosome == other.chromosome

    def __repr__(self) -> str:
        return (
            f"Individual(fitness={self.fitness:.2f}, "
            f"vehicles={self.n_vehicles}, "
            f"feasible={self.evaluation.feasible})"
        )


class Population:
    """Fixed-capacity container with tournament selection, best tracking,
    and duplicate rejection.
    """

    def __init__(self, max_size: int):
        self.max_size = max_size
        self.individuals: list[Individual] = []
        self._seen: set[tuple[int, ...]] = set()

    def insert(self, ind: Individual) -> bool:
        """Insert if not a duplicate. Returns True if inserted."""
        genes = tuple(ind.chromosome.genes)
        if genes in self._seen:
            return False
        self._seen.add(genes)
        self.individuals.append(ind)
        self.individuals.sort(key=lambda i: i.fitness)
        if len(self.individuals) > self.max_size:
            removed = self.individuals.pop()
            self._seen.discard(tuple(removed.chromosome.genes))
        return True

    def purge_and_refill(self, new_individuals: list[Individual]) -> None:
        """Replace population entirely (used by restart logic)."""
        self.individuals = []
        self._seen.clear()
        for ind in new_individuals:
            genes = tuple(ind.chromosome.genes)
            if genes not in self._seen:
                self._seen.add(genes)
                self.individuals.append(ind)
        self.individuals.sort(key=lambda i: i.fitness)

    def tournament_select(
        self, k: int, rng: np.random.Generator
    ) -> Individual:
        """Tournament selection: draw k random, return the best.

        Duplicates are fine — a strong individual can appear in many
        tournaments, which is the point.
        """
        if not self.individuals:
            raise ValueError("Cannot select from empty population")
        actual_k = min(k, len(self.individuals))
        idx = rng.integers(0, len(self.individuals), size=actual_k)
        return min(self.individuals[i] for i in idx)

    @property
    def best(self) -> Individual | None:
        if not self.individuals:
            return None
        return self.individuals[0]

    @property
    def worst(self) -> Individual | None:
        if not self.individuals:
            return None
        return self.individuals[-1]

    def __len__(self) -> int:
        return len(self.individuals)

    def __iter__(self):
        return iter(self.individuals)


__all__ = ["Population", "Individual"]
