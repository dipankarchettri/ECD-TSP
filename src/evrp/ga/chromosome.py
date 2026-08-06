"""Chromosome — permutation of customer IDs, no depot, no stations.

A chromosome is a giant-tour encoding from docs/04 §4.2: a permutation of
customers 1..N_c. Split finds the optimal vehicle partition. Stations are
never genes; they enter via the repair operator in `evaluate_route`.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from evrp.domain.entities import Instance, Vehicle
from evrp.model.energy import EnergyModel


@dataclass
class Chromosome:
    """Permutation of customer node IDs (1..N_c)."""

    genes: list[int]

    def __post_init__(self) -> None:
        if any(g <= 0 for g in self.genes):
            raise ValueError(
                f"Chromosome gene ids must be >= 1 (got {self.genes!r})"
            )

    def __len__(self) -> int:
        return len(self.genes)

    def __iter__(self):
        return iter(self.genes)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Chromosome):
            return NotImplemented
        return self.genes == other.genes

    def __hash__(self) -> int:
        return hash(tuple(self.genes))

    # ------------------------------------------------------------------ #
    # Constructors
    # ------------------------------------------------------------------ #

    @classmethod
    def random(
        cls, n_customers: int, rng: np.random.Generator
    ) -> Chromosome:
        """Uniformly random permutation of customers 1..N_c."""
        if n_customers <= 0:
            raise ValueError(f"n_customers must be > 0, got {n_customers}")
        genes = list(range(1, n_customers + 1))
        rng.shuffle(genes)
        return cls(genes=list(genes))

    @classmethod
    def nearest_neighbour(
        cls,
        instance: Instance,
        vehicle: Vehicle,
        energy_model: EnergyModel | None,
        rng: np.random.Generator,
        start_customer: int | None = None,
    ) -> Chromosome:
        """Greedy nearest-neighbour giant tour, time-window aware.

        At each step, prefer the nearest customer that is still reachable
        before its time-window closes (arrival + service <= tw_end). Fall
        back to pure Euclidean distance only if no customer is reachable.
        Gives a reasonable seed for the population without burning the
        wall-clock budget.
        """
        n_customers = len(instance.customers)
        if n_customers == 0:
            return cls(genes=[])
        ids = list(range(1, n_customers + 1))
        if start_customer is not None:
            current = start_customer
            ids.remove(current)
        else:
            current = int(rng.choice(ids))
            ids.remove(current)
        order = [current]
        dist = instance.distance_m
        dur = instance.duration_s
        cust_by_id = instance.customers_by_id
        current_arrival = 0.0  # starts at depot, arrives at first customer at time=0
        while ids:
            # Partition unvisited into reachable (TW-closed) and unreachable
            reachable = []
            unreachable = []
            for j in ids:
                c = cust_by_id(j)
                arrival = current_arrival + dur[current, j]
                if arrival + c.service_time_s <= c.tw_end:
                    reachable.append(j)
                else:
                    unreachable.append(j)
            pool = reachable if reachable else unreachable
            nxt = min(pool, key=lambda j: dist[current, j])
            ids.remove(nxt)
            order.append(nxt)
            current_arrival = current_arrival + dur[current, nxt]
            c_next = cust_by_id(nxt)
            service_start = max(current_arrival, c_next.tw_start)
            current_arrival = service_start + c_next.service_time_s
            current = nxt
        return cls(genes=order)

    def copy(self) -> Chromosome:
        return Chromosome(genes=list(self.genes))


__all__ = ["Chromosome"]
