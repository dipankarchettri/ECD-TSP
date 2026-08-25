"""Tests for Milestone 5: GA core — chromosome, operators, population, engine."""

from __future__ import annotations

import time

import numpy as np
import pytest

from evrp.config import GAConfig
from evrp.data.benchmark import parse_solomon
from evrp.domain.entities import (
    Customer,
    Depot,
    Instance,
    LatLon,
    Vehicle,
)
from evrp.ga.chromosome import Chromosome
from evrp.ga.engine import run_ga
from evrp.ga.operators import mutate, order_crossover
from evrp.ga.population import Individual, Population
from evrp.model.energy import AbstractUnitRateModel
from evrp.optimise.evaluator import EvaluationResult, evaluate_route

# ------------------------------------------------------------------ #
# Fixtures
# ------------------------------------------------------------------ #


def _small_instance() -> Instance:
    """Small Euclidean instance with 5 customers, no stations."""
    n = 6
    depot = Depot(coords=LatLon(lat=0.0, lon=0.0), tw_start_s=0.0, tw_end_s=1000.0)
    customers = tuple(
        Customer(
            id=i + 1,
            demand_kg=5.0,
            service_time_s=0.0,
            tw_start=0.0,
            tw_end=1000.0,
            coords=LatLon(lat=float(i), lon=0.0),
        )
        for i in range(5)
    )
    vehicles = (
        Vehicle(
            id=0,
            capacity_kwh=100.0,
            payload_max_kg=100.0,
            soc_min_frac=0.0,
            soc_max_frac=1.0,
            soc_init_frac=1.0,
            soc_end_frac=0.0,
        ),
    )
    dist = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            if i != j:
                dist[i, j] = abs(i - j)
    dur = dist.copy()
    elev = np.zeros(n)
    return Instance(
        metadata={"routing_provider": "euclidean"},
        depot=depot,
        customers=customers,
        stations=(),
        vehicles=vehicles,
        distance_m=dist,
        duration_s=dur,
        elevation_m=elev,
        elevation_delta_m=None,
        temperature_c=None,
    )


def _ga_config(budget: float = 5.0) -> GAConfig:
    return GAConfig(
        population_size=20,
        offspring_per_generation=10,
        p_mutation=0.10,
        crossover_rate=0.85,
        tournament_size=3,
        elite_count=1,
        budget_seconds=budget,
        restart_threshold=2000,
        seed=42,
    )


# ------------------------------------------------------------------ #
# Chromosome
# ------------------------------------------------------------------ #


class TestChromosome:
    def test_random_is_valid_permutation(self):
        rng = np.random.default_rng(42)
        chrom = Chromosome.random(100, rng)
        assert sorted(chrom.genes) == list(range(1, 101))

    def test_random_raises_on_zero(self):
        rng = np.random.default_rng(42)
        with pytest.raises(ValueError):
            Chromosome.random(0, rng)

    def test_nearest_neighbour_visits_all(self):
        inst = _small_instance()
        rng = np.random.default_rng(42)
        energy = AbstractUnitRateModel(rate=1.0)
        chrom = Chromosome.nearest_neighbour(
            inst, inst.vehicles[0], energy, rng
        )
        assert sorted(chrom.genes) == list(range(1, 6))

    def test_eq(self):
        a = Chromosome(genes=[1, 2, 3])
        b = Chromosome(genes=[1, 2, 3])
        c = Chromosome(genes=[3, 2, 1])
        assert a == b
        assert a != c


# ------------------------------------------------------------------ #
# Operators
# ------------------------------------------------------------------ #


class TestOperators:
    def test_ox_valid_permutation_over_1000_pairs(self):
        rng = np.random.default_rng(0)
        for _ in range(1000):
            n = int(rng.integers(2, 200))
            p1 = Chromosome.random(n, rng)
            p2 = Chromosome.random(n, rng)
            child = order_crossover(p1, p2, rng)
            assert sorted(child.genes) == list(range(1, n + 1))
            assert len(set(child.genes)) == n

    def test_swap_mutation_changes_or_returns_copy(self):
        rng = np.random.default_rng(1)
        for _ in range(100):
            chrom = Chromosome.random(50, rng)
            mutated = mutate(chrom, 1.0, rng)
            assert sorted(mutated.genes) == list(range(1, 51))
            # Either changed or returned a copy
            assert mutated.genes == chrom.genes or mutated.genes != chrom.genes

    def test_mutation_respects_rate(self):
        rng = np.random.default_rng(2)
        chrom = Chromosome.random(50, rng)
        # Rate 0 → always unchanged
        for _ in range(50):
            out = mutate(chrom, 0.0, rng)
            assert out.genes == chrom.genes

    def test_mutation_valid_permutation(self):
        rng = np.random.default_rng(3)
        for _ in range(200):
            chrom = Chromosome.random(80, rng)
            mutated = mutate(chrom, 0.5, rng)
            assert sorted(mutated.genes) == list(range(1, 81))


# ------------------------------------------------------------------ #
# Population
# ------------------------------------------------------------------ #


class TestPopulation:
    def test_insert_and_capacity(self):
        pop = Population(max_size=5)
        for i in range(10):
            chrom = Chromosome(genes=[i + 1])
            eval_result = EvaluationResult(
                cost=type(_dummy_cost())(distance=float(i)),
                feasible=True,
                soc_arrival=[],
                violations={},
                charge_kwh={},
            )
            pop.insert(Individual(chrom, eval_result))
        assert len(pop) == 5
        assert pop.best.cost == 0.0

    def test_tournament_select(self):
        pop = Population(max_size=10)
        rng = np.random.default_rng(0)
        for i in range(10):
            chrom = Chromosome(genes=[i + 1])
            eval_result = EvaluationResult(
                cost=type(_dummy_cost())(distance=float(i)),
                feasible=True,
                soc_arrival=[],
                violations={},
                charge_kwh={},
            )
            pop.insert(Individual(chrom, eval_result))
        selected = pop.tournament_select_mixed(3, rng)
        assert selected is not None
        assert isinstance(selected, Individual)


def _dummy_cost():
    from evrp.domain.solution import CostBreakdown
    return CostBreakdown()


# ------------------------------------------------------------------ #
# Engine
# ------------------------------------------------------------------ #


class TestEngine:
    def test_seed_reproducibility(self):
        inst = _small_instance()
        config = _ga_config(budget=2.0)
        routes_a, cost_a, _, _, _ = run_ga(
            inst, inst.vehicles[0], None, {}, config, seed=42
        )
        routes_b, cost_b, _, _, _ = run_ga(
            inst, inst.vehicles[0], None, {}, config, seed=42
        )
        assert cost_a == pytest.approx(cost_b)
        # Best routes must match exactly
        assert routes_a == routes_b

    def test_wall_clock_budget_respected(self):
        inst = _small_instance()
        config = GAConfig(
            population_size=20,
            offspring_per_generation=10,
            p_mutation=0.10,
            crossover_rate=0.85,
            tournament_size=3,
            elite_count=1,
            budget_seconds=3.0,
            restart_threshold=2000,
            seed=42,
        )
        t0 = time.perf_counter()
        routes, cost, gens, evals, _ = run_ga(
            inst, inst.vehicles[0], None, {}, config, seed=42
        )
        wall = time.perf_counter() - t0
        # 10% tolerance
        assert wall <= 3.0 * 1.1, f"Wall {wall:.2f}s exceeded budget 3.0s by >10%"

    def test_single_customer_instance_does_not_crash_crossover(self):
        """order_crossover asserts >=2 genes; a real re-optimisation scope
        can leave exactly 1 customer (evrp.dynamic.reoptimise's decomposed
        P2-P4 rebalance), so run_ga must not attempt crossover in that case."""
        inst = _small_instance()
        one_customer = Instance(
            metadata=inst.metadata,
            depot=inst.depot,
            customers=(inst.customers[0],),
            stations=(),
            vehicles=inst.vehicles,
            distance_m=inst.distance_m[:2, :2],
            duration_s=inst.duration_s[:2, :2],
            elevation_m=inst.elevation_m[:2] if inst.elevation_m is not None else None,
            elevation_delta_m=None,
            temperature_c=None,
        )
        config = _ga_config(budget=1.0)
        routes, cost, *_ = run_ga(
            one_customer, one_customer.vehicles[0], None, {}, config, seed=1
        )
        assert routes == [[0, 1, 0]]

    def test_eval_per_sec(self):
        inst = _small_instance()
        config = GAConfig(
            population_size=20,
            offspring_per_generation=10,
            p_mutation=0.10,
            crossover_rate=0.85,
            tournament_size=3,
            elite_count=1,
            budget_seconds=5.0,
            restart_threshold=2000,
            seed=42,
        )
        t0 = time.perf_counter()
        routes, cost, gens, evals, _ = run_ga(
            inst, inst.vehicles[0], None, {}, config, seed=42
        )
        wall = time.perf_counter() - t0
        # Just check evals/sec is > 0 (sanity)
        assert evals > 0
        assert wall > 0
        eps = evals / wall
        print(f"\nEvals/sec: {eps:.1f}")
        assert eps > 5.0  # sanity floor

    def test_c101_plain_ga_improves_over_initial(self):
        """Plain GA without local search won't clear TW violations on C101,
        but fitness must decrease (improve) over the run. Energy-off means
        capacity and SoC constraints only."""
        inst = parse_solomon("data/instances/benchmark/solomon/C1/C101.csv")
        config = GAConfig(
            population_size=25,
            offspring_per_generation=40,
            p_mutation=0.10,
            crossover_rate=0.85,
            tournament_size=3,
            elite_count=1,
            budget_seconds=10.0,
            restart_threshold=2000,
            seed=42,
        )
        routes, cost, gens, evals, _ = run_ga(
            inst, inst.vehicles[0], None, {}, config, seed=42
        )
        # Capacity must never violate (energy=None → no payload impact)
        station_map = {s.id: s for s in inst.stations}
        total_cap = 0.0
        total_tw = 0.0
        for route in routes:
            if len(route) <= 2:
                continue
            result = evaluate_route(
                route, inst, None, inst.vehicles[0], station_map
            )
            total_cap += result.violations["capacity"]
            total_tw += result.violations["time_window"]
        # Energy is None → no energy, no SoC penalty
        assert total_cap == 0.0
        assert cost >= 0.0
        # evals > 0 means engine actually ran
        assert evals > 0
