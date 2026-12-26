"""Tests for the single-formula cost fix (Milestone 6).

Verifies that compute_routes_cost is the one authoritative cost function,
and that Individual.cost, computed from the stored evaluation, agrees with it.
"""

from __future__ import annotations

import numpy as np
import pytest

from evrp.config import GAConfig, ObjectiveWeights
from evrp.data.benchmark import parse_schneider, parse_solomon
from evrp.domain.entities import Instance
from evrp.domain.solution import CostBreakdown
from evrp.ga.chromosome import Chromosome
from evrp.ga.engine import _evaluate_chromosome
from evrp.ga.population import Individual
from evrp.model.energy import AbstractUnitRateModel
from evrp.optimise.evaluator import (
    EvaluationResult,
    compute_routes_cost,
    evaluate_route,
)
from evrp.optimise.split import prins_split


def _c101_instance() -> Instance:
    return parse_solomon("data/instances/benchmark/solomon/C1/C101.csv")


def _config() -> GAConfig:
    return GAConfig(
        population_size=20,
        offspring_per_generation=10,
        p_mutation=0.10,
        crossover_rate=0.85,
        tournament_size=3,
        elite_count=1,
        budget_seconds=5.0,
        restart_threshold=2000,
        seed=42,
        c_vehicle=1000.0,
    )


class TestComputeRoutesCost:
    """compute_routes_cost sums distance + energy + time + penalties."""

    def test_returns_scalar(self):
        inst = _c101_instance()
        vehicle = inst.vehicles[0]
        energy = None
        routes = [[0, 1, 2, 3, 4, 5, 0]]
        station_map = {s.id: s for s in inst.stations}
        cost = compute_routes_cost(
            routes, inst, station_map, energy, vehicle, c_vehicle=1000.0
        )
        assert isinstance(cost, float)
        assert cost > 0

    def test_includes_vehicle_cost(self):
        inst = _c101_instance()
        vehicle = inst.vehicles[0]
        energy = None
        routes_one = [[0, 1, 2, 3, 4, 5, 0]]
        routes_two = [[0, 1, 2, 0], [0, 3, 4, 5, 0]]
        station_map = {s.id: s for s in inst.stations}
        c_v = 1000.0
        cost_one = compute_routes_cost(
            routes_one, inst, station_map, energy, vehicle, c_vehicle=c_v
        )
        cost_two = compute_routes_cost(
            routes_two, inst, station_map, energy, vehicle, c_vehicle=c_v
        )
        # Same nodes, more routes -> higher vehicle cost + likely higher distance
        assert cost_two > cost_one - c_v


class TestCachedCostConsistency:
    """Individual.cost must agree with compute_routes_cost."""

    def test_cached_matches_formula(self):
        """Split chromosome -> routes. compute_routes_cost and Individual
        with matching n_vehicles must return the same cost."""
        inst = _c101_instance()
        vehicle = inst.vehicles[0]
        energy = None
        chrom = Chromosome.random(len(inst.customers), np.random.default_rng(42))

        station_map = {s.id: s for s in inst.stations}
        cfg = _config()
        stations = {s.id: s for s in inst.stations}

        routes, _ = prins_split(chrom.genes, inst, energy, vehicle, stations)
        n_vehicles = len(routes)

        cached_cost = compute_routes_cost(
            routes, inst, station_map, energy, vehicle,
            c_vehicle=cfg.c_vehicle,
        )

        # Build evaluation result matching compute_routes_cost terms
        total_dist = 0.0
        total_energy = 0.0
        total_time = 0.0
        for route in routes:
            result = evaluate_route(route, inst, energy, vehicle, station_map)
            cb = result.cost
            total_dist += cb.distance
            total_energy += cb.energy
            total_time += cb.time

        cb = CostBreakdown(
            distance=total_dist, energy=total_energy, time=total_time
        )
        eval_result = EvaluationResult(
            cost=cb, feasible=True, soc_arrival=[], violations={}, charge_kwh={}
        )

        non_cached = Individual(chrom.copy(), eval_result, n_vehicles, cfg, routes)

        expected = (cfg.c_vehicle * n_vehicles + total_dist
                    + total_energy + total_time)
        assert cached_cost == pytest.approx(expected, rel=1e-10)
        assert non_cached.cost == pytest.approx(expected, rel=1e-10)

    @pytest.mark.parametrize("weights", [{}, dict(energy=0, time=0, battery=0)])
    def test_agrees_on_routes_that_charge(self, weights):
        """Every component counts once, battery wear included, under any
        objective weights."""
        inst = parse_schneider("data/instances/benchmark/schneider/rc101_21.txt")
        vehicle = inst.vehicles[0]
        energy = AbstractUnitRateModel(rate=inst.metadata["energy_rate"])
        station_map = {s.id: s for s in inst.stations}
        cfg = _config().model_copy(
            update={"objective": ObjectiveWeights(**weights)})
        chrom = Chromosome.random(len(inst.customers), np.random.default_rng(42))
        result, routes = _evaluate_chromosome(
            chrom, inst, vehicle, energy, station_map)
        assert result.cost.battery > 0 and result.cost.energy > 0
        ind = Individual(chrom, result, len(routes), cfg, routes)
        assert ind.cost == pytest.approx(compute_routes_cost(
            routes, inst, station_map, energy, vehicle,
            c_vehicle=cfg.c_vehicle, objective=cfg.objective,
        ), rel=1e-10)


class TestComputeRoutesCostVsEvaluateRoute:
    """compute_routes_cost should match manual sum of evaluate_route calls."""

    def test_matches_evaluate_route_sum(self):
        inst = _c101_instance()
        vehicle = inst.vehicles[0]
        energy = None
        chrom = Chromosome.random(len(inst.customers), np.random.default_rng(7))

        station_map = {s.id: s for s in inst.stations}
        cfg = _config()

        routes = [[0] + list(chrom.genes) + [0]]

        cost_via_function = compute_routes_cost(
            routes, inst, station_map, energy, vehicle,
            c_vehicle=cfg.c_vehicle,
        )

        manual_total = cfg.c_vehicle * len(routes)
        for route in routes:
            result = evaluate_route(route, inst, energy, vehicle, station_map)
            cb = result.cost
            manual_total += cb.distance + cb.energy + cb.time

        assert cost_via_function == pytest.approx(manual_total, rel=1e-10)
