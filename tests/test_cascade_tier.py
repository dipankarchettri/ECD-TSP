"""Tests for the T0/T1/T2 evaluation cascade wired into the GA engine.

Coverage: default (T0) behaviour is unchanged, T1/T2 cascades run without
error and still find good solutions, and the tier-agnostic feasibility fix
(T1/T2's `result.feasible` means "the LP solved", not "zero violations" --
see m7.md) is correct.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest
import yaml

from evrp.config import GAConfig
from evrp.data.benchmark import parse_schneider
from evrp.domain.entities import Vehicle
from evrp.ga.chromosome import Chromosome
from evrp.ga.engine import _evaluate_chromosome, _rng, run_ga
from evrp.model.energy import AbstractUnitRateModel, PhysicsModel
from evrp.optimise.evaluator import (
    EvaluationCache,
    Tier,
    _build_arc_arrays,
    _evaluate_route_tier,
    evaluate_route,
    planning_temperature_c,
)
from evrp.optimise.split import prins_split
from evrp.paths import project_root
from tests.test_kernel import _hilly_city

C5_PATH = project_root() / "data/instances/benchmark/schneider/c101C5.txt"
GA_CONFIG_PATH = project_root() / "configs/ga.yaml"


def _c5_instance():
    inst = parse_schneider(C5_PATH)
    rate = inst.metadata["consumption_rate"]
    velocity = inst.metadata["velocity"]
    energy_model = AbstractUnitRateModel(rate=rate / (velocity * 3600.0))
    raw_vehicle = inst.vehicles[0]
    vehicle = Vehicle(
        id=raw_vehicle.id,
        capacity_kwh=raw_vehicle.capacity_kwh,
        payload_max_kg=raw_vehicle.payload_max_kg,
        soc_min_frac=0.15,
        soc_max_frac=1.0,
        soc_init_frac=1.0,
        soc_end_frac=0.0,
    )
    stations = {s.id: s for s in inst.stations}
    return inst, energy_model, vehicle, stations


def _ga_config(**overrides):
    cfg_dict = yaml.safe_load(GA_CONFIG_PATH.read_text())
    cfg_dict.update(overrides)
    return GAConfig(**cfg_dict)


class TestCascadeDefaultUnchanged:
    def test_t0_default_matches_pre_cascade_baseline(self):
        """cascade_tier defaults to 't0', whose result is pinned so that work
        on the other tiers cannot change it unnoticed.

        Uses max_generations rather than budget_seconds to stop the GA --
        wall-clock budgets make the exact result machine/load-dependent
        (how many generations fit in 5s varies run to run), which isn't a
        usable regression signal. A fixed generation count is deterministic
        regardless of machine speed. Solomon C101, seed 42, no local search.
        Re-pinned 2026-12-26 for the exact Split and the overlapping
        generations; the engine before that gave 23 vehicles, 37985.55.
        """
        from evrp.data.benchmark import parse_solomon

        inst = parse_solomon(
            project_root() / "data/instances/benchmark/solomon/C1/C101.csv"
        )
        cfg = _ga_config(budget_seconds=3600.0, max_generations=50)
        assert cfg.cascade_tier == "t0"

        routes, cost, gens, evals, diag = run_ga(
            inst, inst.vehicles[0], None, {}, cfg, seed=42
        )
        assert gens == 50
        assert len(routes) == 19
        assert cost == pytest.approx(35598.71117866112, rel=1e-6)


class TestCascadeTiersRun:
    def test_t1_runs_and_matches_proven_optimum(self):
        inst, energy_model, vehicle, stations = _c5_instance()
        cfg = _ga_config(budget_seconds=8.0, use_local_search=True, cascade_tier="t1")

        routes, cost, gens, evals, diag = run_ga(
            inst, vehicle, energy_model, stations, cfg, seed=42
        )
        assert cost == pytest.approx(3968.8752444915535, rel=1e-3)

    def test_t2_runs_without_error(self):
        inst, energy_model, vehicle, stations = _c5_instance()
        cfg = _ga_config(
            budget_seconds=8.0, use_local_search=True,
            cascade_tier="t2", t2_interval=20,
        )

        routes, cost, gens, evals, diag = run_ga(
            inst, vehicle, energy_model, stations, cfg, seed=42
        )
        assert routes
        assert cost < 1e8  # sane, not the "no routes" 1e9 sentinel

    def test_unknown_cascade_tier_raises(self):
        inst, energy_model, vehicle, stations = _c5_instance()
        cfg = _ga_config(budget_seconds=1.0, cascade_tier="t3")
        with pytest.raises(ValueError, match="cascade_tier"):
            run_ga(inst, vehicle, energy_model, stations, cfg, seed=42)


class TestTierAgnosticFeasibility:
    def test_t0_and_t1_agree_on_feasibility_for_a_feasible_route(self):
        """Regression: T1's EvaluationResult.feasible means "the elastic LP
        solved" (always true), not "zero violations" -- unlike T0's. Judging
        feasibility from the tier's own `.feasible` flag would make T1 call
        every route feasible regardless of real lateness/SoC shortfall.
        `_evaluate_chromosome` must derive feasibility from the raw
        violations instead, uniformly across tiers.
        """
        inst, energy_model, vehicle, stations = _c5_instance()
        chrom = Chromosome.nearest_neighbour(
            inst, vehicle, energy_model, _rng(42, "x"), start_customer=1
        )

        t0_result, _ = _evaluate_chromosome(
            chrom, inst, vehicle, energy_model, stations,
            omega_cap=500.0, omega_tw=1.0, omega_soc=500.0,
            tier=Tier.T0_GREEDY,
        )
        t1_result, _ = _evaluate_chromosome(
            chrom, inst, vehicle, energy_model, stations,
            omega_cap=500.0, omega_tw=1.0, omega_soc=500.0,
            tier=Tier.T1_LINEAR_LP,
        )
        assert t0_result.feasible == t1_result.feasible


def test_t2_is_not_answered_from_t1s_cache():
    """Regression: the cache was keyed by route alone, so the nonlinear
    charging model never ran on a route T1 had already solved."""
    inst, _, vehicle, stations = _c5_instance()
    energy_model = AbstractUnitRateModel(rate=inst.metadata["energy_rate"])
    routes, _ = prins_split([1, 2, 3, 4, 5], inst, energy_model, vehicle, stations)
    route = next(r for r in routes if any(n in stations for n in r))
    cache = EvaluationCache()
    args = (route, inst, vehicle, energy_model, stations)
    _evaluate_route_tier(*args, Tier.T1_LINEAR_LP, cache)
    _evaluate_route_tier(*args, Tier.T2_SOS2_MILP, cache)
    assert cache.hits == 0
    _evaluate_route_tier(*args, Tier.T2_SOS2_MILP, cache)
    assert cache.hits == 1


def test_lp_tiers_see_the_load_and_the_climb():
    """Regression: the LP used to assume an empty van on flat ground."""
    inst, _ = _hilly_city()
    model = PhysicsModel()
    route = [0, 1, 2, 3, 0]
    arc_energy, _ = _build_arc_arrays(route, inst, model)
    hottest = planning_temperature_c(inst, model)
    all_day = dataclasses.replace(inst, temperature_c=np.full(9, hottest))
    same = evaluate_route(route, all_day, model, inst.vehicles[0], {})
    assert arc_energy.sum() == pytest.approx(same.cost.energy)
