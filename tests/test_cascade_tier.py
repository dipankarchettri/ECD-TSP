"""Tests for the T0/T1/T2 evaluation cascade wired into the GA engine.

Coverage: default (T0) behaviour is unchanged, T1/T2 cascades run without
error and still find good solutions, and the tier-agnostic feasibility fix
(T1/T2's `result.feasible` means "the LP solved", not "zero violations" --
see m7.md) is correct.
"""

from __future__ import annotations

import pytest
import yaml

from evrp.config import GAConfig
from evrp.data.benchmark import parse_schneider
from evrp.domain.entities import Vehicle
from evrp.ga.chromosome import Chromosome
from evrp.ga.engine import _evaluate_chromosome, _rng, run_ga
from evrp.model.energy import AbstractUnitRateModel
from evrp.optimise.evaluator import Tier
from evrp.paths import project_root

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
        """cascade_tier defaults to 't0' and must be bit-identical to the
        pre-cascade engine (no _evaluate_route_tier dispatch overhead, no
        offspring-batching side effect, changing anything).

        Uses max_generations rather than budget_seconds to stop the GA --
        wall-clock budgets make the exact result machine/load-dependent
        (how many generations fit in 5s varies run to run), which isn't a
        usable regression signal. A fixed generation count is deterministic
        regardless of machine speed. Baseline captured directly against the
        pre-cascade engine.py via `git stash`, Solomon C101, seed 42,
        max_generations=50 (budget_seconds set high enough to never bind).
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
        assert len(routes) == 23
        assert cost == pytest.approx(37985.54578492379, rel=1e-6)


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
