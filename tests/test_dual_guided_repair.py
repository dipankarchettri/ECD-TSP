"""Tests for dual-guided station insertion, wired into prins_split and the
GA engine as an opt-in refinement of min-detour station choice (docs/04
sec 4.7). `insert_stations_dual_guided` (station_insertion.py) existed but
was unreachable from anywhere except tests/scripts before this was wired in.
"""

from __future__ import annotations

import pytest
import yaml

from evrp.config import GAConfig
from evrp.data.benchmark import parse_schneider
from evrp.domain.entities import Vehicle
from evrp.ga.chromosome import Chromosome
from evrp.ga.engine import _rng, run_ga
from evrp.model.energy import AbstractUnitRateModel
from evrp.optimise.evaluator import evaluate_route
from evrp.optimise.split import prins_split
from evrp.paths import project_root

C10_PATH = project_root() / "data/instances/benchmark/schneider/c101C10.txt"
GA_CONFIG_PATH = project_root() / "configs/ga.yaml"


def _c10_instance():
    inst = parse_schneider(C10_PATH)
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


class TestPrinsSplitDualGuidedRepair:
    def test_default_off_is_unchanged(self):
        """use_dual_guided_repair defaults to False -- must not alter
        routes at all relative to a call that omits the parameter.
        """
        inst, energy_model, vehicle, stations = _c10_instance()
        chrom = Chromosome.nearest_neighbour(
            inst, vehicle, energy_model, _rng(1, "x"), start_customer=1
        )

        routes_default, cost_default = prins_split(
            chrom.genes, inst, energy_model, vehicle, stations,
        )
        routes_explicit_off, cost_explicit_off = prins_split(
            chrom.genes, inst, energy_model, vehicle, stations,
            use_dual_guided_repair=False,
        )
        assert routes_default == routes_explicit_off
        assert cost_default == cost_explicit_off

    def test_enabled_produces_feasible_routes(self):
        """Whatever dual-guided repair changes, the result must still be a
        feasible partition under the independent T0 evaluator -- repair
        that trades an infeasible route for a "better" one would be worse
        than doing nothing.
        """
        inst, energy_model, vehicle, stations = _c10_instance()
        for i in range(5):
            chrom = Chromosome.nearest_neighbour(
                inst, vehicle, energy_model, _rng(1, "seed", i),
                start_customer=(i % 10) + 1,
            )
            routes, _ = prins_split(
                chrom.genes, inst, energy_model, vehicle, stations,
                use_dual_guided_repair=True,
            )
            for route in routes:
                result = evaluate_route(route, inst, energy_model, vehicle, stations)
                assert result.feasible, (
                    f"dual-guided repair produced an infeasible route: {route}"
                )

    def test_only_touches_routes_that_used_a_station(self):
        """A route with no station node must be untouched -- there's
        nothing for dual-guided repair to improve on it.
        """
        inst, energy_model, vehicle, stations = _c10_instance()
        # A short, single-customer route never needs a station.
        route_genes = [1]
        routes_off, _ = prins_split(
            route_genes, inst, energy_model, vehicle, stations,
            use_dual_guided_repair=False,
        )
        routes_on, _ = prins_split(
            route_genes, inst, energy_model, vehicle, stations,
            use_dual_guided_repair=True,
        )
        assert routes_off == routes_on


class TestGaWithDualGuidedRepair:
    def test_runs_without_error_and_finds_feasible_solution(self):
        inst, energy_model, vehicle, stations = _c10_instance()
        cfg_dict = yaml.safe_load(GA_CONFIG_PATH.read_text())
        cfg_dict.update(
            budget_seconds=8.0, use_local_search=True, use_dual_guided_repair=True,
        )
        cfg = GAConfig(**cfg_dict)

        routes, cost, gens, evals, diag = run_ga(
            inst, vehicle, energy_model, stations, cfg, seed=42
        )
        assert routes
        assert cost < 1e8
        for route in routes:
            result = evaluate_route(route, inst, energy_model, vehicle, stations)
            assert result.feasible

    def test_composes_with_t1_cascade(self):
        """Dual-guided repair and the T1 cascade both touch route/cost
        computation independently -- confirm they don't interfere.
        """
        inst = parse_schneider(
            project_root() / "data/instances/benchmark/schneider/c101C5.txt"
        )
        rate = inst.metadata["consumption_rate"]
        velocity = inst.metadata["velocity"]
        energy_model = AbstractUnitRateModel(rate=rate / (velocity * 3600.0))
        raw_vehicle = inst.vehicles[0]
        vehicle = Vehicle(
            id=raw_vehicle.id, capacity_kwh=raw_vehicle.capacity_kwh,
            payload_max_kg=raw_vehicle.payload_max_kg,
            soc_min_frac=0.15, soc_max_frac=1.0,
            soc_init_frac=1.0, soc_end_frac=0.0,
        )
        stations = {s.id: s for s in inst.stations}

        cfg_dict = yaml.safe_load(GA_CONFIG_PATH.read_text())
        cfg_dict.update(
            budget_seconds=8.0, use_local_search=True,
            use_dual_guided_repair=True, cascade_tier="t1",
        )
        cfg = GAConfig(**cfg_dict)

        routes, cost, gens, evals, diag = run_ga(
            inst, vehicle, energy_model, stations, cfg, seed=42
        )
        assert cost == pytest.approx(3968.8752444915535, rel=1e-3)
