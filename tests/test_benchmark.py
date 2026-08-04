"""Tests for benchmark parsers."""

from __future__ import annotations

import pytest

from evrp.data.benchmark import parse_schneider, parse_solution
from evrp.model.energy import AbstractUnitRateModel
from evrp.optimise.evaluator import evaluate_route


class TestSchneiderParser:
    def test_r205_counts(self):
        inst = parse_schneider("data/instances/benchmark/schneider/r205_21.txt")
        assert len(inst.customers) == 100
        assert len(inst.stations) == 21

    def test_r205_metadata(self):
        inst = parse_schneider("data/instances/benchmark/schneider/r205_21.txt")
        assert inst.metadata["battery_kwh"] == pytest.approx(198.88)
        assert inst.metadata["payload_kg"] == pytest.approx(1000.0)

    def test_r205_solution_distance(self):
        inst = parse_schneider("data/instances/benchmark/schneider/r205_21.txt")
        sol = parse_solution("tests/fixtures/verifier/r205.sol.txt", inst)
        model = AbstractUnitRateModel(rate=1.0)
        stations = {s.id: s for s in inst.stations}
        vehicle = inst.vehicles[0]

        total_distance = 0.0
        for route in sol.routes:
            result = evaluate_route(
                route.nodes,
                inst,
                model,
                vehicle,
                stations,
                charge_policy="full",
            )
            total_distance += result.cost.distance

        assert total_distance == pytest.approx(sol.cost.distance, rel=1e-3)
