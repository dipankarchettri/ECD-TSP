"""Plan stability metrics (docs/05 sec 5.6)."""

from __future__ import annotations

from evrp.data.benchmark import parse_schneider
from evrp.dynamic.stability import churn, churn_assign, churn_edges, churn_seq

INSTANCE_PATH = "data/instances/benchmark/schneider/c101C5.txt"


def _instance():
    return parse_schneider(INSTANCE_PATH)


class TestChurnMetrics:
    def test_identical_plans_have_zero_churn(self):
        inst = _instance()
        ids = {c.id for c in inst.customers}
        routes = [[0] + sorted(ids) + [0]]
        result = churn(inst, routes, routes, ids)
        assert result["assign"] == 0.0
        assert result["seq"] == 0.0
        assert result["time"] == 0.0
        assert result["edges"] == 0.0

    def test_reassigning_a_customer_shows_up_in_churn_assign(self):
        inst = _instance()
        ids = sorted(c.id for c in inst.customers)
        prev = [[0, ids[0], ids[1], 0], [0, ids[2], 0]]
        new = [[0, ids[0], 0], [0, ids[1], ids[2], 0]]
        result = churn_assign(prev, new, set(ids))
        assert result > 0.0

    def test_reordering_within_same_vehicle_shows_up_in_churn_seq(self):
        inst = _instance()
        ids = sorted(c.id for c in inst.customers)
        prev = [[0, ids[0], ids[1], ids[2], 0]]
        new = [[0, ids[2], ids[1], ids[0], 0]]
        result = churn_seq(prev, new, set(ids))
        assert result > 0.0

    def test_edges_zero_for_identical_routes(self):
        inst = _instance()
        ids = sorted(c.id for c in inst.customers)
        routes = [[0] + ids + [0]]
        assert churn_edges(routes, routes) == 0.0

    def test_edges_positive_for_different_routes(self):
        inst = _instance()
        ids = sorted(c.id for c in inst.customers)
        prev = [[0] + ids + [0]]
        new = [[0] + list(reversed(ids)) + [0]]
        assert churn_edges(prev, new) > 0.0
