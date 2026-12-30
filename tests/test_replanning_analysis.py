"""The loss split of docs/11 sec 11.3 on numbers worked out by hand."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from evrp.analysis.replanning import (
    compare_with_p0,
    decompose,
    paired_costs,
    share_interval,
)


def _table(costs: dict[str, list[float]], errors=()) -> pd.DataFrame:
    return pd.DataFrame([
        dict(instance="a", intensity="high", seed=s, day="disrupted", policy=p,
             cost=c, error="boom" if (p, s) in errors else None)
        for p, values in costs.items() for s, c in enumerate(values)])


COSTS = {
    "P0": [110.0, 200.0], "J1": [108.0, 190.0], "J4-long": [105.0, 180.0],
    "hindsight": [100.0, 140.0]}


def test_the_parts_add_up_to_the_loss():
    parts = decompose(paired_costs(_table(COSTS)))
    assert parts["loss"].tolist() == [10.0, 60.0]
    assert parts["recoverable"].tolist() == [5.0, 20.0]
    assert (parts["recoverable"] + parts["unavoidable"]).tolist() == [10.0, 60.0]


def test_shares_are_ratios_of_sums():
    out = compare_with_p0(paired_costs(_table(COSTS)), np.random.default_rng(1))
    assert out.loc["J1", "recovered"] == pytest.approx(6.0)
    assert out.loc["J1", "share"] == pytest.approx(12.0 / 70.0)
    assert out.loc["J4-long", "days_better"] == 1.0


def test_a_failed_run_removes_the_day_for_every_policy():
    costs = paired_costs(_table(COSTS, errors={("J1", 0)}))
    assert costs.index.get_level_values("seed").tolist() == [1]


def test_interval_holds_the_share_and_shrinks_with_more_days():
    rng = np.random.default_rng(2)
    whole = rng.uniform(10, 20, 400)
    part = whole * rng.uniform(0.2, 0.4, 400)
    share, low, high = share_interval(part, whole, rng)
    _s, low_few, high_few = share_interval(part[:20], whole[:20], rng)
    assert low < share < high
    assert high - low < high_few - low_few
