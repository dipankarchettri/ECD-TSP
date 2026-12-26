from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from evrp.analysis.stats import friedman, holm, vargha_delaney, wilcoxon


def test_a12_matches_its_definition_by_counting():
    rng = np.random.default_rng(0)
    a, b = rng.integers(0, 6, 17), rng.integers(1, 7, 11)
    count = sum((x > y) + 0.5 * (x == y) for x in a for y in b) / (17 * 11)
    assert vargha_delaney(a, b) == pytest.approx(count)
    assert vargha_delaney([1, 2], [3, 4]) == 0.0
    assert vargha_delaney([5, 5], [5]) == 0.5


def test_wilcoxon_exact_p_for_a_consistent_win():
    # Six pairs, all in one direction: two-sided exact p is 2 / 2**6.
    t = wilcoxon([1, 2, 3, 4, 5, 6], [2, 4, 6, 8, 10, 12])
    assert t.p_value == pytest.approx(2 / 64)
    assert t.a12 < 0.5 and t.median_difference == -3.5


def test_wilcoxon_on_identical_samples_is_not_nan():
    assert wilcoxon([1, 2, 3], [1, 2, 3]).p_value == 1.0


def test_holm_textbook_example_keeps_order_and_monotonicity():
    adjusted = holm({"a": 0.01, "b": 0.04, "c": 0.03, "d": 0.005})
    assert adjusted == pytest.approx({"a": 0.03, "b": 0.06, "c": 0.06, "d": 0.02})


def test_nemenyi_critical_difference_matches_demsar():
    # Demsar (2006), table 5: q_0.05 for 4 classifiers is 2.569; with 14 data
    # sets the critical difference is 1.25.
    rng = np.random.default_rng(1)
    t = friedman(pd.DataFrame(rng.random((14, 4)), columns=list("abcd")))
    assert t.critical_difference == pytest.approx(1.25, abs=0.005)


def test_friedman_ranks_and_posthoc_agree_with_the_critical_difference():
    rng = np.random.default_rng(2)
    base = rng.random(30)
    df = pd.DataFrame({
        "good": base, "same": base + rng.normal(0, 0.01, 30), "bad": base + 1,
    })
    t = friedman(df)
    assert t.p_value < 1e-6
    assert t.mean_ranks["bad"] == 3.0
    for x in df:
        for y in df:
            gap = abs(t.mean_ranks[x] - t.mean_ranks[y])
            assert (t.nemenyi_p.loc[x, y] < 0.05) == (gap > t.critical_difference)


def test_friedman_refuses_gaps_and_two_algorithms():
    with pytest.raises(ValueError, match="three"):
        friedman(pd.DataFrame({"a": [1, 2], "b": [2, 1]}))
    with pytest.raises(ValueError, match="complete"):
        friedman(pd.DataFrame({"a": [1, 2], "b": [2, 1], "c": [None, 1]}))
