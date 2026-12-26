"""Non-parametric tests for comparing algorithms (docs/08 sec 8.3).

Lower values are better throughout, as costs are. Compare per-instance
summaries (one value per instance), not raw seeds pooled over instances:
seeds of one instance are not independent evidence about other instances.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats


@dataclass(frozen=True)
class PairedTest:
    statistic: float
    p_value: float
    a12: float  # chance that a value of `a` is above one of `b`
    n: int
    median_difference: float  # a - b


@dataclass(frozen=True)
class FriedmanTest:
    statistic: float
    p_value: float
    mean_ranks: dict[str, float]  # 1 = best
    critical_difference: float  # Nemenyi, at the alpha passed in
    nemenyi_p: pd.DataFrame


def vargha_delaney(a: Sequence[float], b: Sequence[float]) -> float:
    """A12: P(a > b) + P(a = b) / 2. 0.5 is no effect; below 0.5 means `a`
    tends to be lower, which for costs is better."""
    x, y = np.asarray(a, float), np.asarray(b, float)
    if len(x) == 0 or len(y) == 0:
        raise ValueError("vargha_delaney needs values on both sides")
    ranks = stats.rankdata(np.concatenate([x, y]))
    m, n = len(x), len(y)
    return float((ranks[:m].sum() / m - (m + 1) / 2) / n)


def wilcoxon(a: Sequence[float], b: Sequence[float]) -> PairedTest:
    """Two-sided Wilcoxon signed-rank test on pairs (a[i], b[i])."""
    x, y = np.asarray(a, float), np.asarray(b, float)
    if x.shape != y.shape:
        raise ValueError("wilcoxon needs paired samples of equal length")
    diff = x - y
    if np.all(diff == 0):  # no evidence either way; scipy would return nan
        statistic, p = 0.0, 1.0
    else:
        statistic, p = stats.wilcoxon(x, y)
    return PairedTest(
        float(statistic), float(p), vargha_delaney(x, y), len(x),
        float(np.median(diff)),
    )


def holm(p_values: Mapping[str, float]) -> dict[str, float]:
    """Holm-Bonferroni adjusted p-values, for a family of comparisons."""
    adjusted, running = {}, 0.0
    ordered = sorted(p_values.items(), key=lambda kv: kv[1])
    for i, (name, p) in enumerate(ordered):
        running = max(running, min(1.0, (len(ordered) - i) * p))
        adjusted[name] = running
    return {name: adjusted[name] for name in p_values}


def friedman(results: pd.DataFrame, alpha: float = 0.05) -> FriedmanTest:
    """Friedman test over algorithms (columns) on instances (rows), with
    Nemenyi post-hoc p-values. Needs at least three algorithms."""
    n, k = results.shape
    if k < 3:
        raise ValueError("friedman needs three or more algorithms; use wilcoxon")
    if results.isna().any().any():
        raise ValueError("friedman needs a complete block design (no gaps)")
    values = results.to_numpy(float)
    if np.all(values == values[:, :1]):
        statistic, p = 0.0, 1.0
    else:
        statistic, p = stats.friedmanchisquare(*values.T)
    ranks = stats.rankdata(values, axis=1).mean(axis=0)
    # Mean ranks differ significantly when |Ri - Rj| > q * sqrt(k(k+1)/6n),
    # q being the studentised range over sqrt(2) with infinite df (Demsar 2006).
    se = np.sqrt(k * (k + 1) / (6.0 * n))
    q = np.abs(ranks[:, None] - ranks[None, :]) / se * np.sqrt(2.0)
    nemenyi = stats.studentized_range.sf(q, k, np.inf)
    cd = stats.studentized_range.isf(alpha, k, np.inf) / np.sqrt(2.0) * se
    names = [str(c) for c in results.columns]
    return FriedmanTest(
        float(statistic), float(p), dict(zip(names, ranks.tolist(), strict=True)),
        float(cd), pd.DataFrame(nemenyi, index=names, columns=names),
    )


__all__ = [
    "FriedmanTest", "PairedTest", "friedman", "holm", "vargha_delaney", "wilcoxon",
]
