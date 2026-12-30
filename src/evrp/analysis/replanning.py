"""Splitting the loss of disrupted days (docs/11 sec 11.3 and 11.6).

Input is the table of scripts/run_replanning.py: one row per day and policy.
Everything is paired by day.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from evrp.analysis.stats import holm, vargha_delaney, wilcoxon

DAY = ["instance", "intensity", "seed"]
BEST = "J4-long"
REFERENCES = ("P0", "hindsight")


def paired_costs(df: pd.DataFrame, day_kind: str = "disrupted") -> pd.DataFrame:
    """Cost by day (rows) and policy (columns). A day on which any run failed
    is left out for all policies."""
    bad = set(map(tuple, df.loc[df["error"].notna(), DAY].to_numpy()))
    part = df[df["day"] == day_kind]
    table = part.pivot(index=DAY, columns="policy", values="cost")
    return table[[day not in bad for day in table.index]].dropna()


def share_interval(
    part: np.ndarray, whole: np.ndarray, rng: np.random.Generator,
    n_boot: int = 10_000,
) -> tuple[float, float, float]:
    """sum(part) / sum(whole) with a 95 % bootstrap interval over days. A
    ratio of sums, because on quiet days `whole` is close to zero."""
    part, whole = np.asarray(part, float), np.asarray(whole, float)
    pick = rng.integers(0, len(part), (n_boot, len(part)))
    below = whole[pick].sum(axis=1)
    ratios = part[pick].sum(axis=1)[below > 0] / below[below > 0]
    low, high = np.percentile(ratios, [2.5, 97.5])
    return float(part.sum() / whole.sum()), float(low), float(high)


def mean_interval(
    values: np.ndarray, rng: np.random.Generator, n_boot: int = 10_000,
) -> tuple[float, float, float]:
    values = np.asarray(values, float)
    means = values[rng.integers(0, len(values), (n_boot, len(values)))].mean(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return float(values.mean()), float(low), float(high)


def decompose(costs: pd.DataFrame, best: str = BEST) -> pd.DataFrame:
    """Per day: loss = recoverable (P0 - best) + unavoidable (best - hindsight)."""
    return pd.DataFrame({
        "loss": costs["P0"] - costs["hindsight"],
        "recoverable": costs["P0"] - costs[best],
        "unavoidable": costs[best] - costs["hindsight"],
    })


def compare_with_p0(costs: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Every policy against P0: rupees recovered per day, share of the loss,
    and a paired test with Holm correction."""
    loss = (costs["P0"] - costs["hindsight"]).to_numpy()
    names = [p for p in costs if p not in REFERENCES]
    tests = {p: wilcoxon(costs[p], costs["P0"]) for p in names}
    adjusted = holm({p: t.p_value for p, t in tests.items()})
    rows = {}
    for p in names:
        gain = (costs["P0"] - costs[p]).to_numpy()
        mean, low, high = mean_interval(gain, rng)
        share, s_low, s_high = share_interval(gain, loss, rng)
        rows[p] = dict(
            recovered=mean, low=low, high=high, share=share, share_low=s_low,
            share_high=s_high, days_better=float((gain > 1e-6).mean()),
            days_worse=float((gain < -1e-6).mean()), p_holm=adjusted[p],
            a12_cheaper=1.0 - vargha_delaney(costs[p], costs["P0"]))
    return pd.DataFrame(rows).T


__all__ = ["compare_with_p0", "decompose", "mean_interval", "paired_costs",
           "share_interval"]
