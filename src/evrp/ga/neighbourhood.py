"""Granular neighbourhood precompute — O(n^2) nearest-neighbour lists.

Restricted-move search (Toth & Vigo): confine LS moves to a customer's
geometric Gamma nearest neighbours. Cuts LS from O(n^2) to O(n*Gamma) with
negligible quality loss. Gamma=20 is the docs/04 sec 4.4 default.
"""

from __future__ import annotations

import numpy as np


def build_nn_lists(
    distance_m: np.ndarray,
    customer_ids: list[int],
    gamma: int = 20,
) -> dict[int, list[int]]:
    """Return {customer_id: [Gamma nearest customer_ids]}."""
    out: dict[int, list[int]] = {}
    for cid in customer_ids:
        row = distance_m[cid, customer_ids]
        order = np.argsort(row)
        nbrs: list[int] = []
        for idx in order:
            other = customer_ids[int(idx)]
            if other != cid:
                nbrs.append(other)
            if len(nbrs) >= gamma:
                break
        out[cid] = nbrs
    return out


__all__ = ["build_nn_lists"]
