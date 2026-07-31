"""Reproducible RNG — derives independent numpy Generators from (base_seed, stream_name, index)."""

from __future__ import annotations

import hashlib

import numpy as np


def make_rng(base_seed: int, stream: str, index: int = 0) -> np.random.Generator:
    """Return a deterministic Generator for a named stream.

    No module in this project ever calls np.random.* directly.
    Every stream (individual, instance, event generator) derives its own
    Generator from a shared base so experiments are reproducible.
    """
    payload = f"{base_seed}:{stream}:{index}".encode()
    digest = hashlib.sha256(payload).hexdigest()
    seed = int(digest[:16], 16)
    return np.random.default_rng(seed)
