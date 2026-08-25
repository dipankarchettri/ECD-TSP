"""Warm-start seed population for dynamic repair (docs/04 sec 4.9)."""

from __future__ import annotations

import numpy as np

from evrp.data.benchmark import parse_schneider
from evrp.dynamic.warmstart import (
    _patch_with_missing,
    build_seed_population,
    ruin_and_recreate,
)
from evrp.ga.chromosome import Chromosome
from evrp.model.energy import AbstractUnitRateModel

INSTANCE_PATH = "data/instances/benchmark/schneider/c101C5.txt"


def _load():
    inst = parse_schneider(INSTANCE_PATH)
    energy_model = AbstractUnitRateModel(rate=inst.metadata["energy_rate"])
    vehicle = inst.vehicles[0]
    return inst, vehicle, energy_model


class TestPatchWithMissing:
    def test_missing_customer_gets_inserted(self):
        inst, *_ = _load()
        order = [1, 2, 3]
        patched = _patch_with_missing(order, [1, 2, 3, 4, 5], inst)
        assert sorted(patched) == [1, 2, 3, 4, 5]
        assert len(patched) == len(set(patched))

    def test_no_missing_customers_is_a_no_op(self):
        inst, *_ = _load()
        order = [3, 1, 2]
        patched = _patch_with_missing(order, [1, 2, 3], inst)
        assert patched == [3, 1, 2]

    def test_drops_ids_outside_all_customer_ids(self):
        inst, *_ = _load()
        order = [1, 2, 99]
        patched = _patch_with_missing(order, [1, 2, 3], inst)
        assert 99 not in patched
        assert sorted(patched) == [1, 2, 3]


class TestRuinAndRecreate:
    def test_preserves_the_full_customer_set(self):
        inst, *_ = _load()
        genes = [1, 2, 3, 4, 5]
        rng = np.random.default_rng(0)
        variant = ruin_and_recreate(genes, inst, rng, ruin_frac=0.4)
        assert sorted(variant) == sorted(genes)

    def test_empty_input_is_a_no_op(self):
        inst, *_ = _load()
        rng = np.random.default_rng(0)
        assert ruin_and_recreate([], inst, rng) == []

    def test_reproducible_given_same_rng_state(self):
        inst, *_ = _load()
        genes = [1, 2, 3, 4, 5]
        v1 = ruin_and_recreate(genes, inst, np.random.default_rng(42))
        v2 = ruin_and_recreate(genes, inst, np.random.default_rng(42))
        assert v1 == v2


class TestBuildSeedPopulation:
    def test_seed_zero_is_the_patched_incumbent(self):
        inst, vehicle, energy_model = _load()
        rng = np.random.default_rng(0)
        seeds = build_seed_population(
            [1, 2, 4], [1, 2, 3, 4, 5], inst, vehicle, energy_model, rng, mu=6
        )
        assert sorted(seeds[0].genes) == [1, 2, 3, 4, 5]

    def test_every_seed_is_a_valid_full_permutation(self):
        inst, vehicle, energy_model = _load()
        rng = np.random.default_rng(1)
        seeds = build_seed_population(
            [2, 1, 3, 4, 5], [1, 2, 3, 4, 5], inst, vehicle, energy_model, rng, mu=8
        )
        for chrom in seeds:
            assert isinstance(chrom, Chromosome)
            assert sorted(chrom.genes) == [1, 2, 3, 4, 5]

    def test_population_size_matches_mu(self):
        inst, vehicle, energy_model = _load()
        rng = np.random.default_rng(2)
        seeds = build_seed_population(
            [1, 2, 3, 4, 5], [1, 2, 3, 4, 5], inst, vehicle, energy_model, rng, mu=10
        )
        assert len(seeds) == 10

    def test_empty_customer_ids_returns_empty(self):
        inst, vehicle, energy_model = _load()
        rng = np.random.default_rng(0)
        seeds = build_seed_population([], [], inst, vehicle, energy_model, rng, mu=6)
        assert seeds == []
