"""Sub-instance construction correctness."""

from __future__ import annotations

from evrp.config import GAConfig
from evrp.data.benchmark import parse_schneider
from evrp.dynamic.subinstance import build_sub_instance
from evrp.ga.engine import run_ga
from evrp.model.energy import AbstractUnitRateModel

INSTANCE_PATH = "data/instances/benchmark/schneider/c101C5.txt"


def _load():
    inst = parse_schneider(INSTANCE_PATH)
    energy_model = AbstractUnitRateModel(rate=inst.metadata["energy_rate"])
    vehicle = inst.vehicles[0]
    stations = {s.id: s for s in inst.stations}
    return inst, vehicle, energy_model, stations


class TestSubInstanceStructure:
    def test_full_subset_preserves_shape(self):
        inst, *_ = _load()
        all_ids = {c.id for c in inst.customers}
        sub, node_map = build_sub_instance(inst, all_ids)

        assert len(sub.customers) == len(inst.customers)
        assert len(sub.stations) == len(inst.stations)
        assert sub.distance_m.shape == inst.distance_m.shape

    def test_proper_subset_shrinks_correctly(self):
        inst, *_ = _load()
        all_ids = sorted({c.id for c in inst.customers})
        keep = set(all_ids[: len(all_ids) // 2]) or {all_ids[0]}
        sub, node_map = build_sub_instance(inst, keep)

        assert len(sub.customers) == len(keep)
        # depot always node 0, customers renumbered 1..k contiguously
        assert {c.id for c in sub.customers} == set(range(1, len(keep) + 1))

    def test_translate_route_roundtrip(self):
        inst, *_ = _load()
        all_ids = sorted({c.id for c in inst.customers})
        keep = set(all_ids[:2])
        sub, node_map = build_sub_instance(inst, keep)

        new_route = [0] + sorted(node_map.old_to_new[i] for i in keep) + [0]
        old_route = node_map.translate_route(new_route)
        assert old_route[0] == 0 and old_route[-1] == 0
        assert set(old_route) - {0} == keep

    def test_distances_match_original_for_kept_nodes(self):
        inst, *_ = _load()
        all_ids = sorted({c.id for c in inst.customers})
        keep = set(all_ids[:2])
        sub, node_map = build_sub_instance(inst, keep)

        for old_i in list(keep) + [0]:
            for old_j in list(keep) + [0]:
                new_i, new_j = node_map.old_to_new[old_i], node_map.old_to_new[old_j]
                assert sub.distance_m[new_i, new_j] == inst.distance_m[old_i, old_j]

    def test_ga_on_full_subset_matches_ga_on_original(self):
        """A sub-instance built from *every* customer is not just structurally
        equivalent -- it must produce the same GA result as the original,
        since this is the identity case the scoped re-optimisation reduces
        to when scope = the whole fleet (P4-FULL)."""
        inst, vehicle, energy_model, stations = _load()
        all_ids = {c.id for c in inst.customers}
        sub, node_map = build_sub_instance(inst, all_ids)
        sub_stations = {s.id: s for s in sub.stations}
        sub_vehicle = sub.vehicles[0]
        sub_energy_model = AbstractUnitRateModel(rate=sub.metadata["energy_rate"])

        cfg = GAConfig(
            population_size=10, offspring_per_generation=15, budget_seconds=2.0
        )

        routes_orig, cost_orig, *_ = run_ga(
            inst, vehicle, energy_model, stations, cfg, seed=7
        )
        routes_sub, cost_sub, *_ = run_ga(
            sub, sub_vehicle, sub_energy_model, sub_stations, cfg, seed=7
        )

        assert cost_sub == cost_orig
        translated = [node_map.translate_route(r) for r in routes_sub]
        assert translated == routes_orig
