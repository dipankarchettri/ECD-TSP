"""dod=0 static-equivalence gate (.claude/rules/dynamic.md, docs/05 sec 5.7).

"With all disruption rates set to zero, the dynamic run must reproduce the
static solution exactly. ... If it fails, the bug is in the state manager,
not the GA." This is the cheapest and most diagnostic of the dynamic
layer's five validation invariants: the GA and LP are independently
validated elsewhere (tests/test_milp_exact.py, tests/test_lp_charging.py),
so any mismatch here isolates a fleet-state-manager/simulator bug.
"""

from __future__ import annotations

from evrp.config import GAConfig
from evrp.data.benchmark import parse_schneider
from evrp.dynamic.engine import run_dynamic
from evrp.ga.engine import run_ga
from evrp.model.energy import AbstractUnitRateModel

INSTANCE_PATH = "data/instances/benchmark/schneider/c101C5.txt"


def _config() -> GAConfig:
    return GAConfig(
        population_size=10,
        offspring_per_generation=15,
        budget_seconds=2.0,
        use_local_search=True,
    )


def _load():
    inst = parse_schneider(INSTANCE_PATH)
    energy_model = AbstractUnitRateModel(rate=inst.metadata["energy_rate"])
    vehicle = inst.vehicles[0]
    stations = {s.id: s for s in inst.stations}
    return inst, vehicle, energy_model, stations


class TestDoD0StaticEquivalence:
    def test_dynamic_matches_static_routes_and_cost(self):
        inst, vehicle, energy_model, stations = _load()
        cfg = _config()

        static_routes, static_cost, *_ = run_ga(
            inst, vehicle, energy_model, stations, cfg, seed=7
        )
        dynamic_routes, dynamic_cost, *_ = run_dynamic(
            inst, vehicle, energy_model, stations, cfg, seed=7, disruption_rate=0.0
        )

        assert dynamic_routes == static_routes
        assert dynamic_cost == static_cost

    def test_different_seeds_still_agree_pairwise(self):
        inst, vehicle, energy_model, stations = _load()
        cfg = _config()

        for seed in (1, 2, 3):
            static_routes, static_cost, *_ = run_ga(
                inst, vehicle, energy_model, stations, cfg, seed=seed
            )
            dynamic_routes, dynamic_cost, *_ = run_dynamic(
                inst, vehicle, energy_model, stations, cfg,
                seed=seed, disruption_rate=0.0,
            )
            assert dynamic_routes == static_routes, f"seed={seed}"
            assert dynamic_cost == static_cost, f"seed={seed}"

    def test_conservation_invariant_holds(self):
        """Every customer in exactly one vehicle's routes, no dupes, none missing."""
        inst, vehicle, energy_model, stations = _load()
        cfg = _config()

        routes, _cost, *_ = run_dynamic(
            inst, vehicle, energy_model, stations, cfg, seed=7, disruption_rate=0.0
        )

        customer_ids = {c.id for c in inst.customers}
        visited = [n for route in routes for n in route if n in customer_ids]
        assert sorted(visited) == sorted(customer_ids)

    def test_all_three_wired_disruption_types_run_and_conserve(self):
        """NEW_REQUEST + CUSTOMER_CANCEL + STATION_OUTAGE together (E4's
        full disruption mix, not just NEW_REQUEST alone)."""
        inst, vehicle, energy_model, stations = _load()
        cfg = _config()

        routes, _cost, _gens, _evals, diagnostics = run_dynamic(
            inst, vehicle, energy_model, stations, cfg, seed=7,
            disruption_rate=50.0, customer_cancel_rate=50.0,
            station_outage_rate=20.0,
        )

        customer_ids = {c.id for c in inst.customers}
        cancelled = set(diagnostics["cancelled_customer_ids"])
        visited = {n for route in routes for n in route if n in customer_ids}
        assert visited | cancelled == customer_ids
        assert visited & cancelled == set()

    def test_held_out_customer_never_released_is_tracked_not_lost(self):
        """Real bug found running the E4 grid: a held-out customer with no
        NEW_REQUEST event ever assigned to it (rate too low, or a seed
        whose Poisson draw under-produces events relative to
        held_out_fraction) vanished from every accounting set --
        assert_invariants raised "customers missing from every vehicle".
        Fixed by seeding pending_requests with the whole held-out set up
        front. disruption_rate=0.0 here (zero NEW_REQUEST events ever
        generated) with a nonzero customer_cancel_rate to still enter the
        dynamic code path -- guarantees every held-out customer stays
        unreleased for the whole run."""
        inst, vehicle, energy_model, stations = _load()
        cfg = _config()

        routes, _cost, _gens, _evals, diagnostics = run_dynamic(
            inst, vehicle, energy_model, stations, cfg, seed=5,
            disruption_rate=0.0, customer_cancel_rate=5.0,
            held_out_fraction=0.4,
        )

        held_out = set(diagnostics["held_out_customer_ids"])
        unreleased = set(diagnostics["unreleased_customer_ids"])
        assert held_out
        assert unreleased == held_out

        customer_ids = {c.id for c in inst.customers}
        cancelled = set(diagnostics["cancelled_customer_ids"])
        visited = {n for route in routes for n in route if n in customer_ids}
        assert visited | cancelled | unreleased == customer_ids

    def test_nonzero_disruption_rate_runs_and_preserves_conservation(self):
        """NEW_REQUEST rolling-horizon repair (Week 11, P1 scope) -- see
        evrp.dynamic.reoptimise's module docstring for what's covered."""
        inst, vehicle, energy_model, stations = _load()
        cfg = _config()

        routes, _cost, *_ = run_dynamic(
            inst, vehicle, energy_model, stations, cfg, seed=7,
            disruption_rate=50.0,  # high rate: guarantee >=1 event on a small horizon
        )

        customer_ids = {c.id for c in inst.customers}
        visited = [n for route in routes for n in route if n in customer_ids]
        assert sorted(visited) == sorted(customer_ids)
