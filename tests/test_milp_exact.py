"""Tests for the exact MILP baseline (solve_milp_exact).

Coverage for the defects found and fixed in the M7 MILP debugging session
(see m7.md for the full narrative): arc indexing, multi-vehicle depot flow,
station flow conservation, and objective parity with compute_routes_cost.
"""

from __future__ import annotations

import numpy as np
import pytest

from evrp.data.benchmark import parse_schneider
from evrp.domain.entities import Vehicle
from evrp.model.energy import AbstractUnitRateModel
from evrp.optimise.evaluator import (
    _build_arc_arrays,
    _node_from_route,
    compute_cost_from_lp,
    evaluate_route,
)
from evrp.optimise.lp_charging import solve_charging_lp
from evrp.optimise.milp_exact import _arc_idx, _decode_routes, solve_milp_exact
from evrp.optimise.types import VehicleSpec
from evrp.paths import project_root

C5_PATH = project_root() / "data/instances/benchmark/schneider/c101C5.txt"


def _c5_instance():
    inst = parse_schneider(C5_PATH)
    # `inst.metadata["energy_rate"]` is the parser's own correct
    # calibration (see benchmark.py's `_benchmark_energy_model`, and
    # data/instances/benchmark/schneider/readme.txt: "r fuel consumption
    # rate: reduction of battery capacity when travelling one unit of
    # distance" -- no unit conversion). This fixture previously used
    # `rate = consumption_rate / (velocity * 3600.0)`, the same 3600x
    # under-calibration bug found and fixed everywhere else this session
    # (m7.md's Bug 1) -- meaning the entire M7 gate (90.0%) was computed
    # under energy consumption 3600x too generous. Fixed; see m7.md's
    # thirteenth/fourteenth findings for what changed once corrected.
    energy_model = AbstractUnitRateModel(rate=inst.metadata["energy_rate"])
    raw_vehicle = inst.vehicles[0]
    vehicle = Vehicle(
        id=raw_vehicle.id,
        capacity_kwh=raw_vehicle.capacity_kwh,
        payload_max_kg=raw_vehicle.payload_max_kg,
        soc_min_frac=0.0,
        soc_max_frac=1.0,
        soc_init_frac=1.0,
        soc_end_frac=0.0,
    )
    return inst, energy_model, vehicle


class TestArcIndex:
    def test_bijection_over_all_arcs(self):
        """No two distinct (i, j) pairs may map to the same slot.

        Regression for a hypothesis raised (and disproven) during the M7
        debugging session: `_arc_idx` was suspected of colliding on station
        nodes. It doesn't -- station identity plays no role in the formula,
        which only depends on the integer node indices -- but the bijection
        property is exactly what the whole variable layout depends on, so
        it's worth locking in permanently rather than re-deriving by hand
        each time it's doubted.
        """
        for n in (2, 5, 9, 13):
            seen = set()
            for i in range(n):
                for j in range(n):
                    if i == j:
                        continue
                    idx = _arc_idx(i, j, n)
                    assert idx not in seen, f"collision at n={n}, arc=({i},{j})"
                    seen.add(idx)
            assert seen == set(range(n * (n - 1)))


class TestDecodeRoutes:
    def test_raises_on_disconnected_solution(self):
        """A solution using zero depot arcs must be rejected loudly, not
        papered over as fabricated single-customer routes.

        Regression for Defect 4 (m7.md): before station flow conservation
        was added to the constraint matrix, the solver found an "optimal"
        solution routing every customer through stations with in/out-degree
        that never touched the depot, paying no vehicle cost. The old
        decoder's "unassigned customer" fallback silently converted that
        into five plausible-looking [0, c, 0] routes instead of surfacing
        the constraint-matrix bug. This test reconstructs that exact shape
        of solution directly (bypassing the solver, which no longer
        produces it) to confirm the decoder itself now refuses it.
        """
        n = 9  # depot=0, customers=1..5, stations=6,7,8
        n_cust = 5
        x_vals = np.zeros(n * (n - 1))
        # Customers routed entirely through stations, never through the depot.
        disconnected_arcs = [
            (1, 3), (2, 1), (3, 6), (4, 6), (5, 4), (7, 2), (8, 5),
        ]
        for i, j in disconnected_arcs:
            x_vals[_arc_idx(i, j, n)] = 1.0

        with pytest.raises(RuntimeError, match="unreachable"):
            _decode_routes(x_vals, n, n_cust)

    def test_decodes_multiple_routes_from_multiple_depot_arcs(self):
        """One route per depot out-arc, each edge consumed once.

        Regression for the decoder half of Defect 2 (m7.md): the original
        `_decode_routes` always read `adj[0][0]` without consuming it, so
        it would have silently dropped every route past the first even
        after the depot-flow constraint was fixed to allow more than one
        vehicle.
        """
        n = 5  # depot=0, customers=1..4, no stations
        x_vals = np.zeros(n * (n - 1))
        for i, j in [(0, 1), (1, 0), (0, 2), (2, 3), (3, 4), (4, 0)]:
            x_vals[_arc_idx(i, j, n)] = 1.0

        routes = _decode_routes(x_vals, n, n_cust=4)
        assert sorted(routes) == sorted([[0, 1, 0], [0, 2, 3, 4, 0]])


class TestSolveC5:
    """End-to-end solve on a real, small, multi-vehicle instance.

    c101C5 (5 customers, 3 stations) needs >= 2 vehicles: no single-vehicle
    permutation of its customers is feasible under T0 (tight, non-overlapping
    time windows) -- exhaustively checked during the M7 debugging session.
    """

    def test_solves_to_verified_optimum(self):
        inst, energy_model, vehicle = _c5_instance()
        routes, cost, diag = solve_milp_exact(
            inst, energy_model, vehicle, time_limit_s=60,
        )

        assert diag.solver_status == "optimal"
        assert diag.gap == pytest.approx(0.0, abs=1e-6)
        assert diag.feasible, "MILP's own elastic slacks must be zero at the optimum"
        assert cost == pytest.approx(4295.429632684456, rel=1e-4)

    def test_uses_more_than_one_vehicle(self):
        """Regression for Defect 2: depot flow must not be capped at 1."""
        inst, energy_model, vehicle = _c5_instance()
        routes, _, _ = solve_milp_exact(inst, energy_model, vehicle, time_limit_s=60)

        assert len(routes) >= 2

    def test_routes_are_feasible_under_the_independent_t0_evaluator(self):
        """The MILP's own feasibility claim, cross-checked against a
        completely independent evaluator (not the MILP's own constraints).

        Uses charge_policy="full", not the default "greedy". T0's "greedy"
        policy is myopic -- it only ever charges enough for the immediate
        next arc -- so it will report a false SoC shortfall on any
        MILP-optimal route whose charging decision correctly anticipates
        multiple arcs ahead (the MILP, like the T1 LP, optimises the whole
        remaining route's charge amount jointly). Confirmed directly on
        `c101C5`: the same MILP route shows a 4.49/34.16 kWh "shortfall"
        under "greedy" and zero under "full" (m7.md's fourteenth finding).
        This is an expected property of the "greedy" heuristic, not a bug
        in the MILP or in `evaluate_route` -- "full" is the correct
        cross-check here because, unlike "greedy", it can never charge
        *less* than what a globally-optimal policy would.
        """
        inst, energy_model, vehicle = _c5_instance()
        routes, _, diag = solve_milp_exact(inst, energy_model, vehicle, time_limit_s=60)
        assert diag.solver_status == "optimal"
        assert diag.feasible

        stations = {s.id: s for s in inst.stations}
        for route in routes:
            result = evaluate_route(
                route, inst, energy_model, vehicle, stations, charge_policy="full"
            )
            assert result.feasible, f"MILP route {route} is not T0-feasible"

    def test_objective_matches_compute_routes_cost(self):
        """The MILP's objective must be the GA's shared cost function, not
        a re-declared formula.

        Regression for the objective-mismatch defect (m7.md): the MILP
        previously priced only vehicle count + distance + charging cost,
        omitting energy and time entirely, which silently made any
        GA-vs-MILP comparison invalid regardless of the MILP's own
        correctness.

        Cross-checks via the T1 LP (solve_charging_lp + compute_cost_from_lp)
        on the MILP's own fixed routes, NOT compute_routes_cost with a T0
        charge_policy. Neither "greedy" (myopic, next-arc-only) nor "full"
        (always top up) reproduces the MILP's own optimal partial-charge
        amount exactly (m7.md's fourteenth finding) -- "greedy" undercounts
        (false SoC shortfall) and "full" overcounts (pays for more energy
        than needed), so neither can match to float precision. The T1 LP
        solves the identical linear charging model the MILP itself uses
        internally (docs/03 eq. 17), so on a FIXED route its charge
        decision -- and therefore its cost -- must match exactly.
        """
        inst, energy_model, vehicle = _c5_instance()
        routes, cost, diag = solve_milp_exact(
            inst, energy_model, vehicle, time_limit_s=60,
        )
        assert diag.solver_status == "optimal"
        assert diag.feasible

        stations = {s.id: s for s in inst.stations}
        vspec = VehicleSpec.from_vehicle(vehicle)
        c_vehicle = 1000.0
        fair_cost = c_vehicle * len(routes)
        for route in routes:
            nodes = _node_from_route(route, inst, stations)
            arc_energy, arc_time = _build_arc_arrays(route, inst, energy_model)
            lp_result = solve_charging_lp(nodes, arc_energy, arc_time, vspec)
            assert lp_result.feasible
            cb = compute_cost_from_lp(route, lp_result, inst, energy_model, stations)
            fair_cost += cb.distance + cb.energy + cb.time + cb.battery

        assert cost == pytest.approx(fair_cost, rel=1e-4)


class TestGaMatchesProvenOptimum:
    """The actual M7 gate check (docs/07 sec 7.3): the GA must find the
    proven optimum -- the exact optimum cannot be beaten by the heuristic,
    and on this instance it should be matched, not just approached.
    """

    @pytest.mark.xfail(
        reason=(
            "The M7 gate (docs/07 sec 7.3, 'GA finds proven optimum on "
            ">=90% of small instances') was originally measured at 90.0% "
            "(9/10) under a wrong energy calibration that made charging "
            "almost never happen (m7.md's Bug 1). Re-verified under the "
            "corrected calibration (this fixture) plus three further real "
            "milp_exact.py bugs found and fixed in the same investigation "
            "(a Big-M sign error that let SoC propagate incorrectly, a "
            "charging-cost objective term double-... actually (n-1)-counted "
            "per station, and a missing elastic-slack feasibility check), "
            "the GA now stagnates at 63.3% above the proven optimum on "
            "this exact instance, identically across 4 seeds and both a "
            "15s and a 60s budget (2200+ generations) -- confirmed "
            "genuine stagnation, not a budget shortfall. The re-verified "
            "gate is currently well below 90% on the broader 10-instance "
            "check (scripts/verify_m7_gate.py). This is a real, "
            "substantial, NOT-yet-understood GA capability gap under the "
            "now energy-realistic regime -- see m7.md's sixteenth "
            "finding. Marked xfail rather than silently deleted so the "
            "gate's current failure stays visible and isn't mistaken for "
            "a pass; un-xfail once the GA's station-aware search is "
            "improved enough to close this gap."
        ),
        strict=True,
    )
    def test_ga_matches_milp_optimum_on_c5(self):
        import yaml

        from evrp.config import GAConfig
        from evrp.ga.engine import run_ga

        inst, energy_model, vehicle = _c5_instance()
        stations = {s.id: s for s in inst.stations}

        _, milp_cost, milp_diag = solve_milp_exact(
            inst, energy_model, vehicle, time_limit_s=60,
        )
        assert milp_diag.solver_status == "optimal"

        cfg_dict = yaml.safe_load((project_root() / "configs/ga.yaml").read_text())
        cfg_dict["budget_seconds"] = 15.0
        cfg_dict["use_local_search"] = True
        cfg = GAConfig(**cfg_dict)

        _, ga_cost, _, _, _ = run_ga(
            inst, vehicle, energy_model, stations, cfg, seed=42,
        )

        assert ga_cost >= milp_cost - 1e-6, (
            "heuristic beat the proven optimum -- impossible"
        )
        assert ga_cost == pytest.approx(milp_cost, rel=1e-3)


class TestStationDuplication:
    """docs/01 sec 1.4: standard node-based MILP formulations forbid
    visiting the same node twice, but a route can legitimately need to
    revisit the same physical charging station. Regression for the
    twenty-first/station-duplication finding (m7.md): without
    `station_duplication_beta`, the un-duplicated MILP baseline reported
    an "optimum" for `c103C5` that the GA legitimately beat (2540.245 <
    3628.553) by revisiting station 6 -- a move the un-duplicated
    formulation cannot represent at all, not a GA quality advantage.
    """

    def test_beta_1_is_the_original_undplicated_behaviour(self):
        """beta=1 (the default) must reproduce the exact pre-duplication
        formulation -- one node per physical station, no extra copies.
        Regression for a bug caught while implementing this: an earlier
        version of the duplication code created brand-new node indices
        for EVERY copy (including the first), orphaning the original
        per-station indices as unconstrained free nodes -- the same class
        of bug as the earlier-fixed Defect 4 (station flow conservation).
        That made even beta=1 diverge from the original behaviour and
        raised `_decode_routes`' "customers unreachable" error on every
        C5-scale instance.
        """
        inst, energy_model, vehicle = _c5_instance()
        routes, cost, diag = solve_milp_exact(
            inst, energy_model, vehicle, time_limit_s=60,
            station_duplication_beta=1,
        )
        assert diag.solver_status == "optimal"
        assert diag.feasible
        assert cost == pytest.approx(4295.429632684456, rel=1e-4)

    def test_beta_2_lets_the_milp_find_the_ga_solution_on_c103C5(self):
        """With station_duplication_beta=2, the MILP must find a route at
        least as good as the GA's independently-found 2540.245 (which
        revisits station 6) -- confirming duplication actually unlocks
        this class of solution rather than just adding unused slack.
        """
        inst = parse_schneider(
            project_root() / "data/instances/benchmark/schneider/c103C5.txt"
        )
        energy_model = AbstractUnitRateModel(rate=inst.metadata["energy_rate"])
        raw_vehicle = inst.vehicles[0]
        vehicle = Vehicle(
            id=raw_vehicle.id,
            capacity_kwh=raw_vehicle.capacity_kwh,
            payload_max_kg=raw_vehicle.payload_max_kg,
            soc_min_frac=0.0, soc_max_frac=1.0,
            soc_init_frac=1.0, soc_end_frac=0.0,
        )
        stations = {s.id: s for s in inst.stations}

        routes, cost, diag = solve_milp_exact(
            inst, energy_model, vehicle, time_limit_s=120,
            station_duplication_beta=2,
        )
        assert diag.feasible
        assert cost <= 2540.245 + 1e-3

        # Independent cross-check against T0 -- not just trusting the
        # MILP's own internal accounting.
        for route in routes:
            result = evaluate_route(
                route, inst, energy_model, vehicle, stations,
                charge_policy="full",
            )
            assert result.feasible, f"MILP route {route} is not T0-feasible"


class TestTimeLimitIncumbent:
    """Week 7 gate (docs/07 sec 7.3): extending MILP validation past
    5-customer instances. c101C10 (10 customers) does not solve to proven
    optimality within a practical time budget -- but HiGHS finds a real
    feasible incumbent before timing out, which `res.success=False`
    (scipy's flag for "optimality not proven") previously caused this
    function to discard entirely, reporting a false gap=1.0/routes=[]
    "infeasible" for an instance that is not actually infeasible, just not
    provably optimal in the time given.
    """

    def test_time_limited_c10_returns_a_real_incumbent_not_a_false_infeasible(self):
        inst = parse_schneider(
            project_root() / "data/instances/benchmark/schneider/c101C10.txt"
        )
        energy_model = AbstractUnitRateModel(rate=inst.metadata["energy_rate"])
        vehicle = inst.vehicles[0]

        routes, cost, diag = solve_milp_exact(
            inst, energy_model, vehicle, time_limit_s=30.0
        )

        assert diag.solver_status == "time_limit_incumbent"
        assert routes, "a real incumbent must produce non-empty routes"
        assert cost < float("inf")
        assert 0.0 < diag.gap < 1.0, (
            "gap should reflect HiGHS's actual remaining MIP gap, "
            "not the old hardcoded 1.0"
        )
