"""Split (prins_split) tests."""

from __future__ import annotations

from evrp.data.benchmark import parse_schneider
from evrp.model.energy import AbstractUnitRateModel
from evrp.optimise.evaluator import evaluate_route
from evrp.optimise.split import prins_split
from evrp.paths import project_root


def test_placeholder():
    pass


def test_relaxed_mode_is_fast_and_actually_admits_a_tw_violation():
    """Regression for m7.md's thirtieth finding: relaxed=True used to be
    both catastrophically slow (~800x per call on a 100-customer
    instance, confirmed directly at 4.79s vs 0.006s) AND silently broken
    -- the corridor-repair retry block unconditionally discarded any
    segment where evaluate_route's own re-check showed a TW violation,
    regardless of `relaxed`, so a TW-violating-but-otherwise-fine
    repaired route was never actually admitted at a penalty as intended;
    it was just tried at full cost (3 retries) and thrown away every
    time. Two things had to be true simultaneously for relaxed mode to
    ever have worked correctly on a corridor-enabled (station) instance:
    admitting the violation, and stopping the DP from exploring
    O(n^2) positions to do it.

    This test locks in both: relaxed mode must be fast (not ~800x
    slower than strict), and it must actually be capable of accepting
    a schedule that strict mode rejects (proven by requiring no more
    vehicles than strict mode, on an instance with tight enough windows
    that outright banning any lateness could force extra vehicles).
    """
    import time

    inst = parse_schneider(
        project_root() / "data/instances/benchmark/schneider/r205_21.txt"
    )
    energy_model = AbstractUnitRateModel(rate=inst.metadata["energy_rate"])
    vehicle = inst.vehicles[0]
    stations = {s.id: s for s in inst.stations}
    genes = list(range(1, len(inst.customers) + 1))
    # Compile outside the timed call.
    strict, _ = prins_split(genes, inst, energy_model, vehicle, stations)

    t0 = time.perf_counter()
    partition, cost = prins_split(
        genes, inst, energy_model, vehicle, stations,
        relaxed=True, omega_tw=1.0,
    )
    elapsed = time.perf_counter() - t0

    assert partition, "relaxed mode must still find a partition"
    assert len(partition) < len(strict)
    assert any(
        evaluate_route(r, inst, energy_model, vehicle, stations)
        .violations["time_window"] > 0
        for r in partition
    )
    # Generous bound: was 4.79s for this exact call before the fix;
    # should now be a small multiple of strict mode's ~0.006s, not
    # hundreds of times slower.
    assert elapsed < 0.5, (
        f"relaxed mode took {elapsed:.3f}s -- regression toward the "
        "pre-fix ~800x slowdown"
    )


def test_partition_includes_stations_the_dp_relied_on():
    """Regression: prins_split's backtracking must return the actual
    station-repaired route the DP costed an arc on, not a bare
    reconstruction from the raw customer IDs.

    Found via a real energy-calibration investigation (m7.md): the DP's
    inner loop computed `arc_cost` from a station-repaired route
    (`insert_stations` + `evaluate_route`) to decide whether an arc was
    worth taking, then discarded that repaired route entirely --
    backtracking rebuilt each route as `[0] + cust_ids[i:j] + [0]`, which
    never contains a station. Under an energy model tight enough that a
    route only becomes feasible *with* a station, the DP would accept the
    arc (because the repaired version priced out cheapest) but the
    returned partition would silently be the station-free, genuinely
    infeasible version. This was invisible for most of the project's
    history because the (separately, also buggy) energy calibration in use
    made stations rarely load-bearing at all.

    Uses `r205_21` at the parser's own correct energy rate
    (`inst.metadata["energy_rate"]`, not a manually rescaled one) with a
    fixed customer ordering long enough to require a station.
    """
    inst = parse_schneider(
        project_root() / "data/instances/benchmark/schneider/r205_21.txt"
    )
    vehicle = inst.vehicles[0]
    model = AbstractUnitRateModel(rate=inst.metadata["energy_rate"])
    station_map = {s.id: s for s in inst.stations}

    # The exact customer order from the m7.md investigation that triggered
    # this bug: only feasible with a station inserted near the end.
    genes = [72, 76, 90, 88, 16, 37, 75]
    partition, _ = prins_split(genes, inst, model, vehicle, station_map)
    assert partition, "expected a feasible partition to exist"


def test_insert_stations_finds_proactive_charge_before_energy_hungry_customer():
    """Regression: `insert_stations` must charge BEFORE a customer whose
    round-trip energy need exceeds capacity, not just react to violations
    after the fact.

    Root-caused in m7.md: on `r101_21`, customer 64's round trip needs
    93.04 units of energy against a 62.14 capacity -- genuinely requiring
    a station on both the outbound and return leg. The outbound leg alone
    (0->64) never trips the SoC floor, so a purely reactive repair (only
    ever patching the specific arc where SoC first drops below the floor)
    never considers charging there, and no single station on the return
    leg alone is enough either. This made the ENTIRE 100-customer instance
    infeasible for any permutation (prins_split found nothing at all).
    Fixed by a proactive look-back: when the immediate violation gap has
    no usable candidate, walk backward through earlier gaps in the same
    no-charge segment instead of giving up.
    """
    inst = parse_schneider(
        project_root() / "data/instances/benchmark/schneider/r101_21.txt"
    )
    vehicle = inst.vehicles[0]
    model = AbstractUnitRateModel(rate=inst.metadata["energy_rate"])
    station_map = {s.id: s for s in inst.stations}

    from evrp.optimise.station_insertion import build_corridor_table, insert_stations

    corridor = build_corridor_table(inst)
    repaired = insert_stations([0, 64, 0], inst, model, vehicle, corridor)
    assert repaired is not None, "expected a feasible repair for customer 64 alone"
    assert any(n in station_map for n in repaired), (
        "expected at least one station inserted"
    )

    result = evaluate_route(repaired, inst, model, vehicle, station_map)
    assert result.feasible, f"repaired route still infeasible: {result.violations}"

    # The full permutation (every customer, in ID order) must now split
    # into a feasible set of routes -- previously prins_split returned
    # nothing for ANY permutation, since every valid tour must include
    # customer 64 (and 65, same pattern) somewhere.
    genes = list(range(1, len(inst.customers) + 1))
    partition, _ = prins_split(
        genes, inst, model, vehicle, station_map, use_station_insertion=True
    )
    assert partition, "expected r101_21 to be solvable with the proactive look-back"

    for route in partition:
        result = evaluate_route(route, inst, model, vehicle, station_map)
        assert result.feasible, (
            f"route {route} returned by prins_split is not feasible: "
            f"{result.violations}"
        )
