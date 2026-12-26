"""Station insertion with min-detour. Repair operator from docs/04 §4.5."""

from __future__ import annotations

import numpy as np

from evrp.domain.entities import Arc, Instance, Station, Vehicle
from evrp.model.energy import EnergyModel, PhysicsModel
from evrp.optimise.evaluator import energy_to_next_charge_stop
from evrp.optimise.lp_charging import solve_charging_lp
from evrp.optimise.types import Node, VehicleSpec


def build_corridor_table(
    instance: Instance,
    delta: float = 0.6,
) -> list[list[list[int]]]:
    """Precompute station corridor: for each (i,j), stations f where
    d(i,f)+d(f,j) <= (1+delta)*d(i,j).

    delta was 0.4 by default; raised to 0.6 after confirming on `c101C5`
    that the true optimum needs a station (id 8, right after the depot)
    that only appears in the corridor at delta >= ~0.57 -- with the
    tighter default, that placement was structurally unreachable no
    matter how the repair operator searched, since a candidate excluded
    from the corridor table never gets tried at all (see m7.md's
    twenty-second finding, combined with the retry-with-exclusion fix in
    split.py -- both were needed together to reach this exact route).

    O(N^2 * |stations|).  Build once per instance.
    """
    dist = instance.distance_m
    station_ids = [s.id for s in instance.stations]
    n = len(dist)
    corridor: list[list[list[int]]] = [[[] for _ in range(n)] for _ in range(n)]
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            direct = dist[i, j]
            if direct <= 0:
                continue
            cutoff = (1.0 + delta) * direct
            corridor[i][j] = [
                sid for sid in station_ids if dist[i, sid] + dist[sid, j] <= cutoff
            ]
    return corridor


def insert_stations(
    route_nodes: list[int],
    instance: Instance,
    energy_model: EnergyModel,
    vehicle: Vehicle,
    corridor: list[list[list[int]]],
    scorer: str = "min_detour",
    max_insertions: int = 5,
    seed_failed_at: dict[int, frozenset[int]] | None = None,
) -> list[int] | None:
    """Walk route simulating SoC. At first floor violation, insert the best
    reachable station from the corridor table. Return modified route or None
    if no station is reachable.

    Solomon instances (no stations) return route unchanged.

    seed_failed_at: pre-seeds the per-departure-node exclusion set (see
    `failed_at` below) instead of starting empty. Lets a caller retry with
    a specific (departure node, station) choice ruled out after this
    function's own choice there (min-detour, which only ever considers
    immediate detour distance) turns out to cause an infeasibility this
    function can't see itself -- SoC is the only thing this function's own
    simulation checks; a downstream time-window violation is only visible
    to the caller's own evaluate_route check after the fact. Keyed by
    departure node (not blanket-excluding a station everywhere) because
    the *same* station is often the right choice at a DIFFERENT departure
    point in the same route -- confirmed directly on `c101C5`: the correct
    solution uses station 6 (matching this function's own first attempt)
    between customers 1 and 4, and ALSO needs station 8 between the depot
    and customer 5 -- excluding station 6 everywhere (rather than just at
    the one departure point that was wrong) makes the route entirely
    unreachable instead of fixing it (see m7.md's twenty-second finding).
    """
    if len(instance.stations) == 0:
        return list(route_nodes)

    if instance.elevation_m is None and isinstance(energy_model, PhysicsModel):
        raise ValueError(
            "PhysicsModel requires elevation data; instance has elevation_m=None. "
            "Use ConstantRateModel or load an instance with terrain."
        )

    stations = {s.id: s for s in instance.stations}
    dist = instance.distance_m
    dur = instance.duration_s
    elev = instance.elevation_m
    temp_c = 22.0  # benchmark instances have no temperature data

    soc_min_kwh = vehicle.soc_min_frac * vehicle.capacity_kwh
    soc_max_kwh = vehicle.soc_max_frac * vehicle.capacity_kwh

    route = list(route_nodes)
    # Stations already tried, keyed by the violation's departure node
    # (violation_prev), that did NOT resolve the violation there. Without
    # this, a station that happens to add near-zero detour (e.g. one
    # co-located with the depot, or with any node already on the route)
    # always wins under min_detour scoring regardless of whether it can
    # actually charge the vehicle -- inserting it right before an arc that
    # already exceeds capacity doesn't help if SoC hasn't dropped by the
    # time the vehicle reaches it, so the same station gets re-picked and
    # re-inserted every retry, burning the whole max_insertions budget on
    # duplicates that were never going to work. Keying by violation_prev
    # (not globally) matters: violation_prev stays the same across retries
    # when a fix genuinely fails (the vehicle is still stuck leaving the
    # same node), but a station ruled out for one departure point may still
    # be exactly the right choice for a different one later in a longer
    # route -- excluding it everywhere would be overcorrecting.
    failed_at: dict[int, set[int]] = {
        node: set(excl) for node, excl in (seed_failed_at or {}).items()
    }

    for _ in range(max_insertions):
        soc_kwh = vehicle.soc_init_frac * vehicle.capacity_kwh
        payload_kg = 0.0
        violation_pos = None
        violation_prev = None
        violation_next = None

        for pos in range(1, len(route)):
            prev = route[pos - 1]
            curr = route[pos]
            if instance.elevation_delta_m is not None:
                arc_elev = float(instance.elevation_delta_m[prev, curr])
            elif elev is not None:
                arc_elev = float(elev[curr] - elev[prev])
            else:
                arc_elev = 0.0
            energy = energy_model.arc_energy(
                Arc(
                    prev,
                    curr,
                    float(dist[prev, curr]),
                    float(dur[prev, curr]),
                    arc_elev,
                ),
                payload_kg,
                temp_c,
            )
            soc_kwh -= energy

            reserve = vehicle.home_reserve_kwh if curr == 0 else 0.0
            if soc_kwh < soc_min_kwh + reserve - 1e-9:
                violation_pos = pos
                violation_prev = prev
                violation_next = curr
                soc_at_departure = soc_kwh + energy
                payload_at_departure = payload_kg
                break

            if curr in stations:
                # Charge enough to reach the NEXT station or the depot,
                # not just enough for the immediate next arc. A myopic
                # "just enough for the next arc" charge amount here (what
                # this used to compute) under-charges whenever two or more
                # ordinary arcs follow before another charging opportunity
                # -- so even after placing a station at the exact position
                # an exact solver would choose, this walk still finds a
                # "violation" further down the route, and tries to fix
                # that by stacking a SECOND, redundant station instead of
                # recognizing the first one already resolved everything.
                # Confirmed as the actual root cause of `insert_stations`
                # returning None (route judged unfixable) on MILP-proven-
                # feasible routes at the c101C5/r105C5 scale (m7.md's
                # twentieth finding). Charging unconditionally to soc_max
                # ("full") fixes this too but overshoots whenever less
                # would do, costing unnecessary charging time that can
                # blow a downstream time window the correct, minimal
                # amount would not have (confirmed directly: it broke
                # r101_21's proactive-lookback repair, which needs tight
                # timing). `energy_to_next_charge_stop` computes the
                # actual minimum needed.
                needed = energy_to_next_charge_stop(
                    route, pos, instance, energy_model, payload_kg, stations, temp_c,
                    vehicle.home_reserve_kwh,
                )
                shortfall = needed - (soc_kwh - soc_min_kwh)
                charge = max(0.0, min(soc_max_kwh - soc_kwh, shortfall))
                soc_kwh += charge
            else:
                customer = instance.customers[curr - 1]
                payload_kg += customer.demand_kg

        if violation_pos is None:
            break  # route feasible

        def _gap_candidates(
            gap_prev: int, gap_next: int, available_soc: float | None = None,
        ) -> list[int]:
            excluded = failed_at.get(gap_prev, set())
            result = [
                c for c in corridor[gap_prev][gap_next]
                if c not in excluded
                # A candidate co-located with either endpoint (zero distance)
                # provides no real charging opportunity distinct from just
                # being at that endpoint -- charging there doesn't reduce the
                # energy needed to reach it, and if the endpoint is the final
                # depot arrival there's no further travel to fund either. Found
                # via routes ending "..., X, depot_colocated_station, 0)" that
                # made downstream LP evaluation behave degenerately (a
                # zero-distance, zero-duration final arc into a wide-open-
                # window node) -- excluding these at the source avoids
                # producing them at all, rather than special-casing every
                # downstream consumer of a route for a stop that was never
                # logistically meaningful.
                and dist[gap_prev, c] > 1e-9
                and dist[c, gap_next] > 1e-9
            ]
            if available_soc is None:
                return result
            # Reachability: a candidate min-detour scoring likes can still
            # be physically unreachable -- arriving there costs MORE energy
            # than remains at gap_prev, which just relocates the violation
            # to the arc into the candidate itself instead of fixing
            # anything. `_pick_station` has no visibility into this (it
            # only scores by detour distance), so filter it out here
            # instead. Confirmed directly on c101C5 once the corridor was
            # widened (m7.md's twenty-third finding): min-detour picked
            # station 7 at the arc into the depot even though reaching 7
            # from that point alone required more energy than was left,
            # producing a self-inflicted second violation and a wasted
            # duplicate insertion.
            reachable = []
            for c in result:
                if instance.elevation_delta_m is not None:
                    c_elev = float(instance.elevation_delta_m[gap_prev, c])
                elif elev is not None:
                    c_elev = float(elev[c] - elev[gap_prev])
                else:
                    c_elev = 0.0
                needed = energy_model.arc_energy(
                    Arc(
                        gap_prev, c,
                        float(dist[gap_prev, c]), float(dur[gap_prev, c]), c_elev,
                    ),
                    payload_at_departure, temp_c,
                )
                if available_soc - needed >= soc_min_kwh:
                    reachable.append(c)
            return reachable

        candidates = _gap_candidates(violation_prev, violation_next, soc_at_departure)
        if candidates:
            best = _pick_station(
                violation_prev, violation_next, candidates, dist, stations, scorer
            )
            failed_at.setdefault(violation_prev, set()).add(best)
            route.insert(violation_pos, best)
            continue

        # Immediate gap exhausted -- proactive look-back. A purely reactive
        # repair (only ever patching the specific arc that first drops SoC
        # below the floor) cannot fix a route where a single customer's
        # round-trip energy need exceeds capacity: the outbound leg alone
        # never trips a violation, so the algorithm never considers
        # charging before that customer, and it can starve indefinitely on
        # the return leg with no reachable station there either (see
        # m7.md's r101_21/rc101_21 finding -- customers needing a station
        # on BOTH the outbound and return leg). Fix: walk backward through
        # every earlier gap since the last charge point (a station, or the
        # depot at the start of this route) and try inserting a station on
        # one of THOSE arcs instead -- proactively, before the violation
        # would otherwise occur.
        segment_start = 1
        for k in range(violation_pos - 1, 0, -1):
            if route[k] in stations:
                segment_start = k + 1
                break

        found = False
        for k in range(violation_pos - 1, segment_start - 1, -1):
            gap_prev, gap_next = route[k - 1], route[k]
            gap_candidates = _gap_candidates(gap_prev, gap_next)
            if gap_candidates:
                best = _pick_station(
                    gap_prev, gap_next, gap_candidates, dist, stations, scorer
                )
                failed_at.setdefault(gap_prev, set()).add(best)
                route.insert(k, best)
                found = True
                break

        if not found:
            return None  # unfixable -- exhausted every candidate in this segment

    return route


def _pick_station(
    prev: int,
    next_node: int,
    candidates: list[int],
    dist: np.ndarray,
    stations: dict[int, Station],
    scorer: str,
) -> int:
    """Pick the best station from candidates using the active scorer."""
    if scorer == "min_detour":
        return min(
            candidates,
            key=lambda s: dist[prev, s] + dist[s, next_node] - dist[prev, next_node],
        )
    if scorer == "power_aware":
        return min(
            candidates,
            key=lambda s: (
                (dist[prev, s] + dist[s, next_node] - dist[prev, next_node])
                / max(stations[s].power_kw, 1e-9)
            ),
        )
    if scorer == "cheapest":
        # RQ1 config A2 (docs/08 sec 8.2, E3): greedy detour-feasible
        # insertion, but among reachable candidates prefer the cheapest
        # price per kWh rather than the least detour.
        return min(candidates, key=lambda s: stations[s].price)
    if scorer == "dual_guided":
        raise ValueError(
            "dual_guided uses insert_stations_dual_guided directly, "
            "not _pick_station"
        )
    raise ValueError(f"unknown station scorer: {scorer}")


def insert_stations_dual_guided(
    route_nodes: list[int],
    instance: Instance,
    energy_model: EnergyModel,
    vehicle: Vehicle,
    stations: dict[int, Station],
    max_insertions: int = 10,
) -> list[int] | None:
    """Dual-guided station insertion.

    Run LP on the route, find the node with maximum lambda_soc (marginal value
    of energy), and insert the best-feasible station there. Iterate up to
    max_insertions times.

    Uses the corridor table (built internally) to find reachable stations.
    """
    if not instance.stations:
        return list(route_nodes)

    route = list(route_nodes)
    corridor = build_corridor_table(instance)

    for _ in range(max_insertions):
        nodes = _route_to_lp_nodes(route, instance, stations)
        arc_energy, arc_time = _route_arc_arrays(route, instance, energy_model)

        lp_result = solve_charging_lp(
            nodes, arc_energy, arc_time, VehicleSpec.from_vehicle(vehicle))

        if not lp_result.feasible:
            return None  # energy-infeasible, can't repair

        lam = lp_result.lambda_soc
        if lam.max() < 1e-6:
            break  # no meaningful scarcity, route is feasible

        # Find node with maximum dual and insert a station before it
        max_idx = int(np.argmax(lam))
        if max_idx == 0:
            insert_pos = 1
        else:
            insert_pos = max_idx

        prev_node = route[insert_pos - 1]
        next_node = route[insert_pos]

        candidates = corridor[prev_node][next_node]
        if not candidates:
            return None

        dist = instance.distance_m
        best = min(
            candidates,
            key=lambda s: dist[prev_node, s] + dist[s, next_node]
                          - dist[prev_node, next_node],
        )
        route.insert(insert_pos, best)

    return route


# ------------------------------------------------------------------ #
# Private helpers used by insert_stations_dual_guided
# ------------------------------------------------------------------ #


def _route_to_lp_nodes(
    route: list[int],
    instance: Instance,
    stations: dict[int, Station],
) -> list[Node]:
    """Minimal route → LP Node conversion (avoids circular imports)."""
    from evrp.optimise.evaluator import _node_from_route
    return _node_from_route(route, instance, stations)


def _route_arc_arrays(
    route: list[int],
    instance: Instance,
    energy_model: EnergyModel,
) -> tuple[np.ndarray, np.ndarray]:
    """Minimal arc array builder."""
    from evrp.optimise.evaluator import _build_arc_arrays
    return _build_arc_arrays(route, instance, energy_model)
