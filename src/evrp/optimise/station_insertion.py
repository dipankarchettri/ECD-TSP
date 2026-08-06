"""Station insertion with min-detour. Repair operator from docs/04 §4.5."""

from __future__ import annotations

import numpy as np

from evrp.domain.entities import Arc, Instance, Station, Vehicle
from evrp.model.energy import EnergyModel, PhysicsModel


def build_corridor_table(
    instance: Instance,
    delta: float = 0.4,
) -> list[list[list[int]]]:
    """Precompute station corridor: for each (i,j), stations f where
    d(i,f)+d(f,j) <= (1+delta)*d(i,j).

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
) -> list[int] | None:
    """Walk route simulating SoC. At first floor violation, insert the best
    reachable station from the corridor table. Return modified route or None
    if no station is reachable.

    Solomon instances (no stations) return route unchanged.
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

            if soc_kwh < soc_min_kwh:
                violation_pos = pos
                violation_prev = prev
                violation_next = curr
                break

            if curr in stations:
                if pos + 1 < len(route):
                    nxt = route[pos + 1]
                    if instance.elevation_delta_m is not None:
                        nxt_elev = float(instance.elevation_delta_m[curr, nxt])
                    elif elev is not None:
                        nxt_elev = float(elev[nxt] - elev[curr])
                    else:
                        nxt_elev = 0.0
                    needed = energy_model.arc_energy(
                        Arc(
                            curr,
                            nxt,
                            float(dist[curr, nxt]),
                            float(dur[curr, nxt]),
                            nxt_elev,
                        ),
                        payload_kg,
                        temp_c,
                    )
                else:
                    needed = 0.0
                charge = max(0.0, min(soc_max_kwh - soc_kwh, needed))
                soc_kwh += charge
            else:
                customer = instance.customers[curr - 1]
                payload_kg += customer.demand_kg

        if violation_pos is None:
            break  # route feasible

        candidates = corridor[violation_prev][violation_next]
        if not candidates:
            return None  # unfixable

        best = _pick_station(
            violation_prev, violation_next, candidates, dist, stations, scorer
        )
        route.insert(violation_pos, best)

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
    if scorer == "dual_guided":
        raise NotImplementedError("dual_guided scorer requires LP duals (Milestone 7)")
    raise ValueError(f"unknown station scorer: {scorer}")
