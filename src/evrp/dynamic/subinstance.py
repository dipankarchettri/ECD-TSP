"""Sub-instance construction for scoped re-optimisation (docs/05 sec 5.5).

Given the full instance and a subset of customer node ids to re-plan
(a scope policy's output, plus any pending new requests), builds a valid,
renumbered `Instance` restricted to the depot, that customer subset, and
every station (station choice is never scope-restricted: any vehicle may
use any operational station). Returns the old<->new node-id maps so a
sub-instance solution's routes can be translated back into the full
instance's numbering.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from evrp.domain.entities import Customer, Depot, Instance, Station


def _node_coords(instance: Instance, node_id: int):
    if node_id == 0:
        return instance.depot.coords
    n_c = len(instance.customers)
    if node_id <= n_c:
        return instance.customers_by_id(node_id).coords
    return instance.stations_by_id(node_id).coords


@dataclass(frozen=True)
class NodeIdMap:
    """old_id <-> new_id for one sub-instance construction."""

    old_to_new: dict[int, int]
    new_to_old: dict[int, int]

    def translate_route(self, route_new_ids: list[int]) -> list[int]:
        return [self.new_to_old[n] for n in route_new_ids]

    def translate_customer_id(self, old_id: int) -> int:
        return self.old_to_new[old_id]


def build_sub_instance(
    instance: Instance,
    customer_ids: set[int],
    excluded_station_ids: set[int] | None = None,
    depot_node_id: int = 0,
    depot_tw_start_s: float | None = None,
) -> tuple[Instance, NodeIdMap]:
    """Restrict `instance` to a depot, `customer_ids`, and all stations
    not in `excluded_station_ids` (e.g. stations currently OUT_OF_SERVICE).

    Node renumbering: depot=0, customers 1..k (in the order customer_ids
    is iterated, sorted for determinism), stations k+1..k+m (original
    relative order preserved).

    `depot_node_id` and `depot_tw_start_s` support re-optimising a single
    vehicle mid-route (docs/05 sec 5.5): rather than requiring a live
    routing query for the vehicle's exact continuous position, the
    vehicle's last *executed* node (already a real node in `instance`,
    with known coordinates and precomputed matrix entries) stands in for
    its current position, and `depot_tw_start_s` overrides the depot's
    departure-window start to the current simulation time. This is a
    deliberate approximation (snapping to the last completed stop rather
    than continuous in-transit position), not a live "where is the
    vehicle right now" query.

    With an anchor, node 0 plays two roles: routes *leave* from the anchor
    but must *return* to the real depot. Split and the evaluator both close
    every route at node 0, so the matrices are made asymmetric: row 0
    holds the anchor's outgoing arcs, column 0 the arcs into the real
    depot. Without this a re-planned vehicle was costed (and routed) as if
    its day ended wherever it happened to be when the event fired.
    """
    excluded_station_ids = excluded_station_ids or set()
    old_customer_ids = sorted(customer_ids - {depot_node_id})
    old_station_ids = [
        1 + len(instance.customers) + i
        for i in range(len(instance.stations))
        if (1 + len(instance.customers) + i) not in excluded_station_ids
        and (1 + len(instance.customers) + i) != depot_node_id
    ]

    old_node_ids = [depot_node_id] + old_customer_ids + old_station_ids
    new_ids = list(range(len(old_node_ids)))
    old_to_new = dict(zip(old_node_ids, new_ids))
    new_to_old = dict(zip(new_ids, old_node_ids))
    node_map = NodeIdMap(old_to_new=old_to_new, new_to_old=new_to_old)

    depot_coords = _node_coords(instance, depot_node_id)
    new_depot = Depot(
        coords=depot_coords,
        tw_start_s=(
            depot_tw_start_s if depot_tw_start_s is not None
            else instance.depot.tw_start_s
        ),
        tw_end_s=instance.depot.tw_end_s,
    )

    new_customers = tuple(
        Customer(
            id=old_to_new[old_id],
            demand_kg=instance.customers_by_id(old_id).demand_kg,
            service_time_s=instance.customers_by_id(old_id).service_time_s,
            tw_start=instance.customers_by_id(old_id).tw_start,
            tw_end=instance.customers_by_id(old_id).tw_end,
            coords=instance.customers_by_id(old_id).coords,
        )
        for old_id in old_customer_ids
    )
    new_stations = tuple(
        Station(
            id=old_to_new[old_id],
            coords=instance.stations_by_id(old_id).coords,
            power_kw=instance.stations_by_id(old_id).power_kw,
            tw_start_s=instance.stations_by_id(old_id).tw_start_s,
            tw_end_s=instance.stations_by_id(old_id).tw_end_s,
            price=instance.stations_by_id(old_id).price,
        )
        for old_id in old_station_ids
    )

    idx = np.array(old_node_ids)
    sub_distance = instance.distance_m[np.ix_(idx, idx)].copy()
    sub_duration = instance.duration_s[np.ix_(idx, idx)].copy()
    sub_elevation = (
        instance.elevation_m[idx].copy() if instance.elevation_m is not None else None
    )
    sub_elevation_delta = (
        instance.elevation_delta_m[np.ix_(idx, idx)].copy()
        if instance.elevation_delta_m is not None
        else None
    )
    if depot_node_id != 0:
        # Arcs *into* node 0 go to the real depot (see docstring).
        sub_distance[:, 0] = instance.distance_m[idx, 0]
        sub_duration[:, 0] = instance.duration_s[idx, 0]
        if sub_elevation_delta is not None:
            sub_elevation_delta[:, 0] = instance.elevation_delta_m[idx, 0]
        elif sub_elevation is not None:
            # Node-elevation mode derives an arc's climb as elev[j] - elev[i],
            # which cannot tell the anchor from the depot at node 0 -- give
            # the sub-instance explicit deltas instead.
            sub_elevation_delta = sub_elevation[None, :] - sub_elevation[:, None]
            sub_elevation_delta[:, 0] = float(instance.elevation_m[0]) - sub_elevation
    # temperature_c is a whole-horizon hourly series (see
    # evaluator.py's evaluate_route: "hour 0 = start of horizon"), not
    # indexed by node id -- copy it through unchanged rather than slicing
    # by `idx`, which would silently misinterpret it as per-node data
    # (the same class of bug fixed in evaluate_route).
    sub_temperature = (
        instance.temperature_c.copy()
        if instance.temperature_c is not None
        else None
    )
    # If the depot's departure-window start moved (re-optimising mid-day),
    # shift the hour-of-day reference by the same amount so temperature
    # lookups stay anchored to real time-of-day rather than resetting to
    # "hour 0" at the new local horizon start.
    sub_temperature_start_hour = instance.temperature_start_hour
    if depot_tw_start_s is not None and instance.temperature_c is not None:
        shift_hours = (depot_tw_start_s - instance.depot.tw_start_s) / 3600.0
        base_hour = instance.temperature_start_hour or 0
        sub_temperature_start_hour = base_hour + shift_hours

    sub_instance = Instance(
        metadata=dict(instance.metadata),
        depot=new_depot,
        customers=new_customers,
        stations=new_stations,
        vehicles=instance.vehicles,
        distance_m=sub_distance,
        duration_s=sub_duration,
        elevation_m=sub_elevation,
        elevation_delta_m=sub_elevation_delta,
        temperature_c=sub_temperature,
        temperature_start_hour=sub_temperature_start_hour,
    )
    return sub_instance, node_map
