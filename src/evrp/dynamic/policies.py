"""Re-optimisation scope policies (docs/05 sec 5.4 knob 2).

Each policy binds to a specific `Instance` snapshot at construction (for
node coordinates / distances), matching the `ReoptimisationPolicy`
Protocol's `scope(event, state)` / `freeze_horizon(state)` /
`budget_seconds(event)` signatures exactly.

Simplifications, stated rather than hidden: `SERVICE_OVERRUN`'s affected
set does not check "downstream lateness exceeds a threshold" (docs/05
sec 5.4) since that needs full ETA propagation under the current plan,
which the simulator does not yet model end-to-end; it always returns the
overrunning vehicle. `TRAFFIC_SURGE`'s affected set approximates "any
planned arc intersects the box" (docs/05 sec 5.4) as "any planned node
falls inside the box", which is a defensible over-approximation, not an
exact intersection test.
"""

from __future__ import annotations

import math

from evrp.config import DynamicConfig, load_dynamic_config
from evrp.domain.entities import Instance
from evrp.domain.state import FleetState, VehicleStatus
from evrp.dynamic.events import Event, EventType


def _node_coords(instance: Instance, node_id: int):
    if node_id == 0:
        return instance.depot.coords
    n_c = len(instance.customers)
    if node_id <= n_c:
        return instance.customers_by_id(node_id).coords
    return instance.stations_by_id(node_id).coords


def affected_vehicles(event: Event, state: FleetState, instance: Instance) -> set[int]:
    """docs/05 sec 5.4 "Defining affected"."""
    if event.type == EventType.VEHICLE_BREAKDOWN:
        return {event.payload["vehicle_id"]}

    if event.type == EventType.NEW_REQUEST:
        return set()  # scope chosen by insertion-cost proximity, in scope()

    if event.type == EventType.STATION_OUTAGE:
        station_node_id = 1 + len(instance.customers) + event.payload["station_idx"]
        return {
            vid
            for vid, vs in state.vehicles.items()
            if station_node_id in vs.planned
        }

    if event.type == EventType.TRAFFIC_SURGE:
        box = event.payload.get("bbox")
        if box is None:
            return set(state.vehicles.keys())
        min_lat, min_lon, max_lat, max_lon = box
        affected = set()
        for vid, vs in state.vehicles.items():
            for node in vs.planned:
                c = _node_coords(instance, node)
                if min_lat <= c.lat <= max_lat and min_lon <= c.lon <= max_lon:
                    affected.add(vid)
                    break
        return affected

    if event.type == EventType.SERVICE_OVERRUN:
        return {event.payload["vehicle_id"]}

    if event.type == EventType.CUSTOMER_CANCEL:
        customer_id = event.payload["customer_id"]
        return {
            vid for vid, vs in state.vehicles.items() if customer_id in vs.planned
        }

    return set()


def _route_centroid(instance: Instance, planned: list[int]):
    if not planned:
        return instance.depot.coords
    lats = [_node_coords(instance, n).lat for n in planned]
    lons = [_node_coords(instance, n).lon for n in planned]
    from evrp.domain.entities import LatLon

    return LatLon(lat=sum(lats) / len(lats), lon=sum(lons) / len(lons))


def _haversine_km(a, b) -> float:
    r = 6371.0
    lat1, lon1, lat2, lon2 = map(math.radians, [a.lat, a.lon, b.lat, b.lon])
    dlat, dlon = lat2 - lat1, lon2 - lon1
    h = (
        math.sin(dlat / 2) ** 2
        + math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2) ** 2
    )
    return 2 * r * math.asin(math.sqrt(h))


def _event_coords(event: Event, instance: Instance):
    """Resolve an event's spatial anchor: an explicit `coords` payload, or
    (for NEW_REQUEST/CUSTOMER_CANCEL referencing an already-known customer
    -- docs/01 sec 1.2's `C_dynamic` release model, evrp.dynamic.reoptimise)
    the coords of `payload["customer_id"]`."""
    coords = event.payload.get("coords")
    if coords is not None:
        return coords
    customer_id = event.payload.get("customer_id")
    if customer_id is not None:
        return instance.customers_by_id(customer_id).coords
    return None


def _nearest_vehicle_to_request(
    event: Event, state: FleetState, instance: Instance
) -> int | None:
    coords = _event_coords(event, instance)
    if coords is None or not state.vehicles:
        return next(iter(state.vehicles), None)
    best_vid, best_dist = None, float("inf")
    for vid, vs in state.vehicles.items():
        centroid = _route_centroid(instance, vs.planned)
        d = _haversine_km(coords, centroid)
        if d < best_dist:
            best_vid, best_dist = vid, d
    return best_vid


class _BasePolicy:
    name = "BASE"

    def __init__(self, instance: Instance, dynamic: DynamicConfig | None = None):
        self.instance = instance
        self.dynamic = dynamic or load_dynamic_config()

    def freeze_horizon(self, state: FleetState) -> float:
        return self.dynamic.commit_horizon_s

    def budget_seconds(self, event: Event) -> float:
        return self.dynamic.policy_budget_s[self.name]

    def _base_scope(
        self, event: Event, state: FleetState, affected: set[int] | None,
    ) -> set[int]:
        """The vehicles the event concerns: as found by the direct response,
        or estimated from the event alone."""
        if affected is not None:
            return set(affected)
        affected = affected_vehicles(event, state, self.instance)
        if event.type == EventType.NEW_REQUEST:
            vid = _nearest_vehicle_to_request(event, state, self.instance)
            return {vid} if vid is not None else set()
        return affected


class PolicyP0(_BasePolicy):
    """No re-optimisation: cheapest feasible insertion / greedy reassignment.
    Handled by a direct insertion routine outside the GA, so scope() returns
    an empty set -- reoptimise() interprets an empty scope from P0 as "do
    not invoke the GA at all"."""

    name = "P0"

    def scope(
        self, event: Event, state: FleetState, affected: set[int] | None = None,
    ) -> set[int]:
        return set()



class PolicyP1(_BasePolicy):
    """Affected vehicle only."""

    name = "P1"

    def scope(
        self, event: Event, state: FleetState, affected: set[int] | None = None,
    ) -> set[int]:
        return self._base_scope(event, state, affected)



class PolicyP2(_BasePolicy):
    """Affected vehicle plus its k spatially closest vehicles."""

    name = "P2"

    def __init__(
        self, instance: Instance, dynamic: DynamicConfig | None = None,
        k: int | None = None,
    ):
        super().__init__(instance, dynamic)
        self.k = self.dynamic.p2_neighbours if k is None else k

    def scope(
        self, event: Event, state: FleetState, affected: set[int] | None = None,
    ) -> set[int]:
        base = self._base_scope(event, state, affected)
        if not base:
            return base
        centre = {
            vid: _route_centroid(self.instance, vs.planned)
            for vid, vs in state.vehicles.items() if vs.status != VehicleStatus.BROKEN
        }
        anchors = [centre[vid] for vid in base if vid in centre]
        if not anchors:
            return base
        ranked = sorted(
            (vid for vid in centre if vid not in base),
            key=lambda vid: min(_haversine_km(a, centre[vid]) for a in anchors),
        )
        return base | set(ranked[: self.k])



class PolicyP3(_BasePolicy):
    """All vehicles with any planned node inside radius R of the disruption."""

    name = "P3"

    def __init__(
        self, instance: Instance, dynamic: DynamicConfig | None = None,
        radius_km: float | None = None,
    ):
        super().__init__(instance, dynamic)
        self.radius_km = self.dynamic.p3_radius_km if radius_km is None else radius_km

    def scope(
        self, event: Event, state: FleetState, affected: set[int] | None = None,
    ) -> set[int]:
        base = self._base_scope(event, state, affected)
        center = _event_coords(event, self.instance)
        if center is None or not base:
            return base
        in_radius = set()
        for vid, vs in state.vehicles.items():
            for node in vs.planned:
                dist = _haversine_km(center, _node_coords(self.instance, node))
                if dist <= self.radius_km:
                    in_radius.add(vid)
                    break
        return base | in_radius



class PolicyP4(_BasePolicy):
    """Entire fleet, all non-frozen nodes."""

    name = "P4"

    def scope(
        self, event: Event, state: FleetState, affected: set[int] | None = None,
    ) -> set[int]:
        return set(state.vehicles.keys())



def build_policy(
    name: str, instance: Instance, dynamic: DynamicConfig | None = None, **kwargs,
):
    registry = {
        "P0": PolicyP0,
        "P1": PolicyP1,
        "P2": PolicyP2,
        "P3": PolicyP3,
        "P4": PolicyP4,
    }
    return registry[name](instance, dynamic, **kwargs)
