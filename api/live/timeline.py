"""Per-vehicle timeline: real-road polyline + position interpolation.

docs/05 sec 5.3: "use the actual OSRM polyline, not a straight line --
it matters for credibility." Position between stops is linear
interpolation along the *real* fetched geometry, not the straight-line
depot-to-customer chord. Stop timing (arrival/departure) uses the same
simplified cumulative duration-and-service-time walk already established
in evrp.dynamic.stability's churn_time (arc duration + service time,
ignoring time-window waiting) -- a documented approximation, not the
LP's exact wait-aware schedule, kept consistent with that precedent
rather than inventing a second approximation.
"""

from __future__ import annotations

import bisect
import math
from dataclasses import dataclass, field

from api.osrm import fetch_route_geometry
from evrp.domain.entities import Instance


def _haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6_371_000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    d_lat = math.radians(lat2 - lat1)
    d_lon = math.radians(lon2 - lon1)
    h = (
        math.sin(d_lat / 2) ** 2
        + math.cos(p1) * math.cos(p2) * math.sin(d_lon / 2) ** 2
    )
    return 2 * r * math.asin(math.sqrt(h))


@dataclass
class Stop:
    node_id: int
    kind: str  # "position" | "customer" | "station" | "depot"
    lat: float
    lon: float
    arrival_s: float
    departure_s: float


@dataclass
class _Leg:
    points: list[tuple[float, float]]  # (lat, lon), real road geometry
    cum_dist_m: list[float]  # same length as points, cum_dist_m[0] == 0.0
    depart_s: float
    arrive_s: float


@dataclass
class VehicleTimeline:
    vehicle_id: int
    stops: list[Stop]
    legs: list[_Leg] = field(default_factory=list)

    @property
    def horizon_end_s(self) -> float:
        return self.stops[-1].departure_s if self.stops else 0.0

    def position_at(self, t_sim: float) -> tuple[float, float, str, int]:
        """Returns (lat, lon, status, current_or_next_stop_node_id).

        status is one of "waiting_at_depot", "serving", "charging",
        "in_transit". current_or_next_stop_node_id is the stop the
        vehicle is at (stationary) or heading to (in transit).
        """
        if not self.stops:
            return (0.0, 0.0, "idle", 0)

        if t_sim <= self.stops[0].arrival_s:
            s = self.stops[0]
            return (s.lat, s.lon, "waiting_at_depot", s.node_id)

        for i, s in enumerate(self.stops):
            if s.arrival_s <= t_sim <= s.departure_s:
                status = "charging" if s.kind == "station" else "serving"
                return (s.lat, s.lon, status, s.node_id)
            if i + 1 < len(self.stops):
                nxt = self.stops[i + 1]
                if s.departure_s <= t_sim <= nxt.arrival_s:
                    leg = self.legs[i]
                    span = nxt.arrival_s - s.departure_s
                    frac = 0.0 if span <= 0 else (t_sim - s.departure_s) / span
                    frac = min(max(frac, 0.0), 1.0)
                    target_dist = frac * leg.cum_dist_m[-1]
                    idx = bisect.bisect_left(leg.cum_dist_m, target_dist)
                    idx = min(idx, len(leg.points) - 1)
                    lat, lon = leg.points[idx]
                    return (lat, lon, "in_transit", nxt.node_id)

        last = self.stops[-1]
        return (last.lat, last.lon, "done", last.node_id)


def build_vehicle_timeline(
    vehicle_id: int,
    route: list[int],
    instance: Instance,
    depot_start_s: float,
    service_times: dict[int, float],
) -> VehicleTimeline:
    """Build a timeline from a route (full node sequence, position/depot
    at both ends) using the instance's duration matrix for stop timing and
    real OSRM geometry for the visual line between consecutive stops.
    """

    def _coords(node_id: int) -> tuple[float, float]:
        n_c = len(instance.customers)
        if node_id == 0 or node_id > n_c + len(instance.stations):
            c = instance.depot.coords
        elif node_id <= n_c:
            c = instance.customers_by_id(node_id).coords
        else:
            c = instance.stations_by_id(node_id).coords
        return (c.lat, c.lon)

    def _kind(node_id: int, position: int) -> str:
        n_c = len(instance.customers)
        if node_id == 0:
            return "depot"
        if node_id <= n_c:
            return "customer"
        return "station"

    stops: list[Stop] = []
    t = depot_start_s
    for i, node_id in enumerate(route):
        lat, lon = _coords(node_id)
        if i == 0:
            arrival = t
        else:
            prev = route[i - 1]
            arc_dur = float(instance.duration_s[prev, node_id])
            arrival = t + arc_dur
        service = service_times.get(node_id, 0.0)
        departure = arrival + service
        stops.append(Stop(node_id, _kind(node_id, i), lat, lon, arrival, departure))
        t = departure

    legs: list[_Leg] = []
    for i in range(len(route) - 1):
        a, b = route[i], route[i + 1]
        lat_a, lon_a = _coords(a)
        lat_b, lon_b = _coords(b)
        try:
            geo = fetch_route_geometry([(lon_a, lat_a), (lon_b, lat_b)])
            raw_points = [(pt[1], pt[0]) for pt in geo["coordinates"]]  # -> (lat, lon)
        except Exception:
            raw_points = [(lat_a, lon_a), (lat_b, lon_b)]

        cum = [0.0]
        for j in range(1, len(raw_points)):
            d = _haversine_m(*raw_points[j - 1], *raw_points[j])
            cum.append(cum[-1] + d)

        legs.append(_Leg(
            points=raw_points, cum_dist_m=cum,
            depart_s=stops[i].departure_s, arrive_s=stops[i + 1].arrival_s,
        ))

    return VehicleTimeline(vehicle_id=vehicle_id, stops=stops, legs=legs)
