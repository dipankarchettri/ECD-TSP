"""What has changed on the road since the plan was made (docs/05 sec 5.1).

`Conditions` holds the slow stretches (a traffic surge in an area, a van
limping after a partial breakdown) and the station closures in force. The
route evaluator asks it how long a leg takes and when a station can be used;
the instance itself, with its base travel times, never changes.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Slowdown:
    """Legs take `factor` times as long between start_s and end_s.

    nodes: applies to legs with an end in this set (None: everywhere).
    vehicle_id: applies to this vehicle only (None: to all).
    """

    start_s: float
    end_s: float
    factor: float
    nodes: frozenset[int] | None = None
    vehicle_id: int | None = None


@dataclass(frozen=True)
class Conditions:
    slowdowns: tuple[Slowdown, ...] = ()
    # station id -> (closed from, open again)
    closures: Mapping[int, tuple[float, float]] = field(default_factory=dict)

    def for_vehicle(self, vehicle_id: int) -> Conditions:
        return Conditions(
            tuple(s for s in self.slowdowns if s.vehicle_id in (None, vehicle_id)),
            self.closures,
        )

    def travel_time(self, a: int, b: int, depart_s: float, duration: float) -> float:
        """Duration of the leg a -> b when left at depart_s. A leg that is
        only partly inside a slow period is only partly slowed, so leaving
        later never means arriving earlier."""
        active = [
            s for s in self.slowdowns
            if s.end_s > depart_s and (s.nodes is None or a in s.nodes or b in s.nodes)
        ]
        if not active or duration <= 0.0:
            return duration
        t, left = depart_s, duration
        edges = {x for s in active for x in (s.start_s, s.end_s) if x > depart_s}
        for edge in [*sorted(edges), math.inf]:
            factor = math.prod(
                s.factor for s in active if s.start_s <= t < s.end_s)
            if left * factor <= edge - t:
                return t + left * factor - depart_s
            left -= (edge - t) / factor
            t = edge
        raise AssertionError("unreachable: the last period never ends")

    def usable_from(self, station_id: int, t: float) -> float:
        """Earliest time from t on at which charging can start. A charge that
        began before the closure is finished: only new ones wait."""
        start, end = self.closures.get(station_id, (0.0, 0.0))
        return end if start <= t < end else t

    def close_station(
        self, station_id: int, start_s: float, end_s: float,
    ) -> Conditions:
        old = self.closures.get(station_id)
        if old is not None and start_s <= old[1]:  # still closed: extend
            start_s, end_s = old[0], max(old[1], end_s)
        return Conditions(
            self.slowdowns, {**self.closures, station_id: (start_s, end_s)})

    def slow_down(self, slowdown: Slowdown) -> Conditions:
        return Conditions((*self.slowdowns, slowdown), self.closures)
