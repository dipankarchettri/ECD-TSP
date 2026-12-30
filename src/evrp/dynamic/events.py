"""Disruption events and their generation (docs/05 sec 5.1-5.2)."""

from __future__ import annotations

import math
from dataclasses import dataclass


class Event:
    type: str = "BASE"
    time: float = 0.0
    payload: dict = None

    def __init__(self, type: str, time: float, payload: dict | None = None):
        self.type = type
        self.time = time
        self.payload = payload or {}

    def __repr__(self) -> str:
        return f"Event({self.type!r}, t={self.time:.2f}, {self.payload!r})"


class EventType:
    NEW_REQUEST = "NEW_REQUEST"
    VEHICLE_BREAKDOWN = "VEHICLE_BREAKDOWN"
    STATION_OUTAGE = "STATION_OUTAGE"
    TRAFFIC_SURGE = "TRAFFIC_SURGE"
    CUSTOMER_CANCEL = "CUSTOMER_CANCEL"
    SERVICE_OVERRUN = "SERVICE_OVERRUN"
    # Nothing happened. Lets a policy re-plan anyway, to measure how much of
    # its gain is only the additional search (docs/11 sec 11.4).
    REVIEW = "REVIEW"
    SERVICE_END = "SERVICE_END"
    ARRIVAL = "ARRIVAL"


# Tie-break order for events sharing an identical timestamp
# (SERVICE_END < ARRIVAL < DISRUPTION).
_TYPE_PRIORITY = {
    EventType.SERVICE_END: 0,
    EventType.ARRIVAL: 1,
    # every disruption type shares priority 2; ties within it break by
    # insertion order (a stable sort / heap tie-break on a monotonic counter)
    EventType.NEW_REQUEST: 2,
    EventType.VEHICLE_BREAKDOWN: 2,
    EventType.STATION_OUTAGE: 2,
    EventType.TRAFFIC_SURGE: 2,
    EventType.CUSTOMER_CANCEL: 2,
    EventType.SERVICE_OVERRUN: 2,
}


def event_priority(event: Event) -> int:
    return _TYPE_PRIORITY.get(event.type, 2)


def poisson_stream(lam: float, T: float, rng) -> list[float]:
    """Homogeneous Poisson process event times on [0, T]."""
    times = []
    t = 0.0
    while True:
        t += rng.exponential(1.0 / lam)
        if t > T:
            break
        times.append(t)
    return times


def nhpp_thinning(lam_fn, lam_max: float, T: float, rng) -> list[float]:
    """Non-homogeneous Poisson process via Lewis-Shedler thinning."""
    times = []
    t = 0.0
    while True:
        t += rng.exponential(1.0 / lam_max)
        if t > T:
            break
        if rng.random() <= lam_fn(t) / lam_max:
            times.append(t)
    return times


def two_peak_rate(t_hours: float, lam_bar: float) -> float:
    """lambda(t) = lam_bar * (1 + 0.8 sin(2 pi (t - 3h) / 12h)), floored at 0."""
    value = lam_bar * (1 + 0.8 * math.sin(2 * math.pi * (t_hours - 3.0) / 12.0))
    return max(value, 0.0)


@dataclass(frozen=True)
class DisruptionRates:
    """Rates per hour, over the whole fleet (docs/05 sec 5.2 table)."""

    new_request: float = 0.0
    breakdown: float = 0.0
    station_outage: float = 0.0
    traffic_surge: float = 0.0
    customer_cancel: float = 0.0


def generate_disruption_stream(
    rates: DisruptionRates,
    horizon_s: float,
    rng,
    n_vehicles: int = 1,
    n_stations: int = 1,
) -> list[Event]:
    """Pre-generate the full disruption stream for one seed (docs/05 sec 5.2:
    "pre-generate all events per seed and store them" -- common random
    numbers across policy comparisons). Returns events sorted by time.
    """
    events: list[Event] = []

    if rates.new_request > 0:
        lam_bar = rates.new_request / 3600.0  # per second
        lam_max = lam_bar * 1.8  # peak of the two-peak profile

        def lam_fn(t_s: float) -> float:
            return two_peak_rate(t_s / 3600.0, lam_bar)

        for t in nhpp_thinning(lam_fn, lam_max, horizon_s, rng):
            events.append(Event(EventType.NEW_REQUEST, t, {}))

    if rates.breakdown > 0 and n_vehicles > 0:
        for t in poisson_stream(rates.breakdown / 3600.0, horizon_s, rng):
            vehicle_id = int(rng.integers(0, n_vehicles))
            severity = "total" if rng.random() < 0.3 else "partial"
            events.append(
                Event(
                    EventType.VEHICLE_BREAKDOWN, t,
                    {"vehicle_id": vehicle_id, "severity": severity},
                )
            )

    if rates.station_outage > 0 and n_stations > 0:
        for t in poisson_stream(rates.station_outage / 3600.0, horizon_s, rng):
            station_idx = int(rng.integers(0, n_stations))
            duration = float(rng.lognormal(mean=math.log(1800.0), sigma=0.5))
            events.append(
                Event(
                    EventType.STATION_OUTAGE, t,
                    {"station_idx": station_idx, "duration_s": duration},
                )
            )

    if rates.traffic_surge > 0:
        for t in poisson_stream(rates.traffic_surge / 3600.0, horizon_s, rng):
            multiplier = float(1.5 + rng.random())
            duration = float(rng.exponential(900.0))
            events.append(
                Event(
                    EventType.TRAFFIC_SURGE, t,
                    {"multiplier": multiplier, "duration_s": duration},
                )
            )

    if rates.customer_cancel > 0:
        for t in poisson_stream(rates.customer_cancel / 3600.0, horizon_s, rng):
            events.append(Event(EventType.CUSTOMER_CANCEL, t, {}))

    events.sort(key=lambda e: (e.time, event_priority(e)))
    return events



def sample_service_overrun(planned_service_s: float, rng, sigma: float = 0.3) -> float:
    """SERVICE_OVERRUN is sampled per visit, not Poisson (docs/05 sec 5.1):
    actual service time ~ LogNormal(mu=ln(planned), sigma). Returns the
    *actual* service time (may be less than planned -- LogNormal has
    support on all positive reals, not only overruns)."""
    if planned_service_s <= 0:
        return 0.0
    mu = math.log(planned_service_s)
    return float(rng.lognormal(mean=mu, sigma=sigma))
