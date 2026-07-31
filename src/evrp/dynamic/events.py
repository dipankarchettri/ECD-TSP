"""Dynamic layer stubs."""

from __future__ import annotations


class Event:
    type: str = "BASE"
    time: float = 0.0
    payload: dict = None

    def __init__(self, type: str, time: float, payload: dict | None = None):
        self.type = type
        self.time = time
        self.payload = payload or {}


class EventType:
    NEW_REQUEST = "NEW_REQUEST"
    VEHICLE_BREAKDOWN = "VEHICLE_BREAKDOWN"
    STATION_OUTAGE = "STATION_OUTAGE"
    TRAFFIC_SURGE = "TRAFFIC_SURGE"
    CUSTOMER_CANCEL = "CUSTOMER_CANCEL"
    SERVICE_OVERRUN = "SERVICE_OVERRUN"


def poisson_stream(lam: float, T: float, rng) -> list[float]:
    """Homogeneous Poisson event times on [0, T]."""
    times = []
    t = 0.0
    while True:
        t += rng.exponential(1.0 / lam)
        if t > T:
            break
        times.append(t)
    return times
