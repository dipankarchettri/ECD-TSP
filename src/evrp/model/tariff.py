"""Tariff types — time-of-use price slabs."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class TariffPeriod:
    """One time-of-use price slab, in seconds from horizon start."""

    start_s: float
    end_s: float
    price_per_kwh: float


def build_tariff_callable(periods: list[TariffPeriod]) -> callable:
    """Return a (station_id, time_s) -> price callable from a flat period list.

    Ignores station_id (uniform tariff).  Per-station tariffs are a thin
    extension: store a dict of period lists keyed by station.
    """

    def tariff(station_id: int, time_s: float) -> float:
        for p in periods:
            if p.start_s <= time_s < p.end_s:
                return p.price_per_kwh
        # fallback: last period (route runs past final window)
        return periods[-1].price_per_kwh if periods else 0.0

    return tariff
