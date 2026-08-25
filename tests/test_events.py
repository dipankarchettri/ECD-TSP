"""Event generation (docs/05 sec 5.1-5.2)."""

from __future__ import annotations

import numpy as np

from evrp.dynamic.events import (
    DisruptionRates,
    EventType,
    event_priority,
    generate_disruption_stream,
    poisson_stream,
    sample_service_overrun,
)


class TestPoissonStream:
    def test_all_times_within_horizon(self):
        rng = np.random.default_rng(1)
        times = poisson_stream(lam=2.0, T=100.0, rng=rng)
        assert all(0 <= t <= 100.0 for t in times)

    def test_zero_rate_is_not_called_but_more_events_for_higher_rate(self):
        rng1 = np.random.default_rng(1)
        rng2 = np.random.default_rng(1)
        low = poisson_stream(lam=0.1, T=1000.0, rng=rng1)
        high = poisson_stream(lam=5.0, T=1000.0, rng=rng2)
        assert len(high) > len(low)


class TestDisruptionStream:
    def test_empty_rates_produce_no_events(self):
        rng = np.random.default_rng(0)
        events = generate_disruption_stream(DisruptionRates(), horizon_s=36000, rng=rng)
        assert events == []

    def test_events_sorted_by_time(self):
        rng = np.random.default_rng(0)
        rates = DisruptionRates(new_request=2.0, breakdown=0.1, station_outage=0.2)
        events = generate_disruption_stream(
            rates, horizon_s=36000, rng=rng, n_vehicles=5, n_stations=10
        )
        times = [e.time for e in events]
        assert times == sorted(times)
        assert all(0 <= t <= 36000 for t in times)

    def test_reproducible_given_same_seed(self):
        rates = DisruptionRates(new_request=2.0, breakdown=0.1)
        events_a = generate_disruption_stream(
            rates, horizon_s=36000, rng=np.random.default_rng(42), n_vehicles=5
        )
        events_b = generate_disruption_stream(
            rates, horizon_s=36000, rng=np.random.default_rng(42), n_vehicles=5
        )
        assert [(e.type, e.time) for e in events_a] == [
            (e.type, e.time) for e in events_b
        ]

    def test_breakdown_events_have_valid_vehicle_ids(self):
        rng = np.random.default_rng(3)
        rates = DisruptionRates(breakdown=1.0)
        events = generate_disruption_stream(
            rates, horizon_s=36000, rng=rng, n_vehicles=4
        )
        assert events
        for e in events:
            assert e.type == EventType.VEHICLE_BREAKDOWN
            assert 0 <= e.payload["vehicle_id"] < 4
            assert e.payload["severity"] in ("total", "partial")


class TestEventPriority:
    def test_service_end_before_arrival_before_disruption(self):
        assert event_priority(_ev(EventType.SERVICE_END)) < event_priority(
            _ev(EventType.ARRIVAL)
        )
        assert event_priority(_ev(EventType.ARRIVAL)) < event_priority(
            _ev(EventType.NEW_REQUEST)
        )


class TestServiceOverrun:
    def test_zero_planned_time_returns_zero(self):
        rng = np.random.default_rng(0)
        assert sample_service_overrun(0.0, rng) == 0.0

    def test_positive_planned_time_returns_positive(self):
        rng = np.random.default_rng(0)
        actual = sample_service_overrun(300.0, rng)
        assert actual > 0


def _ev(t: str):
    from evrp.dynamic.events import Event

    return Event(t, 0.0, {})
