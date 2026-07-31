"""Module contracts — all interfaces defined as Protocol classes.

Replace any implementation without touching the rest of the system.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from evrp.domain.entities import Arc, LatLon, Station, Vehicle
from evrp.domain.solution import CostBreakdown
from evrp.domain.state import FleetState

# --------------------------------------------------------------------------- #
# Supporting types
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class Geometry:
    """Polyline for visualisation."""

    points: list[LatLon]


@dataclass(frozen=True)
class TariffPeriod:
    """One time-of-use price slab (seconds from horizon start)."""

    start_s: float
    end_s: float
    price_per_kwh: float


@dataclass(frozen=True)
class Context:
    """Everything the evaluator needs for one route."""

    vehicle: Vehicle
    energy_model: EnergyModel  # type: ignore[name-defined]
    stations: dict[int, Station]
    tariff: callable | None = None


@dataclass(frozen=True)
class Evaluation:
    """Result of evaluating a route."""

    cost: CostBreakdown
    feasible: bool
    soc_arrival: list[float]
    duals: dict[int, float]
    charge_kwh: dict[int, float]


@dataclass
class Event:
    """Disruption event. Subclassed for each kind."""

    type: str
    time: float
    payload: dict


# --------------------------------------------------------------------------- #
# Protocols
# --------------------------------------------------------------------------- #


class RoutingProvider(Protocol):
    def matrix(self, coords: list[LatLon]) -> tuple:
        """Return (distance_m, duration_s) matrices. MUST be cached."""

    def path(self, a: LatLon, b: LatLon) -> Geometry:
        """Polyline for visualisation + elevation sampling."""


class EnergyModel(Protocol):
    def arc_energy(self, arc: Arc, payload_kg: float, temp_c: float) -> float:
        """kWh consumed. May be negative on downhill (regeneration)."""


class Evaluator(Protocol):
    def evaluate(self, routes: list[list[int]], ctx: Context) -> list[Evaluation]:
        """Runs station insertion + LP. Returns one Evaluation per route."""


class DisruptionSource(Protocol):
    def next_event(self, t_now: float, state: FleetState) -> Event | None:
        """Return next event at or after t_now, or None."""


class ReoptimisationPolicy(Protocol):
    def scope(self, event: Event, state: FleetState) -> set[int]:
        """Which vehicle IDs to re-plan."""

    def freeze_horizon(self, state: FleetState) -> float:
        """Seconds into future that are committed (cannot change)."""

    def budget_seconds(self, event: Event) -> float:
        """CPU-time budget for the re-optimisation run."""
