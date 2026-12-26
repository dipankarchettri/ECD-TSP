"""Solution output types: CostBreakdown, Route, Solution."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class CostBreakdown:
    """Cost components — never a bare float.

    All components in currency units. penalty splits into three independently
    adapted weights (docs/04 §4.6). stability is the churn term from
    docs/03 §3.7, default 0.0 for static problems.
    """

    distance: float = 0.0
    energy: float = 0.0
    time: float = 0.0
    vehicle: float = 0.0
    battery: float = 0.0
    penalty_tw: float = 0.0
    penalty_soc: float = 0.0
    penalty_capacity: float = 0.0
    penalty_unserved: float = 0.0  # customers a fleet cap leaves out
    stability: float = 0.0

    @property
    def penalty(self) -> float:
        return (
            self.penalty_tw + self.penalty_soc + self.penalty_capacity
            + self.penalty_unserved
        )

    @property
    def total(self) -> float:
        return (
            self.distance
            + self.energy
            + self.time
            + self.vehicle
            + self.battery
            + self.penalty
            + self.stability
        )


@dataclass
class Route:
    """One vehicle's planned route.

    charge_kwh is keyed by POSITION in self.nodes (not node ID).  A route can
    visit the same station twice; each visit gets its own entry.
    """

    vehicle_id: int
    nodes: list[int]
    charge_kwh: dict[int, float] = field(default_factory=dict)
    arrival: list[float] = field(default_factory=list)
    soc_arrival: list[float] = field(default_factory=list)


@dataclass
class Solution:
    """Complete solution for an instance."""

    routes: list[Route]
    unserved: list[int]
    cost: CostBreakdown
