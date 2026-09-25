"""Fleet state — the executed / committed / planned three-way split."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum

from evrp.domain.entities import LatLon


class VehicleStatus(StrEnum):
    IDLE = "IDLE"
    IN_TRANSIT = "IN_TRANSIT"
    SERVING = "SERVING"
    CHARGING = "CHARGING"
    BROKEN = "BROKEN"


class StationStatus(StrEnum):
    AVAILABLE = "AVAILABLE"
    OUT_OF_SERVICE = "OUT_OF_SERVICE"


@dataclass
class VehicleState:
    """Per-vehicle state inside the rolling horizon.

    Invariants (asserted on every commit, docs/02 §2.6):
      1. executed is a prefix of the previous plan and never shrinks.
      2. Every customer appears in exactly one of: some vehicle's
         executed ∪ committed ∪ planned, or pending_requests, or unserved.
      3. soc_kwh ∈ [soc_min, soc_max] at every node of every executed prefix.
      4. No node in committed changes vehicle or position across re-optimisation.
    """

    vehicle_id: int
    status: VehicleStatus = VehicleStatus.IDLE
    position: LatLon | None = None
    # Departure time from, and state of charge on leaving, executed[-1] --
    # where the un-frozen part of the plan starts (docs/05 sec 5.5's
    # start_time / start_soc). Maintained by evrp.dynamic.rolling.
    free_at: float = 0.0
    soc_kwh: float = 0.0
    payload_kg: float = 0.0
    executed: list[int] = field(default_factory=list)
    committed: list[int] = field(default_factory=list)
    planned: list[int] = field(default_factory=list)


@dataclass
class FleetState:
    """Snapshot of the entire fleet at a clock time."""

    clock: float
    vehicles: dict[int, VehicleState] = field(default_factory=dict)
    pending_requests: list = field(default_factory=list)
    station_status: dict[int, StationStatus] = field(default_factory=dict)
    # CUSTOMER_CANCEL removes a customer from every plan without serving it --
    # invariant 2 (docs/02 sec 2.6) still requires it accounted for somewhere,
    # so it moves here rather than vanishing (docs/05 sec 5.7 check 1,
    # conservation: served + rejected + unserved_at_horizon = all customers).
    cancelled: list = field(default_factory=list)
