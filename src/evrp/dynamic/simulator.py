"""Discrete-event simulator (docs/05 sec 5.3).

Dispatches each pre-generated disruption event to `reoptimise()`
(evrp.dynamic.reoptimise, P1-scope only -- see its module docstring for
what's covered and what's deferred). No position/SoC interpolation between
events (docs/05 sec 5.3's `advance_clock_to`) -- this milestone tracks the
executed/committed/planned split structurally, not a continuous vehicle
position, so there is nothing to interpolate yet; `self.clock` only
advances to each event's own timestamp.
"""

from __future__ import annotations

import heapq

from evrp.config import GAConfig
from evrp.domain.entities import Instance, Vehicle
from evrp.dynamic.events import Event, event_priority
from evrp.dynamic.fleet_manager import FleetManager
from evrp.dynamic.reoptimise import ReoptimiseOutcome, reoptimise
from evrp.model.energy import EnergyModel


class Simulator:
    def __init__(
        self,
        horizon_s: float,
        fleet: FleetManager | None = None,
        policy=None,
        instance: Instance | None = None,
        vehicle: Vehicle | None = None,
        energy_model: EnergyModel | None = None,
        stations: dict[int, object] | None = None,
        config: GAConfig | None = None,
        seed: int = 42,
    ):
        self.horizon_s = horizon_s
        self._queue: list[tuple[float, int, int, Event]] = []
        self.clock = 0.0
        self.fleet = fleet
        self.policy = policy
        self.instance = instance
        self.vehicle = vehicle
        self.energy_model = energy_model
        self.stations = stations
        self.config = config
        self.seed = seed
        self.outcomes: list[ReoptimiseOutcome] = []

    def schedule(self, event: Event):
        heapq.heappush(
            self._queue, (event.time, event_priority(event), id(event), event)
        )

    def run(self) -> None:
        while self._queue:
            t, _priority, _tiebreak, event = heapq.heappop(self._queue)
            self.clock = t
            outcome = reoptimise(
                event, self.fleet, self.policy, self.instance, self.vehicle,
                self.energy_model, self.stations, self.config, self.seed,
            )
            self.outcomes.append(outcome)
        self.clock = max(self.clock, self.horizon_s)
