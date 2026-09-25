"""Discrete-event simulator (docs/05 sec 5.3).

Dispatches each pre-generated disruption event to `reoptimise()`
(evrp.dynamic.reoptimise -- see its module docstring for what's covered and
what's deferred). Before each event the fleet is advanced to the event's
time (docs/05 sec 5.3's `advance_clock_to`, evrp.dynamic.rolling): stops
already served become executed, the current leg and anything inside the
commitment horizon become committed, and only the rest can be re-planned.
Positions between stops are not interpolated here -- a re-plan starts from
the last frozen node, which is all the optimiser needs.
"""

from __future__ import annotations

import heapq

from evrp.config import GAConfig
from evrp.domain.entities import Instance, Vehicle
from evrp.dynamic.events import Event, event_priority
from evrp.dynamic.fleet_manager import FleetManager
from evrp.dynamic.reoptimise import ReoptimiseOutcome, reoptimise
from evrp.dynamic.rolling import advance_fleet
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
        commit_horizon_s: float = 0.0,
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
        self.commit_horizon_s = commit_horizon_s
        self.outcomes: list[ReoptimiseOutcome] = []

    def schedule(self, event: Event):
        heapq.heappush(
            self._queue, (event.time, event_priority(event), id(event), event)
        )

    def run(self) -> None:
        while self._queue:
            t, _priority, _tiebreak, event = heapq.heappop(self._queue)
            self.clock = t
            advance_fleet(
                self.fleet, t, self.instance, self.energy_model, self.vehicle,
                self.stations, self.commit_horizon_s,
            )
            outcome = reoptimise(
                event, self.fleet, self.policy, self.instance, self.vehicle,
                self.energy_model, self.stations, self.config, self.seed,
            )
            self.outcomes.append(outcome)
        self.clock = max(self.clock, self.horizon_s)
