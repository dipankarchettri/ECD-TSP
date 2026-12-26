"""Discrete-event simulator (docs/05 sec 5.3).

Dispatches each pre-generated disruption event to `reoptimise()`
(evrp.dynamic.reoptimise). Before each event the fleet is advanced to the event's
time (docs/05 sec 5.3's `advance_clock_to`, evrp.dynamic.rolling): stops
already served become executed, the current leg and anything inside the
commitment horizon become committed, and only the rest can be re-planned.
Positions between stops are not interpolated here -- a re-plan starts from
the last frozen node, which is all the optimiser needs.
"""

from __future__ import annotations

import heapq
import itertools
import math

from evrp.config import DynamicConfig, GAConfig, load_dynamic_config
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
        dynamic: DynamicConfig | None = None,
    ):
        self.horizon_s = horizon_s
        self._queue: list[tuple[float, int, int, Event]] = []
        self._order = itertools.count()
        self.clock = 0.0
        self.fleet = fleet
        self.policy = policy
        self.instance = instance
        self.vehicle = vehicle
        self.energy_model = energy_model
        self.stations = stations
        self.config = config
        self.seed = seed
        self.dynamic = dynamic or load_dynamic_config()
        self.outcomes: list[ReoptimiseOutcome] = []

    def schedule(self, event: Event):
        heapq.heappush(
            self._queue, (event.time, event_priority(event), next(self._order), event)
        )

    def run(self) -> None:
        while self._queue:
            t, _priority, _tiebreak, event = heapq.heappop(self._queue)
            self.clock = t
            self._advance(t, self.dynamic.commit_horizon_s)
            outcome = reoptimise(
                event, self.fleet, self.policy, self.instance, self.vehicle,
                self.energy_model, self.stations, self.config, self.seed,
                self.dynamic,
            )
            self.outcomes.append(outcome)
        self.clock = max(self.clock, self.horizon_s)
        if self.fleet is not None:
            self._advance(math.inf, 0.0)  # drive the rest of the plan

    def _advance(self, t: float, commit_horizon_s: float) -> None:
        advance_fleet(
            self.fleet, t, self.instance, self.energy_model, self.vehicle,
            self.stations, commit_horizon_s, self.dynamic.wait_first,
        )
