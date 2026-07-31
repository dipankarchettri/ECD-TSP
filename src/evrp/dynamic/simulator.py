"""Discrete-event simulator. Stub."""

from __future__ import annotations

import heapq

from evrp.dynamic.events import Event


class Simulator:
    def __init__(self, horizon_s: float):
        self.horizon_s = horizon_s
        self._queue: list[tuple[float, int, Event]] = []

    def schedule(self, event: Event):
        heapq.heappush(self._queue, (event.time, id(event), event))

    def run(self):
        raise NotImplementedError("Simulator not yet implemented")
