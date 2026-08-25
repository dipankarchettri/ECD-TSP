"""Discrete-event simulator.

Only the empty-queue path is implemented: with zero disruption events
(the dod=0 case), `run()` has nothing to dispatch and returns immediately.
Event dispatch to a re-optimisation policy is future work (thesis
sec:future-work item 1) -- P1-P4 don't exist yet, so there is nothing to
call even if an event were scheduled.
"""

from __future__ import annotations

import heapq

from evrp.dynamic.events import Event


class Simulator:
    def __init__(self, horizon_s: float):
        self.horizon_s = horizon_s
        self._queue: list[tuple[float, int, Event]] = []
        self.clock = 0.0

    def schedule(self, event: Event):
        heapq.heappush(self._queue, (event.time, id(event), event))

    def run(self) -> None:
        if self._queue:
            raise NotImplementedError(
                "Event dispatch is not implemented -- only the empty-queue "
                "(dod=0) path works. Re-optimisation policies P1-P4 and the "
                "rolling-horizon controller are future work."
            )
        self.clock = self.horizon_s
