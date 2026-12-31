"""The clock search budgets are measured on.

"wall" is what a dispatcher waits for and the default. "cpu" counts only the
time this process really computes: the same on an idle machine, but on a shared
one other programs cannot take search away from an experiment (docs/11).
One setting per process, made before any search starts.
"""

from __future__ import annotations

import time

_CLOCKS = {"wall": time.perf_counter, "cpu": time.process_time}
_clock = _CLOCKS["wall"]


def use(name: str) -> None:
    global _clock
    _clock = _CLOCKS[name]


def now() -> float:
    """Seconds; only differences mean anything."""
    return _clock()


__all__ = ["now", "use"]
