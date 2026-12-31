"""Search budgets on the wall clock or in processor time."""

from __future__ import annotations

import time

import pytest

from evrp import clock


@pytest.fixture(autouse=True)
def _wall_afterwards():
    yield
    clock.use("wall")


def test_processor_time_stands_still_while_others_run():
    clock.use("cpu")
    t0 = clock.now()
    time.sleep(0.2)
    assert clock.now() - t0 < 0.1
    clock.use("wall")
    t0 = clock.now()
    time.sleep(0.2)
    assert clock.now() - t0 >= 0.2


def test_unknown_clock_is_refused():
    with pytest.raises(KeyError):
        clock.use("sundial")
