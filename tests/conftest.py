"""Benchmark and city instances are generated or downloaded, never committed
(.gitignore), so a fresh clone and CI do not have them. Tests that need a
missing one are skipped by name instead of failing. With the data in place
nothing is skipped."""

from __future__ import annotations

from pathlib import Path

import pytest

from evrp.paths import project_root

INSTANCES = project_root() / "data/instances"


def _missing_instance(exc: BaseException) -> str | None:
    if not isinstance(exc, FileNotFoundError) or exc.filename is None:
        return None
    path = (project_root() / Path(str(exc.filename))).resolve()
    return path.name if path.is_relative_to(INSTANCES.resolve()) else None


def _skip_without_data():
    try:
        return (yield)
    except FileNotFoundError as exc:
        name = _missing_instance(exc)
        if name is None:
            raise
        pytest.skip(f"instance {name} is not in this checkout")


@pytest.hookimpl(wrapper=True)
def pytest_runtest_setup(item):
    return (yield from _skip_without_data())


@pytest.hookimpl(wrapper=True)
def pytest_runtest_call(item):
    return (yield from _skip_without_data())
