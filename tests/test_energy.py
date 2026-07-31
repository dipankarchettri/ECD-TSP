"""Smoke test for the energy model."""

from __future__ import annotations

import numpy as np

from evrp.domain.entities import Arc
from evrp.model.energy import ConstantRateModel, PhysicsModel, calibrate_constant_rate


def test_constant_rate_basic():
    m = ConstantRateModel(0.15)
    arc = Arc(0, 1, 5000.0, 450.0, 0.0)
    assert abs(m.arc_energy(arc) - 0.75) < 1e-9


def test_physics_model_flat_positive():
    phys = PhysicsModel()
    arc = Arc(0, 1, 5000.0, 450.0, 0.0)  # 5 km, 40 km/h, flat
    e = phys.arc_energy(arc, 300.0, 22.0)
    assert e > 0
    assert e < 2.0  # sanity: a 5km trip shouldn't use 2 kWh


def test_physics_model_downhill():
    phys = PhysicsModel()
    arc = Arc(0, 1, 1000.0, 60.0, -50.0)  # 1km, 5% downhill
    e = phys.arc_energy(arc, 0.0, 22.0)
    assert e < 0  # regeneration


def test_linearise_in_payload():
    phys = PhysicsModel()
    arc = Arc(0, 1, 5000.0, 450.0, 100.0)
    e0, gamma = phys.linearise_in_payload(arc)
    exact_0 = phys.arc_energy(arc, 0.0)
    exact_max = phys.arc_energy(arc, phys.params.payload_max_kg)
    assert abs(e0 - exact_0) < 1e-9
    assert abs(gamma - (exact_max - exact_0) / phys.params.payload_max_kg) < 1e-9


def test_calibrate_constant_rate():
    phys = PhysicsModel()
    rng = np.random.default_rng(42)
    arcs = [
        Arc(i, i + 1, float(x), float(x / 11.0), float(rng.normal(0, 0.02) * x))
        for i, x in enumerate(rng.uniform(800, 9000, 20))
    ]
    rate = calibrate_constant_rate(phys, arcs)
    assert 0.05 < rate < 0.35  # should be in a reasonable range
