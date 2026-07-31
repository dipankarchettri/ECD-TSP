"""
Energy consumption models for the EV routing problem.

Two implementations, deliberately interchangeable:

  ConstantRateModel : e = r * distance.  What the benchmark literature assumes.
  PhysicsModel      : longitudinal dynamics with gradient, payload, speed,
                      regenerative braking and HVAC load.

Keeping both is what makes RQ3 ("how much does energy-model fidelity change the
routes?") answerable.  Run `python energy_model.py` for a comparison table.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np

G = 9.81
RHO_AIR = 1.225
J_PER_KWH = 3.6e6


@dataclass
class VehicleParams:
    """Light commercial EV.  Cite a manufacturer spec sheet for these in the thesis."""

    mass_curb_kg: float = 1600.0
    payload_max_kg: float = 600.0
    rolling_resistance: float = 0.010
    drag_coefficient: float = 0.36
    frontal_area_m2: float = 3.20
    eta_drivetrain: float = 0.90
    eta_inverter: float = 0.95
    eta_regen: float = 0.60
    aux_power_kw: float = 0.50
    hvac_kw_per_degc: float = 0.12
    comfort_temp_c: float = 22.0
    battery_kwh: float = 25.0
    #: Peak regenerative braking power the drivetrain can absorb.  Without this
    #: cap a long descent "generates" absurd energy and the optimiser will
    #: happily route through the mountains to charge for free.
    regen_power_max_kw: float = 40.0


class EnergyModel(Protocol):
    def arc_energy(
        self, distance_m: float, duration_s: float, delta_elev_m: float,
        payload_kg: float, temp_c: float,
    ) -> float:
        """kWh drawn from the battery.  May be negative on a net-downhill arc."""


@dataclass
class ConstantRateModel:
    """The literature baseline: a flat kWh per km."""

    rate_kwh_per_km: float = 0.15

    def arc_energy(self, distance_m, duration_s=0.0, delta_elev_m=0.0,
                   payload_kg=0.0, temp_c=22.0) -> float:
        return self.rate_kwh_per_km * distance_m / 1000.0


@dataclass
class PhysicsModel:
    params: VehicleParams = None

    def __post_init__(self):
        self.params = self.params or VehicleParams()

    def arc_energy(
        self, distance_m: float, duration_s: float, delta_elev_m: float,
        payload_kg: float = 0.0, temp_c: float = 22.0,
    ) -> float:
        p = self.params
        if distance_m <= 0 or duration_s <= 0:
            return 0.0

        v = distance_m / duration_s                       # mean speed, m/s
        m = p.mass_curb_kg + payload_kg

        # Gradient.  delta_elev / distance is sin(theta) for the road surface;
        # clamp to +/-12% because raw SRTM differencing is noisy (see docs/06).
        sin_theta = float(np.clip(delta_elev_m / distance_m, -0.12, 0.12))
        cos_theta = float(np.sqrt(max(0.0, 1.0 - sin_theta**2)))

        f_roll = m * G * p.rolling_resistance * cos_theta
        f_grade = m * G * sin_theta
        f_aero = 0.5 * RHO_AIR * p.frontal_area_m2 * p.drag_coefficient * v**2
        f_total = f_roll + f_grade + f_aero

        e_wheel = f_total * distance_m                     # J
        if e_wheel >= 0:
            e_batt = e_wheel / (p.eta_drivetrain * p.eta_inverter)
        else:
            recovered = -e_wheel * p.eta_regen * p.eta_drivetrain * p.eta_inverter
            cap = p.regen_power_max_kw * 1000.0 * duration_s
            e_batt = -min(recovered, cap)

        p_aux_kw = p.aux_power_kw + p.hvac_kw_per_degc * abs(temp_c - p.comfort_temp_c)
        e_aux = p_aux_kw * 1000.0 * duration_s             # J

        return (e_batt + e_aux) / J_PER_KWH

    # ------------------------------------------------------------------ #

    def linearise_in_payload(
        self, distance_m: float, duration_s: float, delta_elev_m: float,
        temp_c: float = 22.0,
    ) -> tuple[float, float]:
        """Return (e0, gamma) such that  e(payload) ~= e0 + gamma * payload.

        Energy is *exactly* affine in mass for the rolling and gradient terms and
        independent of it for the aero and auxiliary terms, so this linearisation
        is exact whenever the arc is not regenerating.  That means payload can be
        carried as a decision variable inside the LP without breaking linearity.
        """
        e0 = self.arc_energy(distance_m, duration_s, delta_elev_m, 0.0, temp_c)
        e1 = self.arc_energy(distance_m, duration_s, delta_elev_m,
                             self.params.payload_max_kg, temp_c)
        gamma = (e1 - e0) / self.params.payload_max_kg
        return e0, gamma


def calibrate_constant_rate(
    physics: PhysicsModel, arcs, payload_kg: float = 300.0, temp_c: float = 22.0
) -> float:
    """Fit the constant-rate model to the physics model over a set of real arcs.

    METHODOLOGICAL WARNING: if you compare a constant-rate model at a textbook
    0.15 kWh/km against a physics model whose mean happens to be 0.11 kWh/km,
    you are measuring calibration error, not model fidelity.  Calibrate first,
    then any remaining difference is attributable to *structure* - which is what
    RQ3 is actually asking about.
    """
    total_kwh = sum(physics.arc_energy(d, t, dz, payload_kg, temp_c) for d, t, dz in arcs)
    total_km = sum(d for d, _, _ in arcs) / 1000.0
    return total_kwh / total_km


def route_energy(model: EnergyModel, arcs, payloads, temp_c=22.0) -> np.ndarray:
    """Vectorised helper: arcs is an iterable of (dist_m, dur_s, d_elev_m)."""
    return np.array([
        model.arc_energy(d, t, dz, pl, temp_c)
        for (d, t, dz), pl in zip(arcs, payloads)
    ])


if __name__ == "__main__":
    naive = ConstantRateModel(0.15)
    phys = PhysicsModel()

    print("5 km arc at 40 km/h, 22 C — sensitivity to gradient and payload")
    print(f"{'grade':>7} {'payload':>9} {'physics':>10} {'constant':>10} {'delta':>9}")
    print("-" * 50)
    d, dur = 5000.0, 450.0
    for grade in (-0.05, -0.02, 0.0, 0.02, 0.05):
        for payload in (0.0, 600.0):
            dz = grade * d
            a = phys.arc_energy(d, dur, dz, payload, 22.0)
            b = naive.arc_energy(d)
            print(f"{grade:+7.1%} {payload:8.0f}kg {a:9.3f} {b:9.3f} {a - b:+9.3f}")

    print("\nTemperature effect (5 km, flat, 300 kg payload)")
    for temp in (5, 15, 22, 30, 40):
        e = phys.arc_energy(d, dur, 0.0, 300.0, temp)
        print(f"  {temp:3d} C : {e:.3f} kWh   ({e / 5:.3f} kWh/km)")

    rng = np.random.default_rng(7)
    sample = [(float(x), float(x) / 11.0, float(rng.normal(0, 0.02) * x))
              for x in rng.uniform(800, 9000, 400)]
    fitted = calibrate_constant_rate(phys, sample)
    print(f"\nCalibrated constant rate over 400 synthetic arcs: {fitted:.4f} kWh/km")
    print("  (compare against the textbook 0.15 — calibrate before you compare models)")

    print("\nPayload linearisation (5 km, +2% grade)")
    e0, gamma = phys.linearise_in_payload(d, dur, 0.02 * d)
    print(f"  e(payload) = {e0:.4f} + {gamma:.6f} * payload_kg")
    for pl in (0, 300, 600):
        exact = phys.arc_energy(d, dur, 0.02 * d, pl)
        print(f"    {pl:3d} kg  exact {exact:.4f}   linear {e0 + gamma * pl:.4f}")
