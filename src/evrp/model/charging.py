"""Charging curve — concave piecewise-linear SoC-vs-time for CC-CV charging."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class ChargingCurve:
    """Concave piecewise-linear SoC-vs-time curve, normalised to a 1 kWh battery.

    breakpoints: list of (time_fraction, soc_fraction) starting at (0, 0) and
    ending at (1, 1).  Default is a 3-piece CC-CV approximation: fast to 60%,
    slower to 85%, slow tail.
    """

    points: list[tuple[float, float]] = field(
        default_factory=lambda: [(0.0, 0.0), (0.40, 0.60), (0.70, 0.85), (1.0, 1.0)]
    )
    #: A CC-CV charge to 100% takes longer than capacity/power, because the CV
    #: tail is slow.  With the default breakpoints, tail_factor = 1.5 makes the
    #: first (constant-current) segment run at exactly the rated power.  Without
    #: it the "nonlinear" model would charge FASTER than the charger can deliver.
    tail_factor: float = 1.5

    def full_time(self, capacity_kwh: float, power_kw: float) -> float:
        # docs/03 sec 3.5: T_full = (Q / g_f) * tail_factor -- no unit
        # conversion. power_kw (really "g", docs' inverse refuelling rate)
        # is already expressed in the same time convention as arc_time/
        # duration_s throughout this codebase (evaluate_route's
        # `refuel_time = charge / sta.power_kw`, no factor either) -- for
        # the Schneider benchmark that's dimensionless "distance units", not
        # real hours. A stray 3600.0 here previously made the LP/MILP see
        # charging as ~3600x slower than T0 does for the same station,
        # so the LP avoided charging entirely and ate the (cheaper) SoC-
        # shortfall penalty instead -- the root cause of the T0-vs-LP
        # disagreement in m7.md's sixth finding.
        return capacity_kwh / power_kw * self.tail_factor

    def pieces(
        self, capacity_kwh: float, full_time_s: float
    ) -> list[tuple[float, float]]:
        """Yield (slope kWh/s, intercept kWh) for each linear piece."""
        pts = [(t * full_time_s, s * capacity_kwh) for t, s in self.points]
        out = []
        for (t0, s0), (t1, s1) in zip(pts, pts[1:]):
            slope = (s1 - s0) / (t1 - t0)
            intercept = s0 - slope * t0
            out.append((slope, intercept))
        return out
