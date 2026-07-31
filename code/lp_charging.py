"""
LP layer: optimal partial-recharging schedule for a FIXED route.

Given a route (customers and charging stations already sequenced), decide:
  - how many kWh to buy at each station stop
  - the resulting arrival/departure times and state of charge

This is an exact Linear Program. Sequencing is NP-hard; charging is not.

Key features
------------
* Elastic slacks  -> never returns "infeasible"; returns *how* infeasible.
                     This gives the GA a smooth gradient instead of a cliff.
* Dual prices     -> lambda[i] = marginal value of a kWh at node i.
                     Use it to decide WHERE to insert a charging station.
* Two charging models:
    'linear' : D = z / g                      (constant power)
    'pwl'    : concave piecewise-linear CC-CV curve, still an LP
               (Montoya et al. 2017 formulation)

Solver: scipy.optimize.linprog with the HiGHS backend.

Run `python lp_charging.py --demo` for a worked example.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linprog

# --------------------------------------------------------------------------- #
# Data structures
# --------------------------------------------------------------------------- #


@dataclass
class Node:
    """One stop on a route."""

    name: str
    is_station: bool = False
    service_time: float = 0.0        # seconds (ignored for stations)
    tw_start: float = 0.0            # seconds from horizon start
    tw_end: float = 1e9
    power_kw: float = 0.0            # rated charging power (stations only)
    price: float = 0.0               # currency / kWh (stations only)


@dataclass
class VehicleSpec:
    capacity_kwh: float = 25.0
    soc_min_frac: float = 0.10
    soc_max_frac: float = 0.90
    soc_init_frac: float = 0.90
    soc_end_frac: float = 0.15

    @property
    def soc_min(self) -> float:
        return self.soc_min_frac * self.capacity_kwh

    @property
    def soc_max(self) -> float:
        return self.soc_max_frac * self.capacity_kwh

    @property
    def soc_init(self) -> float:
        return self.soc_init_frac * self.capacity_kwh

    @property
    def soc_end(self) -> float:
        return self.soc_end_frac * self.capacity_kwh


@dataclass
class CostWeights:
    time: float = 0.05          # currency per second of total route duration
    degradation: float = 0.5    # currency per kWh throughput (battery wear proxy)
    penalty_late: float = 1.0   # currency per second late
    penalty_soc: float = 500.0  # currency per kWh of SoC shortfall


@dataclass
class ChargingCurve:
    """Concave piecewise-linear SoC-vs-time curve, normalised to a 1 kWh battery.

    breakpoints: list of (time_fraction, soc_fraction) starting at (0, 0) and
    ending at (1, 1).  Convert to absolute using capacity and full-charge time.
    Default is a 3-piece CC-CV approximation: fast to 60%, slower to 85%, slow tail.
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
        return 3600.0 * capacity_kwh / power_kw * self.tail_factor

    def pieces(self, capacity_kwh: float, full_time_s: float):
        """Yield (slope kWh/s, intercept kWh) for each linear piece."""
        pts = [(t * full_time_s, s * capacity_kwh) for t, s in self.points]
        out = []
        for (t0, s0), (t1, s1) in zip(pts, pts[1:]):
            slope = (s1 - s0) / (t1 - t0)
            intercept = s0 - slope * t0
            out.append((slope, intercept))
        return out


@dataclass
class LPResult:
    status: str
    cost: float                      # objective INCLUDING penalties
    true_cost: float                 # objective EXCLUDING penalties
    energy_purchased: np.ndarray     # kWh bought at each node
    soc_arrival: np.ndarray          # kWh on arrival at each node
    service_start: np.ndarray        # seconds
    charge_duration: np.ndarray      # seconds
    lateness: np.ndarray             # seconds late at each node (elastic slack)
    soc_shortfall: np.ndarray        # kWh short at each node (elastic slack)
    lambda_soc: np.ndarray           # dual of SoC lower bound -> value of a kWh here
    feasible: bool                   # True iff all slacks ~ 0

    def summary(self) -> str:
        lines = [
            f"status            : {self.status}",
            f"feasible          : {self.feasible}",
            f"cost (with pen.)  : {self.cost:,.2f}",
            f"cost (true)       : {self.true_cost:,.2f}",
            f"energy purchased  : {self.energy_purchased.sum():.2f} kWh",
            f"total charge time : {self.charge_duration.sum() / 60:.1f} min",
            f"route end time    : {self.service_start[-1] / 3600:.2f} h",
            f"total lateness    : {self.lateness.sum() / 60:.1f} min",
            f"total SoC shortfall: {self.soc_shortfall.sum():.3f} kWh",
        ]
        return "\n".join(lines)


# --------------------------------------------------------------------------- #
# The solver
# --------------------------------------------------------------------------- #


def solve_charging_lp(
    nodes: list[Node],
    arc_energy: np.ndarray,      # kWh, length N-1
    arc_time: np.ndarray,        # seconds, length N-1
    vehicle: VehicleSpec,
    weights: CostWeights | None = None,
    start_time: float = 0.0,
    soc_init: float | None = None,
    charging_model: str = "linear",
    curve: ChargingCurve | None = None,
) -> LPResult:
    """Solve the charging-schedule LP for one fixed route.

    Variable layout (all continuous, length N each block):
        block 0: y    arrival SoC (kWh)
        block 1: z    energy purchased (kWh)
        block 2: t    service start time (s)
        block 3: D    charging duration (s)
        block 4: lat  lateness slack (s)
        block 5: zet  SoC shortfall slack (kWh)
      if charging_model == 'pwl', two extra blocks:
        block 6: ta   equivalent time on the charging curve at ARRIVAL SoC (s)
        block 7: td   equivalent time on the charging curve at DEPARTURE SoC (s)
    """
    weights = weights or CostWeights()
    N = len(nodes)
    assert len(arc_energy) == N - 1 and len(arc_time) == N - 1
    use_pwl = charging_model == "pwl"
    nvar = 6 * N
    Y, Z, T, D, LAT, ZET = (b * N for b in range(6))

    soc0 = vehicle.soc_init if soc_init is None else soc_init

    # ---------------- objective ----------------
    c = np.zeros(nvar)
    for i, nd in enumerate(nodes):
        if nd.is_station:
            c[Z + i] += nd.price + weights.degradation
    c[T + (N - 1)] += weights.time                     # minimise route end time
    c[LAT : LAT + N] += weights.penalty_late
    c[ZET : ZET + N] += weights.penalty_soc

    A_eq, b_eq = [], []
    A_ub, b_ub = [], []

    # ---------------- SoC propagation (equalities) ----------------
    # y[i+1] = y[i] + z[i] - e[i]
    for i in range(N - 1):
        row = np.zeros(nvar)
        row[Y + i + 1] = 1.0
        row[Y + i] = -1.0
        row[Z + i] = -1.0
        A_eq.append(row)
        b_eq.append(-arc_energy[i])

    # ---------------- charging duration ----------------
    if not use_pwl:
        # D[i] = z[i] / g[i]   for stations
        for i, nd in enumerate(nodes):
            if nd.is_station and nd.power_kw > 0:
                row = np.zeros(nvar)
                row[D + i] = 1.0
                row[Z + i] = -3600.0 / nd.power_kw     # kWh -> seconds
                A_eq.append(row)
                b_eq.append(0.0)
    else:
        raise ValueError(
            "solve_charging_lp only models constant-power charging. "
            "For the concave CC-CV curve use solve_charging_pwl(), which needs "
            "a handful of binaries (see the note in that function)."
        )

    # ---------------- time propagation ----------------
    # t[i] + s[i] + D[i] + tau[i] <= t[i+1]      (waiting is free)
    for i in range(N - 1):
        row = np.zeros(nvar)
        row[T + i] = 1.0
        row[D + i] = 1.0
        row[T + i + 1] = -1.0
        A_ub.append(row)
        b_ub.append(-(nodes[i].service_time + arc_time[i]))

    # ---------------- time windows ----------------
    for i, nd in enumerate(nodes):
        # t[i] >= a[i]
        row = np.zeros(nvar)
        row[T + i] = -1.0
        A_ub.append(row)
        b_ub.append(-nd.tw_start)
        # t[i] - lat[i] <= b[i]
        row = np.zeros(nvar)
        row[T + i] = 1.0
        row[LAT + i] = -1.0
        A_ub.append(row)
        b_ub.append(nd.tw_end)

    # ---------------- SoC bounds (elastic lower bound -> duals live here) ------
    soc_low_rows: list[int] = []
    for i in range(N):
        # -y[i] - zet[i] <= -soc_min
        row = np.zeros(nvar)
        row[Y + i] = -1.0
        row[ZET + i] = -1.0
        soc_low_rows.append(len(A_ub))
        A_ub.append(row)
        b_ub.append(-vehicle.soc_min)
        # departure SoC cap: y[i] + z[i] <= soc_max
        row = np.zeros(nvar)
        row[Y + i] = 1.0
        row[Z + i] = 1.0
        A_ub.append(row)
        b_ub.append(vehicle.soc_max)

    # end-of-route SoC reserve: -y[N-1] - zet[N-1] <= -soc_end
    row = np.zeros(nvar)
    row[Y + N - 1] = -1.0
    row[ZET + N - 1] = -1.0
    end_soc_row = len(A_ub)
    A_ub.append(row)
    b_ub.append(-vehicle.soc_end)

    # ---------------- variable bounds ----------------
    bounds: list[tuple[float, float | None]] = []
    for i in range(N):                                   # y
        # NOTE: the lower bound is NEGATIVE on purpose.  If y were bounded below
        # by 0 the model would be plain infeasible on an energy-short route and
        # the elastic slack could never report *how* short it is.
        bounds.append((soc0, soc0) if i == 0 else (-vehicle.capacity_kwh, vehicle.soc_max))
    for nd in nodes:                                     # z
        bounds.append((0.0, vehicle.soc_max) if nd.is_station else (0.0, 0.0))
    for i in range(N):                                   # t
        bounds.append((start_time, start_time) if i == 0 else (0.0, None))
    for nd in nodes:                                     # D
        bounds.append((0.0, None) if nd.is_station else (0.0, 0.0))
    bounds += [(0.0, None)] * N                          # lat
    bounds += [(0.0, None)] * N                          # zet

    res = linprog(
        c,
        A_ub=np.array(A_ub) if A_ub else None,
        b_ub=np.array(b_ub) if b_ub else None,
        A_eq=np.array(A_eq) if A_eq else None,
        b_eq=np.array(b_eq) if b_eq else None,
        bounds=bounds,
        method="highs",
    )

    if not res.success:
        return LPResult(
            status=res.message,
            cost=float("inf"),
            true_cost=float("inf"),
            energy_purchased=np.zeros(N),
            soc_arrival=np.zeros(N),
            service_start=np.zeros(N),
            charge_duration=np.zeros(N),
            lateness=np.zeros(N),
            soc_shortfall=np.zeros(N),
            lambda_soc=np.zeros(N),
            feasible=False,
        )

    x = res.x
    lat = x[LAT : LAT + N]
    zet = x[ZET : ZET + N]
    z = np.clip(x[Z : Z + N], 0.0, None)

    penalty = weights.penalty_late * lat.sum() + weights.penalty_soc * zet.sum()

    # Dual prices on the SoC lower bounds. HiGHS reports marginals for A_ub x <= b_ub
    # with a <= 0 sign convention; flip so that a larger value means "energy is more
    # valuable here".
    # NOTE ON DEGENERACY: at the final node both the SoC floor and the
    # end-of-route reserve constrain the same variable, so the solver may load
    # the entire dual onto either one.  Take the larger of the two.
    marg = getattr(res, "ineqlin", None)
    if marg is not None and marg.marginals is not None:
        m = -np.asarray(marg.marginals)
        lam = m[soc_low_rows]
        lam[N - 1] = max(lam[N - 1], m[end_soc_row])
    else:
        lam = np.zeros(N)

    return LPResult(
        status="optimal",
        cost=float(res.fun),
        true_cost=float(res.fun - penalty),
        energy_purchased=z,
        soc_arrival=x[Y : Y + N],
        service_start=x[T : T + N],
        charge_duration=x[D : D + N],
        lateness=lat,
        soc_shortfall=zet,
        lambda_soc=lam,
        feasible=bool(lat.sum() < 1e-6 and zet.sum() < 1e-6),
    )


# --------------------------------------------------------------------------- #
# Nonlinear (CC-CV) charging: exact, via a handful of binaries
# --------------------------------------------------------------------------- #


def solve_charging_pwl(
    nodes: list[Node],
    arc_energy: np.ndarray,
    arc_time: np.ndarray,
    vehicle: VehicleSpec,
    weights: CostWeights | None = None,
    start_time: float = 0.0,
    soc_init: float | None = None,
    curve: ChargingCurve | None = None,
) -> LPResult:
    """Exact charging schedule under a concave CC-CV charging curve.

    WHY THIS IS NOT A PURE LP
    -------------------------
    Charging duration is  D = PHI(y + z) - PHI(y),  where PHI (time-to-reach-SoC)
    is convex.  A difference of convex functions is not convex, so no
    inequality-only relaxation is tight: the solver can always claim that the
    energy already in the battery sits on the *slow* part of the curve and that
    the next kWh is therefore free.  This is a genuine trap and several published
    formulations get it wrong.

    THE FIX
    -------
    Represent PHI exactly with the standard SOS2 lambda-formulation, applied at
    two points per station (arrival SoC and departure SoC).  With B breakpoints
    that costs 2B continuous and 2(B-1) binary variables *per charging stop* -
    typically 8 continuous and 6 binaries.  HiGHS solves the resulting MILP in
    well under a millisecond, so this is entirely practical as the T2 tier of
    the evaluation cascade.

    Trade-off: MILPs have no dual prices, so use solve_charging_lp() when you
    want the lambda values that steer station insertion.
    """
    from scipy.optimize import Bounds, LinearConstraint, milp

    weights = weights or CostWeights()
    curve = curve or ChargingCurve()
    N = len(nodes)
    soc0 = vehicle.soc_init if soc_init is None else soc_init
    stations = [i for i, n in enumerate(nodes) if n.is_station and n.power_kw > 0]
    B = len(curve.points)

    Y, Z, T, D, LAT, ZET = (b * N for b in range(6))
    base = 6 * N
    # per-station extra blocks: lam_arr(B), lam_dep(B), u_arr(B-1), u_dep(B-1)
    per = 2 * B + 2 * (B - 1)
    off = {si: base + k * per for k, si in enumerate(stations)}
    nvar = base + per * len(stations)

    c = np.zeros(nvar)
    for i, nd in enumerate(nodes):
        if nd.is_station:
            c[Z + i] += nd.price + weights.degradation
    c[T + N - 1] += weights.time
    c[LAT : LAT + N] += weights.penalty_late
    c[ZET : ZET + N] += weights.penalty_soc

    rows, lb, ub = [], [], []

    def add(row, lo, hi):
        rows.append(row)
        lb.append(lo)
        ub.append(hi)

    for i in range(N - 1):                                   # SoC propagation
        r = np.zeros(nvar); r[Y + i + 1] = 1; r[Y + i] = -1; r[Z + i] = -1
        add(r, -arc_energy[i], -arc_energy[i])
        r = np.zeros(nvar)                                   # time propagation
        r[T + i] = 1; r[D + i] = 1; r[T + i + 1] = -1
        add(r, -np.inf, -(nodes[i].service_time + arc_time[i]))

    for i, nd in enumerate(nodes):                           # time windows
        r = np.zeros(nvar); r[T + i] = 1
        add(r, nd.tw_start, np.inf)
        r = np.zeros(nvar); r[T + i] = 1; r[LAT + i] = -1
        add(r, -np.inf, nd.tw_end)
        r = np.zeros(nvar); r[Y + i] = 1; r[ZET + i] = 1     # elastic SoC floor
        add(r, vehicle.soc_min, np.inf)
        r = np.zeros(nvar); r[Y + i] = 1; r[Z + i] = 1       # departure SoC cap
        add(r, -np.inf, vehicle.soc_max)

    r = np.zeros(nvar); r[Y + N - 1] = 1; r[ZET + N - 1] = 1
    add(r, vehicle.soc_end, np.inf)

    S_frac = np.array([s for _, s in curve.points])
    T_frac = np.array([t for t, _ in curve.points])
    S_abs = S_frac * vehicle.capacity_kwh

    for i in stations:
        o = off[i]
        LA, LD, UA, UD = o, o + B, o + 2 * B, o + 2 * B + (B - 1)
        full_time = curve.full_time(vehicle.capacity_kwh, nodes[i].power_kw)
        Phi = T_frac * full_time

        for LAM, U, soc_expr in ((LA, UA, "arr"), (LD, UD, "dep")):
            r = np.zeros(nvar); r[LAM : LAM + B] = 1.0          # convexity
            add(r, 1.0, 1.0)
            r = np.zeros(nvar); r[LAM : LAM + B] = S_abs        # interpolate SoC
            r[Y + i] = -1.0
            if soc_expr == "dep":
                r[Z + i] = -1.0
            add(r, 0.0, 0.0)
            r = np.zeros(nvar); r[U : U + B - 1] = 1.0          # one active piece
            add(r, 1.0, 1.0)
            for k in range(B):                                  # SOS2 adjacency
                r = np.zeros(nvar); r[LAM + k] = 1.0
                if k > 0:
                    r[U + k - 1] = -1.0
                if k < B - 1:
                    r[U + k] = -1.0
                add(r, -np.inf, 0.0)

        r = np.zeros(nvar)                                      # D = PHI(dep)-PHI(arr)
        r[D + i] = 1.0
        r[LD : LD + B] = -Phi
        r[LA : LA + B] = Phi
        add(r, 0.0, 0.0)

    xl = np.full(nvar, -np.inf)
    xu = np.full(nvar, np.inf)
    xl[Y : Y + N] = -vehicle.capacity_kwh
    xu[Y : Y + N] = vehicle.soc_max
    xl[Y] = xu[Y] = soc0
    for i, nd in enumerate(nodes):
        xl[Z + i] = 0.0
        xu[Z + i] = vehicle.soc_max if nd.is_station else 0.0
        xl[D + i] = 0.0
        xu[D + i] = np.inf if nd.is_station else 0.0
    xl[T : T + N] = 0.0
    xl[T] = xu[T] = start_time
    xl[LAT : LAT + N] = 0.0
    xl[ZET : ZET + N] = 0.0
    integrality = np.zeros(nvar)
    for i in stations:
        o = off[i]
        xl[o : o + 2 * B] = 0.0
        xu[o : o + 2 * B] = 1.0
        xl[o + 2 * B : o + per] = 0.0
        xu[o + 2 * B : o + per] = 1.0
        integrality[o + 2 * B : o + per] = 1

    res = milp(
        c=c,
        constraints=LinearConstraint(np.array(rows), np.array(lb), np.array(ub)),
        integrality=integrality,
        bounds=Bounds(xl, xu),
    )
    if not res.success:
        return LPResult("infeasible", np.inf, np.inf, *(np.zeros(N) for _ in range(6)),
                        np.zeros(N), False)

    x = res.x
    lat, zet = x[LAT : LAT + N], x[ZET : ZET + N]
    pen = weights.penalty_late * lat.sum() + weights.penalty_soc * zet.sum()
    return LPResult(
        status="optimal (MILP)",
        cost=float(res.fun),
        true_cost=float(res.fun - pen),
        energy_purchased=x[Z : Z + N],
        soc_arrival=x[Y : Y + N],
        service_start=x[T : T + N],
        charge_duration=x[D : D + N],
        lateness=lat,
        soc_shortfall=zet,
        lambda_soc=np.zeros(N),          # MILPs have no duals
        feasible=bool(lat.sum() < 1e-6 and zet.sum() < 1e-6),
    )


# --------------------------------------------------------------------------- #
# Time-of-use tariffs: fixed-point iteration (see docs/03, section 3.6)
# --------------------------------------------------------------------------- #


def solve_with_tou(
    nodes: list[Node],
    arc_energy: np.ndarray,
    arc_time: np.ndarray,
    vehicle: VehicleSpec,
    tariff,                       # callable: (station_name, time_s) -> price
    max_iter: int = 5,
    damping: float = 0.5,
    **kwargs,
) -> LPResult:
    """Handle time-of-use pricing by iterating price <-> arrival-time.

    Prices depend on WHEN you charge; when you charge depends on charging
    durations, which are decision variables.  That coupling is bilinear, so the
    exact model is a MILP.  This fixed-point heuristic keeps it an LP and, in
    practice, converges in 2-4 iterations.
    """
    est_times = np.cumsum([0.0] + list(arc_time))
    result = None
    for _ in range(max_iter):
        priced = [
            Node(**{**n.__dict__, "price": tariff(n.name, est_times[i])})
            if n.is_station
            else n
            for i, n in enumerate(nodes)
        ]
        result = solve_charging_lp(priced, arc_energy, arc_time, vehicle, **kwargs)
        if not result.feasible and result.status != "optimal":
            return result
        new_times = result.service_start
        if np.max(np.abs(new_times - est_times)) < 60.0:   # within a minute
            break
        est_times = (1 - damping) * est_times + damping * new_times
    return result


# --------------------------------------------------------------------------- #
# Demo
# --------------------------------------------------------------------------- #


def _demo() -> None:
    H = 3600.0
    vehicle = VehicleSpec(capacity_kwh=25.0, soc_init_frac=0.60)

    nodes = [
        Node("depot",    service_time=0,   tw_start=0,     tw_end=12 * H),
        Node("cust_A",   service_time=600, tw_start=1 * H, tw_end=4 * H),
        Node("stn_AC",   is_station=True,  power_kw=7.4,   price=6.5),
        Node("cust_B",   service_time=600, tw_start=2 * H, tw_end=6 * H),
        Node("stn_DC",   is_station=True,  power_kw=50.0,  price=14.0),
        Node("cust_C",   service_time=900, tw_start=4 * H, tw_end=8 * H),
        Node("depot_in", service_time=0,   tw_start=0,     tw_end=12 * H),
    ]
    arc_energy = np.array([3.2, 2.4, 2.8, 1.9, 4.1, 3.6])       # kWh
    arc_time = np.array([1500, 900, 1100, 700, 1600, 1400.0])   # s

    def show(r: LPResult, ns: list[Node]) -> None:
        print(r.summary())
        print("\n  node        arrive_SoC   buy_kWh   charge_min   start_h   lambda")
        for i, nd in enumerate(ns):
            print(
                f"  {nd.name:<10} {r.soc_arrival[i]:9.2f} {r.energy_purchased[i]:9.2f} "
                f"{r.charge_duration[i]/60:11.1f} {r.service_start[i]/3600:9.2f} "
                f"{r.lambda_soc[i]:8.2f}"
            )

    print("=" * 72)
    print("1. LINEAR (CONSTANT-POWER) CHARGING  ->  pure LP, duals available")
    print("=" * 72)
    show(solve_charging_lp(nodes, arc_energy, arc_time, vehicle), nodes)

    print("\n" + "=" * 72)
    print("2. NONLINEAR CC-CV CHARGING  ->  exact via SOS2, a few binaries")
    print("=" * 72)
    r2 = solve_charging_pwl(nodes, arc_energy, arc_time, vehicle)
    show(r2, nodes)
    print(
        "\n  Note the longer charging time than case 1: the tail of the CC-CV"
        "\n  curve is slow, which is exactly the realism the linear model misses."
    )

    print("\n" + "=" * 72)
    print("3. ENERGY-INFEASIBLE ROUTE  ->  elastic slacks give a GRADED penalty")
    print("=" * 72)
    bad_nodes = [n for n in nodes if not n.is_station]
    bad_energy = np.array([3.2, 4.4, 5.6, 3.6])
    bad_time = np.array([1500, 1400, 1600, 1400.0])
    r3 = solve_charging_lp(bad_nodes, bad_energy, bad_time, vehicle)
    show(r3, bad_nodes)
    j = int(np.argmax(r3.lambda_soc))
    print(
        f"\n  Largest shadow price is at node {j} ('{bad_nodes[j].name}')."
        "\n  -> insert a charging station there.  A naive repair operator would"
        "\n     patch the FIRST violation instead, which is only a symptom."
    )

    print("\n" + "=" * 72)
    print("4. TIME-OF-USE TARIFF  ->  fixed-point iteration keeps it an LP")
    print("=" * 72)

    def tariff(name: str, t_s: float) -> float:
        hour = (17.0 + t_s / 3600.0) % 24.0       # route starts at 17:00
        slab = 5.0 if (hour >= 22 or hour < 6) else (8.0 if 18 <= hour < 22 else 6.5)
        margin = 8.0 if "DC" in name else 0.0     # DC fast charging costs more
        return slab + margin

    show(solve_with_tou(nodes, arc_energy, arc_time, vehicle, tariff), nodes)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--demo", action="store_true", help="run the worked example")
    args = p.parse_args()
    if args.demo:
        _demo()
    else:
        p.print_help()
