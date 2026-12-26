"""Exact MILP baseline — combined routing + charging.

Binary arc variables + continuous charging/time/SoC variables.
Solved via scipy.optimize.milp (HiGHS). 300s time limit.

Formulation
-----------
Sets: V={0..n-1} all nodes, C=customers, F=stations
Binary: x[i,j] arc (i,j) selected
Continuous: y[i] SoC arrival, z[i] charge, t[i] service start,
            lat[i] lateness, zet[i] SoC shortfall, D[i] charging duration,
            w[i] = x[i,0]*t[i] (McCormick aux, prices each route's elapsed
            time only when vehicle i's return arc is actually used)

Objective: min c_vehicle * num_vehicles + distance + energy + time
           + charging_cost + omega_tw * total_lateness
           + omega_soc * total_shortfall
Matches `compute_routes_cost` (evaluator.py), the GA's shared cost function
-- verified exactly equal on a hand-feasible point, see tests/test_milp_exact.py.
"""

from __future__ import annotations

import time

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

from evrp.domain.entities import Arc, Instance, Vehicle
from evrp.model.energy import EnergyModel
from evrp.optimise.types import CostWeights, VehicleSpec

# --------------------------------------------------------------------------- #
# Diagnostics
# --------------------------------------------------------------------------- #


class MILPDiagnostics:
    """Result metadata for the MILP solver."""

    def __init__(
        self,
        solver_status: str,
        gap: float,
        solve_time: float,
        n_binary: int,
        n_continuous: int,
        n_constraints: int,
        lateness_total: float = 0.0,
        soc_shortfall_total: float = 0.0,
    ):
        self.solver_status = solver_status
        self.gap = gap
        self.solve_time = solve_time
        self.n_binary = n_binary
        self.n_continuous = n_continuous
        self.n_constraints = n_constraints
        self.lateness_total = lateness_total
        self.soc_shortfall_total = soc_shortfall_total

    @property
    def feasible(self) -> bool:
        """True iff the solved solution has zero elastic slack.

        `solver_status == "optimal"` only means HiGHS proved optimality of
        the LP/MILP *relaxation with elastic slacks* -- it says nothing
        about whether the route is actually energy/time feasible. The
        objective's `omega_soc`/`omega_tw` terms make violations *costly*,
        not *forbidden* (mirrors solve_charging_lp's own
        `feasible = lat.sum() < 1e-6 and zet.sum() < 1e-6`, which this
        exact-MILP baseline previously lacked -- see m7.md's thirteenth
        finding: under the corrected energy calibration, several C5-scale
        "optimal" solutions turned out to route over 2x the vehicle's
        capacity, entirely absorbed by the `zet` slack, invisible under the
        old under-calibrated energy model where `zet` was always ~0
        anyway).
        """
        return self.lateness_total < 1e-6 and self.soc_shortfall_total < 1e-6

    def summary(self) -> str:
        return "\n".join([
            f"status   : {self.solver_status}",
            f"feasible : {self.feasible}",
            f"gap      : {self.gap:.6f}",
            f"time     : {self.solve_time:.1f}s",
            f"vars     : {self.n_binary} binary + {self.n_continuous} continuous",
            f"constrs  : {self.n_constraints}",
        ])


# --------------------------------------------------------------------------- #
# Constants
# --------------------------------------------------------------------------- #

_DEFAULT_TIME_LIMIT_S = 300.0
_DEFAULT_C_VEHICLE = 1000.0
_DEFAULT_OMEGA_TW = 1.0
_DEFAULT_OMEGA_SOC = 500.0


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #


def _arc_idx(i: int, j: int, n: int) -> int:
    """Map arc (i,j), i!=j, to compact index 0..n*(n-1)-1.

    For source i, destinations j<i map before j>=i, so we skip the
    diagonal entry.  This avoids the i*n+j scheme which produces
    indices >= n*(n-1) and collides with continuous-variable slots.
    """
    return i * (n - 1) + (j if j < i else j - 1)


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #


def solve_milp_exact(
    instance: Instance,
    energy_model: EnergyModel | None,
    vehicle: Vehicle,
    c_vehicle: float = _DEFAULT_C_VEHICLE,
    omega_tw: float = _DEFAULT_OMEGA_TW,
    omega_soc: float = _DEFAULT_OMEGA_SOC,
    time_limit_s: float = _DEFAULT_TIME_LIMIT_S,
    weights: CostWeights | None = None,
    station_duplication_beta: int = 1,
) -> tuple[list[list[int]], float, MILPDiagnostics]:
    """Solve the EVRPTW-PC (routing + partial charging) as a MILP.

    Returns (routes, cost, diagnostics).
    Routes are lists [depot, customer_ids..., station_ids..., depot], with
    station IDs remapped back to the real physical station (see
    station_duplication_beta below).

    station_duplication_beta: standard node-based MILP formulations forbid
    visiting the same node twice, but a vehicle can plausibly need to visit
    the same physical charging station twice on one route (docs/01 sec
    1.4). The fix used in the literature: replicate each physical station
    into `beta` dummy nodes, identical in every attribute (coordinates,
    price, power, time window), each still visitable at most once -- so
    the *station*, not the *node*, can effectively be visited up to `beta`
    times. Default 1 = disabled (original, single-node-per-station
    behaviour, fast) -- this is what every existing test and the M7 gate
    script use, and it is WRONG whenever the true optimum needs a station
    revisit (confirmed on `c103C5`: the GA legitimately beat this MILP's
    "optimum" by revisiting a station the un-duplicated formulation
    cannot represent at all -- m7.md's twenty-first finding). Docs/01
    suggests `beta ~= ceil(|K| * 1.5)` (K = fleet-size bound) for a
    solver that can handle it; at C5 scale that's beta=8, which timed out
    every test in this file even at 300s. Pass `station_duplication_beta=2`
    explicitly (enough for one revisit) when specifically investigating a
    station-revisit question on a small instance -- expect it to take
    substantially longer (minutes, not seconds) even at C5 scale, and
    treat "still doesn't solve" as a real, separate tractability wall
    (same family as the documented C10 wall), not a bug.
    """
    weights = weights or CostWeights()
    vspec = VehicleSpec.from_vehicle(vehicle)
    dist_m_raw = instance.distance_m
    dur_s_raw = instance.duration_s
    n_raw = dist_m_raw.shape[0]

    n_cust = len(instance.customers)
    customers = list(range(1, n_cust + 1))

    beta = max(1, station_duplication_beta)
    # Map each physical station (by its original node index, s.id, in
    # 0..n_raw-1) to `beta` node indices representing it: the FIRST copy
    # IS the physical station's own original index (so beta=1 reproduces
    # the original, single-node-per-station formulation exactly); any
    # additional copies (beta>1) are new indices appended after the real
    # nodes. station_copy_of[node_id] = physical_station_id -- used to
    # remap routes back to real station IDs after decoding, and to look
    # up each copy's distances/attributes from the physical node.
    physical_station_ids = [s.id for s in instance.stations]
    dummy_of: dict[int, list[int]] = {}
    station_copy_of: dict[int, int] = {}
    next_id = n_raw
    for phys_id in physical_station_ids:
        copies = [phys_id]
        station_copy_of[phys_id] = phys_id
        for _ in range(beta - 1):
            copies.append(next_id)
            station_copy_of[next_id] = phys_id
            next_id += 1
        dummy_of[phys_id] = copies
    n = next_id  # depot + customers + physical stations + extra dummy copies
    stations = [node for copies in dummy_of.values() for node in copies]
    all_nodes = list(range(n))

    # Expand distance/duration to cover dummy nodes: a dummy copy sits at
    # the exact same coordinates as its physical station, so its distance
    # to/from any other node (real or dummy) equals the distance between
    # the underlying physical nodes.
    def _physical(node_id: int) -> int:
        return station_copy_of.get(node_id, node_id)

    dist_m = np.zeros((n, n))
    dur_s = np.zeros((n, n))
    for i in all_nodes:
        pi = _physical(i)
        for j in all_nodes:
            if i == j:
                continue
            pj = _physical(j)
            dist_m[i, j] = dist_m_raw[pi, pj]
            dur_s[i, j] = dur_s_raw[pi, pj]

    # Precompute per-node metadata
    service_time = np.zeros(n)
    tw_start = np.zeros(n)
    tw_end = np.zeros(n)
    is_station = np.zeros(n, dtype=bool)
    station_price = np.zeros(n)
    station_power = np.zeros(n)

    tw_start[0] = instance.depot.tw_start_s
    tw_end[0] = instance.depot.tw_end_s

    for c in instance.customers:
        service_time[c.id] = c.service_time_s
        tw_start[c.id] = c.tw_start
        tw_end[c.id] = c.tw_end

    for s in instance.stations:
        for dummy_id in dummy_of[s.id]:
            tw_start[dummy_id] = s.tw_start_s
            tw_end[dummy_id] = s.tw_end_s
            is_station[dummy_id] = True
            station_price[dummy_id] = s.price
            # kWh per time unit of dur_s (Instance.time_units_per_hour).
            station_power[dummy_id] = s.power_kw / instance.time_units_per_hour

    # Arc energy
    arc_energy = np.zeros((n, n))
    if energy_model is not None:
        for i in range(n):
            for j in range(n):
                if i == j:
                    continue
                arc = Arc(i, j, float(dist_m[i, j]), float(dur_s[i, j]), 0.0)
                arc_energy[i, j] = energy_model.arc_energy(arc, 0.0, 22.0)

    soc_min = vspec.soc_min
    soc_max = vspec.soc_max
    soc_init = vspec.soc_init
    cap = vspec.capacity_kwh

    # ---- Variable layout ----
    # 0 .. n_arcs-1       : x[i,j] binary (i!=j), compact index
    # n_arcs .. n_arcs+n-1 : y[i] continuous (SoC arrival)
    # n_arcs+n ..          : z[i] continuous (charge), t, lat, zet, D, w
    #
    # w[i] linearizes x[i,0]*t[i] (McCormick, exact since x is binary) so the
    # objective can price each route's elapsed time -- compute_routes_cost
    # (the GA's shared cost function, evaluator.py) is c_vehicle*n_routes +
    # distance + energy + time + penalties. The objective below previously
    # priced only vehicle count + distance + charging price, silently
    # omitting energy and time -- comparing that number directly against a
    # GA cost computed by compute_routes_cost was comparing two different
    # objectives, not measuring solution quality. Energy is a constant per
    # arc (already computed below as arc_energy) so it's a plain linear
    # coefficient; time needs w[i] because it multiplies a decision (which
    # arc closes the route) by a continuous variable (when that closure
    # happens).
    n_arcs = n * (n - 1)
    n_cont = 7 * n
    y_off = n_arcs
    z_off = y_off + n
    t_off = z_off + n
    lat_off = t_off + n
    zet_off = lat_off + n
    D_off = zet_off + n
    w_off = D_off + n

    # T_MAX: a finite, instance-derived upper bound on any feasible t[i],
    # needed for the w[i] McCormick linearization (t must be bounded, not
    # bounded above by +inf as it previously was) and as the M in that
    # linearization. Deliberately generous (visiting every node in sequence
    # from the depot's own close time, at the slowest observed arc), not
    # tuned -- looseness here only weakens the time-cost approximation for
    # solutions with severe, heavily-penalized lateness, it never affects
    # feasibility of any block 1-10 constraint.
    T_MAX = float(tw_end[0] + service_time.sum() + float(dur_s.max()) * n)

    # ---- Bounds ----
    lb = []
    ub = []
    # x: binary
    lb += [0.0] * n_arcs
    ub += [1.0] * n_arcs
    # y: y[0]=soc_init fixed
    for i in all_nodes:
        lb += [soc_init] if i == 0 else [-cap]
        ub += [soc_max]
    # z: non-zero only at stations
    for i in all_nodes:
        if is_station[i]:
            lb += [0.0]
            ub += [soc_max]
        else:
            lb += [0.0]
            ub += [0.0]
    # t: >= 0, now bounded by T_MAX (was +inf; needed for w's linearization)
    INF = float("inf")
    for _ in range(n):
        lb += [0.0]
        ub += [T_MAX]
    # lat, zet: >= 0, unbounded (elastic slacks)
    for _ in range(2 * n):
        lb += [0.0]
        ub += [INF]
    # D: non-zero only at stations with power > 0
    for i in all_nodes:
        if is_station[i] and station_power[i] > 0:
            lb += [0.0]
            ub += [INF]
        else:
            lb += [0.0]
            ub += [0.0]
    # w[i] = x[i,0] * t[i] (McCormick aux). w[0] unused (depot never returns
    # to itself) but kept for offset simplicity; pinned to 0.
    for i in all_nodes:
        if i == 0:
            lb += [0.0]
            ub += [0.0]
        else:
            lb += [0.0]
            ub += [T_MAX]

    # ---- Objective ----
    c_obj = np.zeros(n_arcs + n_cont)
    for i in all_nodes:
        for j in all_nodes:
            if i == j:
                continue
            arc_idx = _arc_idx(i, j, n)
            # Vehicle cost for depot departures
            if i == 0:
                c_obj[arc_idx] += c_vehicle
            # Distance cost
            c_obj[arc_idx] += float(dist_m[i, j])
            # Energy cost (matches compute_routes_cost's `cb.energy` term:
            # total battery drain, a constant per arc once x is fixed)
            c_obj[arc_idx] += float(arc_energy[i, j])
    # Charging cost: z_off + j is a per-NODE variable (kWh bought at
    # station j, however the vehicle got there), priced once per station,
    # not once per possible predecessor arc. This used to live inside the
    # (i, j) arc loop above and so was accumulated once for every i != j
    # (n-1 times), inflating every station's price+degradation coefficient
    # by a factor of (n-1). Invisible under the old, wrong energy
    # calibration: with charging almost never happening (z always ~0),
    # 0 times any inflated coefficient is still 0. Surfaced once the
    # corrected calibration made these C5 routes genuinely need to charge
    # (see m7.md's fifteenth finding).
    for j in all_nodes:
        if is_station[j]:
            c_obj[z_off + j] += station_price[j] + weights.degradation
    # Time cost (matches compute_routes_cost's `cb.time` term): for each
    # vehicle's return arc (i,0), the route's elapsed time is
    # t[i] + service_time[i] + dur(i,0) - tw_start[depot]. The t[i] part is
    # w[i] (= x[i,0]*t[i]); the rest is a constant multiplying x[i,0].
    for i in all_nodes:
        if i == 0:
            continue
        c_obj[w_off + i] += 1.0
        c_obj[_arc_idx(i, 0, n)] += (
            service_time[i] + float(dur_s[i, 0]) - tw_start[0]
        )
    # Lateness and shortfall penalties
    c_obj[lat_off:lat_off + n] += omega_tw
    c_obj[zet_off:zet_off + n] += omega_soc

    # ---- Constraints ----
    A_eq: list[np.ndarray] = []
    b_eq: list[float] = []
    A_ub: list[np.ndarray] = []
    b_ub: list[float] = []
    nn = n_arcs + n_cont  # total vars

    # 1. Each customer visited exactly once
    for i in customers:
        row = np.zeros(nn)
        for j in all_nodes:
            if j == i:
                continue
            row[_arc_idx(i, j, n)] = 1.0
        A_eq.append(row)
        b_eq.append(1.0)

    # 2. Each station visited at most once
    for i in stations:
        row = np.zeros(nn)
        for j in all_nodes:
            if j == i:
                continue
            row[_arc_idx(i, j, n)] = 1.0
        A_ub.append(row)
        b_ub.append(1.0)

    # 2b. Station flow conservation: in-degree == out-degree.
    # WITHOUT this, a station's in-degree is entirely unconstrained (block 2
    # only caps out-degree), so it can act as a free flow source or sink --
    # a path can start at a station with zero in-degree and end at another
    # station with zero out-degree, visiting customers along the way while
    # never touching the depot and never paying c_vehicle. This is a real
    # defect that was found by the solver itself: with blocks 4-10 otherwise
    # correct, the true optimum exploited exactly this loophole (all 5
    # customers connected through stations 6/7/8, zero depot arcs used,
    # objective ~196 instead of >= 5000). Combined with an out-degree <= 1
    # cap, in == out forces in-degree <= 1 too, so this does not reintroduce
    # "visited more than once".
    for i in stations:
        row = np.zeros(nn)
        for j in all_nodes:
            if j == i:
                continue
            row[_arc_idx(i, j, n)] = 1.0
            row[_arc_idx(j, i, n)] -= 1.0
        A_eq.append(row)
        b_eq.append(0.0)

    # 3. Flow conservation for customers.
    for i in customers:
        row = np.zeros(nn)
        for j in all_nodes:
            if j == i:
                continue
            row[_arc_idx(i, j, n)] = 1.0  # out
            row[_arc_idx(j, i, n)] -= 1.0  # in
        A_eq.append(row)
        b_eq.append(0.0)

    # 4. Depot flow: balanced in/out-degree, bounded above by a fleet-size
    # cap K (one vehicle per customer in the worst case). The objective's
    # c_vehicle term drives the solver to the minimum feasible fleet size;
    # this only bounds it from above, it does not fix it at 1.
    K = float(n_cust)
    dep_out = np.zeros(nn)
    dep_in = np.zeros(nn)
    for j in all_nodes:
        if j == 0:
            continue
        dep_out[_arc_idx(0, j, n)] = 1.0   # arc (0,j)
        dep_in[_arc_idx(j, 0, n)] = 1.0     # arc (j,0)
    A_ub.append(dep_out)
    b_ub.append(K)
    A_ub.append(dep_in)
    b_ub.append(K)
    # depot out-degree == depot in-degree (fleet departs == fleet returns)
    A_eq.append(dep_out - dep_in)
    b_eq.append(0.0)

    # 5. SoC propagation (big-M): forces y[j] = y[i] + z[i] - e on selected arcs.
    # Depot returns (j=0) are handled separately: y[0] is fixed at soc_init, so
    # full propagation would force impossible equations. Instead we add a lower
    # bound check: y[i] >= e(i,0) when returning to depot.
    M_s = cap * 4
    for i in all_nodes:
        for j in all_nodes:
            if i == j or j == 0:
                continue
            e_val = float(arc_energy[i, j])

            # y[j] - y[i] - z[i] <= -e + M*(1-x)
            #   = -e + M - M*x
            # Move -M*x to the LHS: y[j] - y[i] - z[i] + M*x <= M - e.
            # (A previous version of this comment derived "- M*x" here and
            # the code matched it -- both wrong: with a *negative*
            # coefficient on x, the constraint is 2*M_s slack even when
            # x=1, i.e. it NEVER binds regardless of which arc is used.
            # This let the solver set y[j] to anything up to soc_max
            # regardless of the actual arc energy, silently manufacturing
            # SoC out of nowhere -- invisible while energy was still under-
            # calibrated by 3600x (arc energies tiny relative to capacity,
            # so nothing ever needed the ceiling this constraint was
            # supposed to enforce); surfaced once the correct calibration
            # made routes genuinely energy-tight. See m7.md's thirteenth
            # finding.)
            row = np.zeros(nn)
            row[y_off + j] = 1.0
            row[y_off + i] = -1.0
            row[z_off + i] = -1.0
            row[_arc_idx(i, j, n)] = M_s
            A_ub.append(row)
            b_ub.append(M_s - e_val)

            # -y[j] + y[i] + z[i] + M*x[i,j] <= e + M  (lower)
            row = np.zeros(nn)
            row[y_off + j] = -1.0
            row[y_off + i] = 1.0
            row[z_off + i] = 1.0
            row[_arc_idx(i, j, n)] = M_s
            A_ub.append(row)
            b_ub.append(e_val + M_s)

    # 5b. Return to the depot with the end reserve (docs/03 eq. 16):
    # y[i] + z[i] >= e(i,0) + soc_end when x[i,0]=1. Until 2026-12-27 the
    # charge z bought at a last stop and the reserve were both missing.
    # In <= form: -y[i] - z[i] + M*x[i,0] <= M - e - soc_end
    for i in all_nodes:
        if i == 0:
            continue
        e_val = float(arc_energy[i, 0])
        row = np.zeros(nn)
        row[y_off + i] = -1.0
        row[z_off + i] = -1.0
        row[_arc_idx(i, 0, n)] = M_s
        A_ub.append(row)
        b_ub.append(M_s - e_val - max(vspec.soc_end, soc_min))

    # 6. Charging duration: D[i] = z[i] / power_kw (docs/03 eq. 17 -- no
    # unit conversion; station_power is already in the same time
    # convention as dur_s, matching evaluate_route's `refuel_time =
    # charge / sta.power_kw`. A stray *3600 here previously disagreed
    # with T0 by 3600x for the Schneider benchmark's dimensionless
    # convention -- see m7.md's sixth finding / lp_charging.py's identical
    # fix.)
    for i in stations:
        if station_power[i] > 0:
            row = np.zeros(nn)
            row[D_off + i] = 1.0
            row[z_off + i] = -1.0 / station_power[i]
            A_eq.append(row)
            b_eq.append(0.0)

    # 7. Time propagation (big-M)
    # M_t must bound the LHS's max minus the RHS's min so the constraint is
    # non-binding when x[i,j]=0: max(t[i]) + s[i] + max(D[i]) + tau(i,j) - min(t[j]).
    # max(t[i]) ~= tw_end[i]; max(D[i]) = full-tank charge time at a station;
    # min(t[j]) = tw_start[j] (t[j]'s lower bound, NOT tw_end[j] -- the previous
    # formula subtracted tw_end[j], which collapses M_t to 0 whenever a node has
    # a wide-open window, exactly the "M too tight" trap: the destination could
    # still be sitting at its EARLIEST feasible time, not its latest).
    # j == 0 (returns to depot) are excluded here and handled in 7b below.
    # Reason: t[0] is a single shared variable used as every vehicle's
    # departure release time. Chaining every vehicle's return leg into that
    # same variable forces all routes to finish by the time the earliest one
    # departs, which is infeasible for any two vehicles finishing at
    # different real times. Block 5 (SoC propagation) already excludes
    # j == 0 for the same reason and handles it separately in block 5b; this
    # mirrors that.
    max_D = np.zeros(n)
    for i in all_nodes:
        if is_station[i] and station_power[i] > 0:
            max_D[i] = soc_max / station_power[i]
    for i in all_nodes:
        for j in all_nodes:
            if i == j or j == 0:
                continue
            M_t = max(
                0.0,
                tw_end[i] + service_time[i] + max_D[i]
                + float(dur_s[i, j]) - tw_start[j],
            )
            # t[i] + s[i] + D[i] + tau(i,j) <= t[j] + M*(1-x[i,j])
            row = np.zeros(nn)
            row[t_off + i] = 1.0
            row[D_off + i] = 1.0
            row[t_off + j] = -1.0
            row[_arc_idx(i, j, n)] = M_t
            A_ub.append(row)
            b_ub.append(-(service_time[i] + float(dur_s[i, j])) + M_t)

    # 7b. Depot return time feasibility: t[i] + s[i] + D[i] + tau(i,0) <=
    # tw_end[depot] when x[i,0] = 1. Only checks the return clears the
    # depot's closing time -- it does not chain into t[0] (see above).
    for i in all_nodes:
        if i == 0:
            continue
        M_ret = max(
            0.0,
            tw_end[i] + service_time[i] + max_D[i] + float(dur_s[i, 0]) - tw_end[0],
        )
        row = np.zeros(nn)
        row[t_off + i] = 1.0
        row[D_off + i] = 1.0
        row[_arc_idx(i, 0, n)] = M_ret
        A_ub.append(row)
        b_ub.append(tw_end[0] - service_time[i] - float(dur_s[i, 0]) + M_ret)

    # 8a. TW: t[i] >= a[i]
    for i in all_nodes:
        row = np.zeros(nn)
        row[t_off + i] = -1.0
        A_ub.append(row)
        b_ub.append(-tw_start[i])

    # 8b. TW: t[i] - lat[i] <= b[i]
    for i in all_nodes:
        row = np.zeros(nn)
        row[t_off + i] = 1.0
        row[lat_off + i] = -1.0
        A_ub.append(row)
        b_ub.append(tw_end[i])

    # 9a. SoC floor: -y[i] - zet[i] <= -soc_min
    for i in all_nodes:
        row = np.zeros(nn)
        row[y_off + i] = -1.0
        row[zet_off + i] = -1.0
        A_ub.append(row)
        b_ub.append(-soc_min)

    # 9b. SoC max departure: y[i] + z[i] <= soc_max
    for i in all_nodes:
        row = np.zeros(nn)
        row[y_off + i] = 1.0
        row[z_off + i] = 1.0
        A_ub.append(row)
        b_ub.append(soc_max)

    # 10. Initial SoC
    row = np.zeros(nn)
    row[y_off] = 1.0
    A_eq.append(row)
    b_eq.append(soc_init)

    # 11. w[i] = x[i,0] * t[i] (exact McCormick linearization, x binary):
    #   w[i] <= t[i]
    #   w[i] <= T_MAX * x[i,0]
    #   w[i] >= t[i] - T_MAX * (1 - x[i,0])
    # (w[i] >= 0 already holds via its variable bound.) Needed so the
    # objective's time term (block above) can price t[i] only when vehicle i
    # actually returns to the depot via arc (i,0).
    for i in all_nodes:
        if i == 0:
            continue
        arc_idx = _arc_idx(i, 0, n)

        row = np.zeros(nn)
        row[w_off + i] = 1.0
        row[t_off + i] = -1.0
        A_ub.append(row)
        b_ub.append(0.0)

        row = np.zeros(nn)
        row[w_off + i] = 1.0
        row[arc_idx] = -T_MAX
        A_ub.append(row)
        b_ub.append(0.0)

        row = np.zeros(nn)
        row[w_off + i] = -1.0
        row[t_off + i] = 1.0
        row[arc_idx] = T_MAX
        A_ub.append(row)
        b_ub.append(T_MAX)

    # ---- Solve ----
    A_ub_arr = np.array(A_ub)
    b_ub_arr = np.array(b_ub)
    A_eq_arr = np.array(A_eq)
    b_eq_arr = np.array(b_eq)

    # Sanity checks
    import sys as _sys
    if np.any(np.isnan(A_ub_arr)) or np.any(np.isinf(A_ub_arr)):
        print("NaN/Inf in A_ub", file=_sys.stderr)
    if np.any(np.isnan(b_ub_arr)) or np.any(np.isinf(b_ub_arr)):
        print("NaN/Inf in b_ub", file=_sys.stderr)
    if np.any(np.isnan(A_eq_arr)) or np.any(np.isinf(A_eq_arr)):
        print("NaN/Inf in A_eq", file=_sys.stderr)
    if np.any(np.isnan(b_eq_arr)) or np.any(np.isinf(b_eq_arr)):
        print("NaN/Inf in b_eq", file=_sys.stderr)
    if np.any(np.isnan(c_obj)):
        print("NaN in c_obj", file=_sys.stderr)

    bnds = Bounds(lb=np.array(lb), ub=np.array(ub))

    t0 = time.time()
    res = milp(
        c=c_obj,
        integrality=np.concatenate([
            np.ones(n_arcs, dtype=np.uint8),  # binary
            np.zeros(n_cont, dtype=np.uint8),   # continuous
        ]),
        bounds=bnds,
        constraints=[
            LinearConstraint(A_ub_arr, ub=b_ub_arr),
            LinearConstraint(A_eq_arr, lb=b_eq_arr, ub=b_eq_arr),
        ],
        options={"time_limit": time_limit_s},
    )
    print(
        f"milp status={res.status} success={res.success} msg={res.message}",
        file=_sys.stderr,
    )
    solve_time = time.time() - t0

    if res.x is not None:
        # HiGHS can (and, on Schneider C10/C15-scale instances, often does)
        # find a feasible incumbent before a time limit is reached without
        # scipy's `res.success` ever going True -- `res.success` only means
        # "optimality proven". Discarding `res.x` whenever `success` is
        # False throws away a real, usable best-found solution and reports
        # a false "infeasible" (gap=1.0, routes=[]) for instances that are
        # actually solved, just not proven optimal within the time budget.
        if res.success:
            status = (
                "optimal"
                if res.mip_gap is None or res.mip_gap < 1e-9
                else "best_solution"
            )
        else:
            status = "time_limit_incumbent"
        gap = float(res.mip_gap) if res.mip_gap is not None else 0.0
        x_vals = res.x[:n_arcs]
        raw_routes = _decode_routes(x_vals, n, n_cust)
        # Remap dummy station-copy IDs back to their physical station --
        # callers (evaluate_route, compute_routes_cost) look stations up
        # by the real Instance's station IDs, which know nothing about
        # this MILP's internal duplication bookkeeping.
        routes = [
            [station_copy_of.get(node, node) for node in route]
            for route in raw_routes
        ]
        lateness_total = float(res.x[lat_off:lat_off + n].sum())
        soc_shortfall_total = float(res.x[zet_off:zet_off + n].sum())
        cost_out = float(res.fun)
    else:
        # Genuinely no incumbent found within the time budget (or truly
        # infeasible) -- res.x is None, nothing to extract.
        routes = []
        status = (
            "infeasible" if "infeasible" in str(res.message).lower() else "time_limit"
        )
        gap = 1.0
        lateness_total = 0.0
        soc_shortfall_total = 0.0
        cost_out = float("inf")

    diag = MILPDiagnostics(
        solver_status=status,
        gap=gap,
        solve_time=solve_time,
        n_binary=n_arcs,
        n_continuous=n_cont,
        n_constraints=len(A_eq) + len(A_ub),
        lateness_total=lateness_total,
        soc_shortfall_total=soc_shortfall_total,
    )

    return routes, cost_out, diag


def _decode_routes(
    x_vals: np.ndarray,
    n: int,
    n_cust: int,
) -> list[list[int]]:
    """Extract vehicle routes from binary arc variables.

    Flow conservation ensures each node has in-degree = out-degree (0 or 1).
    Depot may have several out-arcs (one per vehicle used); each is the start
    of a separate route. Follow arcs, consuming each edge once, until back
    at the depot.
    """
    adj: dict[int, list[int]] = {i: [] for i in range(n)}
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            arc_idx = _arc_idx(i, j, n)
            if x_vals[arc_idx] > 0.5:
                adj[i].append(j)

    routes: list[list[int]] = []
    visited_customers = set()
    depot_starts = list(adj[0])  # one per vehicle used

    for start in depot_starts:
        route = [0, start]
        if 1 <= start <= n_cust:
            visited_customers.add(start)
        curr = start
        while curr != 0:
            nxt_list = adj.get(curr)
            if not nxt_list:
                break
            nxt = nxt_list.pop(0)
            route.append(nxt)
            if 1 <= nxt <= n_cust:
                visited_customers.add(nxt)
            curr = nxt
        if route[-1] != 0:
            route.append(0)
        if len(route) >= 2:
            routes.append(route)

    # With customer, station, and depot flow conservation all enforced, every
    # customer must lie on some depot-rooted path -- there is no longer a
    # legitimate way for one to be "unassigned". This used to silently patch
    # over exactly that case with a fabricated [0, c, 0] route, which is what
    # let a solution using zero depot arcs (routing entirely through stations
    # as free sources/sinks, paying no vehicle cost) masquerade as five
    # sensible single-customer routes. Raise instead: if this fires, the
    # constraint matrix has a flow-conservation gap again.
    unassigned = [c for c in range(1, n_cust + 1) if c not in visited_customers]
    if unassigned:
        raise RuntimeError(
            f"_decode_routes: customers {unassigned} unreachable from any "
            "depot-out arc -- flow conservation is violated somewhere in "
            "the constraint matrix (this should be structurally impossible)."
        )

    return routes
