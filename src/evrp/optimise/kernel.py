"""Compiled route evaluator shared by Split and local search.

One question is asked millions of times per run: "what does it cost to serve
these customers, in this order, with one vehicle?" Split asks it for every
segment of the giant tour, local search for every candidate move. This module
answers it once, in Numba (docs/07 sec 7.2), so both layers agree on
feasibility and cost and both agree with `evaluator.evaluate_route`.

Station placement. For a fixed customer sequence, stations are chosen by a
labelling dynamic programme rather than by patching the first SoC violation. A
label is "arrived at station f in gap k" with (cost, time, usable charge); it
is extended over the following customers to a next station or to the depot.
The charge taken at f is that of `evaluate_route`: what is needed to reach
the next stop, in a second pass topped up during time the vehicle would
otherwise spend waiting. Only the `n_candidates` smallest-detour
stations are tried per gap and a bounded number of labels kept per gap, so
this is a beam search, not a proof of optimality.

Everything here works on plain arrays (`Problem`, built by `build_problem`);
`split.py` and `ga/local_search.py` are the public entry points.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
from numba import njit

from evrp.config import ObjectiveWeights
from evrp.domain.entities import Arc, Instance, Vehicle
from evrp.model.energy import (
    AbstractUnitRateModel,
    ConstantRateModel,
    EnergyModel,
    PhysicsModel,
)
from evrp.optimise.evaluator import planning_temperature_c
from evrp.optimise.types import CostWeights

INF = np.inf
EPS = 1e-9
N_CANDIDATES = 5  # stations tried per gap, before any widening
BUCKET = 16  # labels kept per gap and tier


class Problem(NamedTuple):
    """An instance as arrays, plus the objective it is solved for."""

    dist: np.ndarray
    dur: np.ndarray
    # Arc energy (kWh) at payload m is a_kwh + b_kwh * m at the wheel; positive
    # draw is as is, negative (regen) is scaled and capped. See `_energy`.
    a_kwh: np.ndarray
    b_kwh: np.ndarray
    aux_kwh: np.ndarray
    regen_cap_kwh: np.ndarray
    regen_factor: float
    demand: np.ndarray
    tw_start: np.ndarray
    tw_end: np.ndarray
    service: np.ndarray
    time_per_kwh: np.ndarray  # charging time per kWh at each station
    price_per_kwh: np.ndarray  # purchase price + battery wear
    cand: np.ndarray  # cand[a, b, :] = station ids by detour, -1 padded
    payload_max: float
    soc_start: float  # usable (above the floor) charge leaving the depot
    soc_range: float  # usable charge when full
    home_reserve: float  # usable charge that must be left at the depot
    n_customers: int
    w_distance: float
    w_energy: float
    w_time: float
    w_battery: float
    c_vehicle: float
    origin: int  # row routes leave from: 0, or one of its own (anchored)
    load_start: float  # on board when leaving it
    symmetric: bool  # distances equal in both directions
    # For lower bounds. energy_floor: a detour over a station uses at least
    # this share of the direct arc's energy (1 where the triangle inequality
    # holds, 0 where downhill arcs void it). per_distance: distance, energy
    # and time cost that every unit of distance brings at the very least.
    energy_floor: float
    min_price: float
    per_distance: float
    kwh_value: float  # money and time a kWh on board saves later, at least


class Work(NamedTuple):
    """Scratch memory for the labelling DP; one per caller, reused."""

    load: np.ndarray
    # Station-free distance, time and energy of seq[t] -> ... -> depot.
    to_go: np.ndarray
    to_go_time: np.ndarray
    to_go_kwh: np.ndarray
    lab_cost: np.ndarray
    lab_time: np.ndarray
    lab_soc: np.ndarray
    lab_station: np.ndarray
    lab_gap: np.ndarray
    lab_parent: np.ndarray
    bucket: np.ndarray  # [gap, tier, slot] -> label
    n_bucket: np.ndarray
    idle: np.ndarray  # [0] > 0: some stop had idle time to charge in
    close_cost: np.ndarray
    close_label: np.ndarray
    close_s1: np.ndarray
    close_s2: np.ndarray


def make_work(n_customers: int) -> Work:
    g = n_customers + 2
    n_lab = g * 2 * BUCKET * 8
    return Work(
        load=np.zeros(g + 1), to_go=np.zeros(g + 1),
        to_go_time=np.zeros(g + 1), to_go_kwh=np.zeros(g + 1),
        lab_cost=np.zeros(n_lab), lab_time=np.zeros(n_lab), lab_soc=np.zeros(n_lab),
        lab_station=np.zeros(n_lab, np.int64), lab_gap=np.zeros(n_lab, np.int64),
        lab_parent=np.zeros(n_lab, np.int64),
        bucket=np.zeros((g, 2, BUCKET), np.int64),
        n_bucket=np.zeros((g, 2), np.int64), idle=np.zeros(1),
        close_cost=np.zeros(g), close_label=np.zeros(g, np.int64),
        close_s1=np.zeros(g, np.int64), close_s2=np.zeros(g, np.int64),
    )


# --------------------------------------------------------------------- #
# Building the arrays
# --------------------------------------------------------------------- #


def _energy_arrays(instance: Instance, model: EnergyModel | None, payload_max: float):
    dist, dur = instance.distance_m, instance.duration_s
    n = len(dist)
    zero = np.zeros((n, n))
    no_cap = np.full((n, n), INF)
    if model is None:
        return zero, zero.copy(), zero.copy(), no_cap, 1.0
    if isinstance(model, AbstractUnitRateModel):
        return model.rate * dist, zero, zero.copy(), no_cap, 1.0
    if isinstance(model, ConstantRateModel):
        return model.rate_kwh_per_km * dist / 1000.0, zero, zero.copy(), no_cap, 1.0

    if instance.elevation_delta_m is not None:
        elev = np.asarray(instance.elevation_delta_m, float)
    elif instance.elevation_m is not None:
        h = np.asarray(instance.elevation_m, float)
        elev = h[None, :] - h[:, None]
    elif isinstance(model, PhysicsModel):
        raise ValueError(
            "PhysicsModel requires elevation data; instance has elevation_m=None. "
            "Use ConstantRateModel or load an instance with terrain."
        )
    else:
        elev = zero
    temp_c = planning_temperature_c(instance, model)

    if isinstance(model, PhysicsModel):
        from evrp.model.energy import J_PER_KWH, RHO_AIR, G

        p = model.params
        ok = (dist > 0) & (dur > 0)
        d = np.where(ok, dist, 1.0)
        t = np.where(ok, dur, 1.0)
        sin = np.clip(elev / d, -0.12, 0.12)
        cos = np.sqrt(np.maximum(0.0, 1.0 - sin**2))
        per_kg = G * (p.rolling_resistance * cos + sin) * d
        aero = 0.5 * RHO_AIR * p.frontal_area_m2 * p.drag_coefficient * (d / t) ** 2 * d
        to_batt = 1.0 / (p.eta_drivetrain * p.eta_inverter * J_PER_KWH)
        aux_kw = p.aux_power_kw + p.hvac_kw_per_degc * abs(temp_c - p.comfort_temp_c)
        eta = p.eta_drivetrain * p.eta_inverter
        return (
            np.where(ok, (p.mass_curb_kg * per_kg + aero) * to_batt, 0.0),
            np.where(ok, per_kg * to_batt, 0.0),
            np.where(ok, aux_kw * 1000.0 * t / J_PER_KWH, 0.0),
            np.where(ok, p.regen_power_max_kw * 1000.0 * t / J_PER_KWH, 0.0),
            p.eta_regen * eta * eta,
        )

    # Any other model: linear in payload between empty and full.
    a = np.zeros((n, n))
    b = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            if i != j:
                arc = Arc(i, j, float(dist[i, j]), float(dur[i, j]), float(elev[i, j]))
                a[i, j] = model.arc_energy(arc, 0.0, temp_c)
                full = model.arc_energy(arc, payload_max, temp_c)
                b[i, j] = (full - a[i, j]) / payload_max
    return a, b, zero.copy(), no_cap, 1.0


def _candidate_table(
    instance, a_kwh, aux_kwh, soc_range: float, home_reserve: float, k: int,
) -> np.ndarray:
    """cand[a, b] = up to k station ids with the smallest detour from a to b
    that a full battery can reach from a and leave towards b. Only for b a
    customer or the depot: no other pair is ever looked up."""
    ids = np.array([s.id for s in instance.stations], np.int64)
    k = min(k, len(ids))
    n, n_to = len(instance.distance_m), len(instance.customers) + 1
    cand = np.full((n, n_to, max(k, 1)), -1, np.int64)
    if k:
        d = np.ascontiguousarray(instance.distance_m, float)
        empty = np.ascontiguousarray(a_kwh + aux_kwh, float)
        empty[:, 0] += home_reserve
        _fill_candidates(
            d, d, empty, empty, ids, float(soc_range), float(soc_range), cand)
    return cand


@njit(cache=True)
def _fill_candidates(d_from, d, empty_from, empty, ids, reach, soc_range, cand):
    """cand rows for the origins whose distances and energies to all nodes are
    the rows of d_from and empty_from, left with `reach` kWh. Equal detours
    keep the order of `ids`. With a tolerance: a van that charged just enough
    for the next station has exactly that much left."""
    n, n_to, k = cand.shape
    best = np.empty(k)
    for a in range(n):
        for b in range(n_to):
            best[:] = INF
            cand[a, b, :] = -1
            for f in ids:
                # A station on top of either endpoint offers no distinct stop.
                if (
                    empty_from[a, f] > reach + EPS or d_from[a, f] <= EPS
                    or empty[f, b] > soc_range + EPS or d[f, b] <= EPS
                ):
                    continue
                detour = d_from[a, f] + d[f, b]
                if detour >= best[k - 1]:
                    continue
                m = k - 1
                while m > 0 and detour < best[m - 1]:
                    best[m], cand[a, b, m] = best[m - 1], cand[a, b, m - 1]
                    m -= 1
                best[m], cand[a, b, m] = detour, f


def _energy_floor(a, b, aux, ids) -> float:
    if (a < 0).any() or (b < 0).any():
        return 0.0
    floor = 1.0
    stations = np.array(ids, np.int64)
    for e in (a + aux, b):
        e = np.ascontiguousarray(e, float)
        floor = min(floor, _least_detour_share(e, stations))
    return 1.0 if floor > 1.0 - 1e-9 else floor


@njit(cache=True)
def _least_detour_share(e, ids):
    """Smallest ratio of going a -> station -> b to going a -> b directly."""
    floor = 1.0
    for a in range(len(e)):
        for b in range(len(e)):
            if e[a, b] > 0.0:
                for f in ids:
                    floor = min(floor, (e[a, f] + e[f, b]) / e[a, b])
    return floor


def build_problem(
    instance: Instance,
    vehicle: Vehicle,
    energy_model: EnergyModel | None,
    c_vehicle: float = 1000.0,
    objective: ObjectiveWeights | None = None,
    charge_weights: CostWeights | None = None,
    use_stations: bool = True,
) -> Problem:
    objective = objective or ObjectiveWeights()
    degradation = (charge_weights or CostWeights()).degradation
    n = len(instance.distance_m)
    n_c = len(instance.customers)
    demand, service = np.zeros(n), np.zeros(n)
    tw_start, tw_end = np.zeros(n), np.zeros(n)
    time_per_kwh, price = np.zeros(n), np.zeros(n)
    tw_start[0], tw_end[0] = instance.depot.tw_start_s, instance.depot.tw_end_s
    for i in range(1, n_c + 1):
        c = instance.customers_by_id(i)
        demand[i], service[i] = c.demand_kg, c.service_time_s
        tw_start[i], tw_end[i] = c.tw_start, c.tw_end
    for s in instance.stations:
        tw_start[s.id], tw_end[s.id] = s.tw_start_s, s.tw_end_s
        time_per_kwh[s.id] = instance.time_units_per_hour / s.power_kw
        price[s.id] = s.price + degradation

    a, b, aux, cap, regen = _energy_arrays(
        instance, energy_model, vehicle.payload_max_kg
    )
    floor = vehicle.soc_min_frac * vehicle.capacity_kwh
    soc_range = vehicle.soc_max_frac * vehicle.capacity_kwh - floor
    soc_start = vehicle.soc_init_frac * vehicle.capacity_kwh - floor
    home_reserve = vehicle.home_reserve_kwh
    if energy_model is None:
        soc_start = soc_range = INF
        home_reserve = 0.0

    ids = [s.id for s in instance.stations]
    energy_floor = _energy_floor(a, b, aux, ids)
    dist, dur = instance.distance_m, instance.duration_s
    off = dist > 0
    per_distance = objective.distance + (
        objective.time * float((dur[off] / dist[off]).min())
        + objective.energy * energy_floor * float(((a + aux)[off] / dist[off]).min())
        if off.any() else 0.0
    )

    def with_candidates(k: int) -> Problem:
        return Problem(
            np.ascontiguousarray(instance.distance_m, float),
            np.ascontiguousarray(instance.duration_s, float),
            np.ascontiguousarray(a, float), np.ascontiguousarray(b, float),
            np.ascontiguousarray(aux, float), np.ascontiguousarray(cap, float),
            float(regen), demand, tw_start, tw_end, service, time_per_kwh, price,
            _candidate_table(instance, a, aux, soc_range, home_reserve, k),
            float(vehicle.payload_max_kg), float(soc_start), float(soc_range),
            float(home_reserve), n_c,
            objective.distance, objective.energy, objective.time, objective.battery,
            float(c_vehicle), 0, 0.0,
            bool(np.allclose(instance.distance_m, instance.distance_m.T)),
            energy_floor, float(price[ids].min()) if ids else 0.0, per_distance,
            objective.battery * float(price[ids].min())
            + objective.time * float(time_per_kwh[ids].min()) if ids else 0.0,
        )

    n_st = len(instance.stations) if use_stations and energy_model is not None else 0
    problem = with_candidates(min(N_CANDIDATES, n_st))
    # A customer that cannot be served alone makes every permutation
    # infeasible, so widen the station choice before accepting that.
    k = N_CANDIDATES
    work = make_work(n_c)
    n_bad = _count_unservable(problem, work)
    while n_bad and k < n_st:
        k = min(2 * k, n_st)
        wider = with_candidates(k)
        n_wider = _count_unservable(wider, work)
        if n_wider < n_bad:
            problem, n_bad = wider, n_wider
    return problem


def anchored(
    p: Problem,
    station_ids: list[int],
    anchor: int,
    depart_s: float,
    soc_kwh: float,
    payload_kg: float,
    first_leg_s: np.ndarray,
    tw_start: np.ndarray,
    tw_end: np.ndarray,
) -> Problem:
    """The same problem for one vehicle already on the road: routes leave from
    node `anchor` at `depart_s` with `soc_kwh` above the floor and
    `payload_kg` on board, and still end at the depot. The start is an extra
    last row of the matrices; node ids do not change. The depot may also come
    up on the way (0 in a sequence): the vehicle unloads there and goes on.

    first_leg_s: travel time from the anchor to every node. tw_start, tw_end:
    windows by node, for closed stations and extended deadlines.
    """
    def with_start(m: np.ndarray, row: np.ndarray | None = None) -> np.ndarray:
        return np.concatenate([m, m[anchor][None] if row is None else row[None]])

    empty = p.a_kwh + p.aux_kwh
    empty[:, 0] += p.home_reserve
    cand = with_start(p.cand)
    reach = min(soc_kwh, p.soc_range)
    if station_ids and np.isfinite(p.soc_range):
        # What is within reach depends on the charge left, not a full battery.
        _fill_candidates(
            p.dist[anchor : anchor + 1], p.dist,
            (p.a_kwh + p.b_kwh * payload_kg + p.aux_kwh)[anchor : anchor + 1],
            empty, np.array(station_ids, np.int64), float(reach), p.soc_range,
            cand[-1:])
    tw_start = tw_start.copy()
    tw_start[0] = depart_s
    return p._replace(
        dist=with_start(p.dist), dur=with_start(p.dur, first_leg_s),
        a_kwh=with_start(p.a_kwh), b_kwh=with_start(p.b_kwh),
        aux_kwh=with_start(p.aux_kwh), regen_cap_kwh=with_start(p.regen_cap_kwh),
        tw_start=tw_start, tw_end=tw_end, cand=cand, soc_start=float(reach),
        # Nothing is charged at the start; the DP looks its price up all the same.
        time_per_kwh=np.append(p.time_per_kwh, 0.0),
        price_per_kwh=np.append(p.price_per_kwh, 0.0),
        origin=len(p.dist), load_start=float(payload_kg), symmetric=False,
    )


# --------------------------------------------------------------------- #
# Compiled core
# --------------------------------------------------------------------- #


@njit(cache=True)
def _energy(p, a, b, payload):
    e = p.a_kwh[a, b] + p.b_kwh[a, b] * payload
    if e < 0.0:
        e = -min(-e * p.regen_factor, p.regen_cap_kwh[a, b])
    return e + p.aux_kwh[a, b]


@njit(cache=True)
def _walk(p, seq, frm, t0, t1, end, depart):
    """Drive frm -> seq[t0..t1] -> end; returns (arrival at end, lateness)."""
    late = 0.0
    prev = frm
    for t in range(t0, t1 + 1):
        c = seq[t]
        start = max(depart + p.dur[prev, c], p.tw_start[c])
        late += max(0.0, start - p.tw_end[c])
        depart = start + p.service[c]
        prev = c
    arrival = depart + p.dur[prev, end]
    return arrival, late + max(0.0, arrival - p.tw_end[end])


@njit(cache=True)
def _add_label(p, w, n_lab, gap, tier, nxt, st, cost, time, soc, parent):
    """Keep a label unless dominated; returns the new label count."""
    if time + p.dur[st, nxt] > p.tw_end[nxt] + EPS or n_lab >= len(w.lab_cost):
        return n_lab
    nb = w.n_bucket[gap, tier]
    slot = -1
    # When the bucket is full the label with the worst prospects goes: money
    # spent and time used, less what the charge on board is worth.
    worst = -1
    worst_merit = cost + p.w_time * time - p.kwh_value * soc
    for k in range(nb):
        o = w.bucket[gap, tier, k]
        if w.lab_station[o] == st:
            if (
                w.lab_cost[o] <= cost + EPS
                and w.lab_time[o] <= time + EPS
                and w.lab_soc[o] >= soc - EPS
            ):
                return n_lab
            if (
                cost <= w.lab_cost[o] and time <= w.lab_time[o]
                and soc >= w.lab_soc[o]
            ):
                slot = k
        merit = w.lab_cost[o] + p.w_time * w.lab_time[o] - p.kwh_value * w.lab_soc[o]
        if merit > worst_merit:
            worst, worst_merit = k, merit
    if slot < 0:
        if nb < BUCKET:
            slot = nb
            w.n_bucket[gap, tier] = nb + 1
        elif worst >= 0:
            slot = worst
        else:
            return n_lab
    w.bucket[gap, tier, slot] = n_lab
    w.lab_cost[n_lab], w.lab_time[n_lab], w.lab_soc[n_lab] = cost, time, soc
    w.lab_station[n_lab], w.lab_gap[n_lab] = st, gap
    w.lab_parent[n_lab] = parent
    return n_lab + 1


@njit(cache=True)
def _leg_cost(p, dist, energy, kwh, st):
    return (
        p.w_distance * dist + p.w_energy * energy
        + p.w_battery * kwh * p.price_per_kwh[st]
    )


@njit(cache=True)
def _top_up(w, kwh, s, rate, room, idle_until, top_up):
    """Extra charge that fits before `idle_until` (see evaluator._idle_until).
    Without `top_up` only notes that there was some."""
    if rate <= 0.0 or idle_until <= s + EPS or room <= kwh + EPS:
        return kwh, s
    if not top_up:
        w.idle[0] = 1.0
        return kwh, s
    extra = min(room - kwh, (idle_until - s) / rate)
    return kwh + extra, s + extra * rate


@njit(cache=True)
def _extend(
    p, w, seq, t_last, n_lab, label, final_only, relaxed, omega_tw, ub, top_up,
):
    """Drive on from a stop (label, or the depot when label < 0): close the
    route after each reachable customer and open labels at the next stations.
    Returns (new label count, last customer index closed directly)."""
    if label < 0:
        frm, t0, tier = p.origin, 0, -1
        cost0, ready, soc = 0.0, p.tw_start[0], p.soc_start
        room, rate = 0.0, 0.0
    else:
        frm, t0 = w.lab_station[label], w.lab_gap[label]
        parent = w.lab_parent[label]
        tier = 1 if parent >= 0 and w.lab_gap[parent] == t0 else 0
        cost0, ready, soc = w.lab_cost[label], w.lab_time[label], w.lab_soc[label]
        room, rate = p.soc_range - soc, p.time_per_kwh[frm]
    n_cand = p.cand.shape[2]
    budget = soc + room + EPS
    used = peak = dist = 0.0
    # Time over the customers so far as a function of the departure s from
    # frm: finish = max(s + drive, earliest), punctual iff s <= latest.
    drive, earliest, latest = 0.0, -INF, INF
    prev = frm
    closed = -1
    for t in range(t0 - 1, t_last + 1):
        if t >= t0:
            c = seq[t]
            used += _energy(p, prev, c, w.load[t])
            peak = max(peak, used + (p.home_reserve if c == 0 else 0.0))
            if peak > budget:
                break
            a = p.dur[prev, c]
            dist += p.dist[prev, c]
            latest = min(latest, p.tw_end[c] - drive - a)
            on_time = earliest + a <= p.tw_end[c] + EPS
            earliest = max(earliest + a, p.tw_start[c]) + p.service[c]
            drive += a + p.service[c]
            prev = c
            start = ready + max(0.0, peak - soc) * rate
            on_time = on_time and start <= latest + EPS
            if not on_time and not relaxed:
                break

            if t == t_last or not final_only:
                # Straight home.
                e = _energy(p, c, 0, w.load[t + 1])
                need = max(peak, used + e + p.home_reserve)
                home = False
                if need <= budget:
                    closed = t
                    kwh = max(0.0, need - soc)
                    s = ready + kwh * rate
                    arr = max(s + drive, earliest) + p.dur[c, 0]
                    late = 0.0
                    if s > latest + EPS or arr > p.tw_end[0] + EPS or not on_time:
                        if relaxed:
                            arr, late = _walk(p, seq, frm, t0, t, 0, s)
                        else:
                            late = INF
                    total = (
                        cost0 + _leg_cost(p, dist + p.dist[c, 0], used + e, kwh, frm)
                        + p.w_time * arr
                    )
                    home = late == 0.0
                    if late > 0.0:
                        total = total + omega_tw * late if relaxed else INF
                    if total < w.close_cost[t]:
                        w.close_cost[t], w.close_label[t] = total, label
                        w.close_s1[t] = w.close_s2[t] = -1
                if not home and on_time:
                    # Home through one, or if needed two, more stations: the
                    # charge does not reach, or buying it all before these
                    # customers would make one of them late.
                    for k in range(n_cand):
                        g = p.cand[c, 0, k]
                        if g < 0:
                            break
                        e = _energy(p, c, g, w.load[t + 1])
                        need = max(peak, used + e)
                        if need > budget:
                            continue
                        kwh = max(0.0, need - soc)
                        kwh, s = _top_up(
                            w, kwh, ready + kwh * rate, rate, room,
                            min(latest, earliest - drive), top_up)
                        at_g = max(s + drive, earliest) + p.dur[c, g]
                        at_g = max(at_g, p.tw_start[g])
                        if s > latest + EPS or at_g > p.tw_end[g] + EPS:
                            continue
                        soc_g = soc + kwh - used - e
                        cost_g = cost0 + _leg_cost(
                            p, dist + p.dist[c, g], used + e, kwh, frm
                        )
                        _close_from(p, w, t, label, g, -1, cost_g, at_g, soc_g)
                        straight = _energy(p, g, 0, w.load[t + 1]) + p.home_reserve
                        if straight <= p.soc_range + EPS:
                            continue
                        for m in range(n_cand):
                            h = p.cand[g, 0, m]
                            if h < 0:
                                break
                            e2 = _energy(p, g, h, w.load[t + 1])
                            if e2 > p.soc_range + EPS:
                                continue
                            kwh2 = max(0.0, e2 - soc_g)
                            at_h = at_g + kwh2 * p.time_per_kwh[g] + p.dur[g, h]
                            at_h = max(at_h, p.tw_start[h])
                            if at_h > p.tw_end[h] + EPS:
                                continue
                            cost_h = cost_g + _leg_cost(p, p.dist[g, h], e2, kwh2, g)
                            _close_from(
                                p, w, t, label, g, h, cost_h, at_h,
                                soc_g + kwh2 - e2,
                            )
            if not on_time:
                break

        # Stop at a station before the next customer. At most two stations in
        # a row (tier 1 labels do not open a third).
        if t == t_last or (t < t0 and tier == 1):
            continue
        nxt = seq[t + 1]
        new_tier = 1 if t < t0 and label >= 0 else 0
        for k in range(n_cand):
            g = p.cand[prev, nxt, k]
            if g < 0:
                break
            if g == frm and t < t0:
                continue
            e = _energy(p, prev, g, w.load[t + 1])
            need = max(peak, used + e)
            if need > budget:
                continue
            kwh = max(0.0, need - soc)
            kwh, s = _top_up(
                w, kwh, ready + kwh * rate, rate, room,
                min(latest, earliest - drive), top_up)
            at_g = max(max(s + drive, earliest) + p.dur[prev, g], p.tw_start[g])
            if s > latest + EPS or at_g > p.tw_end[g] + EPS:
                continue
            cost_g = cost0 + _leg_cost(
                p, dist + p.dist[prev, g], used + e, kwh, frm)
            # With one target the rest of the drive bounds what is left.
            if final_only:
                kwh_left = p.energy_floor * (
                    _energy(p, g, nxt, w.load[t + 1]) + w.to_go_kwh[t + 1])
                if (
                    cost_g + p.w_distance * (p.dist[g, nxt] + w.to_go[t + 1])
                    + p.w_time * max(
                        at_g + p.dur[g, nxt] + w.to_go_time[t + 1], w.to_go_time[-1])
                    + p.w_energy * kwh_left
                    + p.w_battery * p.min_price * max(
                        0.0, kwh_left + p.home_reserve - (soc + kwh - used - e))
                ) >= ub:
                    continue
            n_lab = _add_label(
                p, w, n_lab, t + 1, new_tier, nxt, g, cost_g, at_g,
                soc + kwh - used - e, label,
            )
    return n_lab, closed


@njit(cache=True)
def _close_from(p, w, t, label, g, h, cost, ready, soc):
    """Finish a route at the depot from final station h (or g when h < 0)."""
    last = h if h >= 0 else g
    e = _energy(p, last, 0, w.load[t + 1])
    if e + p.home_reserve > p.soc_range + EPS:
        return
    kwh = max(0.0, e + p.home_reserve - soc)
    arr = ready + kwh * p.time_per_kwh[last] + p.dur[last, 0]
    if arr > p.tw_end[0] + EPS:
        return
    total = cost + _leg_cost(p, p.dist[last, 0], e, kwh, last) + p.w_time * arr
    if total < w.close_cost[t]:
        w.close_cost[t], w.close_label[t] = total, label
        w.close_s1[t], w.close_s2[t] = g, h


@njit(cache=True)
def _solve_from(p, w, seq, m, final_only, relaxed, omega_tw, ub=INF):
    """Cost of serving seq[0..j] for every j < m (only j = m-1 when
    `final_only`), into w.close_*. Returns the number of j examined."""
    load = p.load_start
    depart = p.tw_start[0]
    prev = p.origin
    t_last = -1
    w.load[0] = load
    for t in range(m):  # load and station-free time windows bound the segment
        c = seq[t]
        load = load + p.demand[c] if c else 0.0  # the depot empties the van
        if load > p.payload_max + EPS:
            break
        start = max(depart + p.dur[prev, c], p.tw_start[c])
        late = start > p.tw_end[c] + EPS
        if late and not relaxed:
            break
        w.load[t + 1] = load
        w.close_cost[t] = INF
        w.close_label[t] = w.close_s1[t] = w.close_s2[t] = -1
        w.n_bucket[t, 0] = w.n_bucket[t, 1] = 0
        t_last = t
        depart = start + p.service[c]
        prev = c
        if late:
            break
    if t_last < 0 or (final_only and t_last < m - 1):
        return 0
    if final_only:
        w.to_go[m] = w.to_go_time[m] = w.to_go_kwh[m] = 0.0
        for t in range(t_last, -1, -1):
            c, nxt = seq[t], seq[t + 1] if t < t_last else 0
            w.to_go[t] = w.to_go[t + 1] + p.dist[c, nxt]
            w.to_go_time[t] = w.to_go_time[t + 1] + p.service[c] + p.dur[c, nxt]
            w.to_go_kwh[t] = w.to_go_kwh[t + 1] + _energy(p, c, nxt, w.load[t + 1])
        # Last slot: when the whole route ends at the earliest.
        w.to_go_time[-1] = depart + p.dur[prev, 0]
    # Charging in idle time never hurts when charge has no price, so then the
    # plain pass is skipped; otherwise both rules are tried.
    n_lab = 0
    w.idle[0] = 1.0 if p.w_battery == 0.0 else 0.0
    for top_up in (False, True):
        if top_up != (w.idle[0] > 0.0):
            continue
        for gap in range(t_last + 1):
            w.n_bucket[gap, 0] = w.n_bucket[gap, 1] = 0
        n_lab, closed = _extend(
            p, w, seq, t_last, n_lab, -1, final_only, relaxed, omega_tw, ub, top_up)
        if closed == t_last:
            break  # the battery alone covers every segment
        for gap in range(t_last + 1):
            for tier in range(2):
                k = 0
                while k < w.n_bucket[gap, tier]:
                    n_lab, _ = _extend(
                        p, w, seq, t_last, n_lab, w.bucket[gap, tier, k],
                        final_only, relaxed, omega_tw,
                        min(ub, w.close_cost[t_last]), top_up,
                    )
                    k += 1
    return t_last + 1


@njit(cache=True)
def sequence_cost(p, w, seq, m, relaxed=False, omega_tw=0.0, ub=INF):
    """Cost of one vehicle serving seq[:m] in order, including its fixed
    cost; INF when no feasible plan was found, 0 when there is nothing to do.
    Plans costing `ub` or more may be reported as INF."""
    if m == 0:
        return 0.0
    if _solve_from(p, w, seq, m, True, relaxed, omega_tw, ub - p.c_vehicle) < m:
        return INF
    return p.c_vehicle + w.close_cost[m - 1]


@njit(cache=True)
def _count_unservable(p, w):
    bad = 0
    seq = np.zeros(1, np.int64)
    for c in range(1, p.n_customers + 1):
        seq[0] = c
        if not np.isfinite(sequence_cost(p, w, seq, 1)):
            bad += 1
    return bad


@njit(cache=True)
def _route_nodes(w, seq, m, out):
    """Full node list of the plan behind w.close_*[m-1]; returns its length.
    Must directly follow `sequence_cost(..., m)`."""
    n = 0
    out[n] = 0
    n += 1
    if w.close_s2[m - 1] >= 0:
        out[n] = w.close_s2[m - 1]
        n += 1
    if w.close_s1[m - 1] >= 0:
        out[n] = w.close_s1[m - 1]
        n += 1
    lab = w.close_label[m - 1]
    for t in range(m - 1, -1, -1):
        out[n] = seq[t]
        n += 1
        while lab >= 0 and w.lab_gap[lab] == t:
            out[n] = w.lab_station[lab]
            n += 1
            lab = w.lab_parent[lab]
    out[n] = 0
    n += 1
    out[:n] = out[:n][::-1].copy()
    return n


@njit(cache=True)
def split_kernel(p, w, tour, relaxed, omega_tw):
    """Prins' Split over `tour`: returns (total cost, prev) where prev[j] is
    the start of the last segment of the best partition of tour[:j]."""
    n = len(tour)
    best = np.full(n + 1, INF)
    prev = np.full(n + 1, -1, np.int64)
    best[0] = 0.0
    for i in range(n):
        if not np.isfinite(best[i]):
            continue
        k = _solve_from(p, w, tour[i:], n - i, False, relaxed, omega_tw)
        base = best[i] + p.c_vehicle
        for j in range(k):
            total = base + w.close_cost[j]
            if total < best[i + j + 1]:
                best[i + j + 1] = total
                prev[i + j + 1] = i
    return best[n], prev


@njit(cache=True)
def split_capped_kernel(p, w, tour, relaxed, omega_tw, max_routes, unserved):
    """Split with at most `max_routes` segments, where a customer may be left
    out at cost `unserved`. best[v, j]: cheapest way to deal with tour[:j]
    using v routes. Returns (total cost, routes used, prev) with prev[v, j]
    the start of the last segment, or -2 if customer j-1 is left out."""
    n = len(tour)
    best = np.full((max_routes + 1, n + 1), INF)
    prev = np.full((max_routes + 1, n + 1), -1, np.int64)
    best[0, 0] = 0.0
    for i in range(n):
        for v in range(max_routes + 1):
            if best[v, i] + unserved < best[v, i + 1]:
                best[v, i + 1] = best[v, i] + unserved
                prev[v, i + 1] = -2
        if not np.isfinite(best[:max_routes, i].min()):
            continue
        k = _solve_from(p, w, tour[i:], n - i, False, relaxed, omega_tw)
        for v in range(max_routes):
            base = best[v, i] + p.c_vehicle
            for j in range(k):
                total = base + w.close_cost[j]
                if total < best[v + 1, i + j + 1]:
                    best[v + 1, i + j + 1] = total
                    prev[v + 1, i + j + 1] = i
    used = int(np.argmin(best[:, n]))
    return best[used, n], used, prev


def pack(seqs, spare: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Customer sequences as a padded array and their lengths. Rows have room
    for every customer of all rows, plus `spare`."""
    length = np.array([len(s) for s in seqs], np.int64)
    rows = np.zeros((len(seqs), int(length.sum()) + spare + 1), np.int64)
    for r, s in enumerate(seqs):
        rows[r, : len(s)] = s
    return rows, length


@njit(cache=True)
def _all_routes(p, w, rows, length, relaxed, omega_tw, out, out_len):
    """Station-inserted route of every row; length 0 where there is none."""
    for r in range(len(length)):
        cost = sequence_cost(p, w, rows[r], length[r], relaxed, omega_tw)
        out_len[r] = (
            _route_nodes(w, rows[r], length[r], out[r]) if np.isfinite(cost) else 0)


def routes_for(
    p: Problem, w: Work, seqs: list[list[int]], relaxed=False, omega_tw=0.0,
) -> list[list[int] | None]:
    """`route_for` over many sequences in one compiled call: crossing from
    Python into Numba costs more than solving a typical route."""
    if not seqs:
        return []
    rows, length = pack(seqs)
    out = np.zeros((len(seqs), 4 * int(length.max()) + 8), np.int64)
    out_len = np.zeros(len(seqs), np.int64)
    _all_routes(p, w, rows, length, relaxed, float(omega_tw), out, out_len)
    return [out[r, :k].tolist() if k else None for r, k in enumerate(out_len)]


def route_for(
    p: Problem, w: Work, customers: list[int], relaxed=False, omega_tw=0.0,
) -> list[int] | None:
    """Station-inserted route [0, ..., 0] for one customer sequence, or None."""
    return routes_for(p, w, [customers], relaxed, omega_tw)[0]


__all__ = [
    "Problem", "Work", "anchored", "build_problem", "make_work", "pack", "route_for",
    "routes_for", "sequence_cost", "split_capped_kernel", "split_kernel",
]
