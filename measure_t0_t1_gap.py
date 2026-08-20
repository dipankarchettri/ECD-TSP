"""Measure T0 vs T1 cost gap on real routes.

Usage: python3 measure_t0_t1_gap.py [--instances <name>...]
"""

from __future__ import annotations

import sys
from itertools import permutations
from pathlib import Path

import numpy as np

from evrp.data.benchmark import parse_schneider
from evrp.domain.entities import Arc, Vehicle, Instance, Depot, Customer, Station, LatLon
from evrp.model.energy import AbstractUnitRateModel, ConstantRateModel
from evrp.optimise.split import prins_split
from evrp.optimise.evaluator import evaluate_route
from evrp.optimise.lp_charging import solve_charging_lp
from evrp.optimise.types import Node, VehicleSpec
from evrp.ga.chromosome import Chromosome
from evrp.ga.engine import _rng
from evrp.ga.operators import mutate

DATA_DIR = Path("data/instances/benchmark/schneider")


# --------------------------------------------------------------------------- #
# Benchmark instance measurement
# --------------------------------------------------------------------------- #


def _node_from_id(node_id, instance, stations):
    if node_id == 0:
        return Node(name="depot", service_time=0.0,
                    tw_start=instance.depot.tw_start_s,
                    tw_end=instance.depot.tw_end_s)
    if node_id in stations:
        s = stations[node_id]
        return Node(name=f"s_{node_id}", is_station=True,
                    service_time=getattr(s, "service_time_s", 0.0),
                    tw_start=getattr(s, "tw_start_s", 0),
                    tw_end=getattr(s, "tw_end_s", 1e9),
                    power_kw=getattr(s, "power_kw", 0.0),
                    price=getattr(s, "price", 0.0))
    c = instance.customers_by_id(node_id)
    return Node(name=f"c_{node_id}", service_time=c.service_time_s,
                tw_start=c.tw_start, tw_end=c.tw_end)


def _build_arc_arrays(route_nodes, instance, energy_model):
    n = len(route_nodes)
    arc_energy = np.zeros(n - 1)
    arc_time = np.zeros(n - 1)
    for i in range(n - 1):
        prev_id = route_nodes[i]
        curr_id = route_nodes[i + 1]
        arc_time[i] = instance.duration_s[prev_id, curr_id]
        if energy_model is not None:
            arc_dist = instance.distance_m[prev_id, curr_id]
            arc = Arc(prev_id, curr_id, arc_dist, arc_time[i], 0.0)
            arc_energy[i] = energy_model.arc_energy(arc, 0.0, 22.0)
    return arc_energy, arc_time


def score_t0(route, instance, energy_model, vehicle, stations):
    result = evaluate_route(route, instance, energy_model, vehicle, stations, charge_policy="greedy")
    cb = result.cost
    time_duration = cb.time - instance.depot.tw_start_s
    total = cb.distance + cb.energy + time_duration + cb.penalty
    return total, result


def score_t1(route, instance, energy_model, vehicle, stations):
    nodes = [_node_from_id(nid, instance, stations) for nid in route]
    vspec = VehicleSpec.from_vehicle(vehicle)
    arc_energy, arc_time = _build_arc_arrays(route, instance, energy_model)
    result = solve_charging_lp(nodes, arc_energy, arc_time, vspec)
    if not result.feasible:
        return float("inf"), result, 0.0
    dist = sum(instance.distance_m[route[k], route[k + 1]] for k in range(len(route) - 1))
    total_arc_energy = float(arc_energy.sum())
    time_elapsed = float(result.service_start[-1] - result.service_start[0])
    penalty_late = float(result.lateness.sum())
    penalty_soc = float(result.soc_shortfall.sum())
    total = dist + total_arc_energy + time_elapsed + penalty_late + 500.0 * penalty_soc
    return total, result, result.true_cost


# --------------------------------------------------------------------------- #
# Synthetic instance measurement (where charging actually binds)
# --------------------------------------------------------------------------- #


def build_synthetic_instance(n_customers=10, n_stations=3, battery_kwh=30.0,
                              rate_kwh_km=0.2, seed=42):
    np.random.seed(seed)
    depot = Depot(coords=LatLon(lat=50.0, lon=50.0), tw_start_s=0, tw_end_s=28800)
    customers = tuple(
        Customer(id=i+1, demand_kg=20+np.random.randint(0,30), service_time_s=900,
                 tw_start=int(3600+np.random.randint(0,4*3600)),
                 tw_end=int(14*3600+np.random.randint(0,2*3600)),
                 coords=LatLon(lat=10+np.random.uniform(0,80), lon=10+np.random.uniform(0,80)))
        for i in range(n_customers))
    stations = tuple(
        Station(id=n_customers+1+i, coords=LatLon(lat=10+np.random.uniform(0,80), lon=10+np.random.uniform(0,80)),
                power_kw=50.0 if i==0 else 22.0)
        for i in range(n_stations))
    n = 1 + n_customers + n_stations
    coords = [depot.coords] + [c.coords for c in customers] + [s.coords for s in stations]
    dist = np.zeros((n, n))
    dur = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            if i != j:
                d = np.sqrt((coords[i].lat-coords[j].lat)**2 + (coords[i].lon-coords[j].lon)**2)
                dist[i, j] = d * 1000.0
                dur[i, j] = d * 1000.0 / 11.1
    vehicle = type('V', (), {'id':0, 'capacity_kwh':battery_kwh, 'payload_max_kg':200.0,
                             'soc_min_frac':0.15, 'soc_max_frac':1.0,
                             'soc_init_frac':1.0, 'soc_end_frac':0.0})()
    instance = Instance(metadata={}, depot=depot, customers=customers, stations=stations,
                        vehicles=(vehicle,), distance_m=dist, duration_s=dur,
                        elevation_m=None, elevation_delta_m=None, temperature_c=None)
    energy_model = ConstantRateModel(rate_kwh_per_km=rate_kwh_km)
    stations_dict = {s.id: s for s in stations}
    return instance, vehicle, energy_model, stations_dict


def generate_synthetic_routes(n_samples=500, n_customers=10, n_stations=3, seed=123):
    """Generate diverse routes that include stations."""
    np.random.seed(seed)
    station_ids = set(range(n_customers+1, n_customers+1+n_stations))
    feasible_routes = []
    charged_routes = []

    for _ in range(n_samples):
        n_cust = np.random.randint(3, min(8, n_customers+1))
        n_stn = np.random.randint(1, min(3, n_stations+1))
        custs = np.random.choice(range(1, n_customers+1), n_cust, replace=False)
        stns = np.random.choice(list(station_ids), n_stn, replace=False)

        for perm in permutations(custs):
            custs_list = list(perm)
            route = [0]
            for i, c in enumerate(custs_list):
                route.append(c)
                if len(stns) > 0 and i < len(stns) and np.random.random() < 0.7:
                    route.append(stns[i % len(stns)])
            route.append(0)

            feasible_routes.append(route)
            if len(feasible_routes) >= 3000:
                break
        if len(feasible_routes) >= 3000:
            break

    return feasible_routes


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #


def main():
    instances = sys.argv[1:] or ["synthetic"]

    for inst_name in instances:
        if inst_name == "synthetic":
            print(f"\n{'='*70}")
            print(f"SYNTHETIC INSTANCE (energy-constrained routing)")
            print(f"{'='*70}")

            instance, vehicle, energy_model, stations_dict = build_synthetic_instance(
                n_customers=10, n_stations=3, battery_kwh=30.0, rate_kwh_km=0.2)
            print(f"  Customers: 10, Stations: 3, Battery: 30 kWh, soc_min: 0.15")
            print(f"  Energy rate: 0.2 kWh/km")

            routes = generate_synthetic_routes(n_samples=500)
            print(f"  Generated {len(routes)} candidate routes")

            # Score with T0 and T1
            t0_charges = []
            t1_charges = []
            t0_times = []
            t1_times = []
            n_t0_feas = 0
            n_t1_feas = 0

            for route in routes:
                t0_total, t0_res = score_t0(route, instance, energy_model, vehicle, stations_dict)
                charge_t0 = sum(t0_res.charge_kwh.values())

                if t0_res.feasible:
                    n_t0_feas += 1

                # T1
                nodes = [_node_from_id(nid, instance, stations_dict) for nid in route]
                vspec = VehicleSpec.from_vehicle(vehicle)
                ae = np.array([energy_model.arc_energy(
                    Arc(route[i], route[i+1], instance.distance_m[route[i],route[i+1]],
                        instance.duration_s[route[i],route[i+1]], 0.0), 0.0, 22.0)
                    for i in range(len(route)-1)])
                at = np.array([instance.duration_s[route[i],route[i+1]] for i in range(len(route)-1)])
                t1_res = solve_charging_lp(nodes, ae, at, vspec)

                if t1_res.feasible:
                    n_t1_feas += 1

                charge_t1 = float(t1_res.energy_purchased.sum())
                t0_time = t0_res.cost.time - instance.depot.tw_start_s
                t1_time = float(t1_res.service_start[-1] - t1_res.service_start[0])

                t0_charges.append(charge_t0)
                t1_charges.append(charge_t1)
                t0_times.append(t0_time)
                t1_times.append(t1_time)

            charged_t0 = [c for c in t0_charges if c > 0.01]
            charged_t1 = [c for c in t1_charges if c > 0.01]

            print(f"\n  Feasible: T0={n_t0_feas}/{len(routes)}, T1={n_t1_feas}/{len(routes)}")
            print(f"  Routes with charging: {len(charged_t0)}/{len(routes)} (T0 > 0), "
                  f"{len(charged_t1)}/{len(routes)} (T1 > 0)")

            if charged_t0:
                gaps = [t0 - t1 for t0, t1 in zip(t0_charges, t1_charges) if t1 != float("inf")]
                time_gaps = [t0 - t1 for t0, t1 in zip(t0_times, t1_times)]

                print(f"\n  CHARGE COMPARISON:")
                print(f"    T0 mean charge:  {np.mean(charged_t0):.2f} kWh "
                      f"(range [{np.min(charged_t0):.2f}, {np.max(charged_t0):.2f}])")
                print(f"    T1 mean charge:  {np.mean(charged_t1):.2f} kWh "
                      f"(range [{np.min(charged_t1):.2f}, {np.max(charged_t1):.2f}])")
                print(f"    Charge gap (T0-T1): mean={np.mean(gaps):.3f} kWh, "
                      f"median={np.median(gaps):.3f}")
                print(f"    T0 > T1 (greedy over-charges): "
                      f"{np.sum(np.array(gaps) > 0)}/{len(gaps)} "
                      f"({100*np.mean(np.array(gaps) > 0):.0f}%)")

                print(f"\n  TIME COMPARISON:")
                print(f"    T0 mean time:  {np.mean(t0_times):.0f}s")
                print(f"    T1 mean time:  {np.mean(t1_times):.0f}s")
                print(f"    Time gap (T0-T1): mean={np.mean(time_gaps):.1f}s")
                print(f"    T0 < T1 (T0 misses waiting): "
                      f"{np.sum(np.array(time_gaps) < 0)}/{len(time_gaps)}")

                # Worked example
                best_idx = np.argsort(gaps)[-1]
                route = routes[best_idx]
                t0_res = score_t0(route, instance, energy_model, vehicle, stations_dict)[1]
                route_ae, route_at = _build_arc_arrays(route, instance, energy_model)
                t1_res = solve_charging_lp(
                    [_node_from_id(nid, instance, stations_dict) for nid in route],
                    route_ae, route_at, vspec)
                print(f"\n  Worked example (largest gap):")
                print(f"    Route: {route}")
                print(f"    T0 charge: {t0_charges[best_idx]:.2f} kWh")
                print(f"    T1 charge: {t1_charges[best_idx]:.2f} kWh")
                print(f"    Charge gap: {gaps[best_idx]:.3f} kWh")
                print(f"    LP energy_purchased per node: {t1_res.energy_purchased}")
                nonzero = [i for i, l in enumerate(t1_res.lambda_soc) if abs(l) > 0.001]
                print(f"    LP lambda_nonzero: {nonzero}")
            else:
                print("  No routes required charging.")

        else:
            # Benchmark instance
            path = DATA_DIR / f"{inst_name}.txt"
            if not path.exists():
                print(f"SKIP {inst_name}: no file at {path}")
                continue

            print(f"\n{'='*70}")
            print(f"INSTANCE: {inst_name}")
            print(f"{'='*70}")

            instance = parse_schneider(path)
            r = instance.metadata["consumption_rate"]
            v = instance.metadata["velocity"]
            energy_model = AbstractUnitRateModel(rate=r / (v * 3600.0))

            vehicle = Vehicle(id=instance.vehicles[0].id,
                              capacity_kwh=instance.vehicles[0].capacity_kwh,
                              payload_max_kg=instance.vehicles[0].payload_max_kg,
                              soc_min_frac=0.15, soc_max_frac=1.0,
                              soc_init_frac=1.0, soc_end_frac=0.0)
            stations = {s.id: s for s in instance.stations}

            print(f"  Customers: {len(instance.customers)}, Stations: {len(instance.stations)}")
            print(f"  Battery: {vehicle.capacity_kwh} kWh, soc_min: {vehicle.soc_min_frac}")

            # Generate routes
            routes_list = []
            for i in range(20):
                start = ((i % len(instance.customers)) + 1)
                chrom = Chromosome.nearest_neighbour(
                    instance, vehicle, energy_model,
                    _rng(42, f"nn_init_{i}"),
                    start_customer=start)
                for p in range((i % 5) + 1):
                    chrom = mutate(chrom, 0.3, _rng(42, f"perturb_{i}_{p}"))
                routes, _ = prins_split(chrom.genes, instance, energy_model, vehicle, stations, relaxed=False)
                if routes:
                    routes_list.extend(routes)
            while len(routes_list) < 50:
                chrom = Chromosome.random(len(instance.customers), _rng(99, f"rnd_{len(routes_list)}"))
                routes, _ = prins_split(chrom.genes, instance, energy_model, vehicle, stations, relaxed=False)
                if routes:
                    routes_list.extend(routes)

            t0_costs = []
            t1_costs = []
            t0_breakdowns = []
            t1_results = []
            lp_true_costs = []

            for route in routes_list[:50]:
                t0_total, t0_res = score_t0(route, instance, energy_model, vehicle, stations)
                t0_costs.append(t0_total)
                t0_breakdowns.append(t0_res.cost)
                t1_total, t1_res, lp_true = score_t1(route, instance, energy_model, vehicle, stations)
                t1_costs.append(t1_total)
                t1_results.append((t1_res, lp_true))

            time_gaps = []
            pen_gaps = []
            for idx in range(len(t0_costs)):
                t0_cb = t0_breakdowns[idx]
                t1_lp = t1_results[idx][0]
                t0_time = t0_cb.time - instance.depot.tw_start_s
                t1_time = float(t1_lp.service_start[-1] - t1_lp.service_start[0])
                time_gaps.append(t0_time - t1_time)
                t0_pen = t0_cb.penalty
                t1_pen = float(t1_lp.lateness.sum() + 500.0 * t1_lp.soc_shortfall.sum())
                pen_gaps.append(t0_pen - t1_pen)

            time_gaps = np.array(time_gaps)
            pen_gaps = np.array(pen_gaps)

            print(f"\n  T0 cost stats: min={np.min(t0_costs):.1f} max={np.max(t0_costs):.1f} "
                  f"mean={np.mean(t0_costs):.1f} median={np.median(t0_costs):.1f}")
            print(f"  T1 cost stats: min={np.min(t1_costs):.1f} max={np.max(t1_costs):.1f} "
                  f"mean={np.mean(t1_costs):.1f} median={np.median(t1_costs):.1f}")
            print(f"  Time gap (T0-T1): mean={np.mean(time_gaps):.1f}s")
            print(f"  Penalty gap (T0-T1): mean={np.mean(pen_gaps):.1f}")
            print(f"  T0 < T1 (T0 misses waiting): {np.sum(time_gaps < 0)}/{len(time_gaps)}")

            if np.mean(pen_gaps) != 0:
                print(f"  T0 > T1 (penalties): {np.sum(pen_gaps > 0)}/{len(pen_gaps)}")
                print(f"  This means T1 finds more violations (charging needs T0 doesn't address)")


if __name__ == "__main__":
    main()
