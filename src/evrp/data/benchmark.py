"""Benchmark instance parsers — Solomon VRPTW and Schneider E-VRPTW.

Both produce the same ``Instance`` type.  Benchmark instances use abstract
units where travel time equals Euclidean distance regardless of the ``v``
parameter (the verifier implementation confirms this: ``getTravelTime``
returns ``getTravelDistance`` directly).  Do NOT interpret distance_m as
metres or duration_s as seconds.

Schneider node indexing differs from our convention:
  - Ours: depot=0, customers 1..C, stations C+1..C+S
  - Verifier: depot=0, stations 1..S, customers S+1..S+C
The reverse mapping (sequential ID → original StringID) is stored in
``instance.metadata["id_map"]`` for verifier compatibility.
"""

from __future__ import annotations

import csv
import math
import re
from pathlib import Path

import numpy as np

from evrp.domain.entities import (
    Customer,
    Depot,
    Instance,
    LatLon,
    Station,
    Vehicle,
)
from evrp.domain.solution import CostBreakdown, Route, Solution
from evrp.model.energy import AbstractUnitRateModel

# ------------------------------------------------------------------ #
# Solomon capacities — keyed by class prefix
# ------------------------------------------------------------------ #

_SOLOMON_CAPACITIES: dict[str, dict] = {
    "C1": {"vehicles": 25, "capacity": 200},
    "C2": {"vehicles": 25, "capacity": 700},
    "R1": {"vehicles": 25, "capacity": 200},
    "R2": {"vehicles": 25, "capacity": 1000},
    "RC1": {"vehicles": 25, "capacity": 200},
    "RC2": {"vehicles": 25, "capacity": 1000},
}

# ------------------------------------------------------------------ #
# Helpers
# ------------------------------------------------------------------ #


def _euclidean_dist(x1: float, y1: float, x2: float, y2: float) -> float:
    return math.sqrt((x1 - x2) ** 2 + (y1 - y2) ** 2)


def _solomon_prefix(path: Path) -> str:
    """Extract class prefix from instance filename. E.g. C101.csv -> C1."""
    stem = path.stem  # "C101"
    return stem[:2]  # "C1"


def _load_solomon_capacity(prefix: str) -> tuple[int, float]:
    if prefix not in _SOLOMON_CAPACITIES:
        raise ValueError(
            f"Unknown Solomon class prefix '{prefix}'. "
            f"Known: {sorted(_SOLOMON_CAPACITIES)}"
        )
    entry = _SOLOMON_CAPACITIES[prefix]
    return entry["vehicles"], entry["capacity"]


def _benchmark_energy_model(rate: float) -> AbstractUnitRateModel:
    return AbstractUnitRateModel(rate=rate)


# ------------------------------------------------------------------ #
# Solomon parser
# ------------------------------------------------------------------ #


def parse_solomon(path: str | Path) -> Instance:
    """Parse a Solomon VRPTW instance (CSV format).

    The instance uses abstract units: distance and duration are numerically
    identical.  Do NOT divide by speed_mps.

    Vehicle capacity is looked up from a hardcoded table by class prefix
    (e.g. ``C101`` → class ``C1`` → capacity 200).
    """
    path = Path(path)
    prefix = _solomon_prefix(path)
    n_vehicles, capacity = _load_solomon_capacity(prefix)

    customers: list[Customer] = []
    depot: Depot | None = None

    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            cust_no = int(row["CUST NO."])
            x = float(row["XCOORD."])
            y = float(row["YCOORD."])
            demand = float(row["DEMAND"])
            ready = float(row["READY TIME"])
            due = float(row["DUE DATE"])
            service = float(row["SERVICE TIME"])

            if cust_no == 1 and demand == 0:
                depot = Depot(
                    coords=LatLon(lat=y, lon=x), tw_start_s=ready, tw_end_s=due
                )
            else:
                customers.append(
                    Customer(
                        id=len(customers) + 1,
                        demand_kg=demand,
                        service_time_s=service,
                        tw_start=ready,
                        tw_end=due,
                        coords=LatLon(lat=y, lon=x),
                    )
                )

    assert depot is not None, "Solomon instance must have a depot (cust_no=1, demand=0)"
    assert len(customers) == 100, f"Expected 100 customers, got {len(customers)}"

    node_coords: list[LatLon] = [depot.coords] + [c.coords for c in customers]
    n = 1 + len(customers)  # depot + customers, no stations

    dist = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            if i != j:
                dist[i, j] = _euclidean_dist(
                    node_coords[i].lat,
                    node_coords[i].lon,
                    node_coords[j].lat,
                    node_coords[j].lon,
                )

    # Abstract units: duration == distance
    dur = dist.copy()
    temp = None

    vehicle = Vehicle(
        id=0,
        capacity_kwh=25.0,
        payload_max_kg=capacity,
        soc_min_frac=0.0,
        soc_max_frac=1.0,
        soc_init_frac=1.0,
        soc_end_frac=0.0,
    )
    assert vehicle.soc_min_frac == 0.0
    assert vehicle.soc_max_frac == 1.0
    assert vehicle.soc_init_frac == 1.0
    assert vehicle.soc_end_frac == 0.0

    metadata = {
        "source": "solomon",
        "instance_name": path.stem,
        "class_prefix": prefix,
        "n_vehicles": n_vehicles,
        "routing_provider": "euclidean",
        "elevation_mode": "none",
        "energy_model": None,
        "id_map": {i: str(i) for i in range(n)},
    }

    return Instance(
        metadata=metadata,
        depot=depot,
        customers=tuple(customers),
        stations=(),
        vehicles=(vehicle,),
        distance_m=dist,
        duration_s=dur,
        elevation_m=None,
        elevation_delta_m=None,
        temperature_c=temp,
    )


# ------------------------------------------------------------------ #
# Schneider parser
# ------------------------------------------------------------------ #


def _parse_schneider_properties(lines: list[str], start: int) -> dict:
    """Parse the 5 property lines at the bottom of a Schneider file."""
    props = {}
    pattern = re.compile(r"/\s*([^/]+)\s*/")
    keys = ["Q", "C", "r", "g", "v"]
    for i, key in enumerate(keys):
        m = pattern.search(lines[start + i])
        if not m:
            raise ValueError(f"Could not parse property line: {lines[start + i]}")
        props[key] = float(m.group(1))
    return props


def parse_schneider(path: str | Path) -> Instance:
    """Parse a Schneider E-VRPTW instance.

    Node types: d=depot, f=recharging station, c=customer.
    S0 is intentionally at the same coordinates as D0 — do NOT deduplicate.

    Our node indexing: depot=0, customers 1..C, stations C+1..C+S.
    Verifier uses: depot=0, stations 1..S, customers S+1..S+C.
    Reverse mapping stored in metadata["id_map"].
    """
    path = Path(path)
    lines = path.read_text().splitlines()

    # Find where nodes end and properties begin
    prop_start = None
    for i in range(len(lines) - 1, -1, -1):
        if lines[i].strip().startswith("Q Vehicle"):
            prop_start = i
            break

    if prop_start is None:
        raise ValueError(f"No vehicle properties found in {path}")

    props = _parse_schneider_properties(lines, prop_start)
    Q = props["Q"]  # battery capacity (kWh)
    C_cap = props["C"]  # payload capacity (kg)
    r = props["r"]  # fuel consumption rate (kWh per unit distance)
    g = props["g"]  # inverse refueling rate (time per unit energy)
    v = props["v"]  # average velocity (units per time)

    nodes_raw: list[dict] = []
    for line in lines[1:prop_start]:  # skip header
        line = line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) < 7:
            continue
        nodes_raw.append(
            {
                "name": parts[0],
                "type": parts[1],
                "x": float(parts[2]),
                "y": float(parts[3]),
                "demand": float(parts[4]),
                "ready": float(parts[5]),
                "due": float(parts[6]),
                "service": float(parts[7]) if len(parts) > 7 else 0.0,
            }
        )

    # Separate by type — keep original order for id_map
    depot_nodes = [n for n in nodes_raw if n["type"] == "d"]
    station_nodes = [n for n in nodes_raw if n["type"] == "f"]
    customer_nodes = [n for n in nodes_raw if n["type"] == "c"]

    assert len(depot_nodes) >= 1, f"No depot found in {path}"
    dep = depot_nodes[0]

    n_customers = len(customer_nodes)
    n_stations = len(station_nodes)

    depot = Depot(
        coords=LatLon(lat=dep["y"], lon=dep["x"]),
        tw_start_s=dep["ready"],
        tw_end_s=dep["due"],
    )

    customers = tuple(
        Customer(
            id=i + 1,
            demand_kg=c["demand"],
            service_time_s=c["service"],
            tw_start=c["ready"],
            tw_end=c["due"],
            coords=LatLon(lat=c["y"], lon=c["x"]),
        )
        for i, c in enumerate(customer_nodes)
    )

    stations = tuple(
        Station(
            id=1 + n_customers + i,
            coords=LatLon(lat=s["y"], lon=s["x"]),
            power_kw=1.0 / g,
        )
        for i, s in enumerate(station_nodes)
    )

    n = 1 + n_customers + n_stations

    # Build coordinates in OUR order: depot, customers, stations
    all_coords: list[LatLon] = (
        [depot.coords] + [c.coords for c in customers] + [s.coords for s in stations]
    )

    dist = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            if i != j:
                dist[i, j] = _euclidean_dist(
                    all_coords[i].lat,
                    all_coords[i].lon,
                    all_coords[j].lat,
                    all_coords[j].lon,
                )

    # Verifier: getTravelTime = getTravelDistance regardless of v
    dur = dist.copy()

    # Elevation: not available for benchmark instances
    temp = None

    vehicle = Vehicle(
        id=0,
        capacity_kwh=Q,
        payload_max_kg=C_cap,
        soc_min_frac=0.0,
        soc_max_frac=1.0,
        soc_init_frac=1.0,
        soc_end_frac=0.0,
    )
    assert vehicle.soc_min_frac == 0.0
    assert vehicle.soc_max_frac == 1.0
    assert vehicle.soc_init_frac == 1.0
    assert vehicle.soc_end_frac == 0.0
    energy_model = _benchmark_energy_model(r)

    # id_map: sequential ID -> original StringID in OUR order:
    #   0 = depot, 1..N_c = customers, N_c+1..N_c+N_s = stations.
    # Verifier uses the reverse (depot, stations, customers). Translation
    # goes through to_verifier_id() / from_verifier_id() — verifier ordering
    # must not leak into our internal indexing.
    id_map: dict[int, str] = {0: dep["name"]}
    for i, c in enumerate(customer_nodes):
        id_map[1 + i] = c["name"]
    for j, s in enumerate(station_nodes):
        id_map[1 + n_customers + j] = s["name"]

    metadata = {
        "source": "schneider",
        "instance_name": path.stem,
        "battery_kwh": Q,
        "payload_kg": C_cap,
        "consumption_rate": r,
        "inverse_refuel_rate": g,
        "velocity": v,
        "routing_provider": "euclidean",
        "elevation_mode": "none",
        "energy_model": energy_model.__class__.__name__,
        "energy_rate": energy_model.rate,
        "id_map": id_map,
    }

    return Instance(
        metadata=metadata,
        depot=depot,
        customers=customers,
        stations=stations,
        vehicles=(vehicle,),
        distance_m=dist,
        duration_s=dur,
        elevation_m=None,
        elevation_delta_m=None,
        temperature_c=temp,
    )


def parse_solution(path: str | Path, instance: Instance) -> Solution:
    """Parse a Schneider solution file.

    File format:
    - line 1: comment
    - line 2: published cost
    - remaining lines: comma-separated StringIDs, e.g. D0, C21, S7, D0

    Routes are mapped back to internal node IDs using ``instance.metadata["id_map"]``.
    The published cost is stored in ``Solution.cost.distance`` because that is the
    component the benchmark gate compares against.
    """
    path = Path(path)
    lines = [line.strip() for line in path.read_text().splitlines() if line.strip()]
    if len(lines) < 2:
        raise ValueError(f"Solution file is too short: {path}")

    published_cost = float(lines[1])
    id_map = instance.metadata.get("id_map")
    if not isinstance(id_map, dict):
        raise ValueError(
            "Instance metadata must include id_map for Schneider solutions"
        )

    string_to_id = {string_id: node_id for node_id, string_id in id_map.items()}
    routes: list[Route] = []
    for route_idx, line in enumerate(lines[2:]):
        node_ids: list[int] = []
        for token in line.split(","):
            string_id = token.strip()
            if not string_id:
                continue
            try:
                node_ids.append(string_to_id[string_id])
            except KeyError as exc:
                raise ValueError(f"Unknown StringID '{string_id}' in {path}") from exc
        if node_ids:
            routes.append(Route(vehicle_id=route_idx, nodes=node_ids))

    return Solution(
        routes=routes,
        unserved=[],
        cost=CostBreakdown(distance=published_cost),
    )
