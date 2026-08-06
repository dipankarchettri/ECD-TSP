"""Read-only FastAPI server for inspecting instances and running simple evaluations.

This server intentionally does not mutate anything in `src/evrp/` and only
calls existing read/compute primitives.
"""

from __future__ import annotations

import json
import time
import sys
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

# Ensure project root is importable when running via `python api/server.py`
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evrp.domain.entities import Instance, Arc, Customer, Station, Vehicle
from evrp.optimise.evaluator import evaluate_route
from evrp.optimise.types import VehicleSpec, Node
from evrp.optimise.lp_charging import solve_charging_lp, solve_charging_pwl
from evrp.model.energy import PhysicsModel, AbstractUnitRateModel
from evrp.model.charging import ChargingCurve
from evrp.data import benchmark as benchmark_parsers

app = FastAPI(title="EVRP Read-Only API")
app.add_middleware(
    CORSMiddleware,
    allow_origin_regex=r"http://(127\.0\.0\.1|localhost):\d+",
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


def instances_dir() -> Path:
    return ROOT / "data" / "instances"


class EvaluateRequest(BaseModel):
    instance: str
    route: list[int]
    vehicle_index: int = 0
    charge_policy: str = "full"
    energy_model: dict | None = None
    vehicle_overrides: dict[str, float] | None = None


class LPSolveRequest(BaseModel):
    instance: str
    route: list[int]
    charging_model: str = "linear"  # or 'pwl'
    energy_model: dict | None = None
    station_prices: dict[int, float] | None = None
    curve: dict | None = None
    vehicle_overrides: dict[str, float] | None = None
    weights: dict[str, float] | None = None
    start_time_s: float = 0.0


class EnergyCurveRequest(BaseModel):
    distance_m: float
    duration_s: float
    gradients: list[float]
    temps_c: list[float]
    payloads: list[float]
    mass_curb_kg: float = 1600.0
    drag_coefficient: float = 0.36


@app.get("/instances")
def list_instances() -> Any:
    d = instances_dir()
    if not d.exists():
        return []
    names = [p.stem for p in sorted(d.iterdir()) if p.suffix == ".json"]
    return names


@app.get("/instance/{name}")
def get_instance(name: str) -> Any:
    p = instances_dir() / f"{name}.json"
    if not p.exists():
        raise HTTPException(status_code=404, detail="instance not found")
    inst = Instance.from_json(p)
    nodes = _instance_nodes(inst)
    return {
        "metadata": inst.metadata,
        "stats": _instance_stats(inst),
        "depot": {"lat": inst.depot.coords.lat, "lon": inst.depot.coords.lon},
        "customers": [
            {
                "id": c.id,
                "lat": c.coords.lat,
                "lon": c.coords.lon,
                "demand_kg": c.demand_kg,
                "service_time_s": c.service_time_s,
                "tw_start": c.tw_start,
                "tw_end": c.tw_end,
            }
            for c in inst.customers
        ],
        "stations": [
            {
                "id": s.id,
                "lat": s.coords.lat,
                "lon": s.coords.lon,
                "power_kw": s.power_kw,
                "tw_start_s": s.tw_start_s,
                "tw_end_s": s.tw_end_s,
            }
            for s in inst.stations
        ],
        "vehicles": [
            {
                "id": v.id,
                "capacity_kwh": v.capacity_kwh,
                "payload_max_kg": v.payload_max_kg,
                "soc_min_frac": v.soc_min_frac,
                "soc_max_frac": v.soc_max_frac,
                "soc_init_frac": v.soc_init_frac,
                "soc_end_frac": v.soc_end_frac,
            }
            for v in inst.vehicles
        ],
        "nodes": nodes,
    }


@app.get("/instance/{name}/matrix")
def get_instance_matrix(name: str, max_points: int | None = None) -> Any:
    p = instances_dir() / f"{name}.json"
    if not p.exists():
        raise HTTPException(status_code=404, detail="instance not found")
    inst = Instance.from_json(p)
    if max_points is not None and max_points > 0 and inst.distance_m.shape[0] > max_points:
        step = max(1, inst.distance_m.shape[0] // max_points)
        idx = list(range(0, inst.distance_m.shape[0], step))
        distance = inst.distance_m[np.ix_(idx, idx)].tolist()
        duration = inst.duration_s[np.ix_(idx, idx)].tolist()
        return {"downsampled": True, "indices": idx, "distance_m": distance, "duration_s": duration}
    return {
        "downsampled": False,
        "distance_m": inst.distance_m.tolist(),
        "duration_s": inst.duration_s.tolist(),
    }


def _make_energy_model(spec: dict):
    """Construct a simple unit-rate energy model when requested.

    The benchmark uses abstract units; clients can pass {"type":"unit","rate":1.0}.
    """
    if spec is None:
        return None
    t = spec.get("type")
    if t == "unit":
        # lazy import to avoid heavy deps at module import time
        from evrp.data.benchmark import AbstractUnitRateModel

        return AbstractUnitRateModel(rate=float(spec.get("rate", 1.0)))
    return None


def _make_charging_curve(spec: dict | None) -> ChargingCurve | None:
    if not spec:
        return None
    points = spec.get("points")
    tail = spec.get("tail_factor")
    if points is None:
        return None
    return ChargingCurve(points=points, tail_factor=float(tail) if tail else 1.5)


def _override_vehicle(vehicle: Vehicle, overrides: dict[str, float] | None) -> Vehicle:
    if not overrides:
        return vehicle
    payload = {
        "id": vehicle.id,
        "capacity_kwh": float(overrides.get("capacity_kwh", vehicle.capacity_kwh)),
        "payload_max_kg": float(overrides.get("payload_max_kg", vehicle.payload_max_kg)),
        "soc_min_frac": float(overrides.get("soc_min_frac", vehicle.soc_min_frac)),
        "soc_max_frac": float(overrides.get("soc_max_frac", vehicle.soc_max_frac)),
        "soc_init_frac": float(overrides.get("soc_init_frac", vehicle.soc_init_frac)),
        "soc_end_frac": float(overrides.get("soc_end_frac", vehicle.soc_end_frac)),
    }
    return Vehicle(**payload)


def _override_weights(overrides: dict[str, float] | None):
    from evrp.optimise.types import CostWeights

    if not overrides:
        return CostWeights()
    return CostWeights(
        time=float(overrides.get("time", 0.05)),
        degradation=float(overrides.get("degradation", 0.5)),
        penalty_late=float(overrides.get("penalty_late", 1.0)),
        penalty_soc=float(overrides.get("penalty_soc", 500.0)),
    )


def _instance_nodes(inst: Instance) -> list[dict[str, Any]]:
    nodes: list[dict[str, Any]] = [
        {
            "id": 0,
            "kind": "depot",
            "lat": inst.depot.coords.lat,
            "lon": inst.depot.coords.lon,
            "tw_start_s": inst.depot.tw_start_s,
            "tw_end_s": inst.depot.tw_end_s,
            "elevation_m": float(inst.elevation_m[0]) if inst.elevation_m is not None else None,
        }
    ]
    for customer in inst.customers:
        elevation = float(inst.elevation_m[customer.id]) if inst.elevation_m is not None else None
        nodes.append(
            {
                "id": customer.id,
                "kind": "customer",
                "lat": customer.coords.lat,
                "lon": customer.coords.lon,
                "demand_kg": customer.demand_kg,
                "service_time_s": customer.service_time_s,
                "tw_start": customer.tw_start,
                "tw_end": customer.tw_end,
                "elevation_m": elevation,
            }
        )
    offset = 1 + len(inst.customers)
    for index, station in enumerate(inst.stations):
        node_id = offset + index
        elevation = float(inst.elevation_m[node_id]) if inst.elevation_m is not None else None
        nodes.append(
            {
                "id": node_id,
                "kind": "station",
                "lat": station.coords.lat,
                "lon": station.coords.lon,
                "power_kw": station.power_kw,
                "tw_start_s": station.tw_start_s,
                "tw_end_s": station.tw_end_s,
                "elevation_m": elevation,
            }
        )
    return nodes


def _instance_stats(inst: Instance) -> dict[str, Any]:
    metadata = inst.metadata
    station_meta = metadata.get("station_meta", {}) if isinstance(metadata, dict) else {}
    customer_stats = metadata.get("customer_stats", {}) if isinstance(metadata, dict) else {}
    feasibility = metadata.get("feasibility", {}) if isinstance(metadata, dict) else {}
    elev = inst.elevation_m
    elev_min = float(elev.min()) if elev is not None else None
    elev_max = float(elev.max()) if elev is not None else None
    return {
        "n_nodes": 1 + len(inst.customers) + len(inst.stations),
        "n_customers": len(inst.customers),
        "n_stations": len(inst.stations),
        "n_vehicles": len(inst.vehicles),
        "station_counts": station_meta.get("counts"),
        "customer_stats": customer_stats,
        "feasibility": feasibility,
        "elevation_min_m": elev_min,
        "elevation_max_m": elev_max,
    }


@app.post("/evaluate")
def evaluate(req: EvaluateRequest) -> Any:
    p = instances_dir() / f"{req.instance}.json"
    if not p.exists():
        raise HTTPException(status_code=404, detail="instance not found")
    inst = Instance.from_json(p)
    if req.vehicle_index >= len(inst.vehicles):
        raise HTTPException(status_code=400, detail="invalid vehicle_index")

    energy_model = _make_energy_model(req.energy_model)
    # Fallback to a trivial model if none provided: unit-rate with 1.0
    if energy_model is None:
        from evrp.data.benchmark import AbstractUnitRateModel

        energy_model = AbstractUnitRateModel(rate=1.0)

    vehicle = _override_vehicle(inst.vehicles[req.vehicle_index], req.vehicle_overrides)
    # stations mapping by id
    stations = {s.id: s for s in inst.stations}

    started = time.perf_counter()
    res = evaluate_route(req.route, inst, energy_model, vehicle, stations, req.charge_policy)
    elapsed_ms = (time.perf_counter() - started) * 1000.0

    return {
        "feasible": res.feasible,
        "solve_time_ms": elapsed_ms,
        "cost": {
            "distance": res.cost.distance,
            "energy": res.cost.energy,
            "time": res.cost.time,
            "penalty_tw": res.cost.penalty_tw,
            "penalty_soc": res.cost.penalty_soc,
            "penalty_capacity": res.cost.penalty_capacity,
        },
        "soc_arrival": res.soc_arrival,
        "violations": res.violations,
        "charge_kwh": res.charge_kwh,
    }


@app.post("/lp/solve")
def lp_solve(req: LPSolveRequest) -> Any:
    p = instances_dir() / f"{req.instance}.json"
    if not p.exists():
        raise HTTPException(status_code=404, detail="instance not found")
    inst = Instance.from_json(p)

    energy_model = _make_energy_model(req.energy_model)
    if energy_model is None:
        energy_model = AbstractUnitRateModel(rate=1.0)
    vehicle = _override_vehicle(inst.vehicles[0], req.vehicle_overrides)
    weights = _override_weights(req.weights)

    # Build nodes for LP
    nodes: list[Node] = []
    for idx in req.route:
        if idx == 0:
            # depot
            nodes.append(Node(name="depot", is_station=False, service_time=0.0))
        else:
            # determine whether station or customer
            n_customers = len(inst.customers)
            if idx <= n_customers:
                c = inst.customers_by_id(idx)
                nodes.append(
                    Node(
                        name=f"cust_{c.id}",
                        is_station=False,
                        service_time=c.service_time_s,
                        tw_start=c.tw_start,
                        tw_end=c.tw_end,
                    )
                )
            else:
                s = inst.stations_by_id(idx)
                price = req.station_prices.get(idx, 0.0) if req.station_prices else 0.0
                nodes.append(
                    Node(
                        name=f"sta_{s.id}",
                        is_station=True,
                        service_time=0.0,
                        power_kw=s.power_kw,
                        price=price,
                    )
                )

    # arc energy and time arrays
    arc_energy = []
    arc_time = []
    for a, b in zip(req.route[:-1], req.route[1:]):
        elev_delta = 0.0
        if inst.elevation_delta_m is not None:
            elev_delta = float(inst.elevation_delta_m[a, b])
        elif inst.elevation_m is not None:
            elev_delta = float(inst.elevation_m[b] - inst.elevation_m[a])
        arc = Arc(a, b, float(inst.distance_m[a, b]), float(inst.duration_s[a, b]), elev_delta)
        arc_energy.append(float(energy_model.arc_energy(arc, 0.0, 22.0)))
        arc_time.append(float(inst.duration_s[a, b]))

    import numpy as np

    arc_energy = np.array(arc_energy)
    arc_time = np.array(arc_time)

    curve = _make_charging_curve(req.curve)

    started = time.perf_counter()
    solver = solve_charging_pwl if req.charging_model == "pwl" else solve_charging_lp
    res = solver(
        nodes,
        arc_energy,
        arc_time,
        VehicleSpec.from_vehicle(vehicle),
        weights=weights,
        start_time=req.start_time_s,
        soc_init=vehicle.soc_init_frac * vehicle.capacity_kwh,
        curve=curve,
    )
    elapsed_ms = (time.perf_counter() - started) * 1000.0

    return {
        "feasible": res.feasible,
        "solve_time_ms": elapsed_ms,
        "status": res.status,
        "cost": res.cost,
        "true_cost": res.true_cost,
        "energy_purchased": res.energy_purchased.tolist(),
        "soc_arrival": res.soc_arrival.tolist(),
        "service_start": res.service_start.tolist(),
        "charge_duration": res.charge_duration.tolist(),
        "lateness": res.lateness.tolist(),
        "soc_shortfall": res.soc_shortfall.tolist(),
        "lambda_soc": res.lambda_soc.tolist(),
        "summary": res.summary(),
    }


@app.post("/energy/curve")
def energy_curve(req: EnergyCurveRequest) -> Any:
    # Build a sample arc and sweep PhysicsModel
    phys = PhysicsModel()
    phys.params.mass_curb_kg = req.mass_curb_kg
    phys.params.drag_coefficient = req.drag_coefficient
    out = {}
    for payload in req.payloads:
        series = []
        for grad in req.gradients:
            for temp in req.temps_c:
                arc = Arc(0, 1, req.distance_m, req.duration_s, grad * req.distance_m)
                e = phys.arc_energy(arc, payload, temp)
                series.append({"payload": payload, "gradient": grad, "temp": temp, "energy_kwh": e})
        out[f"pl_{payload}"] = series
    return out


@app.get("/benchmark/instances")
def benchmark_instances() -> Any:
    # scan data/instances for those with metadata.source in (solomon, schneider)
    d = instances_dir()
    out = []
    for p in sorted(d.iterdir()):
        if p.suffix != ".json":
            continue
        try:
            inst = Instance.from_json(p)
        except Exception:
            continue
        if inst.metadata.get("source") in ("solomon", "schneider"):
            out.append(p.stem)
    return out


@app.get("/benchmark/{name}")
def benchmark_get(name: str) -> Any:
    p = instances_dir() / f"{name}.json"
    if not p.exists():
        raise HTTPException(status_code=404, detail="instance not found")
    inst = Instance.from_json(p)
    return {
        "metadata": inst.metadata,
        "stats": _instance_stats(inst),
        "nodes": _instance_nodes(inst),
        "depot": {"lat": inst.depot.coords.lat, "lon": inst.depot.coords.lon},
    }


if __name__ == "__main__":
    import uvicorn

    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8701
    uvicorn.run("api.server:app", host="127.0.0.1", port=port, reload=False)


@app.get("/route/geometry")
def route_geometry(coords: str) -> Any:
    """Return real road geometry (GeoJSON) for an ordered list of lon,lat pairs.

    coords param format: "lon1,lat1;lon2,lat2;lon3,lat3"
    Proxies to the local OSRM instance — no solver code involved.
    Results are cached on disk so repeated polls do not burn API quota.
    """
    import urllib.request

    pairs = []
    for seg in coords.split(";"):
        parts = seg.strip().split(",")
        if len(parts) != 2:
            continue
        lon, lat = float(parts[0]), float(parts[1])
        pairs.append((lon, lat))
    if len(pairs) < 2:
        raise HTTPException(status_code=400, detail="need at least 2 coordinates")

    # Round to 5 decimal places (~1m) so near-duplicates share a cache entry
    key = ";".join(f"{lon:.5f},{lat:.5f}" for lon, lat in pairs)
    import hashlib
    cache_path = (
        Path(__file__).resolve().parent
        / ".cache"
        / "osrm"
        / f"{hashlib.sha256(key.encode()).hexdigest()[:16]}.json"
    )
    cache_path.parent.mkdir(parents=True, exist_ok=True)

    if cache_path.exists():
        try:
            cached = json.loads(cache_path.read_text())
            return cached
        except Exception:
            cache_path.unlink(missing_ok=True)

    url = f"http://127.0.0.1:5000/route/v1/driving/{';'.join(f'{lon},{lat}' for lon, lat in pairs)}?overview=full&geometries=geojson"
    try:
        with urllib.request.urlopen(url, timeout=10) as resp:
            data = json.loads(resp.read().decode())
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"OSRM request failed: {exc}") from exc

    routes = data.get("routes", [])
    if not routes:
        raise HTTPException(status_code=502, detail="OSRM returned no routes")

    payload = {
        "coordinates": routes[0]["geometry"]["coordinates"],
        "distance_m": routes[0].get("distance"),
        "duration_s": routes[0].get("duration"),
    }
    try:
        cache_path.write_text(json.dumps(payload))
    except Exception:
        pass
    return payload
