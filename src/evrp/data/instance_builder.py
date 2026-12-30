"""Instance builder — fetch data, build matrices, check feasibility, serialize.

No silent fallbacks.  OSRM unreachable raises unless provider="haversine"
is passed explicitly.  Elevation raises unless elevation=False is passed.

Degraded-mode flags are recorded in metadata AND encoded in the output filename
(e.g. bengaluru_n100_haversine_noelev_seed42.json).
"""

from __future__ import annotations

import logging
import math
from datetime import date
from pathlib import Path

import numpy as np
import requests

from evrp.config import load_config
from evrp.data.customers import sample_customers
from evrp.data.elevation import compute_elevation
from evrp.data.haversine import HaversineProvider
from evrp.data.ocm import fetch_stations
from evrp.data.osm_extract import CHARGERS, FUEL, SHOPS, read_nodes
from evrp.data.osrm import OSRMProvider
from evrp.data.weather import fetch_temperature
from evrp.domain.entities import Customer, Depot, Instance, LatLon, Station, Vehicle
from evrp.paths import project_root
from evrp.rng import make_rng

logger = logging.getLogger(__name__)


# ------------------------------------------------------------------ #
# Feasibility check
# ------------------------------------------------------------------ #


def _check_feasibility(
    instance: Instance,
    vehicle: Vehicle,
) -> dict:
    """Verify every customer is reachable from depot, and depot is reachable
    from each customer (directly or via a station).

    Returns stats dict.  Raises RuntimeError if any customer fails.
    """
    dist = instance.distance_m
    N = len(instance.customers)
    S = len(instance.stations)
    n_total = 1 + N + S

    # Approximate max range from vehicle capacity and typical energy per km.
    # Use 0.25 kWh/km as conservative estimate (physics model median for light EV).
    max_range_m = (vehicle.capacity_kwh / 0.25) * 1000.0

    failures = []
    dist_to_nearest_station = []
    stations_by_power: dict[str, int] = {}

    for c in instance.stations:
        kw = c.power_kw
        band = "≤50 kW" if kw <= 50 else ("≤150 kW" if kw <= 150 else ">150 kW")
        stations_by_power[band] = stations_by_power.get(band, 0) + 1

    dur = instance.duration_s
    for i in range(1, N + 1):
        # Depot → customer.
        d_depot = dist[0, i]
        if not math.isfinite(d_depot) or d_depot > max_range_m:
            failures.append(f"customer {i}: unreachable from depot (dist={d_depot})")
            continue

        # Time-window reachability: the vehicle must be able to physically
        # arrive from the depot before the window closes, regardless of
        # route order. Checked separately from energy/range above --
        # a customer can be within battery range and still have a window
        # that closes before the drive time from the depot elapses.
        travel_s = dur[0, i]
        customer = instance.customers[i - 1]
        if math.isfinite(travel_s) and travel_s > customer.tw_end:
            failures.append(
                f"customer {i}: time window closes at {customer.tw_end:.0f}s "
                f"but depot travel time alone is {travel_s:.0f}s"
            )
            continue

        # Customer → depot directly.
        d_return = dist[i, 0]
        if math.isfinite(d_return) and d_return <= max_range_m:
            dist_to_nearest_station.append(d_depot)
            continue

        # Customer → station → depot.
        reachable = False
        nearest_dist = float("inf")
        for j in range(N + 1, n_total):
            d_i_s = dist[i, j]
            d_s_0 = dist[j, 0]
            if (
                math.isfinite(d_i_s)
                and math.isfinite(d_s_0)
                and d_i_s + d_s_0 <= max_range_m
            ):
                reachable = True
                nearest_dist = min(nearest_dist, d_i_s)
                break
        if not reachable:
            failures.append(
                f"customer {i}: depot unreachable via stations "
                f"(dist depot={d_depot:.0f}m, return inf)"
            )
        else:
            dist_to_nearest_station.append(nearest_dist)

    stats = {
        "failures": failures,
        "n_customers": N,
        "n_checked": len(dist_to_nearest_station),
        "mean_dist_to_station_m": (
            float(np.mean(dist_to_nearest_station)) if dist_to_nearest_station else None
        ),
        "min_dist_to_station_m": (
            float(np.min(dist_to_nearest_station)) if dist_to_nearest_station else None
        ),
        "stations_by_power_band": stations_by_power,
    }

    if failures:
        logger.error("Feasibility check FAILED:\n%s", "\n".join(failures))
        logger.error("Stats: %s", stats)
        raise RuntimeError(
            f"Feasibility check failed for {len(failures)} customers. "
            "Instance is infeasible by construction."
        )

    logger.info(
        "Feasibility OK: %d/%d customers reachable, "
        "mean dist to nearest station %.0f m",
        stats["n_checked"],
        N,
        stats["mean_dist_to_station_m"],
    )
    return stats


# ------------------------------------------------------------------ #
# Matrix derivation (node_delta mode)
# ------------------------------------------------------------------ #


def _derive_node_delta_matrix(
    coords: list[LatLon],
    elevation_m: np.ndarray,
    gradient_clamp: float = 0.12,
) -> np.ndarray:
    """Compute (N,N) elevation_delta_m from the N-vector in node_delta mode."""
    n = len(coords)
    delta = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            d = elevation_m[j] - elevation_m[i]
            dist_m = _hav(coords[i], coords[j])
            if dist_m > 0:
                grade = d / dist_m
                grade = max(-gradient_clamp, min(gradient_clamp, grade))
                delta[i, j] = grade * dist_m
    return delta


def _hav(a: LatLon, b: LatLon) -> float:
    from math import asin, cos, radians, sin, sqrt

    R = 6_371_000.0
    d_lat = radians(b.lat - a.lat)
    d_lon = radians(b.lon - a.lon)
    la, lb = radians(a.lat), radians(b.lat)
    h = sin(d_lat / 2) ** 2 + cos(la) * cos(lb) * sin(d_lon / 2) ** 2
    return R * 2 * asin(sqrt(h))


# ------------------------------------------------------------------ #
# Build
# ------------------------------------------------------------------ #


def build_instance(
    config_path: str | Path,
    provider: str = "osrm",
    elevation: bool = True,
) -> Instance:
    """Build a complete instance from a config file.

    Parameters
    ----------
    config_path : str | Path
        Path to YAML config file.
    provider : str
        "osrm" (default, hard fail if unreachable) or "haversine" (explicit opt-in).
    elevation : bool
        True (default, hard fail if no DEM tiles), False for no elevation.

    Returns
    -------
    Instance
        Frozen, serializable problem instance.
    """
    cfg_path = Path(config_path)
    default_path = project_root() / "configs/default.yaml"
    cfg = load_config(cfg_path, default=default_path if default_path.exists() else None)
    dc = cfg.data
    ec = cfg.elevation
    ic = cfg.instance

    seed = ic.seed
    make_rng(seed, "instance", 0)

    # ---- BBox helpers ----
    def _bbox():
        b = dc.bbox
        return b.min_lat, b.min_lon, b.max_lat, b.max_lon

    def _bbox_str():
        """Overpass format: south,west,north,east."""
        b = dc.bbox
        return f"{b.min_lat},{b.min_lon},{b.max_lat},{b.max_lon}"

    shops = chargers = None
    if dc.osm_extract:
        extract = project_root() / dc.osm_extract
        shops, chargers = read_nodes(extract, SHOPS), read_nodes(extract, CHARGERS)

    # ---- Fetch stations ----
    logger.info("Fetching stations (source=%s)...", dc.station_source)
    stations, station_meta = fetch_stations(
        source=dc.station_source,
        lat=dc.depot_lat,
        lon=dc.depot_lon,
        radius_km=dc.station_radius_km,
        bbox_str=_bbox_str(),
        max_results=500,
        merge_distance_m=dc.merge_distance_m,
        osm_elements=chargers,
    )
    n_missing = dc.fill_stations_to - len(stations)
    if n_missing > 0:
        if not dc.osm_extract:
            raise ValueError("fill_stations_to needs osm_extract")
        sites = read_nodes(extract, FUEL)
        pick = make_rng(seed, "assumed_stations").choice(
            len(sites), size=min(n_missing, len(sites)), replace=False)
        stations = [*stations, *(
            Station(id=0, coords=LatLon(sites[k]["lat"], sites[k]["lon"]),
                    power_kw=dc.fill_power_kw) for k in sorted(pick))]
        station_meta["assumed_at_fuel_stations"] = len(pick)
    logger.info("Got %d stations", len(stations))

    # ---- Sample customers ----
    logger.info("Sampling %d customers...", dc.n_customers)
    customers, cust_stats = sample_customers(
        bbox_str=_bbox_str(),
        n=dc.n_customers,
        seed=seed,
        overpass_url=dc.overpass_url,
        osrm_base=dc.osrm_url,
        elements=shops,
    )
    logger.info(
        "Got %d customers (%d snap rejected, %d sep rejected)",
        cust_stats["kept"],
        cust_stats["snap_rejected"],
        cust_stats["sep_rejected"],
    )

    # ---- Renumber stations to the project-wide node-id convention ----
    # (depot=0, customers 1..N_c, stations N_c+1..N-1). `fetch_stations`
    # (ocm.py) assigns each Station.id from the source system's own POI
    # id (an OpenChargeMap or OSM identifier), which is an arbitrary
    # external number with no relationship to the customer id range and
    # can (and, for this project's own Bengaluru instance, did) collide
    # with customer ids 1..N_c. That collision made every station-id
    # filter elsewhere in the codebase (e.g.
    # `evrp.ga.engine._routes_to_chromosome`, which excludes
    # `station_ids` when re-encoding a route into a customer-only
    # chromosome) silently also exclude every customer whose id happened
    # to match a station's raw external id, discovered only when this
    # instance was first run through the full GA pipeline end-to-end.
    n_customers = len(customers)
    stations = tuple(
        Station(
            id=n_customers + 1 + i,
            coords=s.coords, power_kw=s.power_kw,
            tw_start_s=s.tw_start_s, tw_end_s=s.tw_end_s, price=s.price,
        )
        for i, s in enumerate(stations)
    )

    # ---- Depot ----
    depot = Depot(
        coords=LatLon(dc.depot_lat, dc.depot_lon),
        tw_start_s=0.0,
        tw_end_s=ic.horizon_s,
    )

    # ---- Vehicles (one spec, sequential IDs) ----
    vc = cfg.vehicle
    n_vehicles = max(3, math.ceil(len(customers) / 20))
    vehicles = tuple(
        Vehicle(
            id=i,
            capacity_kwh=vc.capacity_kwh,
            payload_max_kg=vc.payload_max_kg,
            soc_min_frac=vc.soc_min_frac,
            soc_max_frac=vc.soc_max_frac,
            soc_init_frac=vc.soc_init_frac,
            soc_end_frac=vc.soc_end_frac,
        )
        for i in range(n_vehicles)
    )

    # ---- Flat coordinate list ----
    all_coords = (
        [depot.coords] + [c.coords for c in customers] + [s.coords for s in stations]
    )
    n = len(all_coords)

    # ---- Routing matrices ----
    if provider not in ("osrm", "haversine"):
        raise ValueError(f"provider must be 'osrm' or 'haversine', got '{provider}'")

    if provider == "osrm":
        prov = OSRMProvider(dc.osrm_url)
    else:
        prov = HaversineProvider()

    logger.info("Fetching %dx%d distance matrix (provider=%s)...", n, n, provider)
    distance_m, duration_s = prov.matrix(all_coords)

    if not math.isfinite(distance_m[0, 1]):
        raise RuntimeError(
            "Depot cannot reach any customer — OSRM may be down or bbox is empty. "
            "Check routing backend or pass --provider haversine."
        )

    # ---- Guarantee every customer's time window is reachable from the
    # depot ---- `sample_customers` (customers.py) assigns each window a
    # Solomon-style random offset with no knowledge of real driving
    # distance, since the routing matrix does not exist yet at that
    # point in the pipeline. On a small synthetic grid (Schneider-scale)
    # this is harmless; on a real, geographically spread city instance it
    # can (and, for the first real Bengaluru build, did) produce windows
    # that close before the vehicle could physically arrive from the
    # depot at all, regardless of route order -- found running the GA
    # against this instance for the first time and seeing it converge to
    # zero feasible routes across an entire population. `_check_feasibility`
    # below only ever checked energy/range reachability, never time, which
    # is why this went undetected. Shift each window forward to start no
    # earlier than the real depot travel time, preserving its width.
    customers = tuple(
        Customer(
            id=c.id, demand_kg=c.demand_kg, service_time_s=c.service_time_s,
            tw_start=max(c.tw_start, math.ceil(duration_s[0, c.id])),
            tw_end=(
                c.tw_end
                if c.tw_start >= duration_s[0, c.id]
                else min(
                    math.ceil(duration_s[0, c.id]) + (c.tw_end - c.tw_start),
                    ic.horizon_s,
                )
            ),
            coords=c.coords,
        )
        for c in customers
    )

    # ---- Elevation ----
    if elevation:
        logger.info("Computing elevation (mode=%s)...", ec.mode)
        elev_m, elev_delta_m = compute_elevation(
            coords=all_coords,
            mode=ec.mode,
            dem_dir=ec.dem_dir,
            smoothing_window=ec.smoothing_window,
            gradient_clamp=ec.gradient_clamp_frac,
            elevation_band=(ec.elevation_band_low_m, ec.elevation_band_high_m),
            depot_lat_lon=(dc.depot_lat, dc.depot_lon),
        )
        # In node_delta mode, derive the (N,N) matrix from the N-vector.
        if ec.mode == "node_delta" and elev_delta_m is None:
            elev_delta_m = _derive_node_delta_matrix(
                all_coords, elev_m, ec.gradient_clamp_frac
            )
    else:
        logger.info("Elevation disabled (--no-elevation).")
        elev_m = np.zeros(n)
        elev_delta_m = None

    # ---- Weather ----
    temperature_c = None
    temperature_start_hour = None
    try:
        series = fetch_temperature(
            dc.depot_lat,
            dc.depot_lon,
            ic.weather_date,
            ic.weather_date,
        )
        # Resample to hourly, fill missing.
        series = series.resample("1h").mean().ffill().bfill()
        temperature_c = series.values.astype(float)
        temperature_start_hour = 0  # hour 0 = start of horizon
        logger.info("Temperature series: %d hourly values", len(temperature_c))
    except (requests.RequestException, ValueError) as exc:
        logger.warning("Weather fetch failed: %s", exc)

    # ---- Feasibility check ----
    feas_stats = _check_feasibility(
        Instance(
            metadata={},  # placeholder — filled below
            depot=depot,
            customers=customers,
            stations=stations,
            vehicles=vehicles,
            distance_m=distance_m.copy(),
            duration_s=duration_s.copy(),
            elevation_m=elev_m,
            elevation_delta_m=elev_delta_m,
            temperature_c=temperature_c,
            temperature_start_hour=temperature_start_hour,
        ),
        vehicles[0],
    )

    # ---- Metadata ----
    bbox_min_lat, bbox_min_lon, bbox_max_lat, bbox_max_lon = _bbox()
    metadata = {
        "name": dc.city,
        "seed": seed,
        "horizon_s": ic.horizon_s,
        # duration_s comes from OSRM in seconds and station power in kW, so
        # an hour is 3600 duration units (see Instance.time_units_per_hour).
        "time_units_per_hour": 3600.0,
        "bbox": {
            "name": dc.city,
            "min_lat": bbox_min_lat,
            "min_lon": bbox_min_lon,
            "max_lat": bbox_max_lat,
            "max_lon": bbox_max_lon,
        },
        "depot": {"lat": dc.depot_lat, "lon": dc.depot_lon},
        "station_source": dc.station_source,
        "station_meta": station_meta,
        "customer_stats": {
            "fetched": cust_stats["fetched"],
            "snap_rejected": cust_stats["snap_rejected"],
            "sep_rejected": cust_stats["sep_rejected"],
            "kept": cust_stats["kept"],
        },
        "routing_provider": provider,
        "elevation_mode": ec.mode if elevation else "none",
        "temperature_start_hour": temperature_start_hour,
        "feasibility": feas_stats,
        "built_on": date.today().isoformat(),
    }

    # ---- Assemble Instance ----
    instance = Instance(
        metadata=metadata,
        depot=depot,
        customers=customers,
        stations=stations,
        vehicles=vehicles,
        distance_m=distance_m,
        duration_s=duration_s,
        elevation_m=elev_m,
        elevation_delta_m=elev_delta_m,
        temperature_c=temperature_c,
        temperature_start_hour=temperature_start_hour,
    )

    logger.info(
        "Instance built: %d customers, %d stations, %d vehicles, N=%d",
        len(customers),
        len(stations),
        len(vehicles),
        n,
    )
    return instance


def save_instance(instance: Instance, output_dir: str | Path) -> Path:
    """Serialize instance to JSON + .npz sidecar under output_dir."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    filename = instance.save_filename()
    path = output_dir / filename
    instance.to_json(path)
    logger.info("Saved instance to %s", path)
    return path
