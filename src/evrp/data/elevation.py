"""Elevation from local SRTM DEM tiles via rasterio.

Two modes:
    node_delta (default): sample DEM at every node → N-vector `elevation_m`.
        The (N,N) delta matrix is the outer difference, derived at load time.
    profile: interpolate OSRM polyline every ~100 m, sum signed segments
        along each arc.  Stores (N,N) `elevation_delta_m`.

Both modes apply a 5-sample centred moving average to raw elevations.
Gradient clamping (±12 %) is applied when computing the arc delta matrix.

Validates: nodata masked, out-of-bounds raises, plausible band enforced.
"""

from __future__ import annotations

import logging
import math
from pathlib import Path

import numpy as np

from evrp.domain.entities import LatLon
from evrp.paths import data_raw_dir

logger = logging.getLogger(__name__)

_DEM_DIR_DEFAULT = data_raw_dir() / "dem"
_SMOOTH_WINDOW = 5
_GRADIENT_CLAMP = 0.12
_PROFILE_SAMPLE_M = 100.0
_SRTM_NODATA = -32768


def _import_rasterio():
    try:
        import rasterio
    except ImportError as exc:
        raise ImportError(
            "Elevation sampling requires the data extra. "
            "Install with: pip install -e '.[data]'"
        ) from exc
    return rasterio


def _plausible_band_for_bbox(
    bbox: tuple[float, float, float, float],
) -> tuple[float, float]:
    """Return a conservative elevation band (low, high) in metres.

    Default (100, 1500) covers most of India.  Override per-bbox in config
    if you know the local terrain.
    """
    return (100.0, 1500.0)


def _hav(a: LatLon, b: LatLon) -> float:
    """Metres between two coords."""
    from math import asin, cos, radians, sin, sqrt

    R = 6_371_000.0
    d_lat = radians(b.lat - a.lat)
    d_lon = radians(b.lon - a.lon)
    la, lb = radians(a.lat), radians(b.lat)
    h = sin(d_lat / 2) ** 2 + cos(la) * cos(lb) * sin(d_lon / 2) ** 2
    return R * 2 * asin(sqrt(h))


def _load_rasters(dem_dir: Path) -> list[tuple]:
    """Open all SRTM .hgt files in dem_dir. Raises if no tiles found."""
    rasterio = _import_rasterio()

    tiles = sorted(dem_dir.glob("*.hgt"))
    if not tiles:
        raise FileNotFoundError(
            f"No DEM tiles in {dem_dir}. Run scripts/fetch_dem.sh first."
        )
    rasters = []
    for tile in tiles:
        src = rasterio.open(tile)
        # Assert bounds match filename
        # (SRS convention: NxxEyyy = [xx,xx+1]×[yyy,yyy+1]).
        name = tile.stem  # e.g. "N12E077"
        expected_lat = int(name[1:3])
        expected_lon = int(name[4:7])
        expected = (expected_lon, expected_lat, expected_lon + 1, expected_lat + 1)
        actual = (
            round(src.bounds.left, 4),
            round(src.bounds.bottom, 4),
            round(src.bounds.right, 4),
            round(src.bounds.top, 4),
        )
        if not all(abs(a - e) < 0.001 for a, e in zip(actual, expected)):
            raise ValueError(
                f"Tile {tile.name} bounds {src.bounds} don't match filename convention "
                f"N{expected_lat}E{expected_lon:03d} = {expected}. "
                f"Georeferencing is wrong — check conversion script."
            )
        logger.info(
            "Loaded DEM tile: %s (%dx%d, bbox=%s)",
            tile.name,
            src.width,
            src.height,
            src.bounds,
        )
        rasters.append((src, src.read(1), src.transform))
    return rasters


def _sample_points(
    coords: list[LatLon],
    rasters: list[tuple],
    elevation_band: tuple[float, float] = (500.0, 1500.0),
    depot_lat_lon: tuple[float, float] | None = None,
) -> np.ndarray:
    """Sample DEM elevation at each LatLon from the correct tile.

    Returns (N,) array in metres.
    - Masks SRTM nodata (-32768) → raises ValueError.
    - Raises if any coordinate falls outside every tile.
    - Validates all sampled elevations fall within elevation_band.

    Prints the depot elevation for sanity-checking against known values.
    """
    rasterio = _import_rasterio()

    elevations = []
    for ll in coords:
        found = False
        for src, dem, transform in rasters:
            try:
                row, col = rasterio.transform.rowcol(transform, ll.lon, ll.lat)
            except rasterio.errors.RasterioError:
                continue
            if 0 <= row < dem.shape[0] and 0 <= col < dem.shape[1]:
                val = float(dem[row, col])
                if val == _SRTM_NODATA or np.isnan(val):
                    raise ValueError(
                        f"SRTM nodata at ({ll.lat}, {ll.lon}) "
                        f"[{src.name} row={row} col={col}]"
                    )
                elevations.append(val)
                found = True
                break
        if not found:
            raise ValueError(
                f"Coordinate ({ll.lat}, {ll.lon}) outside all DEM tile bounds"
            )

    result = np.array(elevations, dtype=float)

    # Validate plausible band.
    low, high = elevation_band
    if result.min() < low or result.max() > high:
        bad = result[(result < low) | (result > high)]
        raise ValueError(
            f"Elevation {bad.min():.0f}m–{bad.max():.0f}m outside plausible band "
            f"{low}–{high}m for this bbox. Check DEM tile coverage."
        )

    # Print depot elevation for sanity check.
    if depot_lat_lon is not None:
        depot_lat, depot_lon = depot_lat_lon
        for src, dem, transform in rasters:
            try:
                row, col = rasterio.transform.rowcol(transform, depot_lon, depot_lat)
            except rasterio.errors.RasterioError:
                continue
            if 0 <= row < dem.shape[0] and 0 <= col < dem.shape[1]:
                depot_elev = float(dem[row, col])
                print(
                    f"Depot ({depot_lat}, {depot_lon}) elevation: {depot_elev:.0f}m "
                    f"(expected ~900m for Bengaluru)"
                )
                if abs(depot_elev - 900.0) > 200.0:
                    msg = (
                        f"WARNING: depot elevation {depot_elev:.0f}m "
                        f"deviates >200m from expected ~900m "
                        f"— verify DEM source/CRS"
                    )
                    print(f"  {msg}")
                break

    return result


def _moving_average(x: np.ndarray, window: int) -> np.ndarray:
    """Centred moving average.  Edge handling: reflect."""
    if window < 2:
        return x.copy()
    pad = window // 2
    padded = np.pad(x, pad, mode="edge")
    kernel = np.ones(window) / window
    smoothed = np.convolve(padded, kernel, mode="valid")
    assert len(smoothed) == len(x), f"MA length mismatch: {len(smoothed)} != {len(x)}"
    return smoothed


def _compute_node_delta(
    coords: list[LatLon],
    rasters: list[tuple],
    smoothing_window: int = _SMOOTH_WINDOW,
    elevation_band: tuple[float, float] = (500.0, 1500.0),
    depot_lat_lon: tuple[float, float] | None = None,
) -> np.ndarray:
    """Node_delta mode — return (N,) elevation vector.  Matrix derived at load time."""
    elev = _sample_points(coords, rasters, elevation_band, depot_lat_lon)
    return _moving_average(elev, smoothing_window)


def _interpolate_profile(
    a: LatLon,
    b: LatLon,
    interval_m: float = _PROFILE_SAMPLE_M,
) -> list[LatLon]:
    """Interpolate points every interval_m along the straight line a→b."""
    dist = _hav(a, b)
    if dist < 1.0:
        return [a, b]
    n = max(2, int(math.ceil(dist / interval_m)))
    return [
        LatLon(
            a.lat + i * (b.lat - a.lat) / (n - 1), a.lon + i * (b.lon - a.lon) / (n - 1)
        )
        for i in range(n)
    ]


def _compute_profile(
    coords: list[LatLon],
    rasters: list[tuple],
    smoothing_window: int = _SMOOTH_WINDOW,
    gradient_clamp: float = _GRADIENT_CLAMP,
    elevation_band: tuple[float, float] = (500.0, 1500.0),
    depot_lat_lon: tuple[float, float] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Profile mode — sample every ~100m along each arc.

    Returns (elevation_m (N,), elevation_delta_m (N,N)).
    """
    # Sample node elevations for the N-vector.
    elev_nodes = _sample_points(coords, rasters, elevation_band, depot_lat_lon)
    elev_nodes = _moving_average(elev_nodes, smoothing_window)

    n = len(coords)
    delta = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            profile_pts = _interpolate_profile(coords[i], coords[j])
            elev_profile = _sample_points(profile_pts, rasters, elevation_band)
            elev_profile = _moving_average(elev_profile, smoothing_window)
            signed_sum = sum(
                elev_profile[k + 1] - elev_profile[k]
                for k in range(len(elev_profile) - 1)
            )
            dist = _hav(coords[i], coords[j])
            if dist > 0:
                grade = signed_sum / dist
                grade = max(-gradient_clamp, min(gradient_clamp, grade))
                signed_sum = grade * dist
            delta[i, j] = signed_sum
    return elev_nodes, delta


def compute_elevation(
    coords: list[LatLon],
    mode: str = "node_delta",
    dem_dir: str | Path = _DEM_DIR_DEFAULT,
    smoothing_window: int = _SMOOTH_WINDOW,
    gradient_clamp: float = _GRADIENT_CLAMP,
    elevation_band: tuple[float, float] = (100.0, 1500.0),
    depot_lat_lon: tuple[float, float] | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Compute elevation for instance nodes.

    Parameters
    ----------
    coords : list[LatLon]
        Node coordinates (depot + customers + stations), depot at index 0.
    mode : str
        "node_delta" or "profile".
    dem_dir : str | Path
        Directory containing SRTM GeoTIFF tiles.
    elevation_band : tuple[float, float]
        Plausible elevation range in metres.  Raises if any sample falls
        outside this range.
    depot_lat_lon : tuple | None
        (lat, lon) of depot — printed for sanity-checking against known
        elevation (e.g. Bengaluru depot ~900 m).

    Returns
    -------
    elevation_m : (N,) ndarray
        Per-node elevation in metres (always present).
    elevation_delta_m : (N, N) ndarray | None
        Signed arc elevation deltas.  Only non-None in profile mode.
    """
    if mode not in ("node_delta", "profile"):
        raise ValueError(f"mode must be 'node_delta' or 'profile', got '{mode}'")

    dem_path = Path(dem_dir)
    rasters = _load_rasters(dem_path)
    band = elevation_band
    depot_ll = depot_lat_lon
    if mode == "profile":
        elev_nodes, delta = _compute_profile(
            coords, rasters, smoothing_window, gradient_clamp, band, depot_ll
        )
        return elev_nodes, delta
    elev_nodes = _compute_node_delta(coords, rasters, smoothing_window, band, depot_ll)
    return elev_nodes, None
