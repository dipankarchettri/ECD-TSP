"""Tests for the data layer: cache, Haversine, OSRM chunking, connection errors."""

from __future__ import annotations

import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from evrp.config import BBoxConfig
from evrp.data.cache import MatrixCache
from evrp.data.customers import sample_customers
from evrp.data.elevation import _moving_average, compute_elevation
from evrp.data.haversine import HaversineProvider
from evrp.data.instance_builder import _check_feasibility
from evrp.data.ocm import IMPUTE_AC_KW, _parse_osm, merge_stations
from evrp.data.osrm import OSRMProvider, _parse_table
from evrp.domain.entities import Customer, Depot, Instance, LatLon, Station, Vehicle

# ======================================================================== #
# Fixtures
# ======================================================================== #


@pytest.fixture()
def cache(tmp_path, monkeypatch):
    """MatrixCache pointed at a temp dir."""
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    monkeypatch.setattr("evrp.data.cache._data_cache_dir", lambda: cache_dir)
    return MatrixCache()


@pytest.fixture()
def coords():
    return [
        LatLon(12.97, 77.59),
        LatLon(13.00, 77.61),
        LatLon(13.03, 77.58),
    ]


@pytest.fixture()
def dist():
    return np.array([[0, 5, 10], [5, 0, 3], [10, 3, 0]], dtype=float)


@pytest.fixture()
def dur():
    return np.array([[0, 600, 1200], [600, 0, 360], [1200, 360, 0]], dtype=float)


# ======================================================================== #
# HaversineProvider
# ======================================================================== #


class TestHaversineProvider:
    def test_satisfies_protocol(self):
        p = HaversineProvider()
        c = [LatLon(0, 0), LatLon(1, 1)]
        d, t = p.matrix(c)
        g = p.path(LatLon(0, 0), LatLon(1, 1))
        assert d.shape == (2, 2)
        assert t.shape == (2, 2)
        assert isinstance(g.points, list)

    def test_detour_and_speed(self):
        p = HaversineProvider(detour_factor=2.0, speed_mps=10.0)
        a, b = LatLon(0, 0), LatLon(0, 1)
        d, t = p.matrix([a, b])
        expected_hav = p._hav(a, b)
        assert abs(d[0, 1] - expected_hav * 2.0) < 1e-6
        assert abs(t[0, 1] - d[0, 1] / 10.0) < 1e-6

    def test_default_detour_factor(self):
        p = HaversineProvider()
        a, b = LatLon(12.97, 77.59), LatLon(13.00, 77.61)
        d, _ = p.matrix([a, b])
        expected_hav = p._hav(a, b)
        assert abs(d[0, 1] - expected_hav * 1.3) < 1e-6

    def test_diagonal_zero(self):
        p = HaversineProvider()
        c = [LatLon(i, i) for i in range(5)]
        d, _ = p.matrix(c)
        assert np.all(np.diag(d) == 0.0)

    def test_symmetric(self):
        p = HaversineProvider()
        c = [LatLon(12.97, 77.59), LatLon(13.00, 77.61)]
        d, _ = p.matrix(c)
        assert abs(d[0, 1] - d[1, 0]) < 1e-12


# ======================================================================== #
# MatrixCache
# ======================================================================== #


class TestMatrixCache:
    def test_roundtrip(self, cache, coords, dist, dur):
        key = cache.make_key(coords, "haversine/1.3")
        cache.put(key, dist, dur, coords)
        result = cache.get(key, coords)
        assert result is not None
        d2, t2 = result
        np.testing.assert_array_equal(d2, dist)
        np.testing.assert_array_equal(t2, dur)

    def test_cache_miss(self, cache):
        assert cache.get("nonexistent/v0_abc123", []) is None

    def test_version_bump(self, cache, coords, dist, dur):
        key1 = cache.make_key(coords, "haversine/1.3")
        cache.put(key1, dist, dur, coords)
        assert cache.get(key1, coords) is not None
        # Bump version → miss (patch to a version guaranteed different from current)
        with patch("evrp.data.cache.CACHE_VERSION", "not_real"):
            key2 = cache.make_key(coords, "haversine/1.3")
        assert key1 != key2
        assert cache.get(key2, coords) is None

    def test_key_order_sensitive(self, cache):
        c1 = [LatLon(0, 0), LatLon(1, 1)]
        c2 = [LatLon(1, 1), LatLon(0, 0)]
        assert cache.make_key(c1, "haversine/1.3") != cache.make_key(
            c2, "haversine/1.3"
        )

    def test_key_includes_provider(self, cache, coords):
        k_osrm = cache.make_key(coords, "osrm/driving-car")
        k_hav = cache.make_key(coords, "haversine/1.3")
        assert k_osrm != k_hav

    def test_coord_mismatch_raises(self, cache, coords, dist, dur):
        key = cache.make_key(coords, "haversine/1.3")
        cache.put(key, dist, dur, coords)
        wrong_coords = [LatLon(99, 99), LatLon(99, 99), LatLon(99, 99)]
        with pytest.raises(ValueError, match="coords mismatch"):
            cache.get(key, wrong_coords)

    def test_shape_mismatch_raises(self, cache, coords):
        with pytest.raises(ValueError, match="same shape"):
            cache.put("bad/v1_abc", np.zeros((2, 2)), np.zeros((3, 3)), coords)

    def test_clear(self, cache, coords, dist, dur):
        key = cache.make_key(coords, "haversine/1.3")
        cache.put(key, dist, dur, coords)
        cache.clear()
        assert cache.get(key, coords) is None

    def test_geometry_roundtrip(self, cache, coords):
        geo = {"coordinates": [[0, 1], [2, 3]]}
        cache.put_geometry(coords[0], coords[1], geo)
        result = cache.get_geometry(coords[0], coords[1])
        assert result == geo

    def test_geometry_miss(self, cache, coords):
        assert cache.get_geometry(coords[0], coords[2]) is None


# ======================================================================== #
# OSRMProvider — chunking logic (unit, no network)
# ======================================================================== #


class FakeProvider:
    """Returns M[i][j] = i*1000 + j so every value is unique."""

    def __init__(self, matrix_size: int = 100):
        self.matrix_size = matrix_size
        self.calls: list = []

    def matrix(self, coords):
        self.calls.append(len(coords))
        n = len(coords)
        mat = [[i * 1000 + j for j in range(n)] for i in range(n)]
        dist = np.array(mat, dtype=float)
        dur = np.zeros((n, n))
        return dist, dur

    def path(self, a, b):
        return None


class TestOSRMChunking:
    def _make_provider(self, **kwargs):
        p = OSRMProvider(base_url="http://fake:9999", **kwargs)
        p._cache = MatrixCache()  # bypass disk cache
        return p

    def _make_block_response(self, n_src, n_dst):
        """Build a fake OSRM /table response for a src×dst block."""
        dist = np.array([[i * 1000 + j for j in range(n_dst)] for i in range(n_src)])
        dur = np.zeros((n_src, n_dst))
        return {
            "distances": dist.tolist(),
            "durations": dur.tolist(),
            "snap_distances": [[5.0] * n_dst] * n_src,
        }

    def test_unchunked_single_call(self):
        p = self._make_provider(max_table_size=100)
        coords = [LatLon(float(i), float(i)) for i in range(20)]
        mat20 = [[i * 1000 + j for j in range(20)] for i in range(20)]
        dist_arr = np.array(mat20)
        zero20 = np.zeros((20, 20))
        with patch.object(p, "_table_all", return_value=(dist_arr, zero20, [5.0] * 20)):
            p._warn_snaps = lambda s: None
            dist, dur = p.matrix(coords)
            assert dist.shape == (20, 20)

    def test_chunking_assembles_correctly(self):
        """Chunk at block=3, verify stitched result matches a single 9-node matrix."""
        p = self._make_provider(max_table_size=6)
        n = 9
        coords = [LatLon(float(i), float(i)) for i in range(n)]
        mat = [[i * 1000 + j for j in range(n)] for i in range(n)]
        expected_dist = np.array(mat, dtype=float)
        expected_dur = np.zeros((n, n))

        def fake_block(src, dst):
            si = int(src[0].lat)
            di = int(dst[0].lat)
            ns, nd = len(src), len(dst)
            return (
                np.array(
                    [[(si + i) * 1000 + (di + j) for j in range(nd)] for i in range(ns)]
                ),
                np.zeros((ns, nd)),
                [5.0] * ns,
            )

        with patch.object(p, "_table_block", side_effect=fake_block):
            p._warn_snaps = lambda s: None
            dist, dur = p.matrix(coords)
            np.testing.assert_array_almost_equal(dist, expected_dist)
            np.testing.assert_array_almost_equal(dur, expected_dur)


# ======================================================================== #
# _parse_table
# ======================================================================== #


class TestParseTable:
    def test_basic(self):
        data = {
            "distances": [[0, 1000], [1000, 0]],
            "durations": [[0, 60], [60, 0]],
            "snap_distances": [[5], [3]],
        }
        d, t, snaps = _parse_table(data, 2)
        assert d[0, 1] == 1000
        assert t[0, 1] == 60
        assert snaps == [5, 3]

    def test_nulls_become_inf(self):
        data = {
            "distances": [[0, None], [1000, 0]],
            "durations": [[0, None], [60, 0]],
        }
        d, t, snaps = _parse_table(data, 2)
        assert np.isinf(d[0, 1])
        assert np.isinf(t[0, 1])


# ======================================================================== #
# OSRMProvider — connection error with timeout
# ======================================================================== #


class _TimeoutHandler(BaseHTTPRequestHandler):
    def do_get(self):
        time.sleep(10)

    def log_message(self, *a):
        pass


def _run_fake_server(port):
    server = HTTPServer(("127.0.0.1", port), _TimeoutHandler)
    server.handle_request()


class TestOSRMConnection:
    def test_connection_error(self):
        port = 19842
        t = threading.Thread(target=_run_fake_server, args=(port,), daemon=True)
        t.start()
        time.sleep(0.2)
        with patch("evrp.data.osrm._REQUEST_TIMEOUT_S", 2):
            p = OSRMProvider(base_url=f"http://127.0.0.1:{port}", max_table_size=100)
            start = time.time()
            try:
                p.matrix([LatLon(0, 0), LatLon(1, 1)])
            except (ConnectionError, TimeoutError, Exception):
                pass
            elapsed = time.time() - start
            assert elapsed < 5.0, f"Timed out too slowly: {elapsed:.1f}s"


# ======================================================================== #
# Integration tests (deselected by default)
# ======================================================================== #


@pytest.mark.integration
class TestIntegration:
    def test_osrm_50x50_matrix(self):
        import urllib.request

        try:
            urllib.request.urlopen(
                "http://127.0.0.1:5000/route/v1/driving/77.59,12.97;77.62,13.01",
                timeout=2,
            )
        except OSError:
            pytest.skip("Requires OSRM running on localhost:5000")
        from evrp.data.osrm import OSRMProvider
        from evrp.domain.entities import LatLon

        provider = OSRMProvider("http://127.0.0.1:5000", max_table_size=100)
        # 5x5 grid within Bengaluru bbox
        coords = [
            LatLon(lat=round(lat, 4), lon=round(lon, 4))
            for lat in np.linspace(12.9, 13.1, 5)
            for lon in np.linspace(77.5, 77.7, 5)
        ]
        dm, dur = provider.matrix(coords)
        assert dm.shape == (25, 25)
        assert dur.shape == (25, 25)
        assert np.all(np.diag(dm) == 0)

    def test_ors_osrm_agree_20_pairs(self):
        pytest.skip("Requires both OSRM and ORS_API_KEY")


# ======================================================================== #
# Instance round-trip
# ======================================================================== #


@pytest.fixture()
def small_instance(tmp_path):
    """A tiny instance for round-trip tests."""
    n = 5  # depot + 3 customers + 1 station
    coords = [LatLon(float(i), float(i)) for i in range(n)]
    dist = np.arange(n * n, dtype=float).reshape(n, n)
    dur = np.arange(n * n, dtype=float).reshape(n, n)
    elev = np.linspace(100.0, 200.0, n)
    elev_delta = elev[:, None] - elev[None, :]
    temp = np.array([20.0, 22.0, 24.0])

    return Instance(
        metadata={"seed": 42, "name": "test", "bbox": {"name": "test"}},
        depot=Depot(coords=coords[0], tw_start_s=0.0, tw_end_s=28800.0),
        customers=(
            Customer(
                id=1,
                demand_kg=50.0,
                service_time_s=300.0,
                tw_start=0.0,
                tw_end=7200.0,
                coords=coords[1],
            ),
            Customer(
                id=2,
                demand_kg=80.0,
                service_time_s=600.0,
                tw_start=3600.0,
                tw_end=10800.0,
                coords=coords[2],
            ),
            Customer(
                id=3,
                demand_kg=30.0,
                service_time_s=180.0,
                tw_start=0.0,
                tw_end=3600.0,
                coords=coords[3],
            ),
        ),
        stations=(Station(id=4, coords=coords[4], power_kw=50.0),),
        vehicles=(
            Vehicle(
                id=0,
                capacity_kwh=50.0,
                payload_max_kg=500.0,
                soc_min_frac=0.1,
                soc_max_frac=0.9,
                soc_init_frac=0.9,
                soc_end_frac=0.15,
            ),
        ),
        distance_m=dist,
        duration_s=dur,
        elevation_m=elev,
        elevation_delta_m=elev_delta,
        temperature_c=temp,
        temperature_start_hour=0,
    )


class TestInstanceRoundTrip:
    def test_full_roundtrip(self, small_instance, tmp_path):
        path = tmp_path / "test_instance.json"
        small_instance.to_json(path)
        loaded = Instance.from_json(path)
        assert loaded.equals(small_instance)

    def test_invariant_node_count(self, small_instance):
        n = 1 + len(small_instance.customers) + len(small_instance.stations)
        assert small_instance.distance_m.shape == (n, n)
        assert small_instance.duration_s.shape == (n, n)
        assert len(small_instance.elevation_m) == n
        assert small_instance.elevation_delta_m is not None
        assert small_instance.elevation_delta_m.shape == (n, n)

    def test_arrays_frozen(self, small_instance):
        with pytest.raises(ValueError):
            small_instance.distance_m[0, 0] = 1.0

    def test_equals_detects_difference(self, small_instance):
        """Different metadata should fail equals."""
        d = {k: v for k, v in small_instance.__dict__.items() if not k.startswith("_")}
        d["metadata"] = {"seed": 99}
        assert not small_instance.equals(Instance(**d))

    def test_noelev_instance(self, small_instance):
        """Instance with elevation_delta_m=None and temperature_c=None."""
        inst = Instance(
            metadata={"seed": 1, "name": "noelev", "bbox": {"name": "test"}},
            depot=small_instance.depot,
            customers=small_instance.customers,
            stations=small_instance.stations,
            vehicles=small_instance.vehicles,
            distance_m=small_instance.distance_m.copy(),
            duration_s=small_instance.duration_s.copy(),
            elevation_m=np.zeros(5),
            elevation_delta_m=None,
            temperature_c=None,
            temperature_start_hour=None,
        )
        assert inst.elevation_delta_m is None
        assert inst.temperature_c is None
        assert inst.equals(inst)


# ======================================================================== #
# OCM merge dedup
# ======================================================================== #


class TestOCMMerge:
    @staticmethod
    def _make_station(lat, lon, power_kw=50.0, source="ocm"):
        return {
            "source": source,
            "id": 1,
            "name": f"s_{lat}",
            "lat": lat,
            "lon": lon,
            "operator_id": None,
            "connections": [{"type": "CCS", "power_kw": power_kw, "quantity": 1}],
            "max_power_kw": power_kw,
            "n_bays": 1,
        }

    def test_merge_30m_same_site(self):
        """Two stations 12 m apart → merged, OCM power wins."""
        ocm = [self._make_station(12.97, 77.59, power_kw=150.0, source="ocm")]
        osm = [
            self._make_station(
                12.97 + 0.0001, 77.59 + 0.0001, power_kw=22.0, source="osm"
            )
        ]
        merged, counts = merge_stations(ocm, osm, merge_distance_m=50.0)
        assert len(merged) == 1
        assert merged[0]["max_power_kw"] == 150.0
        assert counts["osm_dropped_overlap"] == 1

    def test_keep_300m_apart(self):
        """Two stations 500 m apart → both kept."""
        ocm = [self._make_station(12.97, 77.59, source="ocm")]
        osm = [self._make_station(12.97 + 0.004, 77.59 + 0.004, source="osm")]
        merged, counts = merge_stations(ocm, osm, merge_distance_m=50.0)
        assert len(merged) == 2
        assert counts["osm_dropped_overlap"] == 0


# ======================================================================== #
# Elevation
# ======================================================================== #


class FakeRaster:
    """Fake raster that returns elevation = lat * 1000."""

    class MockSrc:
        shape = (10, 10)

        def read(self, _):
            return np.ones((10, 10), dtype=float) * 100.0

        transform = type("T", (), {"__getitem__": lambda s, k: (k, k)})()

        def __enter__(self):
            return self

        def __exit__(self, *a):
            pass

    def __init__(self, *tiles):
        self._tiles = tiles

    def glob(self, pattern):
        return self._tiles

    def open(self, path):
        return self.MockSrc()


class TestElevation:
    def _make_coords(self, n=5):
        return [LatLon(float(i), float(i)) for i in range(n)]

    def test_smoothing_reduces_variance(self):
        """MA over oscillating signal has lower std."""
        signal = np.array([0.0, 10.0, 0.0, 10.0, 0.0], dtype=float)
        smoothed = _moving_average(signal, window=5)
        assert np.std(smoothed) < np.std(signal)

    def test_no_tiles_raises(self, tmp_path):
        fake_dir = tmp_path / "dem"
        fake_dir.mkdir()
        with pytest.raises(FileNotFoundError, match="No DEM tiles"):
            compute_elevation(self._make_coords(), mode="node_delta", dem_dir=fake_dir)

    def test_invalid_mode_raises(self):
        with pytest.raises(ValueError, match="mode must be"):
            compute_elevation(self._make_coords(), mode="invalid")

    def _mock_rasterio(self, tile_value=800.0):
        """Create a mock rasterio module with elevation in plausible band."""
        fake_src = MagicMock()
        fake_src.shape = (10, 10)
        fake_src.read.return_value = np.ones((10, 10), dtype=float) * tile_value
        fake_src.transform = MagicMock()
        fake_src.transform.__getitem__ = lambda s, k: (k, k)
        fake_src.__enter__ = lambda s: s
        fake_src.__exit__ = lambda s, *a: None

        fake_rasterio = MagicMock()
        fake_rasterio.open.return_value = fake_src
        fake_rasterio.transform.rowcol = lambda t, lon, lat: (
            int(lat) % 10,
            int(lon) % 10,
        )
        return fake_rasterio

    def test_node_delta_returns_vector(self, tmp_path):
        """node_delta mode returns N-vector and None for delta matrix."""
        fake_dir = tmp_path / "dem"
        fake_dir.mkdir()
        (fake_dir / "N10E010.hgt").touch()

        fake_rasterio = self._mock_rasterio()
        # Bounds must match filename convention: N10E010 = (lon=10, lat=10, 11, 11)
        fake_rasterio.open.return_value.bounds = type(
            "B", (), {"left": 10, "bottom": 10, "right": 11, "top": 11}
        )()
        with patch.dict(
            "sys.modules", {"rasterio": fake_rasterio, "rasterio.sample": MagicMock()}
        ):
            elev, delta = compute_elevation(
                self._make_coords(5), mode="node_delta", dem_dir=fake_dir
            )

        assert delta is None
        assert len(elev) == 5
        assert elev.dtype == float

    def test_profile_returns_matrix(self, tmp_path):
        """profile mode returns both N-vector and N×N matrix."""
        fake_dir = tmp_path / "dem"
        fake_dir.mkdir()
        (fake_dir / "N10E010.hgt").touch()

        fake_rasterio = self._mock_rasterio()
        fake_rasterio.open.return_value.bounds = type(
            "B", (), {"left": 10, "bottom": 10, "right": 11, "top": 11}
        )()
        with patch.dict(
            "sys.modules", {"rasterio": fake_rasterio, "rasterio.sample": MagicMock()}
        ):
            elev, delta = compute_elevation(
                self._make_coords(5), mode="profile", dem_dir=fake_dir
            )

        assert delta is not None
        assert delta.shape == (5, 5)
        np.testing.assert_array_equal(np.diag(delta), np.zeros(5))


# ======================================================================== #
# Feasibility check
# ======================================================================== #


class TestFeasibility:
    def _make_instance(self, dist_matrix):
        n = dist_matrix.shape[0]
        coords = [LatLon(float(i), float(i)) for i in range(n)]
        elev = np.zeros(n)
        duration_matrix = np.full_like(dist_matrix, 60.0)
        np.fill_diagonal(duration_matrix, 0.0)
        inst = Instance(
            metadata={"seed": 1, "name": "test", "bbox": {"name": "test"}},
            depot=Depot(coords=coords[0], tw_start_s=0.0, tw_end_s=28800.0),
            customers=tuple(
                Customer(
                    id=i + 1,
                    demand_kg=50.0,
                    service_time_s=300.0,
                    tw_start=0.0,
                    tw_end=28800.0,
                    coords=coords[i + 1],
                )
                for i in range(n - 2)
            ),
            stations=(Station(id=n, coords=coords[-1], power_kw=50.0),),
            vehicles=(
                Vehicle(
                    id=0,
                    capacity_kwh=50.0,
                    payload_max_kg=500.0,
                    soc_min_frac=0.1,
                    soc_max_frac=0.9,
                    soc_init_frac=0.9,
                    soc_end_frac=0.15,
                ),
            ),
            distance_m=dist_matrix,
            # Deliberately decoupled from distance_m: these tests probe
            # energy/range reachability only, and reusing distance_m as
            # duration_s (e.g. 150000m -> 150000s) made unrelated
            # deliberately-far distances collide with the time-window
            # check added after the Bengaluru instance's real-world time
            # windows were found to ignore depot travel time entirely.
            duration_s=duration_matrix,
            elevation_m=elev,
            elevation_delta_m=None,
            temperature_c=None,
        )
        return inst

    def test_feasible_instance(self):
        """All customers reachable within vehicle range."""
        n = 5  # depot + 3 customers + 1 station
        dist = np.full((n, n), 10000.0, dtype=float)  # 10 km each way
        np.fill_diagonal(dist, 0.0)
        inst = self._make_instance(dist)
        stats = _check_feasibility(inst, inst.vehicles[0])
        assert stats["failures"] == []
        assert stats["n_checked"] == 3

    def test_infeasible_customer(self):
        """Customer beyond vehicle range from depot → failure."""
        n = 5
        dist = np.full((n, n), 10000.0, dtype=float)
        np.fill_diagonal(dist, 0.0)
        dist[0, 2] = 500000.0  # 500 km — beyond range
        inst = self._make_instance(dist)
        with pytest.raises(RuntimeError, match="Feasibility check failed"):
            _check_feasibility(inst, inst.vehicles[0])

    def test_station_recovery(self):
        """Customer reachable from depot, but return trip needs a station."""
        n = 5
        dist = np.full((n, n), 10000.0, dtype=float)
        np.fill_diagonal(dist, 0.0)
        dist[0, 2] = 150000.0  # depot → c2: 150 km (within 200 km range)
        dist[2, 0] = 300000.0  # c2 → depot: 300 km (too far for direct return)
        dist[2, 4] = 10000.0  # c2 → station: 10 km
        dist[4, 0] = 10000.0  # station → depot: 10 km
        # Vehicle range: 50 kWh / 0.25 = 200 km
        inst = self._make_instance(dist)
        stats = _check_feasibility(inst, inst.vehicles[0])
        assert stats["failures"] == []

    def test_time_window_unreachable_from_depot_is_a_failure(self):
        """A customer whose window closes before the depot-travel *time*
        elapses is infeasible regardless of route order or energy range --
        found running the physics energy model against the real Bengaluru
        instance for the first time: `sample_customers` (customers.py)
        assigns windows with a random offset that has no knowledge of real
        depot travel time, which is harmless on a small synthetic grid but
        produced structurally-unreachable windows on a real, spread-out
        city instance (16 of 100 customers, in that case). This check must
        catch it even when the customer is well within energy range.
        """
        n = 5
        dist = np.full((n, n), 10000.0, dtype=float)  # well within energy range
        np.fill_diagonal(dist, 0.0)
        inst = self._make_instance(dist)
        # Override just customer 2's duration_s and window: energy-feasible
        # (10 km, same as every other pair) but a window that closes long
        # before a realistic depot-to-customer drive time would elapse.
        import dataclasses

        long_duration = inst.duration_s.copy()
        long_duration[0, 2] = 20000.0  # 5.5 hours to reach customer 2
        tight_customers = tuple(
            dataclasses.replace(c, tw_end=3600.0) if c.id == 2 else c
            for c in inst.customers
        )
        inst = dataclasses.replace(
            inst, duration_s=long_duration, customers=tight_customers
        )
        with pytest.raises(RuntimeError, match="Feasibility check failed"):
            _check_feasibility(inst, inst.vehicles[0])


# ======================================================================== #
# Customers — reproducibility (no network)
# ======================================================================== #


class TestOSMStationPowerImputation:
    """A station with no power tags at all must be imputed to a positive
    default, never left at power_kw=0.0 -- a real bug found running the
    physics energy model against the Bengaluru instance for the first
    time: OSM's "capacity" tag (bay/socket count) was being read as a
    power-rating fallback, and its missing-tag default of 0.0 survived as
    a genuine station power_kw=0.0 (silently bypassing the imputation
    rule, since 0.0 is not None) rather than triggering `IMPUTE_AC_KW`.
    31 of 180 real stations in that instance had this defect.
    """

    def test_station_with_no_power_tags_is_imputed_not_zero(self):
        nodes = [{
            "type": "node", "lat": 12.9, "lon": 77.6, "id": 1,
            "tags": {"amenity": "charging_station"},  # no power/capacity tags
        }]
        stations = _parse_osm(nodes)
        assert len(stations) == 1
        assert stations[0]["max_power_kw"] == IMPUTE_AC_KW
        assert stations[0]["max_power_kw"] > 0

    def test_station_with_explicit_power_tag_is_used_directly(self):
        nodes = [{
            "type": "node", "lat": 12.9, "lon": 77.6, "id": 2,
            "tags": {"socket:type2:output": "22kW"},
        }]
        stations = _parse_osm(nodes)
        assert stations[0]["max_power_kw"] == 22.0


class TestCustomers:
    def test_reproducible_under_seed(self, tmp_path, monkeypatch):
        """Same seed → identical customer coords and IDs."""
        fake_response = {
            "elements": [
                {
                    "type": "node",
                    "id": i,
                    "lat": 12.97 + i * 0.001,
                    "lon": 77.59 + i * 0.001,
                }
                for i in range(50)
            ]
        }

        call_count = [0]

        def fake_query(bbox_str, url):
            call_count[0] += 1
            return fake_response["elements"]

        def fake_snap(lat, lon, osrm_base):
            return 0.0

        monkeypatch.setattr(
            "evrp.data.customers._query_overpass", staticmethod(fake_query)
        )
        monkeypatch.setattr("evrp.data.customers._snap", staticmethod(fake_snap))

        customers1, _ = sample_customers("12.90,77.50,13.05,77.70", n=5, seed=42)
        call_count[0] = 0  # reset — should use cache on second call
        customers2, _ = sample_customers("12.90,77.50,13.05,77.70", n=5, seed=42)

        assert [c.id for c in customers1] == [c.id for c in customers2]
        for c1, c2 in zip(customers1, customers2):
            assert abs(c1.coords.lat - c2.coords.lat) < 1e-10
            assert abs(c1.coords.lon - c2.coords.lon) < 1e-10

    def test_demand_in_range(self, tmp_path, monkeypatch):
        fake_response = {
            "elements": [
                {
                    "type": "node",
                    "id": i,
                    "lat": 12.97 + i * 0.001,
                    "lon": 77.59 + i * 0.001,
                }
                for i in range(20)
            ]
        }

        monkeypatch.setattr(
            "evrp.data.customers._query_overpass",
            staticmethod(lambda b, u: fake_response["elements"]),
        )
        monkeypatch.setattr(
            "evrp.data.customers._snap", staticmethod(lambda lat, lon, b: 0.0)
        )

        customers, _ = sample_customers("12.90,77.50,13.05,77.70", n=10, seed=99)
        for c in customers:
            assert 5.0 <= c.demand_kg <= 150.0
            assert 120.0 <= c.service_time_s <= 600.0


# ======================================================================== #
# BBox model
# ======================================================================== #


class TestBBox:
    def test_valid_bbox(self):
        b = BBoxConfig(min_lat=12.9, min_lon=77.5, max_lat=13.0, max_lon=77.7)
        assert b.min_lat == 12.9

    def test_invalid_bbox_raises(self):
        with pytest.raises(ValueError, match="min_lat.*max_lat"):
            BBoxConfig(min_lat=13.0, min_lon=77.5, max_lat=12.9, max_lon=77.7)

    def test_lon_swap_raises(self):
        with pytest.raises(ValueError, match="min_lon.*max_lon"):
            BBoxConfig(min_lat=12.9, min_lon=77.7, max_lat=13.0, max_lon=77.5)


# ======================================================================== #
# Customer sampling determinism
# ======================================================================== #


class TestCustomerDeterminism:
    """Two calls with the same seed produce identical customers and stats."""

    def _make_mock_nodes(self, n_nodes: int = 30):
        nodes = []
        for i in range(n_nodes):
            lat = 12.80 + (i % 10) * 0.01
            lon = 77.50 + (i // 10) * 0.02
            nodes.append(
                {
                    "type": "node",
                    "id": 1000 + i,
                    "lat": lat,
                    "lon": lon,
                    "tags": {"amenity": "cafe", "name": f"Cafe {i}"},
                }
            )
        return nodes

    def test_deterministic_sampling(self, monkeypatch):
        from evrp.data.customers import sample_customers

        mock_nodes = self._make_mock_nodes(30)

        # First 20 snap ≤100 m (pass), last 10 snap >200 m (fail).
        snap_distances = [50.0 + i * 5.0 for i in range(20)] + [250.0] * 10
        snap_iter = iter(snap_distances)

        monkeypatch.setattr(
            "evrp.data.customers._query_overpass",
            lambda bbox_str, url: list(mock_nodes),
        )
        monkeypatch.setattr(
            "evrp.data.customers._snap",
            lambda lat, lon, osrm_base="http://localhost:5000": next(snap_iter),
        )

        # Run twice — same seed → identical customers.
        cust1, stats1 = sample_customers(
            bbox_str="12.75,77.35,13.20,77.85",
            n=10,
            seed=42,
            osrm_base="http://localhost:5000",
        )
        cust2, stats2 = sample_customers(
            bbox_str="12.75,77.35,13.20,77.85",
            n=10,
            seed=42,
            osrm_base="http://localhost:5000",
        )

        assert len(cust1) == 10
        assert stats1 == stats2
        coords1 = [(c.coords.lat, c.coords.lon) for c in cust1]
        coords2 = [(c.coords.lat, c.coords.lon) for c in cust2]
        assert coords1 == coords2


# ======================================================================== #
# Integration tests (deselected by default)
# ======================================================================== #


@pytest.mark.integration
class TestIntegrationNew:
    def test_ocm_fetch(self):
        import os

        if not os.environ.get("OCM_API_KEY"):
            pytest.skip("Requires OCM_API_KEY in environment")
        from evrp.data.ocm import OCMProvider

        provider = OCMProvider()
        stations = provider.get_bbox(bbox=(77.35, 12.75, 77.85, 13.20))
        assert len(stations) > 0

    def test_osm_sample_customers(self):
        import urllib.request

        try:
            urllib.request.urlopen("http://127.0.0.1:5000", timeout=2)
        except OSError:
            pytest.skip("Requires OSRM running and network access")
        from evrp.data.customers import sample_customers_osm

        pts = sample_customers_osm(
            bbox=(77.35, 12.75, 77.85, 13.20),
            n=10,
            seed=42,
        )
        assert len(pts) <= 10

    def test_weather_fetch(self):
        pytest.skip("Requires network access")

    def test_build_bengaluru(self):
        pytest.skip("Requires OSRM running, OCM_API_KEY, and OSRM")


class TestProjectRootResolver:
    def test_resolves_to_ecd_tsp(self):
        from evrp.paths import project_root

        text = (project_root() / "pyproject.toml").read_text()
        assert 'name = "evrp-dynamic"' in text

    def test_src_dir_exists(self):
        from evrp.paths import project_root

        assert (project_root() / "src").exists()

    def test_package_resolver_fails(self):
        """Naive parent.parent.parent from src/evrp/data/... points at src/.
        A resolver that stops there would lack pyproject.toml and a data/ dir."""
        import evrp.data.cache as cache_mod
        from evrp.paths import project_root

        naive = Path(cache_mod.__file__).resolve().parent.parent.parent
        assert naive != project_root(), "Naive resolver shouldn't find the repo root"
        assert not (naive / "pyproject.toml").exists(), (
            f"Naive resolver at {naive} shouldn't find pyproject.toml"
        )
