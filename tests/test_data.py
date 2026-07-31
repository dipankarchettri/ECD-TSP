"""Tests for the data layer: cache, Haversine, OSRM chunking, connection errors."""
from __future__ import annotations

import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from unittest.mock import patch

import numpy as np
import pytest

from evrp.data.cache import MatrixCache
from evrp.data.haversine import HaversineProvider
from evrp.data.osrm import OSRMProvider, _parse_table
from evrp.domain.entities import LatLon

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
        # Bump version → miss
        with patch("evrp.data.cache.CACHE_VERSION", "v2"):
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
        mat20 = [[i*1000+j for j in range(20)] for i in range(20)]
        dist_arr = np.array(mat20)
        zero20 = np.zeros((20, 20))
        with patch.object(
            p, "_table_all", return_value=(dist_arr, zero20, [5.0]*20)
        ):
            p._warn_snaps = lambda s: None
            dist, dur = p.matrix(coords)
            assert dist.shape == (20, 20)

    def test_chunking_assembles_correctly(self):
        """Chunk at block=3, verify stitched result matches a single 9-node matrix."""
        p = self._make_provider(max_table_size=6)
        n = 9
        coords = [LatLon(float(i), float(i)) for i in range(n)]
        mat = [[i*1000+j for j in range(n)] for i in range(n)]
        expected_dist = np.array(mat, dtype=float)
        expected_dur = np.zeros((n, n))

        def fake_block(src, dst):
            si = int(src[0].lat)
            di = int(dst[0].lat)
            ns, nd = len(src), len(dst)
            return (
                np.array([[(si+i)*1000+(di+j) for j in range(nd)] for i in range(ns)]),
                np.zeros((ns, nd)),
                [5.0]*ns,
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
        pytest.skip("Requires OSRM running on localhost:5000")

    def test_ors_osrm_agree_20_pairs(self):
        pytest.skip("Requires both OSRM and ORS_API_KEY")
