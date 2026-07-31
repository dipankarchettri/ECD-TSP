#!/usr/bin/env python3
"""Download SRTM1 tiles from AWS S3 for a given bbox and convert to GeoTIFF.

Tiles stored in data/raw/dem/.
Uses the AWS Open Data SRTMGL1 bucket directly.
"""
from __future__ import annotations

import gzip
import os
import shutil
import struct
import sys
from pathlib import Path

import numpy as np

try:
    import rasterio
    from rasterio.crs import CRS
    from rasterio.transform import from_bounds
except ImportError:
    print("rasterio not installed — install with: pip install rasterio")
    sys.exit(1)

DEM_DIR = Path(__file__).resolve().parent.parent / "data" / "dem"
SRTM_BASE = "https://s3.amazonaws.com/elevation-tiles-prod/skadi"


def _srtm_url(tile: str) -> str:
    """Build AWS S3 URL for an SRTM1 tile."""
    lat = int(tile[1:3])
    if tile[0] == 'N':
        ns = 'N'
        n = lat
    else:
        ns = 'S'
        n = -lat
    lon = int(tile[4:7])
    if tile[3] == 'E':
        ew = 'E'
        e = lon
    else:
        ew = 'W'
        e = -lon
    # AWS bucket path: .../N00/N00E000.hgt.gz
    return f"{SRTM_BASE}/{ns}{lat:02d}/{ns}{lat:02d}{ew}{lon:03d}.hgt.gz"


def _read_hgt(path: Path) -> np.ndarray:
    """Read SRTM HGT file (signed 16-bit big-endian, 1201×1201 for SRTM1)."""
    size = 1201  # SRTM1 arc-second resolution
    with open(path, 'rb') as f:
        data = f.read(size * size * 2)
    arr = np.frombuffer(data, dtype='>i2').reshape(size, size).astype(np.float32)
    # Replace -32768 (void) with NaN.
    arr[arr == -32768] = np.nan
    return arr


def download_tile(tile: str, dest_dir: Path) -> Path | None:
    """Download one SRTM tile and return its .tif path."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    tif_path = dest_dir / f"{tile}.tif"

    if tif_path.exists():
        print(f"  SKIP {tile} (exists)")
        return tif_path

    url = _srtm_url(tile)
    gz_path = dest_dir / f"{tile}.hgt.gz"
    hgt_path = dest_dir / f"{tile}.hgt"

    print(f"  FETCH {tile} from {url}")
    try:
        import urllib.request
        urllib.request.urlretrieve(url, gz_path)
    except Exception as exc:
        print(f"  FAILED {tile}: {exc}")
        return None

    # Decompress.
    try:
        with gzip.open(gz_path, 'rb') as f_in, open(hgt_path, 'wb') as f_out:
            shutil.copyfileobj(f_in, f_out)
    except Exception as exc:
        print(f"  FAILED decompress {tile}: {exc}")
        return None
    finally:
        gz_path.unlink(missing_ok=True)

    # Convert to GeoTIFF.
    try:
        arr = _read_hgt(hgt_path)
        lat = int(tile[1:3]) if tile[0] == 'N' else -int(tile[1:3])
        lon = int(tile[4:7]) if tile[3] == 'E' else -int(tile[4:7])
        transform = from_bounds(lon, lat - 1, lon + 1, lat, 1201, 1201)

        with rasterio.open(
            tif_path, 'w',
            driver='GTiff',
            height=1201, width=1201,
            count=1, dtype='float32',
            crs=CRS.from_epsg,
            transform=transform,
            nodata=np.nan,
        ) as dst:
            dst.write(arr, 1)
        hgt_path.unlink(missing_ok=True)
        print(f"  OK {tile}")
        return tif_path
    except Exception as exc:
        print(f"  FAILED convert {tile}: {exc}")
        return None


def main():
    # Tiles for Bengaluru bbox (12.90-13.05 N, 77.50-77.70 E)
    tiles = ['N12E077', 'N12E078', 'N13E077', 'N13E078']
    failed = 0
    for tile in tiles:
        if download_tile(tile, DEM_DIR) is None:
            failed += 1

    print(f"\n=== DEM tiles in {DEM_DIR} ===")
    tifs = list(DEM_DIR.glob('*.tif'))
    for t in tifs:
        print(f"  {t.name}  ({t.stat().st_size // 1024} KB)")
    if not tifs:
        print("  (none)")
    if failed:
        print(f"\nWARNING: {failed}/{len(tiles)} tiles failed.")
        sys.exit(1)
    print(f"\n{len(tifs)}/{len(tiles)} tiles ready.")


if __name__ == '__main__':
    main()
