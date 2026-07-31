#!/usr/bin/env bash
# fetch_dem.sh — download SRTM1 tiles from AWS Open Data for the project bbox.
# Stores .hgt in data/raw/dem/. rasterio reads them natively with correct
# georeferencing (bounds derived from filename, no conversion needed).
# Requires: curl, gunzip, python3 with rasterio installed.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
DEM_DIR="$PROJECT_DIR/data/raw/dem"
PY_BIN="${PYTHON:-${PROJECT_DIR}/.venv/bin/python3}"
if [[ ! -x "$PY_BIN" ]]; then
    PY_BIN="$(command -v python3)"
fi
mkdir -p "$DEM_DIR"

SRTM_BASE="https://s3.amazonaws.com/elevation-tiles-prod/skadi"

# Tiles for bbox 77.35,12.75 to 77.85,13.20.
# SRTM1 tiles: 1°×1° at ~30 m resolution (1201×1201 pixels).
# SRTM naming: NxxEyyy covers [xx, xx+1]°N × [yyy, yyy+1]°E (SW corner).
TILES=(N12E077 N12E078 N13E077 N13E078)
FAILED=0

for tile in "${TILES[@]}"; do
    gz="$DEM_DIR/${tile}.hgt.gz"
    hgt="$DEM_DIR/${tile}.hgt"

    if [[ -f "$hgt" ]]; then
        echo "SKIP  $tile (exists)"
        continue
    fi

    if [[ ! -f "$gz" ]]; then
        lat_dir="${tile:0:3}"
        lon_dir="${tile:0:7}"
        url="${SRTM_BASE}/${lat_dir}/${lon_dir}.hgt.gz"

        echo "FETCH $tile ..."
        if ! curl -sL --max-time 120 -o "$gz" "$url"; then
            echo "  FAILED — download error"
            FAILED=$((FAILED + 1))
            continue
        fi

        if [[ ! -s "$gz" ]]; then
            echo "  FAILED — empty file"
            rm -f "$gz"
            FAILED=$((FAILED + 1))
            continue
        fi
    else
        echo "SKIP  $tile.gz (exists)"
    fi

    echo "  Extracting $tile ..."
    gunzip "$gz"
    echo "  OK $hgt"
done

# Verify rasterio can open all tiles and bounds match filename.
echo ""
echo "=== Verification ==="
OK=0
for hgt in "$DEM_DIR"/*.hgt; do
    [[ -f "$hgt" ]] || continue
    tile=$(basename "$hgt" .hgt)
    lat=$(printf "%d" "${tile:1:2}")
    lon=$(printf "%d" "${tile:4:7}")

    if "$PY_BIN" -c "
import sys, rasterio
src = rasterio.open('$hgt')
expected = rasterio.coords.BoundingBox($lon, $lat, $lon + 1, $lat + 1)
if src.bounds != expected:
    print(f'  BOUNDS MISMATCH: {tile} expected {expected}, got {src.bounds}')
    sys.exit(1)
print(f'  OK  {tile} ({src.width}x{src.height}, bbox={src.bounds})')
" 2>/dev/null; then
        OK=$((OK + 1))
    else
        echo "  BROKEN $tile"
    fi
done
echo "$OK HGT tile(s) verified."

if [[ $FAILED -gt 0 ]]; then
    echo "WARNING: $FAILED tiles could not be fetched."
    exit 1
fi
echo "Done."
