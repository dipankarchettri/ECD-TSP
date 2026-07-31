#!/usr/bin/env bash
# OSRM setup: download, clip, build, and start for a given region.
#
# Usage:
#   REGION=asia/india/southern-zone  \
#   BBOX="77.35,12.75,77.85,13.20"   \
#   OUTPUT_DIR=/data/osrm             \
#   ./scripts/setup_osrm.sh
#
# BBOX format: "west,south,east,north" (lng,lat pairs).

set -euo pipefail

REGION="${REGION:-asia/india/southern-zone}"
BBOX="${BBOX:-}"
OUTPUT_DIR="${OUTPUT_DIR:-/data/osrm}"

for cmd in docker osmium wget; do
    if ! command -v "$cmd" &>/dev/null; then
        echo "ERROR: $cmd not found in PATH" >&2
        exit 1
    fi
done

if [[ -z "$BBOX" ]]; then
    echo "ERROR: BBOX env var required (west,south,east,north)" >&2
    exit 1
fi

WEST=$(echo "$BBOX" | cut -d, -f1)
SOUTH=$(echo "$BBOX" | cut -d, -f2)
EAST=$(echo "$BBOX" | cut -d, -f3)
NORTH=$(echo "$BBOX" | cut -d, -f4)

mkdir -p "$OUTPUT_DIR" data/raw

PBF="$OUTPUT_DIR/$(basename "$REGION").osm.pbf"
CLIPPED="$OUTPUT_DIR/clipped.osm.pbf"

# --- download -------------------------------------------------------- #
if [[ ! -f "$PBF" ]]; then
    URL="https://download.geofabrik.de/${REGION}-latest.osm.pbf"
    echo "Downloading $URL ..."
    wget -q -O "$PBF" "$URL"
else
    echo "PBF already exists: $PBF — skipping download"
fi

# --- extract date ---------------------------------------------------- #
EXTRACT_DATE=$(date +%Y-%m-%d)

# --- clip with osmium ------------------------------------------------- #
echo "Clipping to bbox $WEST,$SOUTH,$EAST,$NORTH ..."
osmium extract \
    -b "${WEST},${SOUTH},${EAST},${NORTH}" \
    -o "$CLIPPED" \
    "$PBF"

# --- OSRM build ------------------------------------------------------ #
OSRM_FILE="$OUTPUT_DIR/clipped.osrm"
if [[ ! -f "${OSRM_FILE}.osrm" ]]; then
    echo "Running osrm-extract ..."
    docker run -t -v "${OUTPUT_DIR}:/data" osrm/osrm-backend \
        osrm-extract -p /opt/car.lua /data/$(basename "$CLIPPED")

    echo "Running osrm-partition ..."
    docker run -t -v "${OUTPUT_DIR}:/data" osrm/osrm-backend \
        osrm-partition /data/$(basename "$OSRM_FILE")

    echo "Running osrm-customize ..."
    docker run -t -v "${OUTPUT_DIR}:/data" osrm/osrm-backend \
        osrm-customize /data/$(basename "$OSRM_FILE")
else
    echo "OSRM data already built — skipping extract/partition/customize"
fi

# --- metadata -------------------------------------------------------- #
cat > data/raw/osm_extract_metadata.json <<EOF
{
    "extract_date": "${EXTRACT_DATE}",
    "region": "${REGION}",
    "source_url": "https://download.geofabrik.de/${REGION}-latest.osm.pbf",
    "bbox": [${WEST}, ${SOUTH}, ${EAST}, ${NORTH}],
    "osrm_file": "${OSRM_FILE}"
}
EOF

echo "Metadata written to data/raw/osm_extract_metadata.json"
echo "To start the server:"
echo "  docker run -t -i -p 5000:5000 -v '${OUTPUT_DIR}:/data' osrm/osrm-backend \\"
echo "    osrm-routed --algorithm mld --max-table-size 10000 /data/clipped.osrm"
