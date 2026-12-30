#!/usr/bin/env bash
# OSRM setup: clip, build (MLD), and start a routing server for a bbox.
#
# Usage:
#   BBOX="77.35,12.75,77.85,13.20" \
#   PORT=5000 \
#   MAX_CLIPPED_MB=150 \
#   ./scripts/setup_osrm.sh
#
# Another city: also set REGION (file names), CONTAINER and a free PORT, as in
# configs/cities/. An extract of the whole zone is reused if it is there.
#
# BBOX format: "west,south,east,north" (lng,lat).
# MLD pipeline: extract -> partition -> customize.
# Idempotent: skips steps whose outputs already exist.

set -euo pipefail

BBOX="${BBOX:-}"
PORT="${PORT:-5000}"
MAX_CLIPPED_MB="${MAX_CLIPPED_MB:-150}"
OUTPUT_DIR="$(pwd)/data/osrm"

if [[ -z "$BBOX" ]]; then
    echo "ERROR: BBOX env var required (west,south,east,north)" >&2
    exit 1
fi

WEST=$(echo "$BBOX" | cut -d, -f1)
SOUTH=$(echo "$BBOX" | cut -d, -f2)
EAST=$(echo "$BBOX" | cut -d, -f3)
NORTH=$(echo "$BBOX" | cut -d, -f4)

for cmd in docker osmium wget; do
    if ! command -v "$cmd" &>/dev/null; then
        echo "ERROR: $cmd not found in PATH" >&2
        exit 1
    fi
done

mkdir -p "$OUTPUT_DIR" data/raw
ABS_OUTPUT="$(cd "$OUTPUT_DIR" && pwd)"

REGION="${REGION:-bengaluru}"
PBF_FULL="$ABS_OUTPUT/southern-zone.osm.pbf"
PBF_CLIPPED="$ABS_OUTPUT/${REGION}.osm.pbf"
EXTRACT_DATE=$(date +%Y-%m-%d)

# --- download full PBF (only if we need to clip) ---------------------- #
if [[ ! -f "$PBF_CLIPPED" ]] && [[ ! -f "$PBF_FULL" ]]; then
    URL="https://download.geofabrik.de/asia/india/southern-zone-latest.osm.pbf"
    echo "Downloading $URL ..."
    wget -q -O "$PBF_FULL" "$URL"
fi

# --- clip (mandatory, idempotent) ------------------------------------- #
if [[ ! -f "$PBF_CLIPPED" ]]; then
    echo "Clipping to bbox $WEST,$SOUTH,$EAST,$NORTH ..."
    osmium extract \
        -b "${WEST},${SOUTH},${EAST},${NORTH}" \
        -o "$PBF_CLIPPED" \
        "$PBF_FULL"
    echo "Clipped: $PBF_CLIPPED"
else
    echo "Clipped PBF exists — skipping clip"
fi

# --- size guard ------------------------------------------------------ #
CLIPPED_MB=$(( $(stat -c%s "$PBF_CLIPPED") / 1024 / 1024 ))
echo "Clipped PBF size: ${CLIPPED_MB} MB"
if [[ "$CLIPPED_MB" -gt "$MAX_CLIPPED_MB" ]]; then
    echo "ERROR: clipped PBF is ${CLIPPED_MB} MB, exceeds ${MAX_CLIPPED_MB} MB threshold" >&2
    echo "Enlarge MAX_CLIPPED_MB or narrow the bbox" >&2
    exit 1
fi

# --- osrm-extract (idempotent) ---------------------------------------- #
OSRM_BASE="$ABS_OUTPUT/${REGION}.osrm"

if [[ ! -f "${OSRM_BASE}.ebg" ]]; then
    echo "Running osrm-extract ..."
    docker run -t -v "${ABS_OUTPUT}:/data" osrm/osrm-backend \
        osrm-extract -p /opt/car.lua /data/${REGION}.osm.pbf
else
    echo "Extract already exists — skipping"
fi

# --- osrm-partition (idempotent) ------------------------------------- #
if [[ ! -f "${OSRM_BASE}.partition" ]]; then
    echo "Running osrm-partition ..."
    docker run -t -v "${ABS_OUTPUT}:/data" osrm/osrm-backend \
        osrm-partition /data/${REGION}.osrm
else
    echo "Partition already exists — skipping"
fi

# --- osrm-customize (idempotent) ------------------------------------- #
if [[ ! -f "${OSRM_BASE}.mldgr" ]]; then
    echo "Running osrm-customize ..."
    docker run -t -v "${ABS_OUTPUT}:/data" osrm/osrm-backend \
        osrm-customize /data/${REGION}.osrm
else
    echo "Customize already exists — skipping"
fi

# --- assert MLD artefacts --------------------------------------------- #
for f in "${OSRM_BASE}.partition" "${OSRM_BASE}.cells" "${OSRM_BASE}.mldgr"; do
    if [[ ! -f "$f" ]]; then
        echo "ERROR: MLD artefact missing: $f" >&2
        exit 1
    fi
done
echo "MLD artefacts verified: .partition .cells .mldgr"

# --- check port is free ----------------------------------------------- #
if command -v ss &>/dev/null && ss -tlnp | grep -q ":${PORT} "; then
    echo "ERROR: port ${PORT} is already in use" >&2
    exit 1
elif command -v lsof &>/dev/null && lsof -i ":${PORT}" &>/dev/null; then
    echo "ERROR: port ${PORT} is already in use" >&2
    exit 1
fi

# --- start server ----------------------------------------------------- #
CONTAINER="${CONTAINER:-evrp-osrm}"
if docker ps --filter "name=^${CONTAINER}$" --filter "status=running" --format "{{.ID}}" | grep -q .; then
    echo "Container ${CONTAINER} already running — skipping start"
else
    echo "Starting osrm-routed on 127.0.0.1:${PORT} ..."
    docker run -d --name "${CONTAINER}" --rm \
        -p "127.0.0.1:${PORT}:5000" \
        -v "${ABS_OUTPUT}:/data" \
        osrm/osrm-backend \
        osrm-routed --algorithm mld --max-table-size 10000 /data/${REGION}.osrm
fi

# --- metadata --------------------------------------------------------- #
NODES=$(docker run --rm -v "${ABS_OUTPUT}:/data" osrm/osrm-backend \
    sh -c 'wc -l < /data/'"${REGION}"'.osrm.names' 2>/dev/null || echo "unknown")
METADATA="data/raw/osm_extract_metadata_${REGION}_${EXTRACT_DATE}.json"
if [[ -e "$METADATA" ]]; then
    echo "$METADATA exists; raw records are never overwritten"
    exit 0
fi
cat > "$METADATA" <<EOF
{
    "source": "Geofabrik asia/india/southern-zone",
    "extract_date": "${EXTRACT_DATE}",
    "bbox": [${WEST}, ${SOUTH}, ${EAST}, ${NORTH}],
    "clipped_file": "${PBF_CLIPPED}",
    "osrm_file": "${OSRM_BASE}",
    "osrm_algorithm": "mld",
    "max_table_size": 10000,
    "port": ${PORT},
    "graph_stats": {
        "nodes": ${NODES}
    }
}
EOF

echo "Metadata written to $METADATA"
echo "Server: http://127.0.0.1:${PORT}"
echo "Stop:   docker stop ${CONTAINER}"
