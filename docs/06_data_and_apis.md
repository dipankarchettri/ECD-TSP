# 06 — Real Data & Free APIs

Everything here is free, and everything here works without a credit card. Sign-up is
required for two services (ORS, OCM); both take under two minutes.

---

## 6.1 The critical decision: self-host your router

You will need distance/duration matrices for `(|C| + |F|)²` node pairs, recomputed for
every instance, plus arc geometries for elevation sampling. For 100 customers and 21
stations that's ~15 000 entries — one matrix. But across 30 seeds × 10 instances ×
several configurations, plus dynamic re-routing, you will make **millions** of queries.

The OpenRouteService free tier gives <cite index="1-1">2,500 requests per day and 40,000 per month, with 40 concurrent requests</cite>. Its matrix endpoint accepts <cite index="8-1">up to 3,500 origin×destination pairs per request (e.g. 50×50)</cite>. That is fine for prototyping and completely inadequate for experiments.

### → Run OSRM locally in Docker. This is the single most important infrastructure decision.

```bash
# 1. Download an OSM extract for your study region (Geofabrik, free)
wget https://download.geofabrik.de/asia/india/southern-zone-latest.osm.pbf

# 2. Optional but recommended: clip to your city bounding box with osmium
osmium extract -b 77.35,12.75,77.85,13.20 southern-zone-latest.osm.pbf \
  -o bengaluru.osm.pbf

# 3. Build the OSRM graph (car profile, Multi-Level Dijkstra)
docker run -t -v "${PWD}:/data" osrm/osrm-backend \
  osrm-extract -p /opt/car.lua /data/bengaluru.osm.pbf
docker run -t -v "${PWD}:/data" osrm/osrm-backend osrm-partition /data/bengaluru.osrm
docker run -t -v "${PWD}:/data" osrm/osrm-backend osrm-customize /data/bengaluru.osrm

# 4. Serve
docker run -t -i -p 5000:5000 -v "${PWD}:/data" osrm/osrm-backend \
  osrm-routed --algorithm mld --max-table-size 10000 /data/bengaluru.osrm
```

Then:
```
GET http://localhost:5000/table/v1/driving/{lon,lat;lon,lat;...}?annotations=duration,distance
GET http://localhost:5000/route/v1/driving/{lon,lat;lon,lat}?overview=full&geometries=geojson
```

**Unlimited, offline, reproducible, ~10 ms for a 120×120 matrix.** Note `--max-table-size`
defaults to 100 and will silently reject bigger matrices — raise it.

**Reproducibility bonus for the thesis:** record the Geofabrik extract date. Your results
are then exactly reproducible; API-based results are not, because OSM changes weekly.

Keep ORS as a **fallback and a cross-check**: routing 20 random pairs through both and
reporting the mean discrepancy is a nice validation paragraph.

---

## 6.2 Charging stations — Open Charge Map

The right source: a free global registry with connector types, power ratings, operators
and status.

- Base URL: `https://api.openchargemap.io/v3/`
- Get a key: sign in at openchargemap.org → profile menu → *My Apps*
- Auth: `key=YOUR_KEY` query parameter, or `X-API-Key` header
- Always send a descriptive `User-Agent`

**Radius query:**
```
GET https://api.openchargemap.io/v3/poi/
    ?output=json&latitude=12.9716&longitude=77.5946
    &distance=25&distanceunit=KM&maxresults=500
    &compact=false&verbose=false&key=YOUR_KEY
```

**Bounding-box query:**
```
GET .../poi/?output=json&boundingbox=(12.75,77.35),(13.20,77.85)&maxresults=1000&key=...
```

**Reference data** (connector type IDs, operator IDs, status codes):
```
GET https://api.openchargemap.io/v3/referencedata/?key=...
```

**Fields you actually need** from each POI:

| JSON path | Use |
|---|---|
| `AddressInfo.Latitude/Longitude` | Node coordinates |
| `Connections[].PowerKW` | → `g_f` in the model. Take the max across connections. |
| `Connections[].ConnectionTypeID` | Filter to CCS2 (33) / Type 2 (25) / CHAdeMO (2) for your vehicle |
| `Connections[].Quantity` | Number of parallel bays → queueing model |
| `StatusTypeID` | Filter to operational (50) |
| `OperatorID` | Group tariffs by operator |
| `UsageTypeID` | Exclude private/restricted access |

**Etiquette (and it's enforced):** OCM asks callers not to repeat identical queries and
to throttle; heavy users are expected to mirror the data locally. So: **pull once, cache
to disk, never call it again during experiments.** `code/ocm_fetch.py` does this.

**Backup / cross-check sources:**
- **OSM Overpass** — free, no key:
  ```
  [out:json];node["amenity"="charging_station"](12.75,77.35,13.20,77.85);out body;
  ```
  Tags of interest: `socket:type2:output`, `capacity`, `operator`, `fee`.
  Endpoint: `https://overpass-api.de/api/interpreter` (be gentle; it's donated capacity).
- **NREL Alternative Fuels Data Center** (US only, free key from `developer.nrel.gov`) —
  useful if you also want a US case study for comparison.
- **data.gov.in** — has public EV charging station datasets for India, and Bureau of
  Energy Efficiency / Ministry of Heavy Industries publish station lists. Good for a
  local-realism section and for cross-validating OCM coverage.

**Expect gaps.** OCM coverage in Indian cities is decent but incomplete, and power
ratings are often missing. Document your imputation rule (e.g. missing `PowerKW` → 7.4 kW
if AC, 50 kW if DC) and report what fraction you imputed. Examiners like honesty about
data quality far more than they like a clean-looking dataset.

---

## 6.3 Elevation — for the physics energy model

You need a gradient per arc. Sample the OSRM polyline every ~100 m and difference the
elevations.

**Option A — OpenTopoData public instance** (free, no key, ~1000 calls/day, 100 points
per call):
```
POST https://api.opentopodata.org/v1/srtm30m
{"locations": "12.97,77.59|12.98,77.60|..."}
```
Datasets available: `srtm30m`, `srtm90m`, `aster30m`, `eudem25m`, `mapzen`.

**Option B — self-host OpenTopoData** with SRTM tiles (same Docker pattern as OSRM).
Do this; it removes the quota entirely and takes 20 minutes.

**Option C — ORS directions with `elevation=true`** returns 3-D coordinates directly in
the geometry, which is the least work if you're already calling ORS:
```
POST https://api.openrouteservice.org/v2/directions/driving-car/geojson
{"coordinates": [[77.59,12.97],[77.62,13.01]], "elevation": true}
```

**Smoothing warning:** raw SRTM at 30 m is noisy; differencing it produces spurious ±8%
gradients on flat roads, which will wreck your energy model. Apply a moving average over
5 samples (~500 m) before computing `sin θ`, and clamp gradients to ±12%. State the
smoothing in your methods section.

---

## 6.4 Weather — Open-Meteo (free, no key, no sign-up)

Ambient temperature drives HVAC load, which is a real and large effect on EV range
(15–35% in extremes).

```
GET https://api.open-meteo.com/v1/forecast
    ?latitude=12.97&longitude=77.59
    &hourly=temperature_2m,relative_humidity_2m,wind_speed_10m
    &timezone=Asia/Kolkata
```

Historical (for reproducible experiments across a whole year):
```
GET https://archive-api.open-meteo.com/v1/archive
    ?latitude=12.97&longitude=77.59
    &start_date=2025-01-01&end_date=2025-12-31
    &hourly=temperature_2m
```

**Use the archive endpoint, not the forecast endpoint,** for experiments. Pick specific
historical dates (a hot day, a mild day, a monsoon day) and report them. Forecast data
changes and destroys reproducibility.

Wind speed is a bonus: add a headwind term `½ρA C_d (v + v_wind·cos φ)²` if you want to
push the physics further, but it's optional and hard to attribute per-arc.

---

## 6.5 Electricity tariffs

The energy-cost objective needs `ρ_{f,p}`.

**India (your context):** state DISCOMs publish EV-specific tariff schedules. For
Karnataka, BESCOM publishes an EV charging tariff with time-of-day slabs; the KERC tariff
order is the citable source. Typical structure:

| Period | Hours | Indicative ₹/kWh |
|---|---|---|
| Off-peak | 22:00–06:00 | ~5.0 |
| Normal | 06:00–18:00 | ~6.5 |
| Peak | 18:00–22:00 | ~8.0 |

Add a per-operator service margin on public chargers (commonly ₹4–12/kWh all-in at DC
fast chargers). **Cite the tariff order and the date.** Put the numbers in a YAML config,
not in code.

**Europe, if you want a second case study:** ENTSO-E Transparency Platform gives free
day-ahead wholesale prices via API (register for a token). This gives you a genuinely
time-varying price signal with real volatility, which makes the LP's charging-timing
decisions much more interesting than a three-slab tariff. Highly recommended if you want
the LP layer to look impressive.

---

## 6.6 Geocoding & customer generation

**Nominatim** (free, no key, hard limit 1 request/second, `User-Agent` mandatory):
```
GET https://nominatim.openstreetmap.org/search?q=...&format=json&countrycodes=in
```

But for generating 100 realistic delivery addresses, **don't geocode — sample from OSM
directly.** Pull building/POI nodes from your `.pbf` with `osmium` or Overpass:

```
[out:json];
(node["shop"](12.90,77.50,13.05,77.70);
 node["amenity"="restaurant"](12.90,77.50,13.05,77.70););
out body;
```

Then sample `n` of them. This gives you customers that are on real road-accessible
locations, with real spatial clustering — far more realistic than uniform random points,
and it's a defensible instance-generation methodology you can describe in one paragraph.

**Depot placement:** pick a real industrial/logistics area in your city. Name it.

---

## 6.7 Benchmark instances — essential for credibility

Real-map instances prove practicality; benchmark instances prove *correctness*. You need
both. Your solver must be validated against published results before anyone will believe
your Bengaluru numbers.

| Dataset | Content | Where |
|---|---|---|
| **Schneider et al. (2014) E-VRPTW** | 36 small (5/10/15 customers, 2–8 stations) + 56 large (100 customers, 21 stations), derived from Solomon (1987) | Mendeley Data `h3mrm5dhxw` |
| **Montoya et al. (2017) E-VRP-NL** | Nonlinear charging instances, 10–320 customers | Author page / VRP-REP |
| **Felipe et al. (2014)** | 3 sets of 20 instances at 100/200/400 customers, partial recharge, multiple technologies | `mat.ucm.es/~gregoriotd/GVRPen.htm` |
| **Solomon (1987) VRPTW** | 56 instances, 100 customers — for validating the non-electric core | Standard, widely mirrored |
| **CVRPLIB** | 376 CVRP instances, 12–30 000 customers | `vrp.atd-lab.inf.puc-rio.br` |
| **VRP-REP** | Aggregator for many VRP variant instance sets | `vrp-rep.org` |

**Suggested validation ladder:**
1. Solomon C101 without energy constraints — your GA must match best-known within 1–2%.
   If not, the GA is broken; fix it before adding anything.
2. Schneider small instances — compare against the exact MILP you build (§03.2). They
   must agree to optimality on 5- and 10-customer cases.
3. Schneider large instances — report gap to best-known.
4. Real Bengaluru instance — the case study.

Step 2 is what proves your LP layer and energy accounting are correct. Do not skip it.

---

## 6.8 Exact solver for the baseline

- **Gurobi** — free academic licence, full-featured, and by far the best MILP performance.
  Register with your institutional email. `pip install gurobipy`.
- **HiGHS** — open source, no licence, excellent LP performance and decent MILP.
  `pip install highspy`. **Use HiGHS for the LP layer regardless** — it's fast, permissive,
  and has no licence server to break on the day of your demo.
- **CBC via PuLP** — fallback, notably slower on MILP.
- **Google OR-Tools** — its CP-SAT and routing library make a strong *heuristic* baseline
  ("how does our GA compare with an industrial-strength off-the-shelf solver?"). OR-Tools
  routing does not natively model partial recharging, so you'd model charging stations as
  optional nodes with a dimension — worth 2 days of effort for a very persuasive
  comparison table.

---

## 6.9 Caching strategy — write this before anything else

```
data/
├── raw/
│   ├── bengaluru.osm.pbf
│   ├── ocm_stations_blr_2026-07-31.json      # date-stamped, never overwritten
│   └── weather_blr_2025.parquet
├── cache/
│   ├── matrices/{instance_hash}.parquet       # distance + duration
│   ├── geometry/{lat1}_{lon1}_{lat2}_{lon2}.json
│   ├── elevation/{polyline_hash}.json
│   └── lp/{route_hash}.pkl
└── instances/
    ├── benchmark/schneider/*.txt
    └── generated/blr_n100_s21_seed*.json
```

**Rules:**
- Every cache key includes a version string. Bump it when the energy model changes, or
  you'll spend a week debugging results computed with stale physics.
- Raw API responses are date-stamped and **immutable**. Never overwrite.
- Commit the *generated instances* to your repo (they're small). Do not commit the `.pbf`.
- Log every external API call to a file with timestamp and response code. When a reviewer
  asks "how much of this is real data?", you have the answer.

---

## 6.10 Quick reference: sign-ups needed

| Service | Key needed? | Cost | Time |
|---|---|---|---|
| OSRM (self-hosted) | No | Free | 30 min setup |
| OpenRouteService | Yes | Free tier | 2 min |
| Open Charge Map | Yes | Free | 2 min |
| Open-Meteo | No | Free | 0 |
| OpenTopoData (public) | No | Free | 0 |
| Overpass / Nominatim | No | Free | 0 |
| Geofabrik extracts | No | Free | 0 |
| Gurobi academic | Yes | Free | 10 min |
| HiGHS | No | Free | `pip install` |
