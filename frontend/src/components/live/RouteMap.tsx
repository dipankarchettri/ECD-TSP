import { memo, useEffect, useMemo, useState } from 'react'
import { CircleMarker, MapContainer, Marker, Polyline, TileLayer, Tooltip, useMap } from 'react-leaflet'
import * as L from 'leaflet'
import 'leaflet/dist/leaflet.css'
import { apiGet } from '../../lib/api'
import { stopTitle, vehicleColor, vehicleName } from '../../lib/fleet'
import type { InstanceGeography } from '../../lib/instanceGeography'
import { STATUS_LABELS, type VehicleStop } from '../../lib/live'

// ESRI Light Gray Canvas: keyless and muted, so routes carry the colour.
// ESRI's tile scheme is {z}/{y}/{x}.
const BASEMAP_URL = 'https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Light_Gray_Base/MapServer/tile/{z}/{y}/{x}'
const BASEMAP_ATTRIBUTION = 'Tiles &copy; Esri'
const IDLE_COLOR = '#94a3b8'
const CHARGE_COLOR = '#d97706'

export type MapVehicle = {
  id: number
  lat: number | null
  lon: number | null
  status: string
  stops: VehicleStop[]
}

type Props = {
  vehicles: MapVehicle[]
  geography: InstanceGeography | null
  /** Driver view: only this vehicle's stops are drawn, numbered, and the map fits to them. */
  focusId?: number | null
  /** Depot view: this van's route is drawn bold with numbered stops, the rest fade. */
  selectedId?: number | null
  onSelect?: (id: number | null) => void
  /** Customer ids already served; drawn hollow. */
  doneIds?: Set<number>
  height?: number | string
  /** Road geometry (OSRM) per route; off for fast scrubbing through many plans. */
  roadGeometry?: boolean
}

const iconCache = new Map<string, L.DivIcon>()
function vehicleIcon(id: number, status: string, focused: boolean): L.DivIcon {
  const key = `${id}:${status}:${focused}`
  let icon = iconCache.get(key)
  if (!icon) {
    const size = focused ? 30 : 24
    icon = L.divIcon({
      className: '',
      html: `<div class="veh-marker ${status === 'charging' ? 'veh-marker--charging' : ''}" style="--c:${vehicleColor(id)};width:${size}px;height:${size}px">${id + 1}</div>`,
      iconSize: [size, size],
      iconAnchor: [size / 2, size / 2],
    })
    iconCache.set(key, icon)
  }
  return icon
}

const depotIcon = L.divIcon({
  className: '',
  html: `<div class="depot-marker"><svg viewBox="0 0 24 24" width="16" height="16"><path fill="#fff" d="M3 11 12 4l9 7v9h-6v-6H9v6H3z"/></svg></div>`,
  iconSize: [30, 30],
  iconAnchor: [15, 15],
})

function numberedIcon(n: number, color: string, done: boolean, kind: string): L.DivIcon {
  const key = `n:${n}:${color}:${done}:${kind}`
  const hit = iconCache.get(key)
  if (hit) return hit
  const icon = L.divIcon({
    className: '',
    html: `<div class="stop-marker ${done ? 'stop-marker--done' : ''} ${kind === 'station' ? 'stop-marker--station' : ''}" style="--c:${color}">${kind === 'station' ? '&#9889;' : n}</div>`,
    iconSize: [22, 22],
    iconAnchor: [11, 11],
  })
  iconCache.set(key, icon)
  return icon
}

const geometryCache = new Map<string, Promise<[number, number][]>>()
function fetchGeometry(stops: VehicleStop[]): Promise<[number, number][]> {
  const coordParam = stops.map((s) => `${s.lon.toFixed(6)},${s.lat.toFixed(6)}`).join(';')
  let p = geometryCache.get(coordParam)
  if (!p) {
    p = apiGet<{ coordinates: [number, number][] }>(`/route/geometry?coords=${encodeURIComponent(coordParam)}`)
      .then((d) => d.coordinates.map(([lon, lat]) => [lat, lon] as [number, number]))
      .catch(() => stops.map((s) => [s.lat, s.lon] as [number, number]))
    geometryCache.set(coordParam, p)
  }
  return p
}

function RoutePolyline({ stops, color, road, faded }: { stops: VehicleStop[]; color: string; road: boolean; faded: boolean }) {
  const straight = useMemo(() => stops.map((s) => [s.lat, s.lon] as [number, number]), [stops])
  const [coords, setCoords] = useState<[number, number][]>(straight)
  useEffect(() => {
    setCoords(straight)
    if (!road || stops.length < 2) return
    let cancelled = false
    fetchGeometry(stops).then((c) => !cancelled && setCoords(c))
    return () => {
      cancelled = true
    }
  }, [stops, straight, road])
  if (stops.length < 2) return null
  return (
    <>
      <Polyline positions={coords} pathOptions={{ color: '#ffffff', weight: faded ? 3 : 6, opacity: faded ? 0.3 : 0.9 }} />
      <Polyline positions={coords} pathOptions={{ color, weight: faded ? 2 : 3.5, opacity: faded ? 0.25 : 0.95 }} />
    </>
  )
}

/** Customers and stations: static for the whole run, so memoised away from
 * the 10 Hz position updates. */
const BaseLayer = memo(function BaseLayer({ geography, assignment, usedStations }: {
  geography: InstanceGeography
  assignment: Map<number, number>
  usedStations: Set<number>
}) {
  return (
    <>
      {geography.stations.map((s) =>
        usedStations.has(s.id) ? null : (
          <CircleMarker key={`s${s.id}`} center={[s.lat, s.lon]} radius={2} pathOptions={{ color: '#a8a29e', weight: 0, fillOpacity: 0.45 }}>
            <Tooltip>Charging station #{s.id} · {s.power_kw.toFixed(0)} kW</Tooltip>
          </CircleMarker>
        ),
      )}
      {geography.customers.map((c) => {
        const vid = assignment.get(c.id)
        const color = vid != null ? vehicleColor(vid) : IDLE_COLOR
        return (
          <CircleMarker key={`c${c.id}`} center={[c.lat, c.lon]} radius={4} pathOptions={{ color: '#fff', weight: 1, fillColor: color, fillOpacity: vid != null ? 0.9 : 0.5 }}>
            <Tooltip>
              Customer #{c.id}
              {vid != null ? ` · ${vehicleName(vid)}` : ' · unassigned'}
            </Tooltip>
          </CircleMarker>
        )
      })}
    </>
  )
})

function FitBounds({ points, fitKey }: { points: [number, number][]; fitKey: string }) {
  const map = useMap()
  useEffect(() => {
    if (points.length === 0) return
    if (points.length === 1) map.setView(points[0], 14)
    else map.fitBounds(points, { padding: [36, 36] })
    // Refit only when what we are framing changes, never on position ticks.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [fitKey, points.length > 0])
  return null
}

export default function RouteMap({ vehicles, geography, focusId = null, selectedId = null, onSelect, doneIds, height = 520, roadGeometry = true }: Props) {
  const focused = focusId != null ? vehicles.find((v) => v.id === focusId) ?? null : null
  const selected = !focused && selectedId != null ? vehicles.find((v) => v.id === selectedId) ?? null : null
  const numbered = focused ?? selected
  // Selected route last so it draws on top of the faded ones.
  const shown = focused ? [focused] : selected ? [...vehicles.filter((v) => v.id !== selected.id), selected] : vehicles

  const assignment = useMemo(() => {
    const m = new Map<number, number>()
    for (const v of vehicles) for (const s of v.stops) if (s.kind === 'customer') m.set(s.node_id, v.id)
    return m
  }, [vehicles.map((v) => v.stops.map((s) => s.node_id).join(',')).join('|')]) // eslint-disable-line react-hooks/exhaustive-deps

  const usedStations = useMemo(() => {
    const set = new Set<number>()
    for (const v of vehicles) for (const s of v.stops) if (s.kind === 'station') set.add(s.node_id)
    return set
  }, [assignment]) // eslint-disable-line react-hooks/exhaustive-deps

  const fitPoints: [number, number][] = numbered
    ? numbered.stops.map((s) => [s.lat, s.lon])
    : geography
      ? [...geography.customers.map((c) => [c.lat, c.lon] as [number, number]), [geography.depot.lat, geography.depot.lon]]
      : []
  const center: [number, number] = geography ? [geography.depot.lat, geography.depot.lon] : [12.9716, 77.5946]

  return (
    <div className="map-frame" style={{ height }}>
      <MapContainer center={center} zoom={12} style={{ height: '100%' }} zoomControl scrollWheelZoom>
        <TileLayer url={BASEMAP_URL} attribution={BASEMAP_ATTRIBUTION} />
        {geography && !focused && <BaseLayer geography={geography} assignment={assignment} usedStations={usedStations} />}
        {shown.map((v) => (
          <RoutePolyline key={`r${v.id}`} stops={v.stops} color={vehicleColor(v.id)} road={roadGeometry} faded={selected != null && v.id !== selected.id} />
        ))}
        {!focused &&
          [...usedStations].map((id) => {
            const st = geography?.stations.find((s) => s.id === id)
            if (!st) return null
            return (
              <CircleMarker key={`us${id}`} center={[st.lat, st.lon]} radius={6} pathOptions={{ color: '#fff', weight: 2, fillColor: CHARGE_COLOR, fillOpacity: 1 }}>
                <Tooltip>Charging stop · station #{id} · {st.power_kw.toFixed(0)} kW</Tooltip>
              </CircleMarker>
            )
          })}
        {numbered &&
          numbered.stops
            .filter((s) => s.kind !== 'depot')
            .map((s, i) => (
              <Marker
                key={`fs${numbered.id}-${i}`}
                position={[s.lat, s.lon]}
                icon={numberedIcon(i + 1, s.kind === 'station' ? CHARGE_COLOR : vehicleColor(numbered.id), !!doneIds?.has(s.node_id), s.kind)}
                zIndexOffset={600}
              >
                <Tooltip>{stopTitle(s)}</Tooltip>
              </Marker>
            ))}
        {geography && (
          <Marker position={[geography.depot.lat, geography.depot.lon]} icon={depotIcon} zIndexOffset={500}>
            <Tooltip direction="top" offset={[0, -14]}>Depot</Tooltip>
          </Marker>
        )}
        {shown.map((v) =>
          v.lat == null || v.lon == null ? null : (
            <Marker
              key={`v${v.id}`}
              position={[v.lat, v.lon]}
              icon={vehicleIcon(v.id, v.status, !!focused || v.id === selected?.id)}
              zIndexOffset={v.id === selected?.id ? 1100 : 1000}
              eventHandlers={onSelect ? { click: () => onSelect(v.id === selected?.id ? null : v.id) } : undefined}
            >
              <Tooltip direction="top" offset={[0, -12]}>
                <strong>{vehicleName(v.id)}</strong> · {STATUS_LABELS[v.status] ?? v.status}
              </Tooltip>
            </Marker>
          ),
        )}
        <FitBounds points={fitPoints} fitKey={numbered ? `v${numbered.id}` : `fleet:${geography ? 1 : 0}`} />
      </MapContainer>
      <div className="map-legend-float">
        <span><i className="lg lg-depot" />Depot</span>
        <span><i className="lg lg-cust" />Customer</span>
        <span><i className="lg lg-charge" />Charging stop</span>
        {!focused && <span><i className="lg lg-idle" />Unassigned</span>}
      </div>
    </div>
  )
}
