import { useEffect, useMemo, useState } from 'react'
import { CircleMarker, MapContainer, Popup, TileLayer, useMap } from 'react-leaflet'
import type { Layer } from 'leaflet'
import * as L from 'leaflet'
import 'leaflet/dist/leaflet.css'
import 'leaflet.heat'
import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { apiGet } from '../lib/api'

type InstancePayload = { metadata: any; stats: any; nodes: Array<any> }

function HeatLayer({ points }: { points: Array<[number, number, number]> }) {
  const map = useMap()

  useEffect(() => {
    const layer = (L as typeof L & { heatLayer?: (pts: Array<[number, number, number]>, options?: Record<string, unknown>) => Layer }).heatLayer?.(points, {
      radius: 28,
      blur: 20,
      minOpacity: 0.3,
      gradient: {
        0.2: '#c8d3d8',
        0.45: '#6d8fa3',
        0.7: '#1b3a4b',
        1: '#8a6d3b',
      },
    })
    if (!layer) return
    layer.addTo(map)
    return () => {
      map.removeLayer(layer)
    }
  }, [map, points])

  return null
}

export default function Terrain() {
  const [instance, setInstance] = useState<InstancePayload | null>(null)

  useEffect(() => {
    apiGet<InstancePayload>('/instance/bengaluru_n100_seed42').then(setInstance).catch(() => setInstance(null))
  }, [])

  const nodes = instance?.nodes ?? []
  const elevations = nodes.map((node) => Number(node.elevation_m ?? 0)).filter((value) => Number.isFinite(value))
  const min = elevations.length ? Math.min(...elevations) : 872
  const max = elevations.length ? Math.max(...elevations) : 920

  const histogram = useMemo(() => {
    const bins = [0, 0, 0, 0]
    elevations.forEach((value) => {
      if (value <= 884) bins[0] += 1
      else if (value <= 896) bins[1] += 1
      else if (value <= 908) bins[2] += 1
      else bins[3] += 1
    })
    return bins
  }, [elevations])

  const heatPoints = nodes
    .filter((node) => Number.isFinite(Number(node.elevation_m)))
    .map((node) => [Number(node.lat), Number(node.lon), normalizeElevation(Number(node.elevation_m), min, max)] as [number, number, number])

  const center: [number, number] = [12.9716, 77.5946]

  return (
    <section className="panel">
      <h2>Terrain</h2>
      <p className="muted">Leaflet map of all 281 nodes coloured by elevation with a heatmap overlay and the histogram beside it.</p>
      <div className="grid two terrain-grid">
        <div className="map-shell">
          <MapContainer center={center} zoom={11} style={{ height: 620, width: '100%' }}>
            <TileLayer
              url="https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png"
              attribution="&copy; OpenStreetMap contributors"
            />
            <HeatLayer points={heatPoints} />
            {nodes.map((node) => {
              const elevation = Number(node.elevation_m ?? min)
              const color = elevationColor(elevation, min, max)
              return (
                <CircleMarker
                  key={String(node.id)}
                  center={[Number(node.lat), Number(node.lon)]}
                  radius={node.kind === 'station' ? 6 : node.kind === 'depot' ? 9 : 5}
                  pathOptions={{ color, fillColor: color, fillOpacity: 0.85, weight: 1 }}
                >
                  <Popup>
                    <strong>{String(node.kind).toUpperCase()} {String(node.id)}</strong>
                    <div>Elevation {elevation.toFixed(0)} m</div>
                  </Popup>
                </CircleMarker>
              )
            })}
            <Legend min={min} max={max} />
          </MapContainer>
        </div>

        <div className="stack">
          <div className="chart-card">
            <h3>Elevation histogram</h3>
            <ResponsiveContainer width="100%" height={260}>
              <BarChart data={[
                { name: '872-884', value: histogram[0] },
                { name: '884-896', value: histogram[1] },
                { name: '896-908', value: histogram[2] },
                { name: '908-920', value: histogram[3] },
              ]}>
                <CartesianGrid strokeDasharray="3 3" />
                <XAxis dataKey="name" />
                <YAxis />
                <Tooltip />
                <Bar dataKey="value" fill="#1b3a4b" />
              </BarChart>
            </ResponsiveContainer>
          </div>
          <div className="panel-note">
            The tile-bounds bug is guarded in the data pipeline; the map uses the backend's per-node elevation values and a continuous color ramp.
          </div>
          <div className="metric-card">
            <div className="metric-label">Elevation range</div>
            <div className="metric-value">{min.toFixed(0)} - {max.toFixed(0)} m</div>
          </div>
        </div>
      </div>
    </section>
  )
}

function Legend({ min, max }: { min: number; max: number }) {
  return (
    <div className="terrain-legend">
      <div>Elevation</div>
      <div className="legend-scale"><span /><span /><span /></div>
      <div className="legend-labels">
        <span>{min.toFixed(0)} m</span>
        <span>{max.toFixed(0)} m</span>
      </div>
    </div>
  )
}

function normalizeElevation(value: number, min: number, max: number) {
  return Math.max(0.05, Math.min(1, (value - min) / Math.max(max - min, 1)))
}

function elevationColor(value: number, min: number, max: number) {
  const ratio = normalizeElevation(value, min, max)
  const low = [14, 116, 110]
  const high = [245, 158, 11]
  const mix = (a: number, b: number) => Math.round(a + (b - a) * ratio)
  return `rgb(${mix(low[0], high[0])}, ${mix(low[1], high[1])}, ${mix(low[2], high[2])})`
}
