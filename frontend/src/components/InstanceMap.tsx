import { useEffect, useMemo, useState } from 'react'
import { MapContainer, TileLayer, Popup, CircleMarker } from 'react-leaflet'
import 'leaflet/dist/leaflet.css'
import { apiGet } from '../lib/api'

type InstancePayload = {
  metadata: Record<string, unknown>
  stats: Record<string, unknown>
  nodes: Array<Record<string, unknown>>
}

export default function InstanceMap() {
  const [inst, setInst] = useState<InstancePayload | null>(null)

  useEffect(() => {
    apiGet<InstancePayload>('/instance/bengaluru_n100_seed42').then(setInst).catch(() => setInst(null))
  }, [])

  const center = [12.9716, 77.5946]
  const stationCount = inst?.nodes.filter((node) => node.kind === 'station').length ?? 0
  const customerCount = inst?.nodes.filter((node) => node.kind === 'customer').length ?? 0
  const stationNodes = inst?.nodes.filter((node) => node.kind === 'station') ?? []
  const customerNodes = inst?.nodes.filter((node) => node.kind === 'customer') ?? []

  const stationRadius = (power: number) => Math.max(5, Math.min(11, power / 12))

  return (
    <section className="panel split-layout">
      <div>
        <h2>Instance Map</h2>
        <p className="muted" style={{ fontSize: 'var(--text-sm)', maxWidth: '60ch' }}>
        Depot, 100 customers, and 180 charging stations across the Bengaluru instance.
      </p>
        <div style={{ height: 560 }}>
        <MapContainer center={center as any} zoom={12} style={{ height: '100%' }}>
          <TileLayer url="https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png" />
          <CircleMarker center={center as any} radius={8} color="#b91c1c">
            <Popup>Depot</Popup>
          </CircleMarker>
          {customerNodes.map((node) => (
            <CircleMarker
              key={String(node.id)}
              center={[Number(node.lat), Number(node.lon)] as any}
              radius={5}
              color="#2563eb"
              fillOpacity={0.7}
            >
              <Popup>
                <strong>Customer {String(node.id)}</strong>
                <div>TW {Number(node.tw_start).toFixed(0)} - {Number(node.tw_end).toFixed(0)}</div>
                <div>Demand {Number(node.demand_kg).toFixed(1)} kg</div>
              </Popup>
            </CircleMarker>
          ))}
          {stationNodes.map((node) => (
            <CircleMarker
              key={String(node.id)}
              center={[Number(node.lat), Number(node.lon)] as any}
              radius={stationRadius(Number(node.power_kw))}
              color="#0f766e"
              fillOpacity={0.75}
            >
              <Popup>
                <strong>Station {String(node.id)}</strong>
                <div>Power {Number(node.power_kw).toFixed(1)} kW</div>
                <div>TW {Number(node.tw_start_s).toFixed(0)} - {Number(node.tw_end_s).toFixed(0)}</div>
              </Popup>
            </CircleMarker>
          ))}
        </MapContainer>
        </div>
      </div>
      <aside className="sidebar-card">
        <h3>Provenance</h3>
        {inst ? (
          <div className="kv-list">
            <KeyValue label="OSM extract date" value={String(inst.metadata.built_on ?? '2026-08-04')} />
            <KeyValue label="OCM fetch date" value={String((inst.metadata.station_meta as any)?.fetched_on ?? '2026-08-04')} />
            <KeyValue label="Elevation mode" value={String(inst.metadata.elevation_mode ?? 'node_delta')} />
            <KeyValue label="Routing provider" value={String(inst.metadata.routing_provider ?? 'osrm')} />
            <KeyValue label="Customers" value={String(customerCount)} />
            <KeyValue label="Stations" value={String(stationCount)} />
          </div>
        ) : (
          <div>Loading...</div>
        )}
        <div className="panel-note">
          The map, counts, and provenance are driven by the frozen backend instance data.
        </div>
      </aside>
    </section>
  )
}

function KeyValue({ label, value }: { label: string; value: string }) {
  return (
    <div className="kv-row">
      <span>{label}</span>
      <strong>{value}</strong>
    </div>
  )
}
