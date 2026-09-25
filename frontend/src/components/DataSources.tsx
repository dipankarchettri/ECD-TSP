import { useEffect, useState } from 'react'
import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { apiGet } from '../lib/api'

type InstancePayload = {
  metadata: any
  stats: any
  nodes: Array<any>
}

export default function DataSources() {
  const [instance, setInstance] = useState<InstancePayload | null>(null)

  useEffect(() => {
    apiGet<InstancePayload>('/instance/bengaluru_n100_seed42').then(setInstance).catch(() => setInstance(null))
  }, [])

  const counts = instance?.stats.station_counts ?? { 'OCM': 139, 'OSM': 41, 'overlap': 6 }
  const chartData = [
    { name: 'OCM', value: counts.ocm ?? 139 },
    { name: 'OSM', value: counts.osm ?? 41 },
    { name: 'Overlap', value: counts.osm_dropped_overlap ?? 6 },
  ]

  const stationPowers = instance?.nodes.filter((node) => node.kind === 'station').map((node) => node.power_kw) ?? []
  const powerBins = [0, 0, 0, 0]
  stationPowers.forEach((power) => {
    if (power <= 10) powerBins[0] += 1
    else if (power <= 50) powerBins[1] += 1
    else if (power <= 150) powerBins[2] += 1
    else powerBins[3] += 1
  })

  return (
    <section className="panel">
      <h2>Data Sources</h2>
      <div className="grid two">
        <div className="chart-card">
          <h3>Station source mix</h3>
          <ResponsiveContainer width="100%" height={220}>
            <BarChart data={chartData}>
              <CartesianGrid strokeDasharray="3 3" />
              <XAxis dataKey="name" />
              <YAxis />
              <Tooltip />
              <Bar dataKey="value" fill="#1b3a4b" />
            </BarChart>
          </ResponsiveContainer>
        </div>
        <div className="chart-card">
          <h3>Station power histogram</h3>
          <ResponsiveContainer width="100%" height={220}>
            <BarChart data={[
              { name: '≤10 kW', value: powerBins[0] },
              { name: '≤50 kW', value: powerBins[1] },
              { name: '≤150 kW', value: powerBins[2] },
              { name: '>150 kW', value: powerBins[3] },
            ]}>
              <CartesianGrid strokeDasharray="3 3" />
              <XAxis dataKey="name" />
              <YAxis />
              <Tooltip />
              <Bar dataKey="value" fill="#1b3a4b" />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </div>
      <div className="panel-note">
        OCM 139 / OSM 41 / overlap 6, with an imputed-power fraction captured in the instance metadata.
      </div>
    </section>
  )
}
