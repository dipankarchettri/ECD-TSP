import { useEffect, useMemo, useState } from 'react'
import { Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis, CartesianGrid } from 'recharts'
import { apiPost } from '../lib/api'

type CurvePoint = { payload: number; gradient: number; temp: number; energy_kwh: number }

export default function EnergyModel() {
  const [mass, setMass] = useState(1600)
  const [drag, setDrag] = useState(0.36)
  const [data, setData] = useState<Record<string, CurvePoint[]>>({})

  useEffect(() => {
    apiPost<Record<string, CurvePoint[]>>('/energy/curve', {
      distance_m: 5000,
      duration_s: 450,
      gradients: [-0.05, 0, 0.05],
      temps_c: [5, 22, 35],
      payloads: [0, 300, 600],
      mass_curb_kg: mass,
      drag_coefficient: drag,
    }).then(setData).catch(() => setData({}))
  }, [mass, drag])

  const flatLine = useMemo(() => Array.from({ length: 5 }, (_, index) => ({ x: index, y: 0.15 })), [])
  const series = Object.entries(data).map(([label, points], index) => ({ label, points, color: ['#0f766e', '#2563eb', '#7c3aed'][index % 3] }))

  return (
    <section className="panel">
      <h2>Energy Model</h2>
      <div className="grid two">
        <label className="field">
          <span>Vehicle mass</span>
          <input type="range" min="1200" max="2400" step="50" value={mass} onChange={(event) => setMass(Number(event.target.value))} />
          <strong>{mass} kg</strong>
        </label>
        <label className="field">
          <span>Drag coefficient</span>
          <input type="range" min="0.24" max="0.5" step="0.01" value={drag} onChange={(event) => setDrag(Number(event.target.value))} />
          <strong>{drag.toFixed(2)}</strong>
        </label>
      </div>

      <div className="chart-card">
        <h3>kWh/km vs payload</h3>
        <ResponsiveContainer width="100%" height={260}>
          <LineChart data={series[0]?.points?.map((point, index) => ({
            name: `${point.gradient}`,
            payload0: series.find((entry) => entry.label === 'pl_0')?.points[index]?.energy_kwh ?? 0,
            payload300: series.find((entry) => entry.label === 'pl_300')?.points[index]?.energy_kwh ?? 0,
            payload600: series.find((entry) => entry.label === 'pl_600')?.points[index]?.energy_kwh ?? 0,
            flat: 0.15,
          })) ?? []}>
            <CartesianGrid strokeDasharray="3 3" />
            <XAxis dataKey="name" />
            <YAxis />
            <Tooltip />
            <Line type="monotone" dataKey="payload0" stroke="#0f766e" dot={false} />
            <Line type="monotone" dataKey="payload300" stroke="#2563eb" dot={false} />
            <Line type="monotone" dataKey="payload600" stroke="#7c3aed" dot={false} />
            <Line type="monotone" dataKey="flat" stroke="#1f2937" strokeDasharray="4 4" dot={false} />
          </LineChart>
        </ResponsiveContainer>
      </div>
      <div className="panel-note">The chart is a live sweep over the backend PhysicsModel, with the literature 0.15 kWh/km reference shown as a flat line.</div>
    </section>
  )
}
