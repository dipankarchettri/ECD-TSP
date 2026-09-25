import { useState } from 'react'
import { Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { apiPost } from '../lib/api'

type LPResult = {
  feasible: boolean
  solve_time_ms: number
  status: string
  cost: number
  true_cost: number
  energy_purchased: number[]
  soc_arrival: number[]
  service_start: number[]
  charge_duration: number[]
  lateness: number[]
  soc_shortfall: number[]
  lambda_soc: number[]
  summary: string
}

export default function ChargingLP() {
  const [routeText, setRouteText] = useState('0,1,2,3,0')
  const [initialSoc, setInitialSoc] = useState(1)
  const [mode, setMode] = useState<'linear' | 'pwl'>('linear')
  const [result, setResult] = useState<LPResult | null>(null)
  const [error, setError] = useState('')

  const run = async () => {
    try {
      setError('')
      const route = routeText.split(',').map((s) => Number(s.trim()))
      const response = await apiPost<LPResult>('/lp/solve', {
        instance: 'bengaluru_n100_seed42',
        route,
        charging_model: mode,
        vehicle_overrides: { soc_init_frac: initialSoc },
        weights: { penalty_soc: 750, penalty_late: 1.5 },
        curve: { points: [[0, 0], [0.4, 0.6], [0.7, 0.85], [1, 1]], tail_factor: 1.5 },
      })
      setResult(response)
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : 'LP solve failed')
      setResult(null)
    }
  }

  const socSeries = result?.soc_arrival.map((value, index) => ({ node: index, soc: value })) ?? []

  return (
    <section className="panel">
      <h2>Charging LP</h2>
      <p className="muted">
        Interactive read-only controls for the LP layer. This tab demonstrates the elastic slack, shadow prices, and the difference between linear and CC-CV charging.
      </p>

      <div className="grid two">
        <label className="field">
          <span>Initial SoC fraction</span>
          <input type="number" min="0" max="1" step="0.05" value={initialSoc} onChange={(event) => setInitialSoc(Number(event.target.value))} />
        </label>
        <label className="field">
          <span>Charging model</span>
          <select value={mode} onChange={(event) => setMode(event.target.value as 'linear' | 'pwl')}>
            <option value="linear">Linear</option>
            <option value="pwl">CC-CV (SOS2)</option>
          </select>
        </label>
      </div>

      <label className="field">
        <span>Route (comma-separated node IDs)</span>
        <input value={routeText} onChange={(event) => setRouteText(event.target.value)} />
      </label>

      <div className="button-row">
        <button className="primary-button" onClick={run}>Solve</button>
        <button className="secondary-button" onClick={() => setRouteText('0,1,4,7,0')}>Energy-infeasible preset</button>
      </div>

      {error ? <div className="error-box">{error}</div> : null}

      <div className="panel-note">
        Current route: <strong>{routeText}</strong>. If infeasible, the elastic slack identifies the violated SoC or time-window bound instead of failing silently.
      </div>

      {result ? (
        <div className="stack">
          <div className="grid two">
            <Metric label="Feasible" value={String(result.feasible)} />
            <Metric label="Solve time" value={`${result.solve_time_ms.toFixed(2)} ms`} />
            <Metric label="True cost" value={result.true_cost.toFixed(3)} />
            <Metric label="Shadow price max" value={Math.max(...result.lambda_soc).toFixed(3)} />
          </div>

          <div className="chart-card">
            <h3>SoC over route</h3>
            <ResponsiveContainer width="100%" height={220}>
              <LineChart data={socSeries}>
                <XAxis dataKey="node" />
                <YAxis />
                <Tooltip />
                <Line type="monotone" dataKey="soc" stroke="#1b3a4b" strokeWidth={2} dot={false} />
              </LineChart>
            </ResponsiveContainer>
          </div>

          <div className="panel-note">
            {result.feasible ? (
              result.summary
            ) : (
              <>Infeasible route {routeText}. SoC shortfall {result.soc_shortfall.reduce((a, b) => a + b, 0).toFixed(3)} kWh and time-window/capacity penalties remain visible in the table.</>
            )}
          </div>

          <table className="data-table">
            <thead>
              <tr>
                <th>Node</th>
                <th>Arrival SoC</th>
                <th>kWh bought</th>
                <th>Charge minutes</th>
                <th>Shadow price</th>
              </tr>
            </thead>
            <tbody>
              {result.soc_arrival.map((value, index) => (
                <tr key={index}>
                  <td>{index}</td>
                  <td>{value.toFixed(3)}</td>
                  <td>{(result.energy_purchased[index] ?? 0).toFixed(3)}</td>
                  <td>{(((result.charge_duration[index] ?? 0) / 60)).toFixed(2)}</td>
                  <td>{(result.lambda_soc[index] ?? 0).toFixed(3)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      ) : null}
    </section>
  )
}

function Metric({ label, value }: { label: string; value: string }) {
  return (
    <div className="metric-card">
      <div className="metric-label">{label}</div>
      <div className="metric-value">{value}</div>
    </div>
  )
}
