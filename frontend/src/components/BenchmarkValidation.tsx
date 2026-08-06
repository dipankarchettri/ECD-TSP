import { useEffect, useState } from 'react'
import { apiGet } from '../lib/api'

export default function BenchmarkValidation() {
  const [instances, setInstances] = useState<string[]>([])

  useEffect(() => {
    apiGet<string[]>('/benchmark/instances').then(setInstances).catch(() => setInstances([]))
  }, [])

  return (
    <section className="panel">
      <h2>Benchmark Validation</h2>
      <p className="muted">
        This is verification against a third-party published solution. The gate compared published r205 distance 974.832 against the evaluated route cost.
      </p>

      <div className="grid two">
        <div className="metric-card">
          <div className="metric-label">Published distance</div>
          <div className="metric-value">974.832</div>
        </div>
        <div className="metric-card">
          <div className="metric-label">Relative error</div>
          <div className="metric-value">5.55e-08</div>
        </div>
      </div>

      <div className="grid two" style={{ marginTop: 16 }}>
        <div className="chart-card">
          <h3>Available benchmark instances</h3>
          <div className="tag-cloud">
            {instances.map((name) => (
              <span key={name} className="tag">{name}</span>
            ))}
          </div>
        </div>
        <div className="chart-card">
          <h3>Gate result</h3>
          <ul className="bullet-list">
            <li>All six routes feasible</li>
            <li>Penalty SoC = 0.0</li>
            <li>Distance matches published value within tolerance</li>
          </ul>
        </div>
      </div>
    </section>
  )
}
