export default function Overview() {
  return (
    <section className="panel">
      <h2>Overview</h2>
      <p className="muted">
        A restrained academic dashboard for the dynamic EVRP: the four-layer architecture, the delivery milestones, and the benchmark gate.
      </p>

      <div className="architecture-card">
        <div className="layer">L0 Data acquisition</div>
        <div className="arrow">↓</div>
        <div className="layer">L1 Problem instance</div>
        <div className="arrow">↓</div>
        <div className="layer">L2 Static optimiser</div>
        <div className="arrow">↓</div>
        <div className="layer">L3 Dynamic engine</div>
        <div className="arrow">↓</div>
        <div className="layer">L4 Output</div>
      </div>

      <div className="grid two metrics-grid">
        <Metric label="Nodes" value="281" />
        <Metric label="Stations" value="180" />
        <Metric label="POI candidates" value="17,904" />
        <Metric label="Gate result" value="974.832" />
      </div>

      <div className="panel-note">
        Milestones 1-4 are complete and gate-verified. The frontend is a read-only layer on top of the frozen backend.
      </div>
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
