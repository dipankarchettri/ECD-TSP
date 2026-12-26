import { useEffect, useMemo, useState } from 'react'
import { Link } from 'react-router-dom'
import { Bar, BarChart, CartesianGrid, Cell, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import RouteMap from '../components/live/RouteMap'
import { eventSubject } from '../components/live/EventFeed'
import { Badge, Card, Empty, PageHeader, PhaseBadge, Progress, Segmented, Stat } from '../components/ui'
import { apiGet } from '../lib/api'
import { DEFAULT_INSTANCE_PATH, INTENSITY_PRESETS, SCOPE_POLICIES, SPEED_OPTIONS, type Intensity } from '../lib/config'
import { sortedVehicles } from '../lib/fleet'
import { useInstanceGeography } from '../lib/instanceGeography'
import { EVENT_LABELS, REASON_LABELS, formatCost, formatDurationMs, formatSimTime, type StartConfig } from '../lib/live'
import { useLive, useNow } from '../lib/LiveProvider'
import { runProgress, useRunControl } from '../lib/useRunControl'
import { savedRunLabel, type SavedRun } from './SimulationView'

type Form = Required<Omit<StartConfig, 'instance_path'>> & { instance_path: string }

const DEFAULT_FORM: Form = {
  instance_path: DEFAULT_INSTANCE_PATH,
  seed: 1,
  policy_name: 'P2',
  speed_multiplier: 120,
  static_budget_seconds: 15,
  energy_model: 'constant_rate',
  held_out_fraction: 0.1,
  ...INTENSITY_PRESETS.medium,
}

function matchingPreset(f: Form): Intensity | 'custom' {
  for (const [k, p] of Object.entries(INTENSITY_PRESETS)) {
    if (Object.entries(p).every(([rate, value]) => f[rate as keyof typeof p] === value)) return k as Intensity
  }
  return 'custom'
}

export default function ResearcherDashboard() {
  const { state } = useLive()
  const { active, pending, error, startRun, stopRun } = useRunControl()
  const [form, setForm] = useState<Form>(DEFAULT_FORM)
  const [instances, setInstances] = useState<string[]>([])
  const [runs, setRuns] = useState<SavedRun[]>([])
  const now = useNow(active)
  const geo = useInstanceGeography(state.runConfig?.instance_path ?? form.instance_path)
  const vehicles = sortedVehicles(state)
  const progress = runProgress(state, now)
  const set = <K extends keyof Form>(k: K, v: Form[K]) => setForm((f) => ({ ...f, [k]: v }))
  const preset = matchingPreset(form)

  useEffect(() => {
    apiGet<string[]>('/instances').then(setInstances).catch(() => setInstances([]))
  }, [])
  useEffect(() => {
    apiGet<SavedRun[]>('/live/transcripts').then(setRuns).catch(() => setRuns([]))
  }, [state.phase])

  const outcomes = state.outcomes
  const accepted = outcomes.filter((o) => o.accepted).length
  const meanWall = outcomes.length ? outcomes.reduce((a, o) => a + o.wallS, 0) / outcomes.length : null
  const totalGens = outcomes.reduce((a, o) => a + o.nGenerations, 0)
  const totalEvals = outcomes.reduce((a, o) => a + o.nEvaluations, 0)
  const firstCost = state.kpis[0]?.total_cost ?? null
  const currentCost = state.finalCost ?? state.kpis[state.kpis.length - 1]?.total_cost ?? null

  const costSeries = state.kpis.map((k) => ({ t: k.t_sim, cost: k.total_cost }))
  const wallSeries = outcomes.map((o, i) => ({ i: i + 1, wall: o.wallS, accepted: o.accepted, label: EVENT_LABELS[o.eventType] ?? o.eventType }))
  const reasonCounts = useMemo(() => {
    const m = new Map<string, number>()
    for (const o of outcomes) m.set(o.reason, (m.get(o.reason) ?? 0) + 1)
    return [...m.entries()]
  }, [outcomes])

  return (
    <div className="page">
      <PageHeader eyebrow="Research console" title="Live experiment">
        <Link to="/methods" className="btn btn--ghost">Methods explainer</Link>
        <Link to="/simulation" className="btn btn--ghost">Whole-day view</Link>
      </PageHeader>

      <Card title="Run configuration" subtitle="Settings are locked while a run is in progress. Each run is saved as a transcript under results/live_transcripts/.">
        <div className="form-grid">
          <div className="field-block field-block--wide">
            <span className="field-label">Re-plan scope policy</span>
            <Segmented
              value={form.policy_name}
              options={SCOPE_POLICIES.map((p) => ({ value: p.value, label: p.label, title: p.description }))}
              onChange={(v) => set('policy_name', v)}
              disabled={active}
            />
            <span className="field-help">{SCOPE_POLICIES.find((p) => p.value === form.policy_name)?.description}</span>
          </div>
          <div className="field-block">
            <span className="field-label">Energy model</span>
            <Segmented
              value={form.energy_model}
              options={[
                { value: 'constant_rate', label: 'Constant-rate' },
                { value: 'physics', label: 'Physics' },
              ]}
              onChange={(v) => set('energy_model', v)}
              disabled={active}
            />
            <span className="field-help">{form.energy_model === 'physics' ? 'Gradient, payload and temperature aware' : '0.15 kWh/km flat'}</span>
          </div>
          <div className="field-block">
            <span className="field-label">Playback speed</span>
            <Segmented value={form.speed_multiplier} options={SPEED_OPTIONS.map((s) => ({ value: s, label: `${s}×` }))} onChange={(v) => set('speed_multiplier', v)} disabled={active} />
            <span className="field-help">Simulated seconds per real second (GA time is real)</span>
          </div>
          <div className="field-block field-block--wide">
            <span className="field-label">Disruption intensity (events per hour)</span>
            <div className="row-wrap">
              <Segmented
                value={preset}
                options={[
                  { value: 'low', label: 'Low' },
                  { value: 'medium', label: 'Medium' },
                  { value: 'high', label: 'High' },
                  { value: 'custom', label: 'Custom' },
                ]}
                onChange={(v) => v !== 'custom' && setForm((f) => ({ ...f, ...INTENSITY_PRESETS[v as Intensity] }))}
                disabled={active}
              />
              <NumberField label="New orders" value={form.new_request_rate} step={0.1} onChange={(v) => set('new_request_rate', v)} disabled={active} />
              <NumberField label="Cancellations" value={form.customer_cancel_rate} step={0.1} onChange={(v) => set('customer_cancel_rate', v)} disabled={active} />
              <NumberField label="Charger outages" value={form.station_outage_rate} step={0.1} onChange={(v) => set('station_outage_rate', v)} disabled={active} />
              <NumberField label="Breakdowns" value={form.breakdown_rate} step={0.1} onChange={(v) => set('breakdown_rate', v)} disabled={active} />
              <NumberField label="Traffic jams" value={form.traffic_surge_rate} step={0.1} onChange={(v) => set('traffic_surge_rate', v)} disabled={active} />
            </div>
          </div>
          <div className="field-block">
            <span className="field-label">Instance</span>
            <select className="input" value={form.instance_path} onChange={(e) => set('instance_path', e.target.value)} disabled={active}>
              {(instances.length ? instances : [DEFAULT_INSTANCE_PATH.split('/').pop()!.replace('.json', '')]).map((n) => (
                <option key={n} value={`data/instances/${n}.json`}>
                  {n}
                </option>
              ))}
            </select>
          </div>
          <div className="row-wrap">
            <NumberField label="Seed" value={form.seed} step={1} onChange={(v) => set('seed', Math.round(v))} disabled={active} />
            <NumberField label="Static GA budget (s)" value={form.static_budget_seconds} step={5} onChange={(v) => set('static_budget_seconds', v)} disabled={active} />
            <NumberField label="Held-out fraction" value={form.held_out_fraction} step={0.05} onChange={(v) => set('held_out_fraction', v)} disabled={active} />
          </div>
        </div>
        <div className="form-actions">
          <PhaseBadge phase={state.phase} />
          {state.runConfig && (
            <div className="run-progress">
              <Progress value={progress.percent} />
              <span className="muted">
                t = {formatSimTime(state.tSim)} of {formatSimTime(state.runConfig.horizon_s)} · {formatDurationMs(progress.elapsedMs)} elapsed
                {progress.etaMs != null && ` · ~${formatDurationMs(progress.etaMs)} left`}
              </span>
            </div>
          )}
          <div className="spacer" />
          <button className="btn btn--ghost" onClick={() => setForm(DEFAULT_FORM)} disabled={active}>
            Reset
          </button>
          {active ? (
            <button className="btn btn--danger-ghost" onClick={stopRun} disabled={pending}>
              Stop run
            </button>
          ) : (
            <button className="btn btn--primary" onClick={() => startRun(form)} disabled={pending}>
              {pending ? 'Starting…' : 'Start run'}
            </button>
          )}
        </div>
        {error && <div className="alert alert--danger">{error}</div>}
        {state.phase === 'solving' && (
          <div className="alert alert--info">
            <span className="spinner" /> Static solve in progress (budget {form.static_budget_seconds}s, cached per configuration after the first run).
          </div>
        )}
      </Card>

      <section className="stat-grid">
        <Stat label="Current plan cost" value={formatCost(currentCost)} hint={firstCost != null && currentCost != null ? `${currentCost <= firstCost ? '' : '+'}${(((currentCost - firstCost) / firstCost) * 100).toFixed(1)}% vs first report` : 'objective units'} />
        <Stat label="Events handled" value={outcomes.length} hint={`${state.events.length} fired`} />
        <Stat label="Replans accepted" value={outcomes.length ? `${Math.round((100 * accepted) / outcomes.length)}%` : '-'} hint={`${accepted} of ${outcomes.length}`} />
        <Stat label="Mean re-opt wall time" value={meanWall != null ? `${meanWall.toFixed(2)} s` : '-'} />
        <Stat label="GA generations" value={totalGens.toLocaleString('en-US')} hint="across all re-optimisations" />
        <Stat label="Evaluations" value={totalEvals.toLocaleString('en-US')} hint="candidate solutions evaluated" />
      </section>

      <section className="grid-3">
        <Card title="Plan cost trajectory" subtitle="Fleet objective after each event">
          <div style={{ height: 200 }}>
            {costSeries.length === 0 ? (
              <Empty title="No data yet" />
            ) : (
              <ResponsiveContainer>
                <LineChart data={costSeries} margin={{ top: 8, right: 8, bottom: 0, left: 0 }}>
                  <CartesianGrid stroke="#e7e5e4" vertical={false} />
                  <XAxis dataKey="t" type="number" domain={[0, state.runConfig?.horizon_s ?? 28800]} tickFormatter={(t) => `${Math.round(t / 3600)}h`} fontSize={11} stroke="#78716c" />
                  <YAxis domain={['auto', 'auto']} tickFormatter={(v) => `${Math.round(v / 1000)}k`} fontSize={11} width={44} stroke="#78716c" />
                  <Tooltip formatter={(v: number) => formatCost(v)} labelFormatter={(t: number) => `t = ${formatSimTime(t)}`} />
                  <Line type="stepAfter" dataKey="cost" stroke="#0f766e" strokeWidth={2} dot={{ r: 2 }} isAnimationActive={false} />
                </LineChart>
              </ResponsiveContainer>
            )}
          </div>
        </Card>
        <Card title="Re-optimisation wall time" subtitle="Per event; green accepted, grey kept">
          <div style={{ height: 200 }}>
            {wallSeries.length === 0 ? (
              <Empty title="No data yet" />
            ) : (
              <ResponsiveContainer>
                <BarChart data={wallSeries} margin={{ top: 8, right: 8, bottom: 0, left: 0 }}>
                  <CartesianGrid stroke="#e7e5e4" vertical={false} />
                  <XAxis dataKey="i" fontSize={11} stroke="#78716c" />
                  <YAxis fontSize={11} width={36} stroke="#78716c" unit="s" />
                  <Tooltip formatter={(v: number) => `${v.toFixed(2)} s`} labelFormatter={(i: number) => `Event ${i}: ${wallSeries[i - 1]?.label ?? ''}`} />
                  <Bar dataKey="wall" isAnimationActive={false} radius={[3, 3, 0, 0]}>
                    {wallSeries.map((d) => (
                      <Cell key={d.i} fill={d.accepted ? '#059669' : '#a8a29e'} />
                    ))}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            )}
          </div>
        </Card>
        <Card title="Outcome mix">
          {reasonCounts.length === 0 ? (
            <Empty title="No data yet" />
          ) : (
            <ul className="mix">
              {reasonCounts.map(([reason, n]) => (
                <li key={reason}>
                  <span>{REASON_LABELS[reason] ?? reason}</span>
                  <div className="mix-bar">
                    <div style={{ width: `${(100 * n) / outcomes.length}%` }} />
                  </div>
                  <strong>{n}</strong>
                </li>
              ))}
            </ul>
          )}
        </Card>
      </section>

      <section className="grid-map grid-map--wide-side">
        <Card title="Fleet" flush>
          <RouteMap vehicles={vehicles} geography={geo} height={460} />
        </Card>
        <Card title="Re-optimisation log" subtitle="One row per disruption, newest first">
          <div className="table-wrap scroll-y" style={{ maxHeight: 400 }}>
            <table className="table table--dense">
              <thead>
                <tr>
                  <th>t</th>
                  <th>Event</th>
                  <th>Scope</th>
                  <th>Outcome</th>
                  <th className="num">Old → new</th>
                  <th className="num">Δ%</th>
                  <th className="num">Seq churn</th>
                  <th className="num">Wall</th>
                  <th className="num">Gens</th>
                </tr>
              </thead>
              <tbody>
                {outcomes.length === 0 && (
                  <tr>
                    <td colSpan={9} className="muted">No events yet.</td>
                  </tr>
                )}
                {[...outcomes].reverse().map((o, ri) => {
                  const i = outcomes.length - 1 - ri
                  const ev = state.events[i]
                  const delta = o.oldCost != null && o.newCost != null && o.oldCost !== 0 ? ((o.newCost - o.oldCost) / o.oldCost) * 100 : null
                  return (
                    <tr key={i}>
                      <td className="mono">{formatSimTime(o.t)}</td>
                      <td>
                        {EVENT_LABELS[o.eventType] ?? o.eventType}
                        {ev && <span className="muted small"> · {eventSubject(ev, geo)}</span>}
                      </td>
                      <td className="mono">{o.scope.length ? o.scope.map((v) => `v${v}`).join(' ') : o.vehicleId != null ? `v${o.vehicleId}` : '-'}</td>
                      <td>
                        <Badge tone={o.accepted ? 'good' : o.reason === 'ga_infeasible' ? 'warn' : 'neutral'}>{REASON_LABELS[o.reason] ?? o.reason}</Badge>
                      </td>
                      <td className="num mono">{o.oldCost != null ? `${formatCost(o.oldCost)} → ${formatCost(o.newCost)}` : '-'}</td>
                      <td className={`num mono ${delta != null && delta < 0 ? 'pos' : ''}`}>{delta != null ? delta.toFixed(1) : '-'}</td>
                      <td className="num mono">{o.churn?.seq != null ? o.churn.seq.toFixed(2) : '-'}</td>
                      <td className="num mono">{o.wallS.toFixed(1)}s</td>
                      <td className="num mono">{o.nGenerations}</td>
                    </tr>
                  )
                })}
              </tbody>
            </table>
          </div>
        </Card>
      </section>

      <section className="grid-map grid-map--wide-side">
        <Card title="Saved runs" subtitle="Transcripts from earlier sessions. Open one in the whole-day view to replay it.">
          <div className="table-wrap scroll-y" style={{ maxHeight: 320 }}>
            <table className="table table--dense">
              <thead>
                <tr>
                  <th>Run</th>
                  <th>Policy</th>
                  <th>Energy</th>
                  <th className="num">Rates (new/cancel/outage)</th>
                  <th className="num">Final cost</th>
                  <th />
                </tr>
              </thead>
              <tbody>
                {runs.length === 0 && (
                  <tr>
                    <td colSpan={6} className="muted">No saved runs yet.</td>
                  </tr>
                )}
                {runs.map((r) => (
                  <tr key={r.name}>
                    <td>
                      {new Date(r.modified * 1000).toLocaleString(undefined, { month: 'short', day: 'numeric', hour: '2-digit', minute: '2-digit' })}
                      <div className="muted small mono" title={savedRunLabel(r)}>seed {r.config.seed}</div>
                    </td>
                    <td>{r.config.policy_name}</td>
                    <td>{r.config.energy_model_name === 'physics' ? 'Physics' : 'Constant'}</td>
                    <td className="num mono">
                      {r.config.new_request_rate}/{r.config.customer_cancel_rate}/{r.config.station_outage_rate}
                    </td>
                    <td className="num mono">{r.complete ? formatCost(r.final_cost) : <Badge tone="warn">incomplete</Badge>}</td>
                    <td className="row-actions">
                      <Link to={`/simulation?run=${r.name}`}>Replay</Link>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Card>
        <Card title="Active run parameters">
          {state.runConfig ? (
            <dl className="kv">
              <dt>Instance</dt>
              <dd className="mono">{state.runConfig.instance_path.split('/').pop()}</dd>
              <dt>Seed</dt>
              <dd>{state.runConfig.seed}</dd>
              <dt>Scope policy</dt>
              <dd>{state.runConfig.policy_name}</dd>
              <dt>Energy model</dt>
              <dd>{state.runConfig.energy_model_name}</dd>
              <dt>Static GA budget</dt>
              <dd>{state.runConfig.static_budget_seconds} s</dd>
              <dt>Population / offspring</dt>
              <dd>
                {state.runConfig.population_size} / {state.runConfig.offspring_per_generation}
              </dd>
              <dt>Held-out fraction</dt>
              <dd>{state.runConfig.held_out_fraction}</dd>
              <dt>Rates (per hour)</dt>
              <dd>
                {state.runConfig.new_request_rate} / {state.runConfig.customer_cancel_rate} / {state.runConfig.station_outage_rate}
              </dd>
              <dt>Horizon</dt>
              <dd>{formatSimTime(state.runConfig.horizon_s)}</dd>
              <dt>Speed</dt>
              <dd>{state.runConfig.speed_multiplier}×</dd>
            </dl>
          ) : (
            <Empty title="No run yet" />
          )}
        </Card>
      </section>
    </div>
  )
}

function NumberField({ label, value, step, onChange, disabled }: { label: string; value: number; step: number; onChange: (v: number) => void; disabled?: boolean }) {
  return (
    <label className="num-field">
      <span className="field-label">{label}</span>
      <input className="input" type="number" value={value} step={step} min={0} disabled={disabled} onChange={(e) => onChange(Number(e.target.value))} />
    </label>
  )
}
