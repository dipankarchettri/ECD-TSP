import { useEffect, useMemo, useRef, useState } from 'react'
import { useSearchParams } from 'react-router-dom'
import { CartesianGrid, Line, LineChart, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import DayTimeline from '../components/live/DayTimeline'
import { EventFeed, feedItems } from '../components/live/EventFeed'
import RouteMap, { type MapVehicle } from '../components/live/RouteMap'
import { Card, Empty, PageHeader, Segmented, Stat } from '../components/ui'
import { apiGet } from '../lib/api'
import { DAY_START_HOUR, DEFAULT_INSTANCE_PATH } from '../lib/config'
import { customerIndex, deliveryCounts, isLate, planAt, positionAt, sortedVehicles } from '../lib/fleet'
import { useInstanceGeography } from '../lib/instanceGeography'
import { formatClock, formatCost, reduceMessages, type RunConfig, type RunState } from '../lib/live'
import { useLive } from '../lib/LiveProvider'

export type SavedRun = {
  name: string
  modified: number
  size_bytes: number
  complete: boolean
  final_cost: number | null
  config: RunConfig
}

const PLAY_SPEEDS = [
  { value: 600, label: '10 min/s' },
  { value: 1800, label: '30 min/s' },
  { value: 3600, label: '1 h/s' },
]

export function savedRunLabel(r: SavedRun): string {
  const when = new Date(r.modified * 1000).toLocaleString(undefined, { month: 'short', day: 'numeric', hour: '2-digit', minute: '2-digit' })
  return `${when} · ${r.config.policy_name} · ${r.config.energy_model_name === 'physics' ? 'physics' : 'constant-rate'} · seed ${r.config.seed}${r.complete ? '' : ' (incomplete)'}`
}

export default function SimulationView() {
  const { state: live } = useLive()
  const [params, setParams] = useSearchParams()
  const source = params.get('run') ?? 'live'
  const [runs, setRuns] = useState<SavedRun[]>([])
  const [saved, setSaved] = useState<RunState | null>(null)
  const [loadError, setLoadError] = useState<string | null>(null)

  useEffect(() => {
    apiGet<SavedRun[]>('/live/transcripts').then(setRuns).catch(() => setRuns([]))
  }, [live.phase])

  useEffect(() => {
    if (source === 'live') return setSaved(null)
    let cancelled = false
    setSaved(null)
    setLoadError(null)
    apiGet<any[]>(`/live/transcripts/${source}`)
      .then((msgs) => {
        if (cancelled) return
        const s = reduceMessages(msgs)
        setSaved({ ...s, phase: 'done', tSim: s.runConfig?.horizon_s ?? s.tSim })
      })
      .catch((e) => !cancelled && setLoadError(e instanceof Error ? e.message : String(e)))
    return () => {
      cancelled = true
    }
  }, [source])

  const run = source === 'live' ? live : saved
  const isLive = source === 'live' && (live.phase === 'running' || live.phase === 'solving')
  const horizon = run?.runConfig?.horizon_s ?? 28800
  const geo = useInstanceGeography(run?.runConfig?.instance_path ?? DEFAULT_INSTANCE_PATH)
  const customers = useMemo(() => customerIndex(geo), [geo])

  // Cursor: follows the live clock until the user grabs it.
  const [cursor, setCursor] = useState(0)
  const [follow, setFollow] = useState(true)
  const [playing, setPlaying] = useState(false)
  const [speed, setSpeed] = useState(1800)
  useEffect(() => {
    setCursor(0)
    setPlaying(false)
    setFollow(true)
  }, [source])
  useEffect(() => {
    if (isLive && follow) setCursor(live.tSim)
  }, [isLive, follow, live.tSim])

  // Playback reads the cursor and its cap through refs so live clock ticks
  // don't restart the animation loop.
  const cursorRef = useRef(cursor)
  cursorRef.current = cursor
  const capRef = useRef(horizon)
  capRef.current = isLive ? live.tSim : horizon
  useEffect(() => {
    if (!playing) return
    let raf = 0
    let last: number | null = null
    const step = (now: number) => {
      const dt = last == null ? 0 : (now - last) / 1000
      last = now
      const next = Math.min(capRef.current, cursorRef.current + dt * speed)
      cursorRef.current = next
      setCursor(next)
      if (next >= capRef.current) setPlaying(false)
      else raf = requestAnimationFrame(step)
    }
    raf = requestAnimationFrame(step)
    return () => cancelAnimationFrame(raf)
  }, [playing, speed])

  const seek = (t: number) => {
    setFollow(false)
    setCursor(isLive ? Math.min(t, live.tSim) : t)
  }

  const vehicles = run ? sortedVehicles(run) : []
  const mapVehicles: MapVehicle[] = vehicles.map((v) => {
    const plan = planAt(v, cursor)
    const pos = positionAt(plan.stops, cursor)
    return { id: v.id, lat: pos?.lat ?? null, lon: pos?.lon ?? null, status: pos?.status ?? 'idle', stops: plan.stops }
  })

  const items = run ? feedItems(run) : []
  const itemsSoFar = items.filter((it) => it.event.t <= cursor)
  const { delivered, total: totalDeliveries } = deliveryCounts(vehicles, cursor, horizon)
  const charging = mapVehicles.filter((v) => v.status === 'charging').length
  const driving = mapVehicles.filter((v) => v.status === 'in_transit').length
  const late = mapVehicles.reduce((n, v) => n + v.stops.filter((s) => isLate(s, customers)).length, 0)
  const kpiAt = run?.kpis.filter((k) => k.t_sim <= cursor).pop()
  const costSeries = (run?.kpis ?? []).map((k) => ({ t: k.t_sim, cost: k.total_cost }))

  const selectedIdx = itemsSoFar.length ? itemsSoFar[itemsSoFar.length - 1].index : null
  const jump = (dir: 1 | -1) => {
    const ts = items.map((it) => it.event.t)
    const target = dir > 0 ? ts.find((t) => t > cursor + 1) : [...ts].reverse().find((t) => t < cursor - 1)
    seek(target ?? (dir > 0 ? horizon : 0))
  }

  return (
    <div className="page">
      <PageHeader eyebrow="Simulation" title="The whole day at once">
        <label className="select-inline">
          <span>Run</span>
          <select value={source} onChange={(e) => setParams(e.target.value === 'live' ? {} : { run: e.target.value })}>
            <option value="live">Current run{live.phase === 'idle' ? ' (none)' : ''}</option>
            {runs.map((r) => (
              <option key={r.name} value={r.name}>
                {savedRunLabel(r)}
              </option>
            ))}
          </select>
        </label>
      </PageHeader>

      {loadError && <div className="alert alert--danger">{loadError}</div>}
      {source !== 'live' && !saved && !loadError && (
        <div className="alert alert--info">
          <span className="spinner" /> Loading saved run…
        </div>
      )}

      {!run || vehicles.length === 0 ? (
        source === 'live' && (
          <Card>
            <Empty title="No current run">Start a run from the Depot or Research screen, or pick a saved run above to replay it.</Empty>
          </Card>
        )
      ) : (
        <>
          <Card flush className="transport">
            <div className="transport-bar">
              <button className="btn btn--icon" onClick={() => jump(-1)} title="Previous event" aria-label="Previous event">⏮</button>
              <button
                className="btn btn--primary btn--icon"
                onClick={() => {
                  if (!playing && cursor >= (isLive ? live.tSim : horizon) - 1) setCursor(0)
                  setFollow(false)
                  setPlaying(!playing)
                }}
                aria-label={playing ? 'Pause' : 'Play'}
              >
                {playing ? '❚❚' : '▶'}
              </button>
              <button className="btn btn--icon" onClick={() => jump(1)} title="Next event" aria-label="Next event">⏭</button>
              <div className="transport-clock">{formatClock(cursor, DAY_START_HOUR)}</div>
              <Segmented value={speed} options={PLAY_SPEEDS} onChange={setSpeed} />
              {isLive && (
                <button className={`btn btn--small ${follow ? 'btn--on' : ''}`} onClick={() => setFollow(!follow)}>
                  {follow ? 'Following live' : 'Follow live'}
                </button>
              )}
              <div className="transport-legend">
                <span><i className="lg lg-serve" />Delivering</span>
                <span><i className="lg lg-drive" />Driving</span>
                <span><i className="lg lg-charge" />Charging</span>
                <span><i className="lg lg-replan" />Re-plan</span>
              </div>
            </div>
            <DayTimeline vehicles={vehicles} horizon={horizon} events={run.events} cursor={cursor} liveT={isLive ? live.tSim : null} onSeek={seek} customers={customers} />
          </Card>

          <section className="stat-grid">
            <Stat label="Delivered by now" value={<>{delivered}<small> / {totalDeliveries}</small></>} />
            <Stat label="Driving / charging" value={<>{driving}<small> / {charging}</small></>} />
            <Stat label="Disruptions so far" value={itemsSoFar.length} hint={`${itemsSoFar.filter((it) => it.outcome?.accepted).length} re-plans accepted`} />
            <Stat label="Late stops in plan" value={late} tone={late ? 'warn' : 'good'} />
            <Stat label="Plan cost" value={formatCost(kpiAt?.total_cost ?? null)} hint={kpiAt ? `after event at ${formatClock(kpiAt.t_sim, DAY_START_HOUR)}` : 'reported after the first event'} />
            <Stat label="Final cost" value={formatCost(run.finalCost)} hint={run.finalCost == null ? 'when the day ends' : 'end of day'} />
          </section>

          <section className="grid-map">
            <Card title={`Fleet at ${formatClock(cursor, DAY_START_HOUR)}`} subtitle="Routes shown are the plans in force at this moment. Positions are interpolated between stops." flush>
              <RouteMap vehicles={mapVehicles} geography={geo} height={500} />
            </Card>
            <div className="stack">
              <Card title="Plan cost through the day">
                <div style={{ height: 180 }}>
                  {costSeries.length === 0 ? (
                    <Empty title="No cost updates yet" />
                  ) : (
                    <ResponsiveContainer>
                      <LineChart data={costSeries} margin={{ top: 8, right: 12, bottom: 0, left: 0 }}>
                        <CartesianGrid stroke="#e7e5e4" vertical={false} />
                        <XAxis dataKey="t" type="number" domain={[0, horizon]} tickFormatter={(t) => formatClock(t, DAY_START_HOUR)} fontSize={11} stroke="#78716c" />
                        <YAxis domain={['auto', 'auto']} tickFormatter={(v) => `${Math.round(v / 1000)}k`} fontSize={11} width={44} stroke="#78716c" />
                        <Tooltip formatter={(v: number) => formatCost(v)} labelFormatter={(t: number) => formatClock(t, DAY_START_HOUR)} />
                        <Line type="stepAfter" dataKey="cost" stroke="#0f766e" strokeWidth={2} dot={{ r: 2 }} isAnimationActive={false} />
                        <ReferenceLine x={cursor} stroke="#0f172a" strokeDasharray="3 3" />
                      </LineChart>
                    </ResponsiveContainer>
                  )}
                </div>
              </Card>
              <Card title="Events" subtitle="Click one to jump there.">
                <div className="scroll-y" style={{ maxHeight: 250 }}>
                  <EventFeed items={items} geo={geo} selectedIndex={selectedIdx} onSelect={(it) => seek(it.event.t)} />
                </div>
              </Card>
            </div>
          </section>
        </>
      )}
    </div>
  )
}
