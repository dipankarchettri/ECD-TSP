import { Fragment, useMemo, useRef, useState } from 'react'
import { Link } from 'react-router-dom'
import RouteMap from '../components/live/RouteMap'
import { EventFeed, feedItems } from '../components/live/EventFeed'
import { StopList } from '../components/live/VehicleItinerary'
import { Badge, Card, Empty, PageHeader, PhaseBadge, Progress, Stat } from '../components/ui'
import { DAY_START_HOUR, OWNER_START_CONFIG } from '../lib/config'
import { chargingCounts, completedCustomers, customerIndex, fleetSummary, isLate, sortedVehicles, stopTitle, vehicleColor, vehicleName } from '../lib/fleet'
import { useInstanceGeography } from '../lib/instanceGeography'
import { formatClock, formatCost, STATUS_LABELS, type VehicleState } from '../lib/live'
import { useLive } from '../lib/LiveProvider'
import { useRunControl } from '../lib/useRunControl'

const STATUS_TONE: Record<string, 'neutral' | 'info' | 'good' | 'warn'> = {
  in_transit: 'info',
  serving: 'good',
  charging: 'warn',
  waiting_at_depot: 'neutral',
  done: 'neutral',
}

export function RunBar() {
  const { state } = useLive()
  const { active, pending, error, startRun, stopRun } = useRunControl()
  return (
    <>
      <div className="runbar">
        <PhaseBadge phase={state.phase} />
        {state.runConfig && (
          <span className="runbar-clock">
            {formatClock(state.tSim, DAY_START_HOUR)}
            <small> of {formatClock(state.runConfig.horizon_s, DAY_START_HOUR)}</small>
          </span>
        )}
        {active ? (
          <button className="btn btn--danger-ghost" onClick={stopRun} disabled={pending}>
            Stop run
          </button>
        ) : (
          <button className="btn btn--primary" onClick={() => startRun(OWNER_START_CONFIG)} disabled={pending}>
            {pending ? 'Starting…' : state.phase === 'idle' ? 'Start the day' : 'Start a new day'}
          </button>
        )}
      </div>
      {error && <div className="alert alert--danger">{error}</div>}
    </>
  )
}

export default function OwnerDashboard() {
  const { state } = useLive()
  const geo = useInstanceGeography(state.runConfig?.instance_path ?? OWNER_START_CONFIG.instance_path)
  const customers = useMemo(() => customerIndex(geo), [geo])
  const vehicles = sortedVehicles(state)
  const horizon = state.runConfig?.horizon_s ?? 0
  const summary = fleetSummary(state, geo)
  const items = feedItems(state)
  const accepted = state.outcomes.filter((o) => o.accepted).length
  const [openId, setOpenId] = useState<number | null>(null)
  const selected = vehicles.find((v) => v.id === openId) ?? null
  const mapRef = useRef<HTMLElement>(null)
  const selectFromTable = (id: number) => {
    const next = openId === id ? null : id
    setOpenId(next)
    if (next != null) mapRef.current?.scrollIntoView({ behavior: 'smooth', block: 'start' })
  }
  const kpi = state.kpis[state.kpis.length - 1]

  return (
    <div className="page">
      <PageHeader eyebrow="Depot operations" title="Today's deliveries">
        <RunBar />
      </PageHeader>

      {state.phase === 'solving' && (
        <div className="alert alert--info">
          <span className="spinner" /> Building this morning's plan. The first run can take up to the planning budget; repeat runs load
          from cache.
        </div>
      )}

      {vehicles.length === 0 && state.phase !== 'solving' ? (
        <Card>
          <Empty title="No run in progress">Press "Start the day" to plan routes for the fleet and watch them drive the day.</Empty>
        </Card>
      ) : (
        <>
          <section className="stat-grid">
            <Stat
              label="Deliveries completed"
              value={
                <>
                  {summary.delivered}
                  <small> / {summary.totalDeliveries}</small>
                </>
              }
              hint={<Progress value={summary.totalDeliveries ? (100 * summary.delivered) / summary.totalDeliveries : 0} />}
            />
            <Stat
              label="Vans on the road"
              value={
                <>
                  {summary.driving + summary.charging}
                  <small> / {vehicles.length}</small>
                </>
              }
              hint={`${summary.charging} charging right now`}
            />
            <Stat label="Disruptions handled" value={items.length} hint={`${accepted} led to a new plan`} />
            <Stat
              label="Stops at risk of being late"
              value={summary.lateStops}
              tone={summary.lateStops > 0 ? 'warn' : 'good'}
              hint="arrival after the customer's window"
            />
            <Stat label="Last van back" value={summary.endOfDay ? formatClock(summary.endOfDay, DAY_START_HOUR) : '-'} hint="at the current plan" />
            <Stat label="Plan cost" value={formatCost(state.finalCost ?? kpi?.total_cost)} hint="solver objective, lower is better" />
          </section>

          <section className="grid-map" ref={mapRef} style={{ scrollMarginTop: 16 }}>
            <Card
              title={selected ? `${vehicleName(selected.id)}: planned route` : 'Live map'}
              subtitle={
                selected
                  ? `${selected.stops.filter((s) => s.kind === 'customer').length} deliveries, ${selected.stops.filter((s) => s.kind === 'station').length} charging stops, back at ${formatClock(selected.stops[selected.stops.length - 1]?.departure_s ?? 0, DAY_START_HOUR)}. Numbers show the stop order.`
                  : 'Click a van on the map or in the fleet table to see its planned route. Amber dots are planned charging stops.'
              }
              actions={
                selected && (
                  <button className="btn btn--small" onClick={() => setOpenId(null)}>
                    Show all vans
                  </button>
                )
              }
              flush
            >
              <RouteMap
                vehicles={vehicles}
                geography={geo}
                height={540}
                selectedId={openId}
                onSelect={setOpenId}
                doneIds={selected ? completedCustomers(selected, state.tSim, horizon) : undefined}
              />
            </Card>
            <Card title="What changed today" subtitle="Every disruption and how the plan responded.">
              <div className="scroll-y" style={{ maxHeight: 470 }}>
                <EventFeed items={items} geo={geo} />
              </div>
            </Card>
          </section>

          <Card title="Fleet" subtitle="Click a van to see its stops and its route on the map.">
            <div className="table-wrap">
              <table className="table table--hover">
                <thead>
                  <tr>
                    <th>Van</th>
                    <th>Status</th>
                    <th>Next stop</th>
                    <th style={{ width: '22%' }}>Progress</th>
                    <th>Charging stops</th>
                    <th>Late</th>
                    <th>Back at depot</th>
                    <th />
                  </tr>
                </thead>
                <tbody>
                  {vehicles.map((v) => (
                    <Fragment key={v.id}>
                      <FleetRow v={v} horizon={horizon} tSim={state.tSim} customers={customers} open={openId === v.id} onToggle={() => selectFromTable(v.id)} />
                      {openId === v.id && (
                        <tr className="row-detail">
                          <td colSpan={8}>
                            <StopList stops={v.stops} currentNodeId={v.targetNodeId} doneIds={completedCustomers(v, state.tSim, horizon)} customers={customers} />
                          </td>
                        </tr>
                      )}
                    </Fragment>
                  ))}
                </tbody>
              </table>
            </div>
          </Card>
        </>
      )}
    </div>
  )
}

function FleetRow({ v, horizon, tSim, customers, open, onToggle }: {
  v: VehicleState
  horizon: number
  tSim: number
  customers: ReturnType<typeof customerIndex>
  open: boolean
  onToggle: () => void
}) {
  const done = completedCustomers(v, tSim, horizon)
  const charging = chargingCounts(v, tSim, horizon)
  const planned = v.stops.filter((s) => s.kind === 'customer')
  const total = new Set([...done, ...planned.map((s) => s.node_id)]).size
  const next = v.stops.find((s) => s.node_id === v.targetNodeId && s.departure_s >= tSim)
  const last = v.stops[v.stops.length - 1]
  const late = v.stops.filter((s) => isLate(s, customers)).length
  return (
    <tr onClick={onToggle} className={open ? 'row-open' : ''}>
      <td>
        <span className="veh-chip" style={{ background: vehicleColor(v.id) }}>{v.id + 1}</span>
        {vehicleName(v.id)}
      </td>
      <td>
        <Badge tone={STATUS_TONE[v.status] ?? 'neutral'}>{STATUS_LABELS[v.status] ?? v.status}</Badge>
      </td>
      <td>{next && v.status !== 'done' ? `${stopTitle(next)} · ${formatClock(next.arrival_s, DAY_START_HOUR)}` : '-'}</td>
      <td>
        <div className="progress-cell">
          <Progress value={total ? (100 * done.size) / total : 0} />
          <span>
            {done.size}/{total}
          </span>
        </div>
      </td>
      <td>
        {charging.done}/{charging.total}
      </td>
      <td>{late ? <Badge tone="danger">{late}</Badge> : <span className="muted">0</span>}</td>
      <td>{last ? formatClock(last.departure_s, DAY_START_HOUR) : '-'}</td>
      <td className="row-actions">
        <Link to={`/driver?v=${v.id}`} onClick={(e) => e.stopPropagation()}>
          Driver view
        </Link>
      </td>
    </tr>
  )
}
