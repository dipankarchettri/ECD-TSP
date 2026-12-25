import { useEffect, useMemo, useState } from 'react'
import { useSearchParams } from 'react-router-dom'
import RouteMap from '../components/live/RouteMap'
import { StopList } from '../components/live/VehicleItinerary'
import { Badge, Card, Empty, Progress } from '../components/ui'
import { DAY_START_HOUR, DEFAULT_INSTANCE_PATH } from '../lib/config'
import { chargingCounts, completedCustomers, customerIndex, isLate, sortedVehicles, stopTitle, vehicleColor, vehicleName } from '../lib/fleet'
import { useInstanceGeography } from '../lib/instanceGeography'
import { EVENT_LABELS, formatChargeDuration, formatClock, formatKwh, formatSimTime, STATUS_LABELS } from '../lib/live'
import { useLive } from '../lib/LiveProvider'

const STORAGE_KEY = 'evrp-driver-vehicle-id'

function readStored(): number | null {
  try {
    const v = localStorage.getItem(STORAGE_KEY)
    return v != null ? Number(v) : null
  } catch {
    return null
  }
}

export default function DriverDashboard() {
  const { state } = useLive()
  const geo = useInstanceGeography(state.runConfig?.instance_path ?? DEFAULT_INSTANCE_PATH)
  const customers = useMemo(() => customerIndex(geo), [geo])
  const vehicles = sortedVehicles(state)
  const horizon = state.runConfig?.horizon_s ?? 0
  const [params, setParams] = useSearchParams()

  // A driver's phone remembers which van is theirs; ?v= from the depot's
  // "Driver view" link wins over that.
  const fromUrl = params.get('v')
  const [selected, setSelected] = useState<number | null>(() => (fromUrl != null ? Number(fromUrl) : readStored()))
  useEffect(() => {
    if (fromUrl != null) setSelected(Number(fromUrl))
  }, [fromUrl])
  useEffect(() => {
    try {
      if (selected != null) localStorage.setItem(STORAGE_KEY, String(selected))
    } catch {
      /* storage unavailable: selection just isn't remembered */
    }
  }, [selected])

  const v = vehicles.find((x) => x.id === selected) ?? vehicles[0] ?? null

  // Route-change banner: shown when this van gets a new plan version.
  const planCount = v?.plans.length ?? 0
  const [seenPlans, setSeenPlans] = useState<Record<number, number>>({})
  useEffect(() => setSeenPlans({}), [state.startedAtMs])
  useEffect(() => {
    if (v && seenPlans[v.id] == null) setSeenPlans((s) => ({ ...s, [v.id]: planCount }))
  }, [v, planCount, seenPlans])
  const unseenChange = v != null && seenPlans[v.id] != null && planCount > seenPlans[v.id] ? v.plans[planCount - 1] : null

  if (!v) {
    return (
      <div className="page driver">
        <Card>
          <Empty title="No route yet">The depot hasn't started today's run. Your stops will appear here as soon as it does.</Empty>
        </Card>
      </div>
    )
  }

  const done = completedCustomers(v, state.tSim, horizon)
  const charging = chargingCounts(v, state.tSim, horizon)
  const customerStops = v.stops.filter((s) => s.kind === 'customer')
  const total = new Set([...done, ...customerStops.map((s) => s.node_id)]).size
  const next = v.stops.find((s) => s.node_id === v.targetNodeId && s.departure_s >= state.tSim) ?? null
  const atStop = v.status === 'serving' || v.status === 'charging'
  const lastStop = v.stops[v.stops.length - 1]
  const upcoming = v.stops.filter((s) => s.departure_s >= state.tSim)
  const color = vehicleColor(v.id)

  return (
    <div className="page driver">
      <div className="driver-top">
        <div className="van-picker" role="tablist" aria-label="Choose your van">
          {vehicles.map((x) => (
            <button
              key={x.id}
              role="tab"
              aria-selected={x.id === v.id}
              className={x.id === v.id ? 'on' : ''}
              style={{ ['--c' as string]: vehicleColor(x.id) }}
              onClick={() => {
                setSelected(x.id)
                if (fromUrl != null) setParams({})
              }}
            >
              {vehicleName(x.id)}
            </button>
          ))}
        </div>
        <div className="driver-clock">{formatClock(state.tSim, DAY_START_HOUR)}</div>
      </div>

      {unseenChange && (
        <div className="alert alert--change">
          <div>
            <strong>Your route was updated at {formatClock(unseenChange.t, DAY_START_HOUR)}</strong>
            {unseenChange.cause && <span> after: {EVENT_LABELS[unseenChange.cause] ?? unseenChange.cause}</span>}
            <div className="muted">The stop list and map below show the new order.</div>
          </div>
          <button className="btn btn--small" onClick={() => setSeenPlans((s) => ({ ...s, [v.id]: planCount }))}>
            Got it
          </button>
        </div>
      )}

      <div className="driver-grid">
        <div className="driver-main">
          <section className="next-card" style={{ ['--c' as string]: color }}>
            <div className="next-label">{v.status === 'done' ? 'Day complete' : atStop ? 'You are at' : 'Next stop'}</div>
            <div className="next-title">
              {v.status === 'done' ? 'Back at the depot' : next ? stopTitle(next) : v.status === 'waiting_at_depot' ? 'Waiting to leave the depot' : '-'}
            </div>
            {next && v.status !== 'done' && (
              <div className="next-meta">
                {atStop ? (
                  <>Leave by {formatClock(next.departure_s, DAY_START_HOUR)}</>
                ) : (
                  <>
                    Arrive {formatClock(next.arrival_s, DAY_START_HOUR)}
                    <span className="muted"> · in {formatSimTime(Math.max(0, next.arrival_s - state.tSim))}</span>
                  </>
                )}
                {isLate(next, customers) && <Badge tone="danger">Late for window</Badge>}
              </div>
            )}
            {next?.kind === 'station' && next.charge_kwh != null && (
              <div className="charge-hint">
                <span className="charge-bolt">⚡</span>
                Charge {formatKwh(next.charge_kwh)}, about {formatChargeDuration(next.departure_s - next.arrival_s).replace('~', '')}
              </div>
            )}
            {next?.kind === 'customer' && customers.get(next.node_id) && (
              <div className="next-foot">
                Delivery window {formatClock(customers.get(next.node_id)!.tw_start, DAY_START_HOUR)} to{' '}
                {formatClock(customers.get(next.node_id)!.tw_end, DAY_START_HOUR)} · {Math.round(customers.get(next.node_id)!.demand_kg)} kg
              </div>
            )}
            <div className="next-status">
              <Badge tone="neutral">{STATUS_LABELS[v.status] ?? v.status}</Badge>
            </div>
          </section>

          <section className="driver-stats">
            <div>
              <div className="stat-label">Delivered</div>
              <div className="stat-value">
                {done.size}
                <small> / {total}</small>
              </div>
              <Progress value={total ? (100 * done.size) / total : 0} />
            </div>
            <div>
              <div className="stat-label">Charging stops</div>
              <div className="stat-value">
                {charging.done}
                <small> / {charging.total}</small>
              </div>
              <div className="muted">
                {charging.total === 0 ? 'none needed today' : charging.done === charging.total ? 'all done' : `${charging.total - charging.done} still to do`}
              </div>
            </div>
            <div>
              <div className="stat-label">Back at depot</div>
              <div className="stat-value">{lastStop ? formatClock(lastStop.departure_s, DAY_START_HOUR) : '-'}</div>
              <div className="muted">planned</div>
            </div>
          </section>

          <Card title="My stops" subtitle={`${upcoming.filter((s) => s.kind !== 'depot').length} left today`}>
            <StopList stops={v.stops} currentNodeId={v.targetNodeId} doneIds={done} customers={customers} compact />
          </Card>
        </div>

        <Card flush className="driver-map">
          <RouteMap vehicles={[v]} geography={geo} focusId={v.id} doneIds={done} height="100%" />
        </Card>
      </div>
    </div>
  )
}
