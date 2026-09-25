import { DAY_START_HOUR } from '../../lib/config'
import { isLate, stopTitle } from '../../lib/fleet'
import type { CustomerNode } from '../../lib/instanceGeography'
import { formatChargeDuration, formatClock, formatKwh, type VehicleStop } from '../../lib/live'

type StopState = 'done' | 'current' | 'upcoming'

/** Stop-by-stop list shared by the owner's fleet drawer and the driver screen. */
export function StopList({ stops, currentNodeId, doneIds, customers, compact = false }: {
  stops: VehicleStop[]
  currentNodeId: number | null
  doneIds: Set<number>
  customers: Map<number, CustomerNode>
  compact?: boolean
}) {
  const visible = stops.filter((s) => s.kind !== 'depot')
  if (visible.length === 0) return <div className="muted">No stops assigned.</div>

  return (
    <ol className={`stoplist ${compact ? 'stoplist--compact' : ''}`}>
      {visible.map((s, i) => {
        const state: StopState = doneIds.has(s.node_id) && s.kind === 'customer' ? 'done' : s.node_id === currentNodeId ? 'current' : 'upcoming'
        const late = isLate(s, customers)
        const c = customers.get(s.node_id)
        return (
          <li key={`${s.node_id}-${i}`} className={`stop stop--${state} ${s.kind === 'station' ? 'stop--station' : ''}`}>
            <span className="stop-dot">{s.kind === 'station' ? '⚡' : state === 'done' ? '✓' : i + 1}</span>
            <div className="stop-body">
              <div className="stop-title">
                {stopTitle(s)}
                {late && <span className="badge badge--danger">Late</span>}
              </div>
              <div className="stop-meta">
                {formatClock(s.arrival_s, DAY_START_HOUR)}
                {s.kind === 'station' && s.charge_kwh != null && (
                  <> · add {formatKwh(s.charge_kwh)}, {formatChargeDuration(s.departure_s - s.arrival_s)}</>
                )}
                {s.kind === 'customer' && c && !compact && (
                  <> · window {formatClock(c.tw_start, DAY_START_HOUR)}-{formatClock(c.tw_end, DAY_START_HOUR)} · {Math.round(c.demand_kg)} kg</>
                )}
              </div>
            </div>
          </li>
        )
      })}
    </ol>
  )
}
