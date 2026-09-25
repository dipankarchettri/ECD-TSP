import { DAY_START_HOUR } from '../../lib/config'
import { stationNodeId, vehicleName } from '../../lib/fleet'
import type { InstanceGeography } from '../../lib/instanceGeography'
import { EVENT_LABELS, EVENT_TONE, formatClock, type DisruptionEvent, type ReoptOutcome, type RunState } from '../../lib/live'
import { Badge } from '../ui'

export type FeedItem = { event: DisruptionEvent; outcome: ReoptOutcome | null; index: number }

/** Each disruption is followed by exactly one reoptimise_outcome in the
 * stream (api/live/session.py), so they pair up by position. */
export function feedItems(state: Pick<RunState, 'events' | 'outcomes'>): FeedItem[] {
  return state.events.map((event, index) => ({ event, outcome: state.outcomes[index] ?? null, index }))
}

export function eventSubject(e: DisruptionEvent, geo: InstanceGeography | null): string {
  if (e.customerId != null) return `Customer #${e.customerId}`
  if (e.stationIdx != null) return `Station #${stationNodeId(e.stationIdx, geo) ?? `idx ${e.stationIdx}`}`
  if (e.vehicleId != null) return vehicleName(e.vehicleId)
  return ''
}

/** What happened, for someone running the depot rather than studying it. */
export function plainOutcome(o: ReoptOutcome | null): { text: string; tone: 'good' | 'neutral' | 'warn' | 'info' } {
  if (!o) return { text: 'Working out a new plan…', tone: 'info' }
  const who = o.scope.length > 1 ? o.scope.map(vehicleName).join(', ') : o.vehicleId != null ? vehicleName(o.vehicleId) : 'the fleet'
  switch (o.reason) {
    case 'p0_direct':
      return { text: `Slotted straight into ${who}'s route`, tone: 'good' }
    case 'improved': {
      const delta = o.oldCost != null && o.newCost != null ? o.newCost - o.oldCost : null
      const pct = delta != null && o.oldCost ? Math.abs((100 * delta) / o.oldCost) : null
      return {
        text: `Re-planned ${who}${pct != null ? ` (${delta! <= 0 ? 'cost down' : 'cost up'} ${pct.toFixed(1)}%)` : ''}`,
        tone: 'good',
      }
    }
    case 'not_worth_churn':
      return { text: `Kept ${who} on their current routes (a change would disrupt more than it saves)`, tone: 'neutral' }
    case 'ga_infeasible':
      // A new order is inserted directly before the re-plan is attempted
      // (reoptimise._apply_event_to_state), so it is still on a route.
      return o.eventType === 'NEW_REQUEST'
        ? { text: 'No on-time plan found; the order was added to the end of the nearest van\'s route', tone: 'warn' }
        : { text: `No workable re-plan for ${who}; existing routes kept`, tone: 'warn' }
    case 'no_affected_vehicle':
      // A cancelled customer that is no longer in any van's planned stops
      // has already been served (or is being served right now).
      return o.eventType === 'CUSTOMER_CANCEL'
        ? { text: 'Already delivered, too late to cancel', tone: 'neutral' }
        : { text: 'No vehicle affected', tone: 'neutral' }
    default:
      return { text: o.reason, tone: 'neutral' }
  }
}

export function EventFeed({ items, geo, onSelect, selectedIndex, max }: {
  items: FeedItem[]
  geo: InstanceGeography | null
  onSelect?: (item: FeedItem) => void
  selectedIndex?: number | null
  max?: number
}) {
  const shown = [...items].reverse().slice(0, max)
  if (shown.length === 0) return <div className="muted feed-empty">Nothing has happened yet. Disruptions show up here as they arrive.</div>
  return (
    <ul className="feed">
      {shown.map((it) => {
        const out = plainOutcome(it.outcome)
        return (
          <li
            key={it.index}
            className={`feed-item ${onSelect ? 'feed-item--clickable' : ''} ${selectedIndex === it.index ? 'feed-item--selected' : ''}`}
            onClick={onSelect ? () => onSelect(it) : undefined}
          >
            <div className="feed-time">{formatClock(it.event.t, DAY_START_HOUR)}</div>
            <div className="feed-body">
              <div className="feed-head">
                <Badge tone={EVENT_TONE[it.event.type] ?? 'neutral'}>{EVENT_LABELS[it.event.type] ?? it.event.type}</Badge>
                <span className="feed-subject">{eventSubject(it.event, geo)}</span>
              </div>
              <div className={`feed-outcome feed-outcome--${out.tone}`}>{out.text}</div>
            </div>
          </li>
        )
      })}
    </ul>
  )
}
