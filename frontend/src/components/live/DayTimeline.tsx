import { useEffect, useRef, useState, type PointerEvent, type RefObject } from 'react'
import { DAY_START_HOUR } from '../../lib/config'
import { isLate, planWindows, stopTitle, vehicleColor, vehicleName } from '../../lib/fleet'
import type { CustomerNode } from '../../lib/instanceGeography'
import { EVENT_LABELS, EVENT_TONE, formatClock, type DisruptionEvent, type VehicleState } from '../../lib/live'

const LABEL_W = 92
const AXIS_H = 26
const EVENT_H = 24
const ROW_H = 34
const BAR_H = 18
const PAD_R = 26

const TONE_COLOR = { info: '#2563eb', warn: '#d97706', danger: '#dc2626', neutral: '#64748b' }
const CHARGE_COLOR = '#f59e0b'

function useWidth<T extends HTMLElement>(): [RefObject<T>, number] {
  const ref = useRef<T>(null)
  const [w, setW] = useState(800)
  useEffect(() => {
    if (!ref.current) return
    const ro = new ResizeObserver(([e]) => setW(Math.max(320, e.contentRect.width)))
    ro.observe(ref.current)
    return () => ro.disconnect()
  }, [])
  return [ref, w]
}

/** Whole-day Gantt: one row per vehicle, each plan version drawn only over
 * the window it was in force, so replans show exactly where they cut in. */
export default function DayTimeline({ vehicles, horizon, events, cursor, liveT, onSeek, customers }: {
  vehicles: VehicleState[]
  horizon: number
  events: DisruptionEvent[]
  cursor: number
  /** Live runs: time already simulated. Everything after is still a plan. */
  liveT?: number | null
  onSeek: (t: number) => void
  customers: Map<number, CustomerNode>
}) {
  const [ref, width] = useWidth<HTMLDivElement>()
  const dragging = useRef(false)
  const plotW = width - LABEL_W - PAD_R
  const x = (t: number) => LABEL_W + (Math.max(0, Math.min(horizon, t)) / horizon) * plotW
  const height = AXIS_H + EVENT_H + vehicles.length * ROW_H + 6
  const rowsTop = AXIS_H + EVENT_H

  const seekFrom = (e: PointerEvent<SVGSVGElement>) => {
    const box = e.currentTarget.getBoundingClientRect()
    const px = e.clientX - box.left - LABEL_W
    onSeek(Math.max(0, Math.min(horizon, (px / plotW) * horizon)))
  }

  const hours: number[] = []
  for (let h = 0; h * 3600 <= horizon; h++) hours.push(h * 3600)

  return (
    <div ref={ref} className="timeline">
      <svg
        width={width}
        height={height}
        onPointerDown={(e) => {
          dragging.current = true
          e.currentTarget.setPointerCapture(e.pointerId)
          seekFrom(e)
        }}
        onPointerMove={(e) => dragging.current && seekFrom(e)}
        onPointerUp={() => (dragging.current = false)}
        role="slider"
        aria-label="Time of day"
        aria-valuemin={0}
        aria-valuemax={horizon}
        aria-valuenow={cursor}
      >
        {hours.map((t) => (
          <g key={t}>
            <line x1={x(t)} x2={x(t)} y1={AXIS_H - 4} y2={height} className="tl-grid" />
            <text x={x(t)} y={AXIS_H - 10} className="tl-axis" textAnchor="middle">
              {formatClock(t, DAY_START_HOUR)}
            </text>
          </g>
        ))}

        <text x={8} y={AXIS_H + EVENT_H / 2 + 4} className="tl-label tl-label--muted">Events</text>
        {events.map((ev, i) => (
          <g key={i} transform={`translate(${x(ev.t)}, ${AXIS_H + EVENT_H / 2})`}>
            <rect x={-5} y={-5} width={10} height={10} transform="rotate(45)" fill={TONE_COLOR[EVENT_TONE[ev.type] ?? 'neutral']} stroke="#fff" strokeWidth={1.5} />
            <title>{`${formatClock(ev.t, DAY_START_HOUR)} ${EVENT_LABELS[ev.type] ?? ev.type}`}</title>
          </g>
        ))}

        {vehicles.map((v, row) => {
          const y = rowsTop + row * ROW_H
          const mid = y + ROW_H / 2
          const color = vehicleColor(v.id)
          return (
            <g key={v.id}>
              <rect x={0} y={y} width={width} height={ROW_H} className={row % 2 ? 'tl-row tl-row--alt' : 'tl-row'} />
              <circle cx={12} cy={mid} r={5} fill={color} />
              <text x={24} y={mid + 4} className="tl-label">{vehicleName(v.id)}</text>
              {planWindows(v, horizon).map(({ plan, from, to }, pi) => (
                <g key={pi}>
                  {plan.stops.map((s, i) => {
                    const next = plan.stops[i + 1]
                    const parts = []
                    // Driving leg to the next stop
                    if (next) {
                      const a = Math.max(s.departure_s, from)
                      const b = Math.min(next.arrival_s, to)
                      if (b > a) parts.push(<rect key={`d${i}`} x={x(a)} y={mid - 2} width={Math.max(0.5, x(b) - x(a))} height={4} fill={color} opacity={0.35} />)
                    }
                    // Dwell at the stop
                    const a = Math.max(s.arrival_s, from)
                    const b = Math.min(s.departure_s, to)
                    if (b > a && s.kind !== 'depot') {
                      const late = isLate(s, customers)
                      parts.push(
                        <rect
                          key={`s${i}`}
                          x={x(a)}
                          y={mid - BAR_H / 2}
                          width={Math.max(1.5, x(b) - x(a))}
                          height={BAR_H}
                          rx={2}
                          fill={s.kind === 'station' ? CHARGE_COLOR : color}
                          stroke={late ? '#dc2626' : 'none'}
                          strokeWidth={late ? 1.5 : 0}
                        >
                          <title>{`${stopTitle(s)}\n${formatClock(s.arrival_s, DAY_START_HOUR)}-${formatClock(s.departure_s, DAY_START_HOUR)}${late ? '\nArrives after the time window' : ''}`}</title>
                        </rect>,
                      )
                    }
                    return parts
                  })}
                  {pi > 0 && (
                    <g transform={`translate(${x(from)}, ${y + 3})`}>
                      <line x1={0} x2={0} y1={0} y2={ROW_H - 6} stroke="#0f172a" strokeWidth={1.5} strokeDasharray="2 2" />
                      <circle cx={0} cy={0} r={3} fill="#0f172a" />
                      <title>{`Re-planned at ${formatClock(from, DAY_START_HOUR)}${plan.cause ? ` (${EVENT_LABELS[plan.cause] ?? plan.cause})` : ''}`}</title>
                    </g>
                  )}
                </g>
              ))}
            </g>
          )
        })}

        {liveT != null && liveT < horizon && (
          <rect x={x(liveT)} y={AXIS_H + EVENT_H} width={x(horizon) - x(liveT)} height={height - rowsTop} className="tl-future" />
        )}

        <g transform={`translate(${x(cursor)}, 0)`} className="tl-cursor">
          <line x1={0} x2={0} y1={AXIS_H - 2} y2={height} />
          <rect x={-22} y={0} width={44} height={16} rx={3} />
          <text x={0} y={12} textAnchor="middle">{formatClock(cursor, DAY_START_HOUR)}</text>
        </g>
      </svg>
    </div>
  )
}
