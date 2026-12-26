// Live-session message model. `applyMessage` is a pure reducer over the
// message stream documented in api/live/session.py and api/live/ws.py, so
// the same code drives the live WebSocket view and a saved-transcript replay.

export type Phase = 'idle' | 'solving' | 'running' | 'done' | 'stopped' | 'error'

export type VehicleStop = {
  node_id: number
  kind: 'depot' | 'customer' | 'station' | 'position'
  lat: number
  lon: number
  arrival_s: number
  departure_s: number
  charge_kwh: number | null
}

/** One version of a vehicle's plan, valid from `t` until the next one. */
export type PlanSnapshot = {
  t: number
  stops: VehicleStop[]
  cause: string | null // event type that triggered it; null for the initial plan
}

export type VehicleState = {
  id: number
  lat: number | null
  lon: number | null
  status: string
  targetNodeId: number | null
  stops: VehicleStop[]
  plans: PlanSnapshot[]
}

export type DisruptionEvent = {
  t: number
  type: string
  customerId: number | null
  stationIdx: number | null
  vehicleId: number | null
}

export type ReoptOutcome = {
  t: number
  eventType: string
  vehicleId: number | null
  scope: number[]
  accepted: boolean
  reason: string
  wallS: number
  oldCost: number | null
  newCost: number | null
  churn: Record<string, number> | null
  nGenerations: number
  nEvaluations: number
}

export type RunConfig = {
  instance_path: string
  seed: number
  policy_name: string
  speed_multiplier: number
  static_budget_seconds: number
  energy_model_name: string
  population_size: number
  offspring_per_generation: number
  held_out_fraction: number
  new_request_rate: number
  customer_cancel_rate: number
  station_outage_rate: number
  breakdown_rate?: number // absent in transcripts saved before these existed
  traffic_surge_rate?: number
  horizon_s: number
}

export type Kpi = {
  t_sim: number
  total_cost: number
  vehicles_active: number
  events_handled: number
  events_accepted: number
  n_late?: number
  n_rejected?: number
  n_unserved?: number
}

export type RunState = {
  phase: Phase
  phaseDetail: string
  runConfig: RunConfig | null
  vehicles: Record<number, VehicleState>
  events: DisruptionEvent[]
  outcomes: ReoptOutcome[]
  kpis: Kpi[]
  tSim: number
  finalCost: number | null
  startedAtMs: number | null
}

export type StartConfig = {
  instance_path: string
  seed?: number
  policy_name?: string
  speed_multiplier?: number
  new_request_rate?: number
  customer_cancel_rate?: number
  station_outage_rate?: number
  breakdown_rate?: number
  traffic_surge_rate?: number
  held_out_fraction?: number
  static_budget_seconds?: number
  energy_model?: string
}

export function emptyRun(): RunState {
  return {
    phase: 'idle',
    phaseDetail: '',
    runConfig: null,
    vehicles: {},
    events: [],
    outcomes: [],
    kpis: [],
    tSim: 0,
    finalCost: null,
    startedAtMs: null,
  }
}

export function applyMessage(s: RunState, msg: any): RunState {
  switch (msg.type) {
    case 'session_reset':
      return emptyRun()
    case 'phase':
      return { ...s, phase: msg.phase, phaseDetail: msg.detail ?? '', startedAtMs: msg.started_at_ms ?? s.startedAtMs }
    case 'session_config': {
      const { type: _type, ...runConfig } = msg
      return { ...s, runConfig: runConfig as RunConfig, startedAtMs: s.startedAtMs ?? Date.now() }
    }
    case 'initial_plan': {
      const vehicles: Record<number, VehicleState> = {}
      for (const [vidStr, stops] of Object.entries<VehicleStop[]>(msg.routes)) {
        const vid = Number(vidStr)
        vehicles[vid] = {
          id: vid,
          lat: stops[0]?.lat ?? null,
          lon: stops[0]?.lon ?? null,
          status: 'waiting_at_depot',
          targetNodeId: null,
          stops,
          plans: [{ t: 0, stops, cause: null }],
        }
      }
      return { ...s, vehicles, phase: s.phase === 'idle' ? 'running' : s.phase }
    }
    case 'vehicle_position': {
      const v = s.vehicles[msg.vehicle_id]
      if (!v) return s
      return {
        ...s,
        tSim: Math.max(s.tSim, msg.t_sim),
        vehicles: {
          ...s.vehicles,
          [msg.vehicle_id]: { ...v, lat: msg.lat, lon: msg.lon, status: msg.status, targetNodeId: msg.target_node_id },
        },
      }
    }
    case 'disruption_fired': {
      const p = msg.payload ?? {}
      const ev: DisruptionEvent = {
        t: msg.t_sim,
        type: msg.event_type,
        customerId: p.customer_id ?? null,
        stationIdx: p.station_idx ?? null,
        vehicleId: p.vehicle_id ?? null,
      }
      return { ...s, tSim: Math.max(s.tSim, msg.t_sim), events: [...s.events, ev] }
    }
    case 'reoptimise_outcome': {
      const o: ReoptOutcome = {
        t: msg.t_sim,
        eventType: msg.event_type,
        vehicleId: msg.vehicle_id ?? null,
        scope: msg.scope ?? [],
        accepted: !!msg.accepted,
        reason: msg.reason,
        wallS: msg.wall_s ?? 0,
        oldCost: msg.old_cost ?? null,
        newCost: msg.new_cost ?? null,
        churn: msg.churn ?? null,
        nGenerations: msg.n_generations ?? 0,
        nEvaluations: msg.n_evaluations ?? 0,
      }
      return { ...s, outcomes: [...s.outcomes, o] }
    }
    case 'route_updated': {
      const v = s.vehicles[msg.vehicle_id]
      if (!v) return s
      // route_updated carries no timestamp of its own: it always follows the
      // reoptimise_outcome of the event that caused it, at that event's t_sim.
      const last = s.outcomes[s.outcomes.length - 1]
      const t = last?.t ?? s.tSim
      const plan: PlanSnapshot = { t, stops: msg.stops, cause: last?.eventType ?? null }
      return {
        ...s,
        vehicles: { ...s.vehicles, [msg.vehicle_id]: { ...v, stops: msg.stops, plans: [...v.plans, plan] } },
      }
    }
    case 'kpi_update':
      return { ...s, kpis: [...s.kpis, msg as Kpi], tSim: Math.max(s.tSim, msg.t_sim) }
    case 'session_done':
      return {
        ...s,
        finalCost: msg.final_cost,
        phase: 'done',
        tSim: s.runConfig?.horizon_s ?? s.tSim,
      }
    default:
      return s
  }
}

export function reduceMessages(msgs: any[], from: RunState = emptyRun()): RunState {
  return msgs.reduce(applyMessage, from)
}

// ---------------------------------------------------------------------------
// Labels (keys match evrp.dynamic.events.EventType, reoptimise reasons, and
// VehicleTimeline.position_at statuses exactly)
// ---------------------------------------------------------------------------

export const EVENT_LABELS: Record<string, string> = {
  NEW_REQUEST: 'New order',
  CUSTOMER_CANCEL: 'Order cancelled',
  STATION_OUTAGE: 'Charger offline',
  VEHICLE_BREAKDOWN: 'Vehicle breakdown',
  TRAFFIC_SURGE: 'Traffic surge',
}

export const EVENT_TONE: Record<string, 'info' | 'warn' | 'danger' | 'neutral'> = {
  NEW_REQUEST: 'info',
  CUSTOMER_CANCEL: 'neutral',
  STATION_OUTAGE: 'warn',
  VEHICLE_BREAKDOWN: 'danger',
  TRAFFIC_SURGE: 'warn',
}

export const STATUS_LABELS: Record<string, string> = {
  waiting_at_depot: 'At depot',
  serving: 'Delivering',
  charging: 'Charging',
  in_transit: 'Driving',
  done: 'Finished',
  idle: 'Idle',
}

export const REASON_LABELS: Record<string, string> = {
  p0_direct: 'Inserted directly',
  improved: 'Re-planned',
  not_worth_churn: 'Kept existing plan',
  rejected_request: 'Order turned down',
  ga_infeasible: 'No feasible re-plan',
  no_affected_vehicle: 'No vehicle affected',
}

export const PHASE_LABELS: Record<Phase, string> = {
  idle: 'No run',
  solving: 'Planning the day',
  running: 'Live',
  done: 'Day complete',
  stopped: 'Stopped',
  error: 'Error',
}

// ---------------------------------------------------------------------------
// Formatting
// ---------------------------------------------------------------------------

/** Duration since the start of the simulated day, "2h 14m". */
export function formatSimTime(simSeconds: number): string {
  const totalMinutes = Math.floor(simSeconds / 60)
  const h = Math.floor(totalMinutes / 60)
  const m = totalMinutes % 60
  return h > 0 ? `${h}h ${m.toString().padStart(2, '0')}m` : `${m}m`
}

/** Simulated seconds shown as a wall-clock time, "10:42". */
export function formatClock(simSeconds: number, dayStartHour: number): string {
  const totalMinutes = Math.floor(simSeconds / 60) + dayStartHour * 60
  const h = Math.floor(totalMinutes / 60) % 24
  const m = totalMinutes % 60
  return `${h.toString().padStart(2, '0')}:${m.toString().padStart(2, '0')}`
}

export function formatDurationMs(ms: number): string {
  const totalSeconds = Math.max(0, Math.round(ms / 1000))
  const m = Math.floor(totalSeconds / 60)
  const s = totalSeconds % 60
  return `${m}m ${s.toString().padStart(2, '0')}s`
}

/** Station dwell is a linear kWh / power_kw approximation (api/live/timeline.py),
 * not the CC-CV model, so it is always shown as approximate. */
export function formatChargeDuration(seconds: number): string {
  return `~${Math.max(1, Math.round(seconds / 60))} min`
}

export function formatKwh(kwh: number): string {
  return `${kwh.toFixed(1)} kWh`
}

export function formatCost(cost: number | null | undefined): string {
  if (cost == null) return '-'
  return Math.round(cost).toLocaleString('en-US')
}
