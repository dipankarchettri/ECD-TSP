// Derived views over RunState: what the screens show, computed from the
// plans the backend streamed. Nothing here re-solves or re-times anything.

import type { CustomerNode, InstanceGeography } from './instanceGeography'
import type { PlanSnapshot, RunState, VehicleState, VehicleStop } from './live'

const VEHICLE_PALETTE = ['#2563eb', '#e11d48', '#059669', '#d97706', '#7c3aed', '#0891b2', '#c2410c', '#4d7c0f', '#db2777', '#475569']

export function vehicleColor(id: number): string {
  return VEHICLE_PALETTE[id % VEHICLE_PALETTE.length]
}

export function vehicleName(id: number): string {
  return `Van ${id + 1}`
}

export function sortedVehicles(state: RunState): VehicleState[] {
  return Object.values(state.vehicles).sort((a, b) => a.id - b.id)
}

export function stopTitle(stop: VehicleStop): string {
  if (stop.kind === 'station') return `Charging station #${stop.node_id}`
  if (stop.kind === 'depot') return 'Depot'
  return `Customer #${stop.node_id}`
}

/** The plan in force at time t: the latest snapshot issued at or before t. */
export function planAt(v: VehicleState, t: number): PlanSnapshot {
  let current = v.plans[0]
  for (const p of v.plans) if (p.t <= t) current = p
  return current ?? { t: 0, stops: v.stops, cause: null }
}

/** Each plan snapshot with the window it was in force for. */
export function planWindows(v: VehicleState, horizon: number): { plan: PlanSnapshot; from: number; to: number }[] {
  return v.plans.map((plan, i) => ({ plan, from: plan.t, to: v.plans[i + 1]?.t ?? Math.max(horizon, plan.t) }))
}

export type SimPosition = { lat: number; lon: number; status: string; nextIdx: number | null }

/** Position at time t along a plan's stops, straight-line between stops.
 * Mirrors VehicleTimeline.position_at's status rules (api/live/timeline.py)
 * but not its road geometry, so replay dots cut corners the live view does not. */
export function positionAt(stops: VehicleStop[], t: number): SimPosition | null {
  if (stops.length === 0) return null
  if (t <= stops[0].arrival_s) return { lat: stops[0].lat, lon: stops[0].lon, status: 'waiting_at_depot', nextIdx: 1 }
  for (let i = 0; i < stops.length; i++) {
    const s = stops[i]
    if (t >= s.arrival_s && t <= s.departure_s) {
      return { lat: s.lat, lon: s.lon, status: s.kind === 'station' ? 'charging' : 'serving', nextIdx: i }
    }
    const n = stops[i + 1]
    if (n && t > s.departure_s && t < n.arrival_s) {
      const f = (t - s.departure_s) / Math.max(1e-9, n.arrival_s - s.departure_s)
      return { lat: s.lat + (n.lat - s.lat) * f, lon: s.lon + (n.lon - s.lon) * f, status: 'in_transit', nextIdx: i + 1 }
    }
  }
  const last = stops[stops.length - 1]
  return { lat: last.lat, lon: last.lon, status: 'done', nextIdx: null }
}

/** Customers whose service finished by time t, under whichever plan was in
 * force when it finished. A replan rebuilds the whole route from the event
 * time, so a customer finished under an earlier plan is not re-counted. */
export function completedCustomers(v: VehicleState, t: number, horizon: number): Set<number> {
  const done = new Set<number>()
  for (const { plan, from, to } of planWindows(v, horizon)) {
    for (const s of plan.stops) {
      if (s.kind === 'customer' && s.departure_s >= from && s.departure_s < to && s.departure_s <= t) done.add(s.node_id)
    }
  }
  return done
}

/** Charging stops finished and still ahead at time t. Counts visits, not
 * stations, since a van may use the same charger twice. */
export function chargingCounts(v: VehicleState, t: number, horizon: number): { done: number; total: number } {
  let done = 0
  for (const { plan, from, to } of planWindows(v, horizon)) {
    done += plan.stops.filter((s) => s.kind === 'station' && s.departure_s >= from && s.departure_s < to && s.departure_s <= t).length
  }
  const ahead = planAt(v, t).stops.filter((s) => s.kind === 'station' && s.departure_s > t).length
  return { done, total: done + ahead }
}

/** Delivered vs total at time t, fleet-wide. Total is everything delivered
 * so far plus everything still in the plans in force at t, de-duplicated
 * across vans (a replan can move a customer from one van to another). */
export function deliveryCounts(vehicles: VehicleState[], t: number, horizon: number): { delivered: number; total: number } {
  const done = new Set<number>()
  const all = new Set<number>()
  for (const v of vehicles) {
    for (const id of completedCustomers(v, t, horizon)) {
      done.add(id)
      all.add(id)
    }
    for (const s of planAt(v, t).stops) if (s.kind === 'customer') all.add(s.node_id)
  }
  return { delivered: done.size, total: all.size }
}

export type FleetSummary = {
  delivered: number
  totalDeliveries: number
  charging: number
  driving: number
  lateStops: number
  endOfDay: number
}

export function fleetSummary(state: RunState, geo: InstanceGeography | null): FleetSummary {
  const horizon = state.runConfig?.horizon_s ?? 0
  const vehicles = Object.values(state.vehicles)
  const tw = customerIndex(geo)
  const { delivered, total } = deliveryCounts(vehicles, state.tSim, horizon)
  let lateStops = 0
  let endOfDay = 0
  for (const v of vehicles) {
    lateStops += v.stops.filter((s) => isLate(s, tw)).length
    const last = v.stops[v.stops.length - 1]
    if (last) endOfDay = Math.max(endOfDay, last.departure_s)
  }
  return {
    delivered,
    totalDeliveries: total,
    charging: vehicles.filter((v) => v.status === 'charging').length,
    driving: vehicles.filter((v) => v.status === 'in_transit').length,
    lateStops,
    endOfDay,
  }
}

export function customerIndex(geo: InstanceGeography | null): Map<number, CustomerNode> {
  return new Map((geo?.customers ?? []).map((c) => [c.id, c]))
}

/** Arrival after the customer's window closes. Arrival times come from the
 * timeline's duration walk, which ignores early-arrival waiting (see
 * api/live/timeline.py), so this is indicative rather than exact. */
export function isLate(stop: VehicleStop, customers: Map<number, CustomerNode>): boolean {
  if (stop.kind !== 'customer') return false
  const c = customers.get(stop.node_id)
  return c != null && stop.arrival_s > c.tw_end
}

/** Stations are streamed by list index in STATION_OUTAGE payloads; map it to
 * the node id the rest of the UI uses. */
export function stationNodeId(stationIdx: number, geo: InstanceGeography | null): number | null {
  return geo?.stations[stationIdx]?.id ?? null
}
