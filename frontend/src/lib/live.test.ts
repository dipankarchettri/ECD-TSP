import { describe, expect, it } from 'vitest'
import { plainOutcome } from '../components/live/EventFeed'
import { INTENSITY_PRESETS, OWNER_START_CONFIG } from './config'
import { planAt, positionAt } from './fleet'
import { EVENT_LABELS, REASON_LABELS, emptyRun, reduceMessages, type ReoptOutcome, type VehicleStop } from './live'
import { runProgress } from './useRunControl'

const stop = (node_id: number, kind: string, arrival_s: number, departure_s: number, lat = node_id): VehicleStop =>
  ({ node_id, kind, lat, lon: 0, arrival_s, departure_s }) as VehicleStop

const day = [stop(0, 'depot', 0, 0), stop(7, 'customer', 100, 160), stop(0, 'depot', 260, 260)]

const run = [
  { type: 'session_reset' },
  { type: 'phase', phase: 'solving', detail: '', started_at_ms: 1000 },
  { type: 'session_config', horizon_s: 400, policy_name: 'P2' },
  { type: 'phase', phase: 'running', started_at_ms: 1000 },
  { type: 'initial_plan', routes: { 0: day, 1: day } },
  { type: 'vehicle_position', vehicle_id: 0, t_sim: 40, lat: 1, lon: 2, status: 'in_transit', target_node_id: 7 },
]

const event = (event_type: string, reason: string, more: object = {}) => [
  { type: 'disruption_fired', event_type, t_sim: 50, payload: { customer_id: 9 } },
  { type: 'reoptimise_outcome', event_type, reason, t_sim: 50, vehicle_id: 1, scope: [1], accepted: true, ...more },
]

describe('run state built from the live stream', () => {
  it('follows a run from start to finish', () => {
    const s = reduceMessages([...run, { type: 'session_done', final_cost: 12 }])
    expect(Object.keys(s.vehicles)).toEqual(['0', '1'])
    expect(s.vehicles[0]).toMatchObject({ status: 'in_transit', targetNodeId: 7, lat: 1 })
    expect(s).toMatchObject({ phase: 'done', finalCost: 12, tSim: 400 })
  })

  it('gives a changed route the time and cause of its event, and keeps the old plan', () => {
    const later = [day[0], stop(9, 'customer', 90, 95), day[2]]
    const s = reduceMessages([...run, ...event('NEW_REQUEST', 'improved'), { type: 'route_updated', vehicle_id: 1, stops: later }])
    expect(s.vehicles[1].plans).toHaveLength(2)
    expect(planAt(s.vehicles[1], 49).stops).toEqual(day)
    expect(planAt(s.vehicles[1], 50)).toMatchObject({ stops: later, cause: 'NEW_REQUEST' })
  })

  it('starts from nothing when a new run begins', () => {
    expect(reduceMessages([...run, { type: 'session_reset' }])).toEqual(emptyRun())
  })

  it('ignores vehicles and messages it does not know', () => {
    const s = reduceMessages(run)
    expect(reduceMessages([{ type: 'vehicle_position', vehicle_id: 99, t_sim: 1 }, { type: 'news' }], s)).toEqual(s)
  })
})

describe('positions in the replay', () => {
  it.each([
    [0, 'waiting_at_depot', 0],
    [50, 'in_transit', 3.5],
    [130, 'serving', 7],
    [300, 'done', 0],
  ])('at %d s: %s', (t, status, lat) => {
    expect(positionAt(day, t)).toMatchObject({ status, lat })
  })
})

describe('what the depot screen says about an event', () => {
  const outcome = (event_type: string, reason: string, more: object = {}): ReoptOutcome =>
    reduceMessages([...run, ...event(event_type, reason, more)]).outcomes[0]

  it('says so when an order is turned down', () => {
    expect(plainOutcome(outcome('NEW_REQUEST', 'rejected_request'))).toMatchObject({ tone: 'warn', text: expect.stringContaining('Turned down') })
  })
  it('does not call a breakdown an insertion', () => {
    expect(plainOutcome(outcome('NEW_REQUEST', 'p0_direct')).text).toContain("into Van 2's route")
    expect(plainOutcome(outcome('VEHICLE_BREAKDOWN', 'p0_direct')).text).not.toContain('Slotted')
  })
  it('reports the saving', () => {
    expect(plainOutcome(outcome('NEW_REQUEST', 'improved', { old_cost: 200, new_cost: 190 })).text).toContain('cost down 5.0%')
  })
  it('has words for everything the server can send', () => {
    // evrp.dynamic.events.EventType and evrp.dynamic.reoptimise's reasons
    expect(Object.keys(EVENT_LABELS)).toEqual(
      expect.arrayContaining(['NEW_REQUEST', 'CUSTOMER_CANCEL', 'STATION_OUTAGE', 'VEHICLE_BREAKDOWN', 'TRAFFIC_SURGE']))
    for (const reason of ['p0_direct', 'improved', 'not_worth_churn', 'no_affected_vehicle', 'rejected_request']) {
      expect(REASON_LABELS[reason]).toBeTruthy()
      expect(plainOutcome(outcome('STATION_OUTAGE', reason)).text).not.toBe(reason)
    }
  })
})

describe('run settings and progress', () => {
  it('presets set every disruption rate, in rising order', () => {
    const { low, medium, high } = INTENSITY_PRESETS
    for (const rate of Object.keys(high) as (keyof typeof high)[]) {
      expect(low[rate]).toBeLessThan(medium[rate])
      expect(medium[rate]).toBeLessThan(high[rate])
    }
    expect(OWNER_START_CONFIG).toMatchObject(medium)
  })
  it('extrapolates the remaining time from the pace so far', () => {
    const s = reduceMessages([...run, { type: 'kpi_update', t_sim: 100 }])
    expect(runProgress(s, 11_000)).toEqual({ percent: 25, elapsedMs: 10_000, etaMs: 30_000 })
  })
})
