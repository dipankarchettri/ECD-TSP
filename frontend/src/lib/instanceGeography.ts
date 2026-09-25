import { useEffect, useState } from 'react'
import { apiGet } from './api'

export type CustomerNode = {
  id: number
  lat: number
  lon: number
  demand_kg: number
  service_time_s: number
  tw_start: number
  tw_end: number
}
export type StationNode = { id: number; lat: number; lon: number; power_kw: number }
export type VehicleSpecNode = { id: number; capacity_kwh: number; payload_max_kg: number }

export type InstanceGeography = {
  depot: { lat: number; lon: number }
  customers: CustomerNode[]
  stations: StationNode[]
  vehicles: VehicleSpecNode[]
  metadata: Record<string, unknown>
}

export function instanceNameFromPath(instancePath: string): string {
  const file = instancePath.split('/').pop() ?? instancePath
  return file.replace(/\.json$/, '')
}

// Shared across screens: every page asks for the same instance, and the
// payload (depot, 100 customers, 180 stations) is worth fetching once.
const cache = new Map<string, Promise<InstanceGeography>>()

export function useInstanceGeography(instancePath: string | null | undefined): InstanceGeography | null {
  const [geo, setGeo] = useState<InstanceGeography | null>(null)

  useEffect(() => {
    if (!instancePath) return
    let cancelled = false
    const name = instanceNameFromPath(instancePath)
    if (!cache.has(name)) {
      const p = apiGet<InstanceGeography>(`/instance/${name}`)
      p.catch(() => cache.delete(name))
      cache.set(name, p)
    }
    cache
      .get(name)!
      .then((data) => !cancelled && setGeo(data))
      .catch(() => !cancelled && setGeo(null))
    return () => {
      cancelled = true
    }
  }, [instancePath])

  return geo
}
