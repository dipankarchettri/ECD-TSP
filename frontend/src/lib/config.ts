// Display-side settings for the dashboard. Solver parameters are not here:
// they live in the API's StartRequest defaults and in configs/*.yaml.

// 5 kWh battery variant (scripts/make_battery_variant.py): the 25 kWh base
// instance never needs to charge, because payload caps every route at ~50 km.
export const DEFAULT_INSTANCE_PATH = 'data/instances/bengaluru_n100_seed42_cap5.json'

/** Wall-clock hour that simulated t=0 is shown as on the owner and driver
 * screens. Display only: the simulator works in seconds from the start of
 * the horizon and knows nothing about clock time. */
export const DAY_START_HOUR = 8

export type Intensity = 'low' | 'medium' | 'high'

/** Poisson disruption rates (events per hour), passed to /live/start. */
export const INTENSITY_PRESETS: Record<Intensity, {
  new_request_rate: number; customer_cancel_rate: number; station_outage_rate: number
  breakdown_rate: number; traffic_surge_rate: number
}> = {
  low: { new_request_rate: 1.0, customer_cancel_rate: 0.1, station_outage_rate: 0.1, breakdown_rate: 0.02, traffic_surge_rate: 0.1 },
  medium: { new_request_rate: 2.0, customer_cancel_rate: 0.3, station_outage_rate: 0.2, breakdown_rate: 0.1, traffic_surge_rate: 0.5 },
  high: { new_request_rate: 5.0, customer_cancel_rate: 0.6, station_outage_rate: 0.5, breakdown_rate: 0.3, traffic_surge_rate: 1.0 },
}

/** What the owner's single "Start the day" button runs. Same defaults the
 * researcher console starts from, so both screens show the same behaviour. */
export const OWNER_START_CONFIG = {
  instance_path: DEFAULT_INSTANCE_PATH,
  seed: 1,
  policy_name: 'P2',
  speed_multiplier: 120,
  static_budget_seconds: 15,
  energy_model: 'constant_rate',
  held_out_fraction: 0.1,
  ...INTENSITY_PRESETS.medium,
}

export const SCOPE_POLICIES = [
  { value: 'P0', label: 'P0', description: 'No re-planning: insert or remove directly' },
  { value: 'P1', label: 'P1', description: 'Re-plan the affected vehicle only' },
  { value: 'P2', label: 'P2', description: 'Affected vehicle plus k nearest neighbours' },
  { value: 'P3', label: 'P3', description: 'Every vehicle within radius R' },
  { value: 'P4', label: 'P4', description: 'Whole fleet' },
]

export const SPEED_OPTIONS = [60, 120, 300, 600]
