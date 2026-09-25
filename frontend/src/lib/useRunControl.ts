import { useState } from 'react'
import { useLive } from './LiveProvider'
import type { RunState, StartConfig } from './live'

/** Start/stop with a pending flag and the server's error message, shared by
 * every screen that can start a run. */
export function useRunControl() {
  const { state, start, stop } = useLive()
  const [pending, setPending] = useState(false)
  const [error, setError] = useState<string | null>(null)

  const wrap = (fn: () => Promise<void>) => async () => {
    setError(null)
    setPending(true)
    try {
      await fn()
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e))
    } finally {
      setPending(false)
    }
  }

  const active = state.phase === 'solving' || state.phase === 'running'
  return {
    active,
    pending,
    error: error ?? (state.phase === 'error' ? state.phaseDetail : null),
    startRun: (cfg: StartConfig) => wrap(() => start(cfg))(),
    stopRun: wrap(stop),
  }
}

export type RunProgress = { percent: number; elapsedMs: number; etaMs: number | null }

/** Real-world progress. The ETA extrapolates the pace observed so far
 * rather than trusting the speed multiplier, which ignores GA compute time. */
export function runProgress(state: RunState, nowMs: number): RunProgress {
  const horizon = state.runConfig?.horizon_s ?? 0
  const fraction = horizon > 0 ? Math.min(1, state.tSim / horizon) : 0
  const elapsedMs = state.startedAtMs != null ? nowMs - state.startedAtMs : 0
  const etaMs = fraction > 0.02 && state.phase === 'running' ? (elapsedMs / fraction) * (1 - fraction) : null
  return { percent: fraction * 100, elapsedMs, etaMs }
}
