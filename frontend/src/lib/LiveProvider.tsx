import { createContext, useCallback, useContext, useEffect, useRef, useState, type ReactNode } from 'react'
import { apiPost, checkSession } from './api'
import { applyMessage, emptyRun, type RunState, type StartConfig } from './live'

type LiveContextValue = {
  state: RunState
  connected: boolean
  start: (config: StartConfig) => Promise<void>
  stop: () => Promise<void>
}

const LiveContext = createContext<LiveContextValue | null>(null)

const RECONNECT_MIN_MS = 500
const RECONNECT_MAX_MS = 8000
const FLUSH_MS = 60

function wsUrl(): string {
  const proto = window.location.protocol === 'https:' ? 'wss:' : 'ws:'
  return `${proto}//${window.location.host}/live/stream`
}

/** One WebSocket for the whole app, shared by every screen, so switching
 * between Owner / Driver / Simulation keeps the run state instead of
 * reconnecting and replaying it each time. */
export function LiveProvider({ children }: { children: ReactNode }) {
  const [state, setState] = useState<RunState>(emptyRun)
  const [connected, setConnected] = useState(false)
  const queue = useRef<any[]>([])
  const frame = useRef<number | null>(null)

  useEffect(() => {
    let ws: WebSocket | null = null
    let retryMs = RECONNECT_MIN_MS
    let retryTimer: number | undefined
    let closed = false

    // Position ticks arrive ~10/s per vehicle. Batch everything that lands
    // within one flush window into a single state update. A timer rather
    // than requestAnimationFrame, which stalls in background tabs.
    const flush = () => {
      frame.current = null
      const batch = queue.current
      queue.current = []
      if (batch.length) setState((s) => batch.reduce(applyMessage, s))
    }

    const connect = () => {
      ws = new WebSocket(wsUrl())
      ws.onopen = () => {
        retryMs = RECONNECT_MIN_MS
        // The server replays the current run on connect; start from empty
        // so a reconnect never double-applies history.
        queue.current = []
        setState(emptyRun())
        setConnected(true)
      }
      ws.onmessage = (raw) => {
        queue.current.push(JSON.parse(raw.data))
        if (frame.current == null) frame.current = window.setTimeout(flush, FLUSH_MS)
      }
      ws.onclose = () => {
        setConnected(false)
        if (closed) return
        void checkSession() // a refused socket looks like a dropped one
        retryTimer = window.setTimeout(connect, retryMs)
        retryMs = Math.min(retryMs * 2, RECONNECT_MAX_MS)
      }
    }
    connect()

    return () => {
      closed = true
      window.clearTimeout(retryTimer)
      if (frame.current != null) window.clearTimeout(frame.current)
      ws?.close()
    }
  }, [])

  const start = useCallback(async (config: StartConfig) => {
    await apiPost('/live/start', config)
  }, [])

  const stop = useCallback(async () => {
    await apiPost('/live/stop', {})
  }, [])

  return <LiveContext.Provider value={{ state, connected, start, stop }}>{children}</LiveContext.Provider>
}

export function useLive(): LiveContextValue {
  const ctx = useContext(LiveContext)
  if (!ctx) throw new Error('useLive must be used inside <LiveProvider>')
  return ctx
}

/** Re-renders once a second while `active`, for clocks that must tick even
 * when no message arrives (a re-optimisation can take several seconds). */
export function useNow(active: boolean): number {
  const [now, setNow] = useState(() => Date.now())
  useEffect(() => {
    if (!active) return
    const id = window.setInterval(() => setNow(Date.now()), 1000)
    return () => window.clearInterval(id)
  }, [active])
  return now
}
