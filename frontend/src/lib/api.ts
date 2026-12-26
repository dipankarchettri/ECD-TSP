// Browser hits same-origin `/api/*` so SSH-tunnelled users don't need a local
// backend on the forwarded host. Vite proxies `/api` to the backend in dev
// (see vite.config.ts); in production the frontend is served behind a reverse
// proxy that does the same rewrite.
export const API_BASE_URL = '/api'

/** Fired on `window` when the server no longer accepts our session. */
export const SIGNED_OUT_EVENT = 'evrp:signed-out'

function noteSignedOut(response: Response) {
  if (response.status === 401) window.dispatchEvent(new Event(SIGNED_OUT_EVENT))
}

/** true / false: signed in or not; null: the server did not answer. */
export async function checkSession(): Promise<boolean | null> {
  try {
    const { signed_in } = await apiGet<{ signed_in: boolean }>('/auth')
    if (!signed_in) window.dispatchEvent(new Event(SIGNED_OUT_EVENT))
    return signed_in
  } catch {
    return null
  }
}

export async function apiGet<T>(path: string): Promise<T> {
  const response = await fetch(`${API_BASE_URL}${path}`)
  noteSignedOut(response)
  if (!response.ok) {
    throw new Error(`GET ${path} failed with ${response.status}`)
  }
  return response.json() as Promise<T>
}

export async function apiPost<T>(path: string, body: unknown): Promise<T> {
  const response = await fetch(`${API_BASE_URL}${path}`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  })
  noteSignedOut(response)
  if (!response.ok) {
    throw new Error(await errorDetail(response, `POST ${path} failed with ${response.status}`))
  }
  return response.json() as Promise<T>
}

/** FastAPI puts a human-readable reason in `detail`; prefer it over the bare status. */
async function errorDetail(response: Response, fallback: string): Promise<string> {
  try {
    const body = await response.json()
    return typeof body?.detail === 'string' ? body.detail : fallback
  } catch {
    return fallback
  }
}
