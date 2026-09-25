// Browser hits same-origin `/api/*` so SSH-tunnelled users don't need a local
// backend on the forwarded host. Vite proxies `/api` to the backend in dev
// (see vite.config.ts); in production the frontend is served behind a reverse
// proxy that does the same rewrite.
export const API_BASE_URL = '/api'

export async function apiGet<T>(path: string): Promise<T> {
  const response = await fetch(`${API_BASE_URL}${path}`)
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
  if (!response.ok) {
    throw new Error(await errorDetail(response, `POST ${path} failed with ${response.status}`))
  }
  return response.json() as Promise<T>
}

export async function apiGetText<T>(path: string): Promise<T> {
  const response = await fetch(`${API_BASE_URL}${path}`)
  if (!response.ok) {
    throw new Error(`GET ${path} failed with ${response.status}`)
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
