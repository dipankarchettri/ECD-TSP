import { useEffect, useState, type FormEvent, type ReactNode } from 'react'
import { apiPost, checkSession, SIGNED_OUT_EVENT } from '../lib/api'

type Session = 'checking' | 'in' | 'out'

/** Shows the app only with a valid session. The server is what enforces it
 * (api/auth.py); this just asks for the password. Runs without a password
 * on the server always count as signed in. */
export function LoginGate({ children }: { children: ReactNode }) {
  const [session, setSession] = useState<Session>('checking')
  const [password, setPassword] = useState('')
  const [error, setError] = useState<string | null>(null)
  const [pending, setPending] = useState(false)

  useEffect(() => {
    const signedOut = () => setSession('out')
    window.addEventListener(SIGNED_OUT_EVENT, signedOut)
    // An unreachable server is not a login problem: show the app, which has
    // its own "reconnecting" state.
    checkSession().then((ok) => ok !== false && setSession('in'))
    return () => window.removeEventListener(SIGNED_OUT_EVENT, signedOut)
  }, [])

  const submit = async (e: FormEvent) => {
    e.preventDefault()
    setPending(true)
    setError(null)
    try {
      await apiPost('/login', { password })
      setPassword('')
      setSession('in')
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err))
    } finally {
      setPending(false)
    }
  }

  if (session === 'in') return <>{children}</>
  if (session === 'checking') return null
  return (
    <main className="login">
      <form className="card login-card" onSubmit={submit}>
        <h1 className="card-title">EVRP Dynamic</h1>
        <label className="field-block">
          <span className="field-label">Password</span>
          <input
            className="input" type="password" autoComplete="current-password" autoFocus required
            value={password} onChange={(e) => setPassword(e.target.value)}
          />
        </label>
        {error && <div className="login-error" role="alert">{error}</div>}
        <button className="btn btn--primary" type="submit" disabled={pending}>{pending ? 'Signing in…' : 'Sign in'}</button>
      </form>
    </main>
  )
}
