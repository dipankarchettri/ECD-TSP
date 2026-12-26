import { BrowserRouter, NavLink, Navigate, Route, Routes } from 'react-router-dom'
import App from './App'
import { LoginGate } from './components/LoginGate'
import { LiveProvider, useLive } from './lib/LiveProvider'
import { DAY_START_HOUR } from './lib/config'
import { formatClock } from './lib/live'
import { PhaseBadge } from './components/ui'
import Home from './pages/Home'
import OwnerDashboard from './pages/OwnerDashboard'
import DriverDashboard from './pages/DriverDashboard'
import SimulationView from './pages/SimulationView'
import ResearcherDashboard from './pages/ResearcherDashboard'

const NAV = [
  { to: '/owner', label: 'Depot', hint: 'Fleet operations', icon: 'M3 11 12 4l9 7v9h-6v-6H9v6H3z' },
  { to: '/driver', label: 'Driver', hint: 'My route today', icon: 'M5 17h14M6 17l1.5-6h9L18 17M8 17v2m8-2v2M7 11l1-4h8l1 4' },
  { to: '/simulation', label: 'Simulation', hint: 'Whole day at once', icon: 'M4 6h16M4 12h10M4 18h6M18 14v6m-3-3h6' },
  { to: '/researcher', label: 'Research', hint: 'Live experiment console', icon: 'M4 19V5m0 14h16M8 15l3-4 3 2 5-7' },
  { to: '/methods', label: 'Methods', hint: 'How the solver works', icon: 'M5 4h11l3 3v13H5zM9 10h6M9 14h6' },
]

function NavIcon({ d }: { d: string }) {
  return (
    <svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" aria-hidden>
      <path d={d} />
    </svg>
  )
}

function Sidebar() {
  const { state, connected } = useLive()
  const live = state.phase === 'running' || state.phase === 'done'
  return (
    <aside className="sidebar">
      <NavLink to="/" className="brand">
        <span className="brand-mark">
          <svg viewBox="0 0 24 24" width="18" height="18" aria-hidden>
            <path fill="currentColor" d="M13 2 4 14h7l-1 8 9-12h-7z" />
          </svg>
        </span>
        <span>
          <span className="brand-name">EVRP Dynamic</span>
          <span className="brand-sub">Electric fleet routing</span>
        </span>
      </NavLink>
      <nav className="side-nav">
        {NAV.map((n) => (
          <NavLink key={n.to} to={n.to} className={({ isActive }) => `side-link ${isActive ? 'active' : ''}`}>
            <NavIcon d={n.icon} />
            <span>
              <span className="side-link-label">{n.label}</span>
              <span className="side-link-hint">{n.hint}</span>
            </span>
          </NavLink>
        ))}
      </nav>
      <div className="side-status">
        <PhaseBadge phase={state.phase} />
        {live && state.runConfig && (
          <div className="side-clock">
            {formatClock(state.tSim, DAY_START_HOUR)}
            <span> / {formatClock(state.runConfig.horizon_s, DAY_START_HOUR)}</span>
          </div>
        )}
        <div className={`conn ${connected ? 'conn--up' : 'conn--down'}`}>{connected ? 'Server connected' : 'Reconnecting to server…'}</div>
      </div>
    </aside>
  )
}

export default function Root() {
  return (
    <BrowserRouter future={{ v7_startTransition: true, v7_relativeSplatPath: true }}>
      <LoginGate>
      <LiveProvider>
        <div className="shell">
          <Sidebar />
          <main className="main">
            <Routes>
              <Route path="/" element={<Home />} />
              <Route path="/owner" element={<OwnerDashboard />} />
              <Route path="/driver" element={<DriverDashboard />} />
              <Route path="/simulation" element={<SimulationView />} />
              <Route path="/researcher" element={<ResearcherDashboard />} />
              <Route path="/methods" element={<App />} />
              <Route path="*" element={<Navigate to="/" replace />} />
            </Routes>
          </main>
        </div>
      </LiveProvider>
      </LoginGate>
    </BrowserRouter>
  )
}
