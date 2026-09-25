import { Link } from 'react-router-dom'
import { useLive } from '../lib/LiveProvider'
import { OWNER_START_CONFIG } from '../lib/config'
import { useRunControl } from '../lib/useRunControl'
import { PhaseBadge } from '../components/ui'

const ROLES = [
  {
    to: '/owner',
    title: 'Depot',
    who: 'For the fleet owner',
    body: 'Live map of every van, deliveries done and remaining, and a plain-language log of every re-plan made during the day.',
  },
  {
    to: '/driver',
    title: 'Driver',
    who: 'For the person in the van',
    body: 'Next stop, arrival time, when and where to charge, and a heads-up whenever the route changes. Works on a phone.',
  },
  {
    to: '/simulation',
    title: 'Simulation',
    who: 'The whole day at once',
    body: 'Every van on one timeline with each disruption and re-plan marked. Scrub through the day or replay a saved run.',
  },
  {
    to: '/researcher',
    title: 'Research',
    who: 'For running experiments',
    body: 'Pick the re-plan scope, disruption rates and energy model, then watch cost, acceptance and GA effort per event.',
  },
]

export default function Home() {
  const { state } = useLive()
  const { active, pending, error, startRun } = useRunControl()

  return (
    <div className="page home">
      <section className="hero">
        <div className="hero-copy">
          <div className="page-eyebrow">Dynamic EV routing with time windows and partial recharging</div>
          <h1 className="hero-title">
            Plan the day. Absorb the surprises.
            <br />
            Keep every van charged.
          </h1>
          <p className="hero-lede">
            A memetic genetic algorithm plans routes and a linear program decides where and how much to charge. When orders
            arrive, get cancelled, or a charger goes down, the affected routes are re-planned while the vans are on the road.
          </p>
          <div className="hero-actions">
            {active ? (
              <Link to="/owner" className="btn btn--primary">Watch today's run</Link>
            ) : (
              <button className="btn btn--primary" disabled={pending} onClick={() => startRun(OWNER_START_CONFIG)}>
                {pending ? 'Starting…' : 'Start a demo day'}
              </button>
            )}
            <Link to="/simulation" className="btn btn--ghost">Replay a saved day</Link>
            <PhaseBadge phase={state.phase} />
          </div>
          {error && <div className="alert alert--danger">{error}</div>}
        </div>
      </section>

      <section className="role-grid">
        {ROLES.map((r) => (
          <Link key={r.to} to={r.to} className="role-card">
            <div className="role-who">{r.who}</div>
            <div className="role-title">{r.title}</div>
            <p className="role-body">{r.body}</p>
            <span className="role-go">Open →</span>
          </Link>
        ))}
      </section>
    </div>
  )
}
