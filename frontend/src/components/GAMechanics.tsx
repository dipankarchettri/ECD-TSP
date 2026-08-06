import { memo, useEffect, useMemo, useRef, useState, type ReactNode } from 'react'
import { motion, AnimatePresence } from 'framer-motion'
import { apiGet, apiPost } from '../lib/api'

/* ────────────────────────────────────────────────────────────────────────
   GA Mechanics — eight illustrated explanations.

   DESIGN RULE #1: a customer is a PLACE. Its position on the scene is a
   function of its id and nothing else. Changing the visiting order must
   redraw the LINES, never move the DOTS. Every panel depends on this.

   DESIGN RULE #2: every route starts and ends at the depot. There is one
   depot marker, not a separate "return" node.

   DESIGN RULE #3: every panel tells the same shape of story —
   problem → a bad answer → the good answer → the mechanism that finds it.
   ──────────────────────────────────────────────────────────────────────── */

type InstancePayload = {
  nodes: Array<Record<string, unknown>>
  metadata: Record<string, unknown>
}

type RouteCost = {
  feasible: boolean
  solve_time_ms: number
  cost: {
    distance: number
    energy: number
    time: number
    penalty_tw: number
    penalty_soc: number
    penalty_capacity: number
  }
}

type ConceptKey =
  | 'encoding' | 'split' | 'station' | 'crossover'
  | 'mutation' | 'fitness' | 'population' | 'cascade'

/* ── design tokens ─────────────────────────────────────────────────── */

const EASE = [0.16, 1, 0.3, 1] as const
const DUR = { fast: 0.3, med: 0.5, slow: 0.85, draw: 1.9, pulse: 2.2 } as const

const C = {
  accent: '#0f766e',
  depot: '#b91c1c',
  customer: '#94a3b8',
  visited: '#0f766e',
  station: '#d97706',
  reject: '#dc2626',
  alt: '#4f46e5',
  inactive: '#cbd5e1',
  surface: '#faf9f7',
  border: '#e7e5e4',
  text: '#1c1917',
  muted: '#78716c',
} as const

const LEGEND = [
  { color: C.depot, label: 'depot' },
  { color: C.customer, label: 'not yet visited' },
  { color: C.visited, label: 'visited' },
  { color: C.station, label: 'charging station' },
] as const

/* ── FIXED GEOGRAPHY ───────────────────────────────────────────────────
   Positions keyed by node id. Never derived from tour position.
   ──────────────────────────────────────────────────────────────────── */

const SCENE_W = 1000
const SCENE_H = 470

const DEPOT_XY: [number, number] = [500, 412]

/** Two natural clusters — the structure real delivery rounds actually have,
 *  and the reason one split is visibly cheaper than the others. */
const CUSTOMER_XY: Record<number, [number, number]> = {
  1: [168, 296],
  2: [204, 174],
  3: [322, 120],
  4: [672, 118],
  5: [796, 180],
  6: [836, 300],
  7: [606, 248],
  8: [372, 246],
}

const STATION_XY: Record<string, [number, number]> = {
  S1: [286, 232],
  S2: [510, 190],
  S3: [724, 250],
}

const xy = (id: number): [number, number] => CUSTOMER_XY[id] ?? DEPOT_XY

/** Build a closed route: depot → …customers… → depot. */
const closedRoute = (ids: number[]): Array<[number, number]> =>
  [DEPOT_XY, ...ids.map(xy), DEPOT_XY]

const dist = (a: [number, number], b: [number, number]) =>
  Math.hypot(a[0] - b[0], a[1] - b[1])

/** Scene-space length of a closed tour, scaled to look like kilometres. */
const tourLength = (ids: number[]) => {
  const pts = closedRoute(ids)
  let total = 0
  for (let i = 1; i < pts.length; i++) total += dist(pts[i - 1], pts[i])
  return total / 11
}

/* ── shared problem data ───────────────────────────────────────────── */

const TOUR = [1, 2, 3, 4, 5, 6]
const DEMAND: Record<number, number> = { 1: 120, 2: 150, 3: 110, 4: 170, 5: 100, 6: 130 }
const CAPACITY_KG = 600
const SOC_MIN_PCT = 10

const load = (ids: number[]) => ids.reduce((s, id) => s + DEMAND[id], 0)

/* ── concept metadata ──────────────────────────────────────────────── */

type Meta = { label: string; docs: string; title: string; problem: string; insight: string; frames: number }

const CONCEPTS: Record<ConceptKey, Meta> = {
  encoding: {
    label: 'Chromosome encoding', docs: 'docs/04 §4.2', frames: 8,
    title: 'The delivery order, written down',
    problem: 'Six deliveries around Bengaluru. The algorithm has to write down a plan it can then improve.',
    insight: 'A chromosome is just the visiting order. Charging stations are never genes — the repair operator adds them afterwards, which keeps the search space small.',
  },
  split: {
    label: 'Split', docs: 'docs/04 §4.2', frames: 6,
    title: 'One van cannot carry it all',
    problem: `Six deliveries weigh ${load(TOUR)} kg in total. Each van holds ${CAPACITY_KG} kg. The trip has to be divided — and where you divide it changes the distance driven.`,
    insight: 'Split evaluates every possible cut at once using a shortest-path graph, so the cheapest division is found in one pass rather than by trying all 32 combinations.',
  },
  station: {
    label: 'Station insertion', docs: 'docs/04 §4.5', frames: 6,
    title: 'Running low, far from home',
    problem: 'An electric van cannot simply drive the route. Somewhere along it the battery runs down, and it has to detour to a charger.',
    insight: 'Stations are inserted only where the van would otherwise strand. Encoding them as genes would need every station duplicated so it could be visited twice — repair avoids that entirely.',
  },
  crossover: {
    label: 'Crossover (OX)', docs: 'docs/04 §4.4', frames: 5,
    title: 'Two good routes make a third',
    problem: 'Two plans each do something well. Can the algorithm keep the good part of one and the good part of the other?',
    insight: 'In routing, cost lives in the edges between stops, not in a stop\u2019s absolute position. Ordered crossover preserves relative order and therefore preserves edges. PMX would pin positions and destroy good sub-tours.',
  },
  mutation: {
    label: 'Mutation', docs: 'docs/04 §4.4', frames: 5,
    title: 'Small changes, occasionally brilliant',
    problem: 'Recombining existing plans can only ever shuffle what the population already contains. New edges have to come from somewhere.',
    insight: 'Most mutations make a route worse and are discarded. The occasional one finds an edge crossover never could. Station reset is specific to electric fleets — it rethinks charging wholesale instead of patching it.',
  },
  fitness: {
    label: 'Fitness and penalties', docs: 'docs/04 §4.6', frames: 5,
    title: 'What counts as a good route',
    problem: 'Distance is easy to score. But what about a van that arrives ten minutes late, or finishes on an empty battery? Ban it, or price it?',
    insight: 'Violations are priced, not banned. A slightly broken route is often one small change away from a very good one — so the algorithm keeps it, and the penalty weights tune themselves toward a target feasible fraction.',
  },
  population: {
    label: 'Population and diversity', docs: 'docs/04 §4.3', frames: 5,
    title: 'Why keeping the best is a mistake',
    problem: 'The algorithm holds many candidate plans. The obvious rule — keep the cheapest — turns out to kill the search.',
    insight: 'Identical parents produce identical children. Ranking on cost and on structural difference keeps an unusual, middling-cost plan alive, and that is the raw material recombination needs.',
  },
  cascade: {
    label: 'Evaluation cascade', docs: 'docs/02 §2.4', frames: 4,
    title: 'Why the exact solver runs three times, not a hundred',
    problem: 'The exact charging solver is correct but costs milliseconds. The algorithm scores hundreds of thousands of candidates per run.',
    insight: 'A fast approximation scores everyone; the exact solver is reserved for the few that matter. This is the engineering that makes the GA→LP decomposition practical rather than merely elegant.',
  },
}

const ORDER: ConceptKey[] = ['encoding', 'split', 'station', 'crossover', 'mutation', 'fitness', 'population', 'cascade']

/* ════════════════════════════════════════════════════════════════════
   Root
   ════════════════════════════════════════════════════════════════════ */

export default function GAMechanics() {
  const [instance, setInstance] = useState<InstancePayload | null>(null)
  const [cost, setCost] = useState<RouteCost | null>(null)
  const [concept, setConcept] = useState<ConceptKey>('encoding')
  const [playing, setPlaying] = useState(true)
  const [step, setStep] = useState(0)
  const [speed, setSpeed] = useState(0.75)

  const meta = CONCEPTS[concept]
  const frames = meta.frames

  useEffect(() => {
    apiGet<InstancePayload>('/instance/bengaluru_n100_seed42').then(setInstance).catch(() => setInstance(null))
    apiPost<RouteCost>('/evaluate', { instance: 'bengaluru_n100_seed42', route: [0, 1, 2, 3, 0] })
      .then(setCost).catch(() => setCost(null))
  }, [])

  useEffect(() => { setStep(0) }, [concept])

  useEffect(() => {
    if (!playing) return
    // Slow by design: a viewer has to read the caption before it changes.
    const delay = Math.max(2600, 3800 / Math.max(speed, 0.25))
    const t = window.setInterval(() => setStep((v) => (v + 1) % frames), delay)
    return () => window.clearInterval(t)
  }, [concept, playing, speed, frames])

  const s = Math.min(step, frames - 1)

  return (
    <section className="panel">
      <h2>How the algorithm works</h2>
      <p className="muted">
        Eight short explanations of the genetic algorithm that plans these deliveries.
        Illustrative — the solver itself is Milestone&nbsp;5.
      </p>

      <div className="ga-toolbar">
        <div className="tabs inline">
          {ORDER.map((k) => (
            <button key={k} className={k === concept ? 'tab active' : 'tab'} onClick={() => setConcept(k)}>
              {CONCEPTS[k].label}
            </button>
          ))}
        </div>
        <div className="controls">
          <button className="primary-button" onClick={() => setPlaying((v) => !v)}>{playing ? 'Pause' : 'Play'}</button>
          <button className="secondary-button" onClick={() => { setPlaying(false); setStep((v) => (v - 1 + frames) % frames) }}>Step −</button>
          <button className="secondary-button" onClick={() => { setPlaying(false); setStep((v) => (v + 1) % frames) }}>Step +</button>
          <label className="speed-control">
            <span>Speed</span>
            <input type="range" min="0.5" max="2" step="0.25" value={speed}
              onChange={(e) => setSpeed(Number(e.target.value))} />
            <strong>{speed.toFixed(2)}×</strong>
          </label>
        </div>
      </div>

      <AnimatePresence mode="wait">
        <motion.div
          key={concept}
          className="ga-stage"
          initial={{ opacity: 0, y: 8 }}
          animate={{ opacity: 1, y: 0 }}
          exit={{ opacity: 0, y: -8 }}
          transition={{ duration: DUR.med, ease: EASE }}
        >
          <div className="ga-stage-header">
            <div>
              <div className="eyebrow">{meta.docs}</div>
              <h3>{meta.title}</h3>
            </div>
            <div className="tag">Step {s + 1} / {frames}</div>
          </div>

          <p className="panel-problem">{meta.problem}</p>

          {concept === 'encoding' && <Encoding step={s} />}
          {concept === 'split' && <Split step={s} />}
          {concept === 'station' && <Station step={s} />}
          {concept === 'crossover' && <Crossover step={s} />}
          {concept === 'mutation' && <Mutation step={s} />}
          {concept === 'fitness' && <Fitness step={s} cost={cost} />}
          {concept === 'population' && <Population step={s} />}
          {concept === 'cascade' && <Cascade step={s} />}

          <p className="panel-insight">{meta.insight}</p>
        </motion.div>
      </AnimatePresence>

      <div className="sr-only">{instance?.nodes.length ?? 0} nodes loaded from the live instance</div>
    </section>
  )
}

/* ════════════════════════════════════════════════════════════════════
   Layout + primitives
   ════════════════════════════════════════════════════════════════════ */

function Stage({ sceneTitle, scene, caption, mechanic, legend = true }: {
  sceneTitle: string
  scene: ReactNode
  caption: string
  mechanic: ReactNode
  legend?: boolean
}) {
  return (
    <div className="panel-shell">
      <div className="panel-shell-grid">
        <div className="panel-shell-map">
          <div className="scene-frame">
            <div className="scene-title">{sceneTitle}</div>
            <div className="scene-stage">{scene}</div>
          </div>
          {legend && (
            <div className="map-legend">
              {LEGEND.map((i) => (
                <span key={i.label} className="legend-item">
                  <span className="swatch" style={{ background: i.color }} />{i.label}
                </span>
              ))}
            </div>
          )}
          <Caption text={caption} />
        </div>
        <div className="panel-shell-mechanic">{mechanic}</div>
      </div>
    </div>
  )
}

function Caption({ text }: { text: string }) {
  return (
    <AnimatePresence mode="wait">
      <motion.div
        key={text}
        className="caption-line"
        initial={{ opacity: 0, y: 4 }}
        animate={{ opacity: 1, y: 0 }}
        exit={{ opacity: 0, y: -4 }}
        transition={{ duration: DUR.fast, ease: EASE }}
      >
        {text}
      </motion.div>
    </AnimatePresence>
  )
}

function Formal({ children }: { children: ReactNode }) {
  return (
    <details className="math-block">
      <summary style={{ cursor: 'pointer', fontSize: 'var(--text-xs)', letterSpacing: '.05em', textTransform: 'uppercase', color: C.muted }}>
        Show formal definition
      </summary>
      <div style={{ marginTop: 10, fontSize: 'var(--text-sm)', lineHeight: 1.65 }}>{children}</div>
    </details>
  )
}

const Scene = memo(function Scene({ children }: { children: ReactNode }) {
  return (
    <svg viewBox={`0 0 ${SCENE_W} ${SCENE_H}`} className="ga-svg" role="img" preserveAspectRatio="xMidYMid meet">
      <rect x="0" y="0" width={SCENE_W} height={SCENE_H} rx="12" fill={C.surface} />
      {children}
    </svg>
  )
})

function Path({ pts, color, weight = 4, opacity = 1, progress = 1, dash, glow = false, delay = 0, animate = true }: {
  pts: Array<[number, number]>
  color: string
  weight?: number
  opacity?: number
  progress?: number
  dash?: string
  glow?: boolean
  delay?: number
  animate?: boolean
}) {
  if (pts.length < 2) return null
  const d = pts.map(([x, y], i) => `${i === 0 ? 'M' : 'L'} ${x.toFixed(1)} ${y.toFixed(1)}`).join(' ')

  // A dashed guide is a static hint, not a journey — never animate its length.
  // (Framer implements pathLength with stroke-dasharray, so the two cannot coexist.)
  if (dash || !animate) {
    return (
      <motion.path d={d} fill="none" stroke={color} strokeWidth={weight}
        strokeLinecap="round" strokeLinejoin="round" strokeDasharray={dash}
        initial={{ opacity: 0 }} animate={{ opacity }}
        transition={{ duration: DUR.med, delay, ease: EASE }} />
    )
  }

  // KEY ON `d`: without this the element is reused when the geometry changes and
  // the line jumps straight to its new shape instead of drawing itself again.
  return (
    <g key={d}>
      {glow && (
        <motion.path d={d} fill="none" stroke={color} strokeWidth={weight + 9}
          strokeLinecap="round" strokeLinejoin="round" opacity={0.13}
          initial={{ pathLength: 0 }} animate={{ pathLength: progress }}
          transition={{ duration: DUR.draw, ease: 'easeInOut', delay }} />
      )}
      <motion.path d={d} fill="none" stroke={color} strokeWidth={weight}
        strokeLinecap="round" strokeLinejoin="round" opacity={opacity}
        initial={{ pathLength: 0 }} animate={{ pathLength: progress }}
        transition={{ duration: DUR.draw, ease: 'easeInOut', delay }} />
    </g>
  )
}

type NodeKind = 'depot' | 'customer' | 'station'

function Node({ id, pos, kind, label, dim = false, pulse = false, badge, delay = 0 }: {
  id: string | number
  pos: [number, number]
  kind: NodeKind
  label?: string
  dim?: boolean
  pulse?: boolean
  badge?: string
  delay?: number
}) {
  const fill = kind === 'depot' ? C.depot : kind === 'station' ? C.station : dim ? C.customer : C.visited
  const r = kind === 'depot' ? 19 : 15
  return (
    <motion.g key={id}
      initial={{ scale: 0, opacity: 0 }}
      animate={{ scale: 1, opacity: dim ? 0.55 : 1 }}
      transition={{ type: 'spring', stiffness: 240, damping: 22, delay }}
    >
      {kind === 'station' ? (
        <motion.rect x={pos[0] - 13} y={pos[1] - 13} width={26} height={26} rx={5}
          fill={fill} stroke="white" strokeWidth={2.5}
          animate={pulse ? { scale: [1, 1.14, 1] } : { scale: 1 }}
          transition={pulse ? { duration: DUR.pulse, repeat: Infinity, ease: 'easeInOut' } : { duration: DUR.med }}
          style={{ transformOrigin: `${pos[0]}px ${pos[1]}px` }} />
      ) : (
        <motion.circle cx={pos[0]} cy={pos[1]} r={r} fill={fill} stroke="white" strokeWidth={3}
          animate={pulse ? { scale: [1, 1.16, 1] } : { scale: 1 }}
          transition={pulse ? { duration: DUR.pulse, repeat: Infinity, ease: 'easeInOut' } : { duration: DUR.med }}
          style={{ transformOrigin: `${pos[0]}px ${pos[1]}px` }} />
      )}
      {label && (
        <text x={pos[0]} y={pos[1] + 5} textAnchor="middle" fill="white"
          fontSize={kind === 'depot' ? 13 : 12} fontWeight={700}>{label}</text>
      )}
      {badge && (
        <g>
          <rect x={pos[0] - 22} y={pos[1] + 20} width={44} height={17} rx={8} fill="white" stroke={C.border} />
          <text x={pos[0]} y={pos[1] + 32} textAnchor="middle" fill={C.muted} fontSize={10} fontWeight={600}>{badge}</text>
        </g>
      )}
    </motion.g>
  )
}

function Van({ pts, progress }: { pts: Array<[number, number]>; progress: number }) {
  if (pts.length < 2) return null
  const t = Math.max(0, Math.min(1, progress))
  const segs = pts.length - 1
  const f = t * segs
  const i = Math.min(Math.floor(f), segs - 1)
  const k = f - i
  const [ax, ay] = pts[i]
  const [bx, by] = pts[i + 1]
  const x = ax + (bx - ax) * k
  const y = ay + (by - ay) * k
  const angle = (Math.atan2(by - ay, bx - ax) * 180) / Math.PI
  return (
    <motion.g animate={{ x, y, rotate: angle }} transition={{ duration: DUR.draw, ease: 'easeInOut' }}>
      <rect x={-13} y={-8} width={26} height={16} rx={4} fill={C.accent} stroke="white" strokeWidth={2.5} />
      <rect x={-6} y={-5} width={9} height={5} rx={1.5} fill="white" opacity={0.75} />
    </motion.g>
  )
}

function CountUp({ value, decimals = 1, suffix = '' }: { value: number; decimals?: number; suffix?: string }) {
  const ref = useRef<HTMLSpanElement>(null)
  const prev = useRef(value)
  useEffect(() => {
    const from = prev.current
    const to = value
    prev.current = value
    if (Math.abs(from - to) < 0.005) {
      if (ref.current) ref.current.textContent = to.toFixed(decimals) + suffix
      return
    }
    const t0 = performance.now()
    let raf = 0
    const tick = (now: number) => {
      const p = Math.min(1, (now - t0) / 500)
      const e = 1 - Math.pow(1 - p, 3)
      if (ref.current) ref.current.textContent = (from + (to - from) * e).toFixed(decimals) + suffix
      if (p < 1) raf = requestAnimationFrame(tick)
    }
    raf = requestAnimationFrame(tick)
    return () => cancelAnimationFrame(raf)
  }, [value, decimals, suffix])
  return <span ref={ref}>{value.toFixed(decimals) + suffix}</span>
}

/** Cargo bar that shows overflow BEYOND the capacity line. */
function CargoBar({ kg, label, color }: { kg: number; label: string; color: string }) {
  const over = kg > CAPACITY_KG
  // capacity occupies 72% of the track, leaving room for overflow to be visible
  const capFrac = 0.72
  const pct = Math.min(kg / CAPACITY_KG, 1) * capFrac * 100
  const overPct = over ? Math.min((kg - CAPACITY_KG) / CAPACITY_KG, 0.38) * capFrac * 100 : 0
  return (
    <div style={{ marginBottom: 10 }}>
      <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 'var(--text-xs)', marginBottom: 3 }}>
        <span style={{ color: C.muted, fontWeight: 600 }}>{label}</span>
        <span style={{ color: over ? C.reject : C.text, fontWeight: 700 }}>
          {kg} kg{over ? ` — ${kg - CAPACITY_KG} over` : ''}
        </span>
      </div>
      <div style={{ position: 'relative', height: 12, background: C.border, borderRadius: 6 }}>
        <motion.div
          style={{ position: 'absolute', left: 0, top: 0, height: 12, borderRadius: 6, background: over ? C.reject : color }}
          initial={{ width: 0 }} animate={{ width: `${pct + overPct}%` }}
          transition={{ duration: DUR.slow, ease: EASE }} />
        <div style={{
          position: 'absolute', left: `${capFrac * 100}%`, top: -3, height: 18,
          width: 2, background: C.text, opacity: 0.5,
        }} />
        <span style={{
          position: 'absolute', left: `${capFrac * 100}%`, top: 16, fontSize: 9,
          color: C.muted, transform: 'translateX(-50%)', whiteSpace: 'nowrap',
        }}>{CAPACITY_KG} kg limit</span>
      </div>
    </div>
  )
}

/* ════════════════════════════════════════════════════════════════════
   1 — Chromosome encoding
   ════════════════════════════════════════════════════════════════════ */

function Encoding({ step }: { step: number }) {
  // 0 = the places; 1..6 = visiting each customer; 7 = close at depot + station note
  const visited = Math.max(0, Math.min(step, TOUR.length))
  const legsTotal = TOUR.length + 1
  const legsDrawn = step === 0 ? 0 : Math.min(step + (step > TOUR.length ? 0 : 0), legsTotal)
  const progress = Math.min(legsDrawn, legsTotal) / legsTotal
  const closed = step >= TOUR.length + 1
  const pts = closedRoute(TOUR)

  const captions = [
    'Six delivery addresses and one depot. Nothing has been decided yet.',
    ...TOUR.map((id, i) => `Stop ${i + 1}: customer ${id}. The chromosome so far reads (${TOUR.slice(0, i + 1).join(', ')}).`),
    'The van returns to the depot. The chromosome is the complete visiting order — six numbers, nothing else.',
  ]

  return (
    <Stage
      sceneTitle={step === 0 ? 'Six addresses, no plan' : closed ? 'Tour complete, back at the depot' : `Visiting customer ${TOUR[visited - 1]}`}
      caption={captions[Math.min(step, captions.length - 1)]}
      scene={
        <Scene>
          <Path pts={pts} color={C.inactive} weight={3} opacity={0.35} dash="7 9" progress={1} />
          {step > 0 && <Path pts={pts} color={C.visited} weight={6} progress={progress} glow />}
          {TOUR.map((id, i) => (
            <Node key={id} id={id} pos={xy(id)} kind="customer" label={String(id)}
              dim={i >= visited} pulse={i === visited - 1 && !closed} delay={i * 0.05} />
          ))}
          <Node id="depot" pos={DEPOT_XY} kind="depot" label="D" pulse={closed} />
          {step > 0 && <Van pts={pts} progress={progress} />}
        </Scene>
      }
      mechanic={
        <div className="ga-visual">
          <div className="eyebrow">The chromosome</div>
          <div className="tile-row" style={{ display: 'flex', gap: 6, flexWrap: 'wrap', marginBottom: 14 }}>
            {TOUR.map((id, i) => (
              <motion.span key={id} layout
                style={{
                  minWidth: 40, padding: '9px 0', textAlign: 'center', borderRadius: 8,
                  fontWeight: 700, fontSize: 'var(--text-sm)',
                  background: i < visited ? C.visited : 'white',
                  color: i < visited ? 'white' : C.muted,
                  border: `1px solid ${i < visited ? C.visited : C.border}`,
                }}
                animate={{ scale: i === visited - 1 ? [1, 1.12, 1] : 1 }}
                transition={{ duration: DUR.med, ease: EASE }}>
                {id}
              </motion.span>
            ))}
          </div>

          <div className="metric-card" style={{ marginBottom: 10 }}>
            <div className="metric-label">Tour length</div>
            <div className="metric-value"><CountUp value={tourLength(TOUR.slice(0, visited))} decimals={1} suffix=" km" /></div>
          </div>

          <div className="math-block" style={{ fontSize: 'var(--text-sm)', lineHeight: 1.65 }}>
            <strong>Stations are not genes.</strong> The chromosome lists customers only.
            Charging stops are added afterwards by the repair operator, exactly where the
            battery would otherwise run out — which is why the same station can be used
            twice without duplicating it in the model.
          </div>

          <Formal>
            <div className="math-line">
              <span className="math-label">Chromosome</span>
              <div className="math-eq"><em>X</em> = (x₁, …, xₙ), a permutation of the customer set <em>C</em></div>
            </div>
            <div className="math-line">
              <span className="math-label">Route</span>
              <div className="math-eq"><em>R</em> = [0, x₁, …, xₙ, 0] &nbsp;(0 = depot)</div>
            </div>
            <div className="math-line">
              <span className="math-label">Objective</span>
              <div className="math-eq">min cost(<em>R</em>) = c<sub>d</sub>·distance + c<sub>e</sub>·energy + c<sub>t</sub>·time + penalties</div>
            </div>
            <ul className="math-constraints">
              <li>Time windows: a<sub>i</sub> ≤ t<sub>i</sub> ≤ b<sub>i</sub></li>
              <li>State of charge never below {SOC_MIN_PCT}% of battery capacity</li>
              <li>Payload ≤ {CAPACITY_KG} kg</li>
            </ul>
          </Formal>
        </div>
      }
    />
  )
}

/* ════════════════════════════════════════════════════════════════════
   2 — Split
   ════════════════════════════════════════════════════════════════════ */

type Cut = { label: string; routes: number[][]; cost: number; valid: boolean; why: string }

function Split({ step }: { step: number }) {
  const total = load(TOUR)

  const options: Cut[] = useMemo(() => {
    const rejected: number[][] = [[1, 2, 3, 4, 5], [6]]   // 650 kg — over the limit
    const costly: number[][] = [[1, 2], [3, 4, 5, 6]]      // valid, but the second van crosses the city
    const best: number[][] = [[1, 2, 3], [4, 5, 6]]        // one van per cluster
    const cost = (rs: number[][]) => Math.round(rs.reduce((s, r) => s + tourLength(r), 0))
    return [
      { label: 'Cut after customer 5', routes: rejected, cost: cost(rejected), valid: false, why: `van 1 would carry ${load(rejected[0])} kg` },
      { label: 'Cut after customer 2', routes: costly, cost: cost(costly), valid: true, why: 'valid, but van 2 crosses the whole city' },
      { label: 'Cut after customer 3', routes: best, cost: cost(best), valid: true, why: 'one van per cluster — the natural division' },
    ]
  }, [])

  const routeColors = [C.visited, C.alt, C.station]

  // frames: 0 problem · 1 one van · 2 rejected · 3 costly · 4 best · 5 DAG
  const shown: number[][] | null =
    step === 0 ? null
      : step === 1 ? [TOUR]
        : step === 2 ? options[0].routes
          : step === 3 ? options[1].routes
            : step === 4 ? options[2].routes
              : null

  const captions = [
    `Six deliveries totalling ${total} kg. Each van holds ${CAPACITY_KG} kg.`,
    `One van cannot do it: ${total} kg is ${total - CAPACITY_KG} kg over the limit.`,
    `${options[0].label} — rejected outright, ${options[0].why}.`,
    `${options[1].label} — valid, and costs ${options[1].cost} km.`,
    `${options[2].label} — valid, and costs only ${options[2].cost} km. This is the cheapest split.`,
    'There are 2⁵ = 32 ways to cut six stops. Rather than test each one, Split builds a graph where every arc is a possible van route, and takes the shortest path.',
  ]

  const dagNodes = useMemo(
    () => Array.from({ length: 7 }, (_, i) => ({ x: 120 + (i / 6) * 760, y: 250, label: i === 0 || i === 6 ? 'D' : String(i) })),
    [],
  )

  const arcs = useMemo(() => {
    const out: Array<{ from: number; to: number; onPath: boolean; kg: number }> = []
    for (let a = 0; a < 6; a++) {
      for (let b = a + 1; b <= 6; b++) {
        const kg = load(TOUR.slice(a, b))
        if (kg <= CAPACITY_KG) out.push({ from: a, to: b, onPath: (a === 0 && b === 3) || (a === 3 && b === 6), kg })
      }
    }
    return out
  }, [])

  return (
    <Stage
      sceneTitle={
        step === 0 ? 'The deliveries and their weights'
          : step === 1 ? 'One van, overloaded'
            : step === 2 ? 'A cut that does not work'
              : step === 3 ? 'A valid cut, but not the cheapest'
                : step === 4 ? 'The cheapest valid cut'
                  : 'How the cut is chosen'
      }
      caption={captions[step]}
      legend={step < 5}
      scene={
        <Scene>
          {step < 5 && shown && shown.map((route, i) => {
            const over = load(route) > CAPACITY_KG
            return (
              <g key={`r${i}`}>
                {over && (
                  <motion.path
                    d={closedRoute(route).map((p, j) => `${j === 0 ? 'M' : 'L'} ${p[0]} ${p[1]}`).join(' ')}
                    fill="none" stroke={C.reject} strokeWidth={16} strokeLinecap="round"
                    animate={{ opacity: [0.08, 0.22, 0.08] }}
                    transition={{ duration: DUR.pulse, repeat: Infinity, ease: 'easeInOut' }} />
                )}
                <Path pts={closedRoute(route)} color={over ? C.reject : routeColors[i % routeColors.length]}
                  weight={5} progress={1} delay={i * 0.18} glow={!over} />
              </g>
            )
          })}

          {step === 5 && (
            <g>
              {arcs.map((a, i) => {
                const f = dagNodes[a.from]
                const t = dagNodes[a.to]
                const lift = 34 + (a.to - a.from) * 20
                return (
                  <motion.path key={i}
                    d={`M ${f.x} ${f.y} Q ${(f.x + t.x) / 2} ${f.y - lift} ${t.x} ${t.y}`}
                    fill="none" stroke={a.onPath ? C.accent : C.inactive}
                    strokeWidth={a.onPath ? 4.5 : 1.5} strokeLinecap="round"
                    initial={{ pathLength: 0, opacity: 0 }}
                    animate={{ pathLength: 1, opacity: a.onPath ? 1 : 0.3 }}
                    transition={{ duration: DUR.med, delay: 0.2 + i * 0.03, ease: EASE }} />
                )
              })}
              {dagNodes.map((n, i) => (
                <g key={`dn${i}`}>
                  <motion.circle cx={n.x} cy={n.y} r={i === 0 || i === 6 ? 17 : 14}
                    fill={i === 0 || i === 6 ? C.depot : i === 3 ? C.accent : C.inactive}
                    stroke="white" strokeWidth={2.5}
                    initial={{ scale: 0 }} animate={{ scale: 1 }}
                    transition={{ duration: DUR.med, delay: i * 0.05 }} />
                  <text x={n.x} y={n.y + 5} textAnchor="middle" fill="white" fontSize={12} fontWeight={700}>{n.label}</text>
                </g>
              ))}
              <motion.text x={SCENE_W / 2} y={370} textAnchor="middle" fill={C.accent}
                fontSize={13} fontWeight={600}
                initial={{ opacity: 0 }} animate={{ opacity: 1 }} transition={{ delay: 1 }}>
                Shortest path D → 3 → D : two vans, {options[2].cost} km
              </motion.text>
              <motion.text x={SCENE_W / 2} y={394} textAnchor="middle" fill={C.muted} fontSize={11}
                initial={{ opacity: 0 }} animate={{ opacity: 1 }} transition={{ delay: 1.2 }}>
                Each arc is one possible van route. Arcs over {CAPACITY_KG} kg are never built.
              </motion.text>
            </g>
          )}

          {step < 5 && TOUR.map((id, i) => (
            <Node key={id} id={id} pos={xy(id)} kind="customer" label={String(id)}
              badge={`${DEMAND[id]} kg`} delay={i * 0.05} />
          ))}
          {step < 5 && <Node id="depot" pos={DEPOT_XY} kind="depot" label="D" />}
        </Scene>
      }
      mechanic={
        <div className="ga-visual">
          <div className="eyebrow">Cargo against the limit</div>
          <div style={{ marginBottom: 14 }}>
            {step === 0 && <CargoBar kg={total} label="if one van did everything" color={C.visited} />}
            {shown && shown.map((r, i) => (
              <CargoBar key={i} kg={load(r)} label={`Van ${i + 1} — customers ${r.join(', ')}`}
                color={routeColors[i % routeColors.length]} />
            ))}
            {step === 5 && <CargoBar kg={load(options[2].routes[0])} label="Van 1 (chosen split)" color={C.visited} />}
            {step === 5 && <CargoBar kg={load(options[2].routes[1])} label="Van 2 (chosen split)" color={C.alt} />}
          </div>

          <div style={{ display: 'grid', gap: 8 }}>
            {options.map((o, i) => {
              const active = step === i + 2 || (step === 5 && i === 2)
              return (
                <motion.div key={o.label} className="metric-card"
                  animate={{
                    borderColor: active ? (o.valid ? C.accent : C.reject) : C.border,
                    opacity: step < 2 ? 0.45 : 1,
                  }}
                  transition={{ duration: DUR.fast }}>
                  <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'baseline' }}>
                    <span className="metric-label">{o.label}</span>
                    <strong style={{ fontSize: 'var(--text-sm)', color: o.valid ? C.text : C.reject }}>
                      {o.valid ? `${o.cost} km` : 'rejected'}
                    </strong>
                  </div>
                  <div style={{ fontSize: 'var(--text-xs)', color: C.muted, marginTop: 2 }}>{o.why}</div>
                </motion.div>
              )
            })}
          </div>

          <Formal>
            <div className="math-line">
              <span className="math-label">Giant tour</span>
              <div className="math-eq"><em>T</em> = (x₁, …, xₙ), customers only</div>
            </div>
            <div className="math-line">
              <span className="math-label">Arc (i, j)</span>
              <div className="math-eq">one route [0, x<sub>i+1</sub>, …, x<sub>j</sub>, 0], built only if Σ demand ≤ {CAPACITY_KG} kg</div>
            </div>
            <div className="math-line">
              <span className="math-label">Recurrence</span>
              <div className="math-eq">
                <em>V</em>(0) = 0 &nbsp;·&nbsp; <em>V</em>(j) = min<sub>i&lt;j</sub> [ <em>V</em>(i) + cost(arc <em>i,j</em>) ]
              </div>
            </div>
            <p style={{ marginTop: 8, color: C.muted }}>
              Shortest path through this acyclic graph is the optimal partition of that
              tour into vehicle routes — O(n²) rather than 2ⁿ⁻¹ enumeration.
            </p>
          </Formal>
        </div>
      }
    />
  )
}

/* ════════════════════════════════════════════════════════════════════
   3 — Station insertion
   ════════════════════════════════════════════════════════════════════ */

function Station({ step }: { step: number }) {
  const pts = closedRoute(TOUR)
  const failAt = 4 // customer id where charge runs out

  const candidates = useMemo(() => ([
    { id: 'S2', detourKm: 2.1, kw: 50, chosen: true },
    { id: 'S3', detourKm: 3.8, kw: 22, chosen: false },
    { id: 'S1', detourKm: 6.4, kw: 150, chosen: false },
  ]), [])

  const chosen = candidates.find((c) => c.chosen)!
  const soc = [100, 74, 41, 12, 12, 88, 63][step] ?? 100
  const critical = soc <= 15

  // route with the station spliced in between customer 4 and customer 5
  const repaired = useMemo(() => {
    const before = [DEPOT_XY, ...[1, 2, 3, 4].map(xy)] as Array<[number, number]>
    const after = [...[5, 6].map(xy), DEPOT_XY] as Array<[number, number]>
    return [...before, STATION_XY[chosen.id], ...after]
  }, [chosen.id])

  const progress = [0, 0.38, 0.55, 0.55, 0.62, 0.82, 1][step] ?? 0
  const showCandidates = step >= 3
  const inserted = step >= 4

  const captions = [
    'The van leaves the depot with a full battery.',
    'Charge falls as it works through the first stops. Still comfortable.',
    'After customer 3 the battery is down to 41%.',
    `At customer ${failAt} only 12% is left — not enough to reach customer 5, let alone return to the depot.`,
    `Three real chargers lie within a reasonable detour. ${chosen.id} adds only ${chosen.detourKm} km and delivers ${chosen.kw} kW.`,
    `${chosen.id} is spliced into the route between customers 4 and 5. The battery recovers to 88%.`,
    'The van completes the remaining stops and returns to the depot with 63% charge. The route is now feasible.',
  ]

  return (
    <Stage
      sceneTitle={
        step <= 1 ? 'Leaving the depot with a full battery'
          : step === 2 ? 'Charge falling'
            : step === 3 ? 'Stranded without a charging stop'
              : step === 4 ? 'Chargers within reach'
                : step === 5 ? 'Charging stop inserted'
                  : 'Route completed'
      }
      caption={captions[step]}
      scene={
        <Scene>
          <Path pts={pts} color={C.inactive} weight={3} opacity={0.4} dash="7 9" progress={1} />
          {!inserted && <Path pts={pts} color={critical ? C.reject : C.visited} weight={5} progress={progress} glow />}
          {inserted && (
            <>
              <Path pts={repaired} color={C.visited} weight={5} progress={progress} glow />
              <Path pts={[xy(4), STATION_XY[chosen.id], xy(5)]} color={C.station} weight={4} dash="8 5" progress={1} />
            </>
          )}

          {TOUR.map((id, i) => (
            <Node key={id} id={id} pos={xy(id)} kind="customer" label={String(id)}
              dim={step < 6 && i > 3} pulse={critical && id === failAt} delay={i * 0.05} />
          ))}
          <Node id="depot" pos={DEPOT_XY} kind="depot" label="D" />

          {showCandidates && candidates.map((c, i) => (
            <Node key={c.id} id={c.id} pos={STATION_XY[c.id]} kind="station" label=""
              dim={inserted && !c.chosen} pulse={inserted && c.chosen}
              badge={`${c.id} · +${c.detourKm} km`} delay={i * 0.08} />
          ))}

          {critical && (
            <motion.text x={xy(failAt)[0]} y={xy(failAt)[1] - 30} textAnchor="middle"
              fill={C.reject} fontSize={12} fontWeight={700}
              initial={{ opacity: 0 }} animate={{ opacity: [0.4, 1, 0.4] }}
              transition={{ duration: DUR.pulse, repeat: Infinity }}>
              cannot continue
            </motion.text>
          )}

          {step > 0 && <Van pts={inserted ? repaired : pts} progress={progress} />}
        </Scene>
      }
      mechanic={
        <div className="ga-visual">
          <div className="eyebrow">State of charge</div>
          <div className="soc-card" style={{ marginBottom: 14 }}>
            <div className="soc-label">Battery</div>
            <div className="battery-gauge">
              <div className="battery-tip" />
              <motion.div className="battery-fill"
                animate={{ height: `${soc}%` }}
                transition={{ duration: DUR.slow, ease: EASE }}
                style={{ background: critical ? C.reject : soc < 40 ? '#d97706' : C.accent }} />
            </div>
            <div className="soc-value"><CountUp value={soc} decimals={0} suffix="%" /></div>
            <div style={{ fontSize: 'var(--text-xs)', color: critical ? C.reject : C.muted, marginTop: 4 }}>
              {critical ? `below the ${SOC_MIN_PCT}% floor` : soc < 40 ? 'getting low' : 'comfortable'}
            </div>
          </div>

          {showCandidates && (
            <>
              <div className="eyebrow" style={{ marginBottom: 8 }}>Candidate chargers</div>
              <div style={{ display: 'grid', gap: 6, marginBottom: 14 }}>
                {candidates.map((c) => {
                  const active = inserted && c.chosen
                  return (
                    <motion.div key={c.id} className="metric-card"
                      animate={{ borderColor: active ? C.accent : C.border, opacity: inserted && !c.chosen ? 0.5 : 1 }}
                      transition={{ duration: DUR.fast }}>
                      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'baseline' }}>
                        <strong style={{ fontSize: 'var(--text-sm)' }}>{c.id}</strong>
                        <span style={{ fontSize: 'var(--text-xs)', color: active ? C.accent : C.muted, fontWeight: 600 }}>
                          {active ? 'chosen' : 'alternative'}
                        </span>
                      </div>
                      <div style={{ fontSize: 'var(--text-xs)', color: C.muted, marginTop: 2 }}>
                        +{c.detourKm} km detour · {c.kw} kW
                      </div>
                    </motion.div>
                  )
                })}
              </div>
            </>
          )}

          <div className="math-block" style={{ fontSize: 'var(--text-sm)', lineHeight: 1.65 }}>
            Charging stops are chosen by detour cost here. Two other rules are available:
            prefer high power when the time window is tight, and prefer cheap electricity
            when the tariff varies. A fourth, guided by the LP&rsquo;s shadow prices, arrives at
            Milestone&nbsp;7.
          </div>

          <Formal>
            <div className="math-line">
              <span className="math-label">Walk the route</span>
              <div className="math-eq">y<sub>i+1</sub> = y<sub>i</sub> − e(i, i+1)</div>
            </div>
            <div className="math-line">
              <span className="math-label">First failure</span>
              <div className="math-eq">smallest <em>i</em> with y<sub>i</sub> &lt; σ<sub>min</sub>·Q</div>
            </div>
            <div className="math-line">
              <span className="math-label">Corridor</span>
              <div className="math-eq">F(i) = &#123; f : d(prev,f) + d(f,next) ≤ 1.4·d(prev,next) &#125;</div>
            </div>
            <div className="math-line">
              <span className="math-label">Choice</span>
              <div className="math-eq">f* = argmin<sub>f ∈ F(i)</sub> detour(f), insert before <em>i</em>, repeat (cap 5)</div>
            </div>
          </Formal>
        </div>
      }
    />
  )
}

/* ════════════════════════════════════════════════════════════════════
   4 — Ordered crossover
   ════════════════════════════════════════════════════════════════════ */

const PARENT_A = [1, 2, 3, 6, 4, 5]
const PARENT_B = [1, 2, 5, 3, 4, 6]
const CUT_A = 1
const CUT_B = 3 // inclusive slice [1..3]

function Crossover({ step }: { step: number }) {
  const segment = PARENT_A.slice(CUT_A, CUT_B + 1)
  const fill = PARENT_B.filter((g) => !segment.includes(g))
  const child = useMemo(() => {
    const out: number[] = new Array(PARENT_A.length)
    for (let i = CUT_A; i <= CUT_B; i++) out[i] = PARENT_A[i]
    let k = 0
    for (let i = 0; i < out.length; i++) if (out[i] === undefined) out[i] = fill[k++]
    return out
  }, [fill])

  const costA = tourLength(PARENT_A)
  const costB = tourLength(PARENT_B)
  const costC = tourLength(child)

  const captions = [
    `Parent A visits ${PARENT_A.join(' → ')} and covers ${costA.toFixed(1)} km.`,
    `Parent B visits ${PARENT_B.join(' → ')} and covers ${costB.toFixed(1)} km.`,
    `A stretch of parent A — customers ${segment.join(', ')} — is kept intact. Those three edges survive into the child.`,
    `The remaining customers ${fill.join(', ')} are filled in following parent B's order.`,
    `The child visits ${child.join(' → ')} at ${costC.toFixed(1)} km${costC < Math.min(costA, costB) ? ' — better than either parent.' : '. Not every child improves; most are discarded.'}`,
  ]

  const show = step >= 4 ? 'child' : step >= 2 ? 'segment' : step === 1 ? 'B' : 'A'

  const Tiles = ({ seq, highlight, label, dimmed }: { seq: Array<number | undefined>; highlight?: number[]; label: string; dimmed?: boolean }) => (
    <div style={{ marginBottom: 12, opacity: dimmed ? 0.45 : 1, transition: 'opacity .3s' }}>
      <div className="metric-label" style={{ marginBottom: 5 }}>{label}</div>
      <div style={{ display: 'flex', gap: 5 }}>
        {seq.map((g, i) => (
          <motion.span key={`${label}-${i}`} layout
            style={{
              flex: 1, padding: '8px 0', textAlign: 'center', borderRadius: 7,
              fontSize: 'var(--text-sm)', fontWeight: 700,
              background: g === undefined ? C.surface : highlight?.includes(g) ? C.accent : 'white',
              color: g === undefined ? C.inactive : highlight?.includes(g) ? 'white' : C.text,
              border: `1px solid ${g === undefined ? C.border : highlight?.includes(g) ? C.accent : C.border}`,
            }}
            transition={{ type: 'spring', stiffness: 260, damping: 24 }}>
            {g ?? '·'}
          </motion.span>
        ))}
      </div>
    </div>
  )

  return (
    <Stage
      sceneTitle={
        show === 'A' ? 'Parent A'
          : show === 'B' ? 'Parent B'
            : show === 'segment' ? 'The inherited stretch'
              : 'The child'
      }
      caption={captions[step]}
      scene={
        <Scene>
          <Path pts={closedRoute(PARENT_A)} color={show === 'A' || show === 'segment' ? C.visited : C.inactive}
            weight={show === 'A' || show === 'segment' ? 5 : 2.5}
            opacity={show === 'child' ? 0.25 : show === 'B' ? 0.3 : 1} progress={1} glow={show === 'A'} />
          <Path pts={closedRoute(PARENT_B)} color={show === 'B' ? C.alt : C.inactive}
            weight={show === 'B' ? 5 : 2.5} dash={show === 'B' ? undefined : '7 8'}
            opacity={show === 'B' ? 1 : 0.28} progress={1} glow={show === 'B'} />

          {show === 'segment' && (
            <Path pts={segment.map(xy)} color={C.accent} weight={8} progress={1} glow />
          )}
          {show === 'child' && (
            <Path pts={closedRoute(child)} color={C.visited} weight={6} progress={1} glow />
          )}

          {[...new Set([...PARENT_A, ...PARENT_B])].map((id, i) => (
            <Node key={id} id={id} pos={xy(id)} kind="customer" label={String(id)}
              pulse={show === 'segment' && segment.includes(id)}
              dim={show === 'segment' && !segment.includes(id)} delay={i * 0.04} />
          ))}
          <Node id="depot" pos={DEPOT_XY} kind="depot" label="D" />
        </Scene>
      }
      mechanic={
        <div className="ga-visual">
          <div className="eyebrow">Genes</div>
          <Tiles seq={PARENT_A} label="Parent A" highlight={step >= 2 ? segment : undefined} dimmed={step === 1} />
          <Tiles seq={PARENT_B} label="Parent B" highlight={step >= 3 ? fill : undefined} dimmed={step === 0} />
          <Tiles
            seq={step < 2 ? PARENT_A.map(() => undefined) : step === 2 ? PARENT_A.map((g, i) => (i >= CUT_A && i <= CUT_B ? g : undefined)) : child}
            label="Child" highlight={segment} />

          <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr 1fr', gap: 8, marginTop: 6 }}>
            {[
              { l: 'Parent A', v: costA, on: show === 'A' },
              { l: 'Parent B', v: costB, on: show === 'B' },
              { l: 'Child', v: step >= 4 ? costC : 0, on: show === 'child' },
            ].map((m) => (
              <motion.div key={m.l} className="metric-card"
                animate={{ borderColor: m.on ? C.accent : C.border }} transition={{ duration: DUR.fast }}>
                <div className="metric-label">{m.l}</div>
                <div className="metric-value" style={{ fontSize: 'var(--text-base)' }}>
                  {m.v ? <CountUp value={m.v} decimals={1} suffix=" km" /> : '—'}
                </div>
              </motion.div>
            ))}
          </div>

          <Formal>
            <div className="math-line">
              <span className="math-label">Choose a window</span>
              <div className="math-eq">1 ≤ a &lt; b ≤ n</div>
            </div>
            <div className="math-line">
              <span className="math-label">Inherit</span>
              <div className="math-eq">child[a..b] = P₁[a..b]</div>
            </div>
            <div className="math-line">
              <span className="math-label">Fill</span>
              <div className="math-eq">remaining positions take P₂&rsquo;s genes in P₂&rsquo;s order, skipping duplicates</div>
            </div>
            <p style={{ marginTop: 8, color: C.muted }}>
              The result is always a valid permutation, so no repair is needed — which is
              precisely why the chromosome holds customers only.
            </p>
          </Formal>
        </div>
      }
    />
  )
}

/* ════════════════════════════════════════════════════════════════════
   5 — Mutation
   ════════════════════════════════════════════════════════════════════ */

const BASE = [1, 2, 3, 4, 5, 6]

type MutationOp = {
  name: string
  apply: (t: number[]) => number[]
  touched: number[]
  blurb: string
}

const MUTATIONS: MutationOp[] = [
  {
    name: 'Swap', apply: (t: number[]) => { const o = [...t];[o[1], o[4]] = [o[4], o[1]]; return o },
    touched: [1, 4], blurb: 'Two customers exchange places in the order.',
  },
  {
    name: 'Or-opt', apply: (t: number[]) => { const o = [...t]; const [g] = o.splice(4, 1); o.splice(1, 0, g); return o },
    touched: [1, 2, 3], blurb: 'A stop is lifted out and reinserted earlier in the round.',
  },
  {
    name: 'Inversion', apply: (t: number[]) => { const o = [...t]; const seg = o.slice(1, 5).reverse(); o.splice(1, 4, ...seg); return o },
    touched: [1, 2, 3, 4], blurb: 'A stretch of the route is driven in reverse — a 2-opt move.',
  },
  {
    name: 'Station reset', apply: (t: number[]) => [...t],
    touched: [], blurb: 'Every charging stop is discarded and the repair operator runs again from scratch.',
  },
]

function Mutation({ step }: { step: number }) {
  const baseCost = tourLength(BASE)
  const idx = step === 0 ? -1 : step - 1
  const active = idx >= 0 ? MUTATIONS[idx] : null
  const mutated = active ? active.apply(BASE) : BASE
  const newCost = active ? (active.name === 'Station reset' ? baseCost + 1.4 : tourLength(mutated)) : baseCost
  const delta = newCost - baseCost
  const better = delta < -0.05

  const captions = [
    `The starting route visits ${BASE.join(' → ')} and covers ${baseCost.toFixed(1)} km.`,
    ...MUTATIONS.map((m) => {
      const mc = m.name === 'Station reset' ? baseCost + 1.4 : tourLength(m.apply(BASE))
      const d = mc - baseCost
      return `${m.name}: ${m.blurb} The route now covers ${mc.toFixed(1)} km — ${d < 0 ? `${Math.abs(d).toFixed(1)} km better` : `${d.toFixed(1)} km worse`}.`
    }),
  ]

  return (
    <Stage
      sceneTitle={active ? `${active.name} applied` : 'The starting route'}
      caption={captions[step]}
      scene={
        <Scene>
          <Path pts={closedRoute(BASE)} color={C.inactive} weight={3}
            opacity={active ? 0.35 : 0} dash="7 9" progress={1} />
          <Path pts={closedRoute(mutated)} color={better ? C.visited : active ? C.alt : C.visited}
            weight={5.5} progress={1} glow />
          {BASE.map((id, i) => (
            <Node key={id} id={id} pos={xy(id)} kind="customer" label={String(id)}
              pulse={!!active && active.touched.includes(mutated.indexOf(id))} delay={i * 0.04} />
          ))}
          <Node id="depot" pos={DEPOT_XY} kind="depot" label="D" />
          {active?.name === 'Station reset' && (
            <Node id="S2" pos={STATION_XY.S2} kind="station" label="" pulse badge="re-inserted" />
          )}
        </Scene>
      }
      mechanic={
        <div className="ga-visual">
          <div className="eyebrow">Local moves</div>
          <div style={{ display: 'grid', gap: 6, marginBottom: 14 }}>
            {MUTATIONS.map((m, i) => (
              <motion.div key={m.name} className="metric-card"
                animate={{ borderColor: i === idx ? C.accent : C.border, opacity: idx < 0 || i === idx ? 1 : 0.5 }}
                transition={{ duration: DUR.fast }}>
                <strong style={{ fontSize: 'var(--text-sm)' }}>{m.name}</strong>
                <div style={{ fontSize: 'var(--text-xs)', color: C.muted, marginTop: 2 }}>{m.blurb}</div>
              </motion.div>
            ))}
          </div>

          <div style={{ display: 'flex', gap: 5, marginBottom: 14 }}>
            {mutated.map((g, i) => (
              <motion.span key={g} layout
                style={{
                  flex: 1, padding: '9px 0', textAlign: 'center', borderRadius: 7,
                  fontWeight: 700, fontSize: 'var(--text-sm)',
                  background: active?.touched.includes(i) ? C.accent : 'white',
                  color: active?.touched.includes(i) ? 'white' : C.text,
                  border: `1px solid ${active?.touched.includes(i) ? C.accent : C.border}`,
                }}
                transition={{ type: 'spring', stiffness: 280, damping: 26 }}>
                {g}
              </motion.span>
            ))}
          </div>

          <div className="metric-card">
            <div className="metric-label">Change in tour length</div>
            <div className="metric-value" style={{ color: better ? C.visited : idx < 0 ? C.text : C.alt }}>
              {idx < 0 ? '—' : <>{delta >= 0 ? '+' : ''}<CountUp value={delta} decimals={1} suffix=" km" /></>}
            </div>
            <div style={{ fontSize: 'var(--text-xs)', color: C.muted, marginTop: 4 }}>
              {idx < 0 ? 'no move applied yet' : better ? 'an improvement — this one is kept' : 'worse, and usually discarded'}
            </div>
          </div>

          <Formal>
            <div className="math-eq">T&prime; = m(T), m drawn uniformly from the four operators</div>
            <p style={{ marginTop: 8, color: C.muted }}>
              Applied with probability p<sub>mut</sub> = 0.10. Crossover can only recombine
              edges already present in the population; mutation is the only source of
              genuinely new ones.
            </p>
          </Formal>
        </div>
      }
    />
  )
}

/* ════════════════════════════════════════════════════════════════════
   6 — Fitness and penalties
   ════════════════════════════════════════════════════════════════════ */

function Fitness({ step, cost }: { step: number; cost: RouteCost | null }) {
  // Penalty weights climb with the step; the feasible share climbs WITH them.
  const w = useMemo(() => {
    const f = step / 4
    return { cap: +(0.2 + f * 1.0).toFixed(2), tw: +(0.3 + f * 1.2).toFixed(2), soc: +(0.4 + f * 1.6).toFixed(2) }
  }, [step])

  const feasiblePct = Math.round(12 + step * 17) // 12 → 80

  const parts = useMemo(() => {
    const c = cost?.cost
    const base = [
      { k: 'distance', v: c?.distance ?? 284, col: C.visited },
      { k: 'energy', v: c?.energy ?? 71, col: C.alt },
      { k: 'time', v: c?.time ?? 38, col: C.station },
    ]
    // penalties shrink as the weights push solutions toward feasibility
    const shrink = 1 - step * 0.22
    return [
      ...base,
      { k: 'late', v: Math.max(0, (c?.penalty_tw ?? 22) * shrink), col: '#b45309' },
      { k: 'battery', v: Math.max(0, (c?.penalty_soc ?? 34) * shrink), col: C.reject },
    ]
  }, [cost, step])

  const total = parts.reduce((s, p) => s + p.v, 0)

  const captions = [
    'With light penalties the algorithm barely notices a late arrival or a flat battery — only 12% of the population is actually feasible.',
    'Raising the weights makes violations expensive. Solutions start moving toward the feasible region.',
    'Half the population now satisfies every constraint.',
    'The penalty on battery shortfall is now the heaviest term. Routes that strand are effectively eliminated.',
    'Around 80% feasible — the target. The weights stop rising here; pushed further, the search would lose the near-feasible solutions that often lead somewhere good.',
  ]

  return (
    <Stage
      sceneTitle="The route being scored"
      caption={captions[step]}
      scene={
        <Scene>
          <Path pts={closedRoute(TOUR)} color={C.visited} weight={5} progress={1} glow />
          {TOUR.map((id, i) => (
            <Node key={id} id={id} pos={xy(id)} kind="customer" label={String(id)}
              pulse={step < 3 && id === 4} delay={i * 0.04} />
          ))}
          <Node id="depot" pos={DEPOT_XY} kind="depot" label="D" />
          {step < 3 && (
            <motion.text x={xy(4)[0]} y={xy(4)[1] - 32} textAnchor="middle"
              fill={C.reject} fontSize={12} fontWeight={700}
              animate={{ opacity: [0.35, 1, 0.35] }} transition={{ duration: DUR.pulse, repeat: Infinity }}>
              14 min late
            </motion.text>
          )}
          <g>
            <rect x={SCENE_W / 2 - 150} y={392} width={300} height={44} rx={10} fill="white" stroke={C.border} />
            <text x={SCENE_W / 2} y={410} textAnchor="middle" fill={C.muted} fontSize={10} fontWeight={600}>
              SCORE FOR THIS ROUTE
            </text>
            <text x={SCENE_W / 2} y={429} textAnchor="middle" fill={C.text} fontSize={16} fontWeight={700}>
              {total.toFixed(0)}
            </text>
          </g>
        </Scene>
      }
      mechanic={
        <div className="ga-visual">
          <div className="eyebrow">Penalty weights</div>
          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(3, 1fr)', gap: 8, marginBottom: 14 }}>
            {[
              { l: 'overload', v: w.cap }, { l: 'lateness', v: w.tw }, { l: 'battery', v: w.soc },
            ].map((x) => (
              <div key={x.l} className="metric-card">
                <div className="metric-label">{x.l}</div>
                <div className="metric-value" style={{ fontSize: 'var(--text-base)' }}>
                  <CountUp value={x.v} decimals={2} />
                </div>
              </div>
            ))}
          </div>

          <div className="eyebrow" style={{ marginBottom: 8 }}>What the score is made of</div>
          <svg viewBox="0 0 420 150" className="ga-svg" role="img" style={{ marginBottom: 14 }}>
            <rect x="0" y="0" width="420" height="150" rx="8" fill={C.surface} />
            {parts.map((p, i) => {
              const h = Math.max(6, (p.v / total) * 108)
              const x = 32 + i * 76
              return (
                <g key={p.k}>
                  <motion.rect x={x} y={122 - h} width={58} height={h} rx={4} fill={p.col}
                    initial={false} animate={{ height: h, y: 122 - h }}
                    transition={{ duration: DUR.med, delay: i * 0.05, ease: EASE }} />
                  <text x={x + 29} y={138} textAnchor="middle" fill={C.muted} fontSize={9} fontWeight={600}>{p.k}</text>
                </g>
              )
            })}
          </svg>

          <div className="metric-card" style={{ marginBottom: 10 }}>
            <div className="metric-label">Feasible share of the population</div>
            <div style={{ position: 'relative', height: 14, background: C.border, borderRadius: 7, marginTop: 6 }}>
              <motion.div style={{ position: 'absolute', inset: 0, borderRadius: 7, background: C.accent }}
                initial={false} animate={{ width: `${feasiblePct}%` }} transition={{ duration: DUR.slow, ease: EASE }} />
            </div>
            <div style={{ fontSize: 'var(--text-xs)', color: C.muted, marginTop: 5 }}>
              <CountUp value={feasiblePct} decimals={0} suffix="%" /> — target is about 80%
            </div>
          </div>

          <Formal>
            <div className="math-eq" style={{ lineHeight: 1.8 }}>
              f(S) = c<sub>d</sub>·D + c<sub>e</sub>·E + c<sub>t</sub>·T + c<sub>v</sub>·|K|
              + ω<sub>cap</sub>·Σexcess + ω<sub>tw</sub>·Σlateness + ω<sub>soc</sub>·Σshortfall
            </div>
            <p style={{ marginTop: 8, color: C.muted }}>
              Every 100 generations: if the feasible share falls below target, ω ← 1.2·ω;
              if it rises above, ω ← ω/1.2. The lateness and shortfall terms come straight
              from the LP&rsquo;s elastic slack variables.
            </p>
          </Formal>
        </div>
      }
    />
  )
}

/* ════════════════════════════════════════════════════════════════════
   7 — Population and diversity
   ════════════════════════════════════════════════════════════════════ */

type Indiv = { id: number; cost: number; diversity: number; feasible: boolean; elite: boolean; tour: number[] }

function Population({ step }: { step: number }) {
  const [selected, setSelected] = useState<number | null>(null)

  // A deterministic population that CONVERGES in cost while diversity is defended.
  const pop: Indiv[] = useMemo(() => {
    const rnd = (n: number) => ((Math.sin(n * 12.9898) * 43758.5453) % 1 + 1) % 1
    const converge = step / 4
    return Array.from({ length: 20 }, (_, i) => {
      const spread = 1 - converge * 0.62
      const cost = 150 + rnd(i + 1) * 120 * spread + converge * 6
      const diversity = 12 + rnd(i + 41) * 78 * (1 - converge * 0.25)
      const tour = [...TOUR].sort((a, b) => rnd(i * 10 + a) - rnd(i * 10 + b))
      return {
        id: i, cost, diversity,
        feasible: rnd(i + 91) > 0.25,
        elite: cost < 168 + converge * 6,
        tour,
      }
    })
  }, [step])

  const best = pop.reduce((a, b) => (a.cost < b.cost ? a : b))
  const shown = selected !== null ? pop[selected] : best

  // scatter geometry — position derives from the VALUES, as the axes claim
  const X0 = 90, X1 = 890, Y0 = 40, Y1 = 250
  const px = (cost: number) => X0 + ((cost - 140) / 160) * (X1 - X0)
  const py = (div: number) => Y1 - (div / 100) * (Y1 - Y0)

  const captions = [
    'Generation 1. The population is scattered: costs vary widely and so do the routes themselves.',
    'Generation 40. Costs are falling and the cloud is tightening.',
    'Generation 90. The cheapest solutions are clustering, but the spread on the vertical axis is deliberately preserved.',
    'Generation 150. Elites are marked. Note that some mid-cost solutions survive because their structure is unlike anything else in the population.',
    'Had selection been on cost alone, every point would now sit on top of every other — identical parents, identical children, and no further progress.',
  ]

  return (
    <Stage
      sceneTitle={selected !== null ? `Individual ${shown.id} — ${shown.cost.toFixed(0)} km` : `Best of the population — ${best.cost.toFixed(0)} km`}
      caption={captions[step]}
      scene={
        <Scene>
          <Path pts={closedRoute(shown.tour)} color={shown.feasible ? C.visited : C.alt}
            weight={5} progress={1} glow />
          {shown.tour.map((id, i) => (
            <Node key={id} id={id} pos={xy(id)} kind="customer" label={String(id)} delay={i * 0.04} />
          ))}
          <Node id="depot" pos={DEPOT_XY} kind="depot" label="D" />
          <text x={SCENE_W / 2} y={444} textAnchor="middle" fill={C.muted} fontSize={11}>
            {selected !== null ? 'Click the same point again to return to the best individual' : 'Click any point in the chart to draw that individual here'}
          </text>
        </Scene>
      }
      mechanic={
        <div className="ga-visual">
          <div className="eyebrow">Population — cost against structural difference</div>
          <svg viewBox="0 0 940 300" className="ga-svg" role="img" style={{ marginBottom: 12 }}>
            <rect x="0" y="0" width="940" height="300" rx="10" fill={C.surface} />
            <line x1={X0} y1={Y1} x2={X1} y2={Y1} stroke={C.inactive} strokeWidth={1.5} />
            <line x1={X0} y1={Y0} x2={X0} y2={Y1} stroke={C.inactive} strokeWidth={1.5} />
            <text x={(X0 + X1) / 2} y={286} textAnchor="middle" fill={C.muted} fontSize={11} fontWeight={600}>
              cost — cheaper to the left
            </text>
            <text x={34} y={(Y0 + Y1) / 2} textAnchor="middle" fill={C.muted} fontSize={11} fontWeight={600}
              transform={`rotate(-90 34 ${(Y0 + Y1) / 2})`}>
              difference from the rest
            </text>

            {step >= 4 && (
              <motion.g initial={{ opacity: 0 }} animate={{ opacity: 1 }} transition={{ delay: 0.3 }}>
                <circle cx={px(152)} cy={py(20)} r={40} fill={C.reject} opacity={0.09} />
                <text x={px(152)} y={py(20) + 62} textAnchor="middle" fill={C.reject} fontSize={11} fontWeight={600}>
                  cost-only selection collapses here
                </text>
              </motion.g>
            )}

            {pop.map((p) => (
              <motion.circle key={p.id}
                r={p.elite ? 11 : 7.5}
                fill={p.elite ? C.accent : p.feasible ? C.visited : C.inactive}
                stroke={selected === p.id ? C.text : 'white'}
                strokeWidth={selected === p.id ? 3 : 1.5}
                initial={false}
                animate={{ cx: px(p.cost), cy: py(p.diversity), opacity: 1 }}
                transition={{ duration: DUR.slow, ease: EASE, delay: p.id * 0.015 }}
                style={{ cursor: 'pointer' }}
                onClick={() => setSelected(selected === p.id ? null : p.id)} />
            ))}
          </svg>

          <div style={{ display: 'flex', gap: 14, fontSize: 'var(--text-xs)', color: C.muted, marginBottom: 12 }}>
            <span className="legend-item"><span className="swatch" style={{ background: C.accent }} />elite</span>
            <span className="legend-item"><span className="swatch" style={{ background: C.visited }} />feasible</span>
            <span className="legend-item"><span className="swatch" style={{ background: C.inactive }} />infeasible</span>
          </div>

          <div className="math-block" style={{ fontSize: 'var(--text-sm)', lineHeight: 1.65 }}>
            Two sub-populations are maintained, one feasible and one not. Infeasible
            solutions are useful stepping stones in a problem this tightly constrained.
            When the population overflows, the worst by combined rank are removed — and
            exact duplicates go first.
          </div>

          <Formal>
            <div className="math-line">
              <span className="math-label">Biased fitness</span>
              <div className="math-eq">BF(i) = rank<sub>cost</sub>(i) + (1 − n<sub>elite</sub>/μ)·rank<sub>div</sub>(i)</div>
            </div>
            <div className="math-line">
              <span className="math-label">Broken-pairs distance</span>
              <div className="math-eq">d<sub>BP</sub>(A,B) = |edges in A not in B| / n</div>
            </div>
          </Formal>
        </div>
      }
    />
  )
}

/* ════════════════════════════════════════════════════════════════════
   8 — Evaluation cascade
   ════════════════════════════════════════════════════════════════════ */

const TIERS = [
  { tier: 'T0', method: 'Greedy charge-to-feasible', ms: 0.01, n: 100, applied: 'every individual, every generation', col: C.visited },
  { tier: 'T1', method: 'Elastic LP, with shadow prices', ms: 3.5, n: 20, applied: 'the best 20%', col: C.alt },
  { tier: 'T2', method: 'Exact MILP, CC-CV charging curve', ms: 21, n: 2, applied: 'elites, every 10th generation', col: C.station },
]

function Cascade({ step }: { step: number }) {
  // Honest arithmetic, stated once:
  //   population 100 × 500 generations = 50,000 individuals
  //   × ~8 routes each                 = 400,000 route evaluations
  //   × 3.5 ms if every one used T1    = 1,400 s ≈ 23 minutes per run
  //   × 1,800 experiment runs          ≈ 700 hours
  const perGen = TIERS.reduce((s, t) => s + t.ms * t.n, 0) // 1 + 70 + 42 = 113 ms
  const allT2 = 100 * 21 // 2,100 ms

  const captions = [
    'Every candidate in the population is scored by a fast greedy rule — about ten microseconds each.',
    'Only the best fifth are re-scored by the exact linear program, which also returns the shadow prices that guide where chargers should go.',
    'A couple of elites reach the full mixed-integer treatment of the real charging curve.',
    'Running the exact solver on everyone instead would take 400,000 evaluations at 3.5 ms — roughly 23 minutes per run, and 700 hours across the full experiment grid.',
  ]

  const maxMs = 25
  const barW = (ms: number) => Math.max(4, (ms / maxMs) * 260)

  return (
    <Stage
      sceneTitle={step < 3 ? `${TIERS[step].tier} — ${TIERS[step].method}` : 'The alternative, if there were no funnel'}
      caption={captions[step]}
      legend={false}
      scene={
        <Scene>
          {/* funnel of candidate routes */}
          {TIERS.map((t, ti) => {
            const active = step === ti
            const survivors = step >= 3 ? 100 : t.n
            const cols = 20
            return (
              <g key={t.tier} opacity={step >= 3 ? (ti === 1 ? 1 : 0.2) : active ? 1 : 0.18}>
                <text x={70} y={90 + ti * 118} fill={C.muted} fontSize={12} fontWeight={700}>{t.tier}</text>
                <text x={70} y={108 + ti * 118} fill={C.muted} fontSize={10}>{t.applied}</text>
                {Array.from({ length: step >= 3 ? (ti === 1 ? 100 : t.n) : t.n }).map((_, i) => (
                  <motion.rect key={i}
                    x={190 + (i % cols) * 33} y={70 + ti * 118 + Math.floor(i / cols) * 15}
                    width={22} height={9} rx={3} fill={t.col}
                    initial={{ scale: 0, opacity: 0 }}
                    animate={{ scale: 1, opacity: active || step >= 3 ? 0.9 : 0.35 }}
                    transition={{ duration: DUR.fast, delay: i * 0.006 }} />
                ))}
                <text x={880} y={92 + ti * 118} textAnchor="end" fill={C.text} fontSize={15} fontWeight={700}>
                  {step >= 3 && ti === 1 ? '100' : survivors}
                </text>
              </g>
            )
          })}
          {step >= 3 && (
            <motion.text x={SCENE_W / 2} y={430} textAnchor="middle" fill={C.reject} fontSize={13} fontWeight={700}
              initial={{ opacity: 0 }} animate={{ opacity: 1 }} transition={{ delay: 0.4 }}>
              400,000 exact solves per run · ≈ 23 minutes · ≈ 700 hours across the experiment grid
            </motion.text>
          )}
        </Scene>
      }
      mechanic={
        <div className="ga-visual">
          <div className="eyebrow">Cost per evaluation, to scale</div>
          <div style={{ marginBottom: 16 }}>
            {TIERS.map((t, i) => (
              <div key={t.tier} style={{ display: 'flex', alignItems: 'center', gap: 10, marginBottom: 9 }}>
                <span style={{ width: 26, fontWeight: 700, fontSize: 'var(--text-sm)', color: step === i ? C.text : C.muted }}>{t.tier}</span>
                <div style={{ flex: 1 }}>
                  <div style={{ height: 12, background: C.border, borderRadius: 6, position: 'relative' }}>
                    <motion.div style={{ height: 12, borderRadius: 6, background: t.col }}
                      initial={{ width: 0 }} animate={{ width: barW(t.ms), opacity: step === i || step >= 3 ? 1 : 0.4 }}
                      transition={{ duration: DUR.draw, delay: i * 0.1, ease: EASE }} />
                  </div>
                  <div style={{ fontSize: 'var(--text-xs)', color: C.muted, marginTop: 3 }}>
                    {t.ms < 1 ? '0.01 ms' : `${t.ms} ms`} · {t.method}
                  </div>
                </div>
              </div>
            ))}
          </div>

          <div className="metric-card" style={{ marginBottom: 10 }}>
            <div className="metric-label">One generation, with the funnel</div>
            <div className="metric-value"><CountUp value={perGen} decimals={0} suffix=" ms" /></div>
            <div style={{ fontSize: 'var(--text-xs)', color: C.muted, marginTop: 4 }}>
              100 × T0 + 20 × T1 + 2 × T2
            </div>
          </div>

          <div className="metric-card" style={{ borderColor: step >= 3 ? C.reject : C.border }}>
            <div className="metric-label">One generation, exact solver on everyone</div>
            <div className="metric-value" style={{ color: step >= 3 ? C.reject : C.text }}>
              <CountUp value={allT2} decimals={0} suffix=" ms" />
            </div>
            <div style={{ fontSize: 'var(--text-xs)', color: C.muted, marginTop: 4 }}>
              {(allT2 / perGen).toFixed(0)}× slower, for a marginal gain in accuracy
            </div>
          </div>

          <Formal>
            <p style={{ margin: 0 }}>
              A run is a population of 100 over 500 generations — 50,000 individuals, roughly
              8 routes each, so about 400,000 route evaluations. At 3.5 ms that is 1,400 s
              per run before the experiment grid multiplies it by 1,800.
            </p>
            <p style={{ marginTop: 8, color: C.muted }}>
              T1 results are memoised on the route&rsquo;s node sequence, station set, initial
              state-of-charge bucket and departure-time bucket. Hit rates above 60% are
              typical late in a run, once the population has converged.
            </p>
          </Formal>
        </div>
      }
    />
  )
}