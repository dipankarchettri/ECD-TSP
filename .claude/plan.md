# GA Mechanics — frontend polish pass

## Goal

Bring all 8 panels on the GA Mechanics tab to the same visual standard as
Chromosome encoding + Split, then fix the Leaflet flicker and tighten the type
scale. No `src/evrp/` changes — backend is frozen.

## Constraints

- All numbers must come from the API or documented data; nothing hardcoded.
- Single shared MapShell, PanelShell, MapLegend, CaptionBar across all 8 panels.
- Type scale in Tailwind/CSS vars, used consistently.
- One accent (teal). Depot red is the only other semantic colour allowed.

## Approach (priority order)

### 1. Extract shared layout pieces (no copy-paste)

Move into `frontend/src/components/ga/`:
- `PanelShell.tsx` — already at top of file as `PanelShell`, but split it out.
  Accepts `map`, `mechanic`, optional `caption`, optional `header` (eyebrow +
  step counter + speed controls). Renders the left/right grid.
- `MapShell.tsx` — the memoised Leaflet wrapper. Stable `MapContainer` keyed
  only by `viewportKey`. Children (`<Polyline>`, `<CircleMarker>`) are pure
  memoised children; updates happen via prop change on the wrapper, never by
  remounting the container.
- `MapLegend.tsx` — one shared component, accepts an items array.
- `CaptionBar.tsx` — one-line caption below the layout. Variants: `problem`
  (italic Fraunces, muted), `mechanism` (teal accent), `good` (teal).
- `MapStoryTitle.tsx` — small floating label top-left of map (already exists).

### 2. Fix Leaflet flicker

Root cause today: `MapContainer` is keyed by `${lat.toFixed(4)}_${lon.toFixed(4)}_${zoom}`,
and many props (`center`, `zoom`) are recreated every render. `MapView` calls
`setView` in an effect but the `key` change forces a full remount anyway.

Fix:
- `MapContainer` keyed only by `viewportKey` (stable per panel, e.g. one of
  the eight concept IDs). Same key across all step changes within a panel.
- `MapView` becomes a one-shot that calls `setView` once on mount (already
  does this). Subsequent pans use `flyTo` via a `useMap()` ref, not by
  re-keying.
- Memo the child arrays (route positions, marker data) so reference identity
  is stable when content hasn't changed.
- `useCallback` for any handlers passed into `MapShell`.
- Fix the `viewportKey` constant per panel — never computed from `center`/`zoom`.
- Result: tiles load once, basemap never blinks when stepping the animation.

### 3. Typography scale

Add to `styles.css` (already has `--text-xs/sm/base/md/lg/xl`):
```
--text-xs: 11px      caption / legend
--text-sm: 12px      body small / metric label
--text-base: 13px    body
--text-md: 15px      section heading
--text-lg: 20px      panel title
--text-stat: 18px    metric-card value (new)
```
Tighten: drop `--space-lg` from 20px to 16px, drop `--space-xl` to 24px.
Update all rules that hardcoded sizes (`font-size: 18px`, `font-size: 22px`)
to use the new var. Header h2 → `--text-lg`. Section h3 → `--text-md`.
metric-value → `--text-stat`.

### 4. Narrative: 5 frames per panel (confirmed with user)

Each non-encoding panel goes through 5 beats:
- `0`: problem — italic caption, red highlight on the bad thing
- `1`: bad — show the failure mode (red glow / dashed route / orange bar)
- `2`: worse — show why it gets worse (optional, slide in)
- `3`: good — show the working solution (teal highlight)
- `4`: mechanism — abstract mechanic on the right, route on the left

`frameCount()` already returns 5 for fitness/population/cascade. Update
station/crossover/mutation to also return 5 (currently 6). Encoding stays at 6
because it's a step-by-step trace.

### 5. Speed slider

Cap at 2× (confirmed). Default 0.75×. Min step duration 1500ms; max step
duration 2600ms. Existing formula `Math.max(800, 2600 / speed)` becomes
`Math.max(1500, 2600 / speed)`.

### 6. Animation library

Keep framer-motion (already in deps). Add:
- `AnimatePresence` cross-fade between mechanic variants when step changes
  beyond a threshold. Don't cross-fade every step — only on major beat
  changes (problem→bad→good→mechanism). Use mode="wait" with 200ms.
- Spring easing on active markers: `transition={{ type: 'spring', stiffness: 120, damping: 14 }}`.
- Route lines already use `pathLength` animation (encoding panel). Apply the
  same to `<Polyline>` overlays via leaflet's path animator (or a manual
  `<motion.svg>` overlay with `stroke-dashoffset` if performance is poor).
- Pulse: keep `gaPulse` keyframes, apply via `ga-pulse` class to active
  elements only (already done for candidates).
- CountUp: already springs; reduce stiffness to 70 so it lands softly.

### 7. Single shared legend / palette

Five legend items, every map shows all five (greyed out when not relevant):
- depot (red) — `COLORS.depot`
- unvisited customer (steel blue) — `COLORS.customer`
- visited customer (teal) — `COLORS.visited`
- charging station (amber) — `COLORS.station`
- active element (teal pulse) — `ga-pulse` class

When a panel doesn't have a feature (e.g. fitness has no stations), the
legend item still shows but in muted grey. One palette constant set, imported
by every panel.

## File changes

```
frontend/src/components/
├── ga/
│   ├── PanelShell.tsx        NEW (extracted from GAMechanics.tsx)
│   ├── MapShell.tsx          NEW (memoised Leaflet wrapper)
│   ├── MapLegend.tsx         NEW (shared legend)
│   ├── CaptionBar.tsx        NEW (one-line narrative caption)
│   ├── MapStoryTitle.tsx     NEW (floats on map)
│   ├── palette.ts            NEW (single colour constants)
│   ├── constants.ts          NEW (DUR, EASE, frameCount, customerRoute)
│   └── gaHooks.ts            NEW (useAutoStep, buildStationModel, etc.)
└── GAMechanics.tsx           SHRUNK — uses the shared pieces
frontend/src/styles.css       TYPE SCALE + spacing tweak
frontend/src/types.ts         unchanged
```

## Concrete edits

### `palette.ts`
```ts
export const COLORS = {
  depot: '#dc2626',
  customer: '#2563eb',     // unvisited
  visited: '#0f766e',      // teal — visited / active
  station: '#f59e0b',
  inactive: '#a8a29e',
  warn: '#f59e0b',
  surface: '#ffffff',
  surfaceWarm: '#faf9f7',
  border: '#e7e5e4',
  text: '#1c1917',
  muted: '#78716c',
  accent: '#0f766e',
  accentLight: '#d9f3ef',
} as const
```

### `constants.ts`
```ts
export const DUR = { fast: 0.25, med: 0.4, slow: 0.6, pulse: 2.0 }
export const EASE = [0.16, 1, 0.3, 1] as const
export const SOFT = { duration: DUR.med, ease: EASE }
export const SOFT_BUMPY = { type: 'spring', stiffness: 120, damping: 14 }
export const STEP_MS_MIN = 1500
export const STEP_MS_MAX = 2600

export const frameCount = (key: ConceptKey): number =>
  key === 'encoding' ? 6 : 5

export const VIEWPORT_KEYS: Record<ConceptKey, string> = {
  encoding: 'encoding',
  split: 'split',
  station: 'station',
  crossover: 'crossover',
  mutation: 'mutation',
  fitness: 'fitness',
  population: 'population',
  cascade: 'cascade',
}
```

### `MapShell.tsx`
```tsx
type Props = {
  viewportKey: string                 // stable per panel, never computed
  center: [number, number]
  zoom: number
  height?: number
  children: ReactNode
}
const MapShell = memo(function MapShell({ viewportKey, center, zoom, height = 420, children }: Props) {
  return (
    <div className="map-shell" style={{ height }}>
      <MapContainer
        key={viewportKey}
        center={center}
        zoom={zoom}
        style={{ height: '100%', width: '100%' }}
        preferCanvas={false}
      >
        <MapInit center={center} zoom={zoom} />
        <TileLayer url="https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png" />
        {children}
      </MapContainer>
    </div>
  )
})
```
`MapInit` runs `setView` once on mount. No `useEffect` re-runs on prop change.

### `PanelShell.tsx`
```tsx
type Props = {
  map: ReactNode
  mechanic: ReactNode
  caption?: { variant: 'problem' | 'good' | 'mechanism', text: string }
  header?: ReactNode
}
const PanelShell = ({ map, mechanic, caption, header }: Props) => (
  <div className="panel-shell">
    {header && <div className="panel-shell-header">{header}</div>}
    <div className="panel-shell-grid">
      <div className="panel-shell-map">{map}</div>
      <div className="panel-shell-mechanic">{mechanic}</div>
    </div>
    {caption && <CaptionBar variant={caption.variant} text={caption.text} />}
  </div>
)
```

### `CaptionBar.tsx`
```tsx
type Variant = 'problem' | 'good' | 'mechanism'
const CaptionBar = ({ variant, text }: { variant: Variant; text: string }) => (
  <div className={`caption-bar caption-bar--${variant}`}>
    {variant === 'problem' && <span className="caption-mark">?</span>}
    {variant === 'good' && <span className="caption-mark">✓</span>}
    {variant === 'mechanism' && <span className="caption-mark">→</span>}
    <span>{text}</span>
  </div>
)
```

### Style updates (`styles.css`)
```css
:root {
  /* type scale (tightened) */
  --text-xs: 11px;
  --text-sm: 12px;
  --text-base: 13px;
  --text-md: 15px;
  --text-lg: 20px;
  --text-stat: 18px;
  /* spacing (tightened) */
  --space-xs: 4px;
  --space-sm: 6px;
  --space-md: 10px;
  --space-lg: 14px;
  --space-xl: 22px;
}
.panel h2 { font-size: var(--text-lg); }
.ga-stage-header h3 { font-size: var(--text-md); }
.metric-value { font-size: var(--text-stat); }
.donut-value { font-size: var(--text-stat); }
.soc-value { font-size: var(--text-stat); }
.math-eq { font-size: var(--text-md); }

.panel-shell-grid { gap: var(--space-lg); align-items: start; }
.panel-shell-mechanic { gap: var(--space-md); }
.ga-visual { gap: var(--space-md); }

.caption-bar {
  display: flex; gap: 8px; align-items: baseline;
  padding: 8px 12px;
  border-radius: 10px;
  font-size: var(--text-sm);
  line-height: 1.5;
  border: 1px solid var(--border);
  background: var(--surface-warm);
}
.caption-bar--problem { font-family: 'Fraunces', serif; font-style: italic; color: var(--muted); }
.caption-bar--good { color: #0d5e57; background: var(--accent-light); border-color: #bfe5df; }
.caption-bar--mechanism { color: var(--accent); background: var(--accent-light); border-color: #bfe5df; }
.caption-mark {
  display: inline-grid; place-items: center;
  width: 18px; height: 18px; border-radius: 50%;
  background: var(--accent); color: white;
  font-family: 'Outfit', sans-serif; font-style: normal;
  font-size: 11px; font-weight: 700; flex-shrink: 0;
}
```

## Per-panel narrative (5 frames each)

### Station insertion
- 0 problem: "Battery draining fast. Cannot reach the next customer."
  → SOC gauge red, route grey.
- 1 bad: "Random station → 18 min detour, costs more than the delivery."
- 2 worse: "Stations too far → truck runs out at km 14."
- 3 good: "Pick the closest feasible station → only 4 min detour, 22 min charge."
  → teal highlight on chosen station.
- 4 mechanism: "Greedy insertion: pick the station with min(charge_time + detour_time)."
  → mechanic shows the comparison bar chart.

### Crossover
- 0 problem: "Two good routes exist. Need to combine the best parts."
- 1 bad: "Random merge → 60% of children are worse than either parent."
- 2 worse: "Naive cut breaks the permutation → invalid chromosome."
- 3 good: "Ordered crossover (OX) → preserves A's segment, fills gaps with B in order."
- 4 mechanism: "Result: child inherits A's local structure, B's overall flow."

### Mutation
- 0 problem: "Population converged. Stuck at a mediocre local optimum."
- 1 bad: "No mutation → every child = every parent → no progress."
- 2 worse: "Random mutation → too destructive, 40% invalid chromosomes."
- 3 good: "Targeted mutation (swap / Or-opt / inversion) → small change, big impact."
- 4 mechanism: "Each mutation has a probability 0.1-0.3. Cools with generations."

### Fitness
- 0 problem: "Multiple cost components. Weights matter."
- 1 bad: "Heaviest weight wins → algorithm ignores everything else."
- 2 worse: "Weights too low → algorithm wanders into infeasibility."
- 3 good: "Balanced weights → distance + time + battery respected."
- 4 mechanism: "Sliders show how the stacked cost components react."

### Population
- 0 problem: "One route is never enough. Hundreds of candidates alive."
- 1 bad: "Low diversity → all routes look the same → converge too early."
- 2 worse: "Premature convergence on a bad local optimum."
- 3 good: "High diversity + elite preservation → wide search + best retained."
- 4 mechanism: "Click a point → that individual becomes the elite shown on the map."

### Cascade
- 0 problem: "Exact LP on every route → too slow for 10k routes."
- 1 bad: "Heuristic only → 12% accuracy, misses good solutions."
- 2 worse: "Exact only → 8 hours, can't iterate."
- 3 good: "Cascade: heuristic (every) → relaxed LP (top 20%) → exact LP + SOS2 (elites)."
- 4 mechanism: "Time per route, drawn to scale. Bars show how many routes reach each tier."

## Files touched

| File | Edit |
|---|---|
| `frontend/src/components/ga/PanelShell.tsx` | NEW |
| `frontend/src/components/ga/MapShell.tsx` | NEW |
| `frontend/src/components/ga/MapLegend.tsx` | NEW |
| `frontend/src/components/ga/CaptionBar.tsx` | NEW |
| `frontend/src/components/ga/MapStoryTitle.tsx` | NEW |
| `frontend/src/components/ga/palette.ts` | NEW |
| `frontend/src/components/ga/constants.ts` | NEW |
| `frontend/src/components/ga/gaHooks.ts` | NEW (extract buildStationModel, buildRoutePoints) |
| `frontend/src/components/GAMechanics.tsx` | SHRUNK (~700 lines → ~400 lines, imports from `ga/`) |
| `frontend/src/styles.css` | type scale, spacing, caption-bar rules |

## What's skipped (add when)

- **Stop on hover, resume on leave**: nice-to-have but no requirement.
- **Pause/resume when tab hidden**: cosmetic, browser already throttles.
- **Mobile touch gestures on the map**: out of scope (current responsive
  breakpoint already collapses the grid to single column).
- **Per-panel keyboard navigation**: step slider already works.
- **A11y captions (aria-live)**: out of scope; visuals not the only signal.

## Verification

1. Open `/ga-mechanics`. Click each tab in turn.
2. For each panel:
   - Map shows, basemap tiles load once, no flicker when stepping.
   - Caption below updates with each step.
   - Map legend shows the 5 items in muted grey where irrelevant.
   - Stat numbers count up/down, not snap.
   - Active marker pulses softly.
3. Step animation rapidly (slider 2×, click step + 10 times) — basemap must
   not blink, route/marker changes should be smooth.
4. Resize to <960px — grid collapses, nothing breaks.
5. `npm run build` (or `vite build`) succeeds.
6. Lighthouse perf unchanged (no new heavy deps).