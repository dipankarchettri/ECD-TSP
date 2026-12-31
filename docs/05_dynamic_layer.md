# 05 — Dynamic Layer: Disruption Simulation & Rolling Horizon

---

## 5.1 Event taxonomy

| Event | Rate | Payload | Effect on state |
|---|---|---|---|
| `NEW_REQUEST` | `λ_req` | customer (coords, demand, `[a,b]`, service time) | Added to `pending_requests` |
| `VEHICLE_BREAKDOWN` | `λ_brk` | vehicle, severity | Total: vehicle → `BROKEN`, remaining customers orphaned. Partial: speed ×0.6 for a duration |
| `STATION_OUTAGE` | `λ_out` | station, duration `~ LogNormal` | Station unavailable; any planned charge there invalidated |
| `TRAFFIC_SURGE` | `λ_traf` | bounding box, multiplier, duration | Travel times in box ×`m` |
| `CUSTOMER_CANCEL` | `λ_can` | customer | Removed from plan |
| `SERVICE_OVERRUN` | per-visit | node, extra seconds | Actual service time exceeds planned |

`SERVICE_OVERRUN` is not a Poisson event — it's sampled at each service completion from
e.g. `LogNormal(μ = ln s_i, σ = 0.3)`. Include it: it's the most common real disruption
and it produces cascading lateness, which is exactly what you want to stress-test.

---

## 5.2 Generating the events

Homogeneous Poisson process on `[0, T]`: inter-arrival times `~ Exp(1/λ)`.

```python
def poisson_stream(lam, T, rng):
    t = 0.0
    while True:
        t += rng.exponential(1.0 / lam)
        if t > T: return
        yield t
```

**Better: non-homogeneous Poisson** for `NEW_REQUEST`, because real orders cluster around
mid-morning and late afternoon. Use thinning (Lewis–Shedler):

```python
def nhpp(lam_fn, lam_max, T, rng):
    t = 0.0
    while True:
        t += rng.exponential(1.0 / lam_max)
        if t > T: return
        if rng.random() <= lam_fn(t) / lam_max:
            yield t
```
with `λ(t) = λ̄ · (1 + 0.8·sin(2π(t − 3h)/12h))` or a two-peak mixture.

This costs you ten lines and gives you a paragraph about realistic demand profiles.

**Pre-generate all events per seed and store them.** Do *not* sample during the run.
Reason: to compare re-optimisation policies fairly, every policy must face the *identical
disruption sequence*. This is called **common random numbers** and it dramatically
reduces variance in your comparisons. State that you used it — it's a mark of
experimental competence.

⚠️ Careful: some events depend on state (a breakdown of a vehicle that's already broken
is a no-op). Pre-generate the *stream of (time, type, parameters)* and resolve
state-dependence at consumption time, skipping inapplicable events but keeping the clock
identical.

**Suggested rate calibration** for a 10-hour horizon, 10 vehicles, 100 customers:

| Rate | Low | Medium | High |
|---|---|---|---|
| `λ_req` (new orders/h) | 0.5 | 2 | 5 |
| `λ_brk` (breakdowns/h/fleet) | 0.02 | 0.1 | 0.3 |
| `λ_out` (station outages/h) | 0.05 | 0.2 | 0.5 |
| `λ_traf` | 0.1 | 0.5 | 1.0 |

---

## 5.3 The simulation clock

Discrete-event simulation with a priority queue. Use `heapq` directly rather than SimPy —
SimPy's generator model adds indirection you don't need and makes the state snapshot
harder to reason about.

```python
class Simulator:
    def run(self):
        self.seed_event_queue()                 # pre-generated disruptions
        self.push_vehicle_events()              # arrivals, service ends, charge ends
        while self.queue:
            t, priority, event = heappop(self.queue)
            self.advance_clock_to(t)            # interpolate vehicle positions
            handler = self.handlers[event.type]
            outcome = handler(event)
            if outcome.requires_replan:
                self.reoptimise(event)          # → §5.4
            self.log_kpis()
```

**Event priority ties:** when two events share a timestamp, order them
`SERVICE_END < ARRIVAL < DISRUPTION`. Otherwise you get non-deterministic replays across
runs and your "identical disruption sequence" guarantee quietly breaks.

**Position interpolation:** for a vehicle in transit on arc `(i,j)` departing at `t_dep`,
```
frac = (t_now − t_dep) / τ_ij
position = interpolate_along_polyline(geometry_ij, frac)
soc = soc_dep − frac · e_ij
```
Use the actual OSRM polyline, not a straight line — it matters for "where do I divert to
now" decisions and it makes the map animation credible.

---

## 5.4 Rolling horizon: the three knobs

### Knob 1 — Freeze / commitment horizon `Δ_commit`

Nodes whose service starts within `t_now + Δ_commit` are frozen. Rationale: you cannot
tell a driver 90 seconds before arrival that they're going somewhere else.

- `Δ_commit = 0` — maximum flexibility, operationally unrealistic
- `Δ_commit = 15 min` — **recommended default**
- `Δ_commit = 60 min` — very stable, poor responsiveness

Additionally: **the current leg is always frozen** (assumption A8). A vehicle in transit
completes its arc.

### Knob 2 — Re-optimisation scope `S`

This is your RQ2 and the most interesting experimental dimension.

| Policy | Scope | Cost | Quality |
|---|---|---|---|
| `P0-INSERT` | No re-optimisation; cheapest feasible insertion of new request, or reassign orphans greedily | ~1 ms | Baseline |
| `P1-LOCAL` | Affected vehicle only (what you specified) | ~0.5 s | Good |
| `P2-NEIGHBOUR` | Affected vehicle + `k` vehicles whose routes are spatially closest (centroid distance, or convex-hull overlap) | ~2 s | Better |
| `P3-REGION` | All vehicles with any planned node inside a radius `R` of the disruption | ~3 s | Better |
| `P4-FULL` | Entire fleet, all non-frozen nodes | ~30 s | Best cost, worst stability and latency |

**Defining "affected":**
```
affected(event) =
  BREAKDOWN      → {vehicle}  ∪  vehicles receiving orphaned customers
  NEW_REQUEST    → {} initially; scope chosen by insertion-cost proximity
  STATION_OUTAGE → {k : station ∈ planned charging stops of k}
  TRAFFIC        → {k : any planned arc intersects the box}
  OVERRUN        → {vehicle} if downstream lateness > threshold, else {}
```

**Neighbour selection for P2:** rank other vehicles by
```
score(k') = min over (i ∈ P_k, j ∈ P_k') of d(i,j)
```
and take the `k` smallest. Precompute route centroids for a fast first filter.

### Knob 3 — Time budget `τ_budget`

Fixed at 2 s for interactive credibility. But run a sensitivity sweep
`τ ∈ {0.25, 0.5, 1, 2, 5, 10} s` — the resulting quality-vs-latency curve is one of the
most convincing figures you can produce, because it directly answers "is this deployable?"

---

## 5.5 The re-optimisation procedure

```python
def reoptimise(self, event):
    t0 = time.perf_counter()
    state   = self.fleet.snapshot()
    A       = self.policy.affected(event, state)
    S       = self.policy.scope(A, state)
    frozen  = {k: state.executed[k] + state.committed[k] for k in S}

    sub = SubInstance(
        vehicles      = S,
        start_nodes   = {k: frozen[k][-1] for k in S},
        start_soc     = {k: state.soc[k] for k in S},
        start_time    = {k: state.free_at[k] for k in S},
        customers     = union(state.planned[k] for k in S) | self.pending,
        stations      = self.available_stations(t0),
        prev_plan     = state.plan,                # for the stability term
    )

    seed = build_seed_population(state.plan, sub)  # §4.9
    new  = memetic_ga(sub, budget_s=self.policy.budget(event), seed_solution=seed)

    if new.cost + KAPPA * churn(new, state.plan) < state.cost_of(S):
        self.fleet.commit(new)
        self.kpi.log_accept(event, time.perf_counter() - t0, churn(new, state.plan))
    else:
        self.kpi.log_reject(event, time.perf_counter() - t0)
```

**The acceptance test matters.** Without it, a re-optimisation that is 0.1% better but
reshuffles half the plan gets accepted. Requiring improvement *net of churn cost* is both
more realistic and gives you a clean stability story.

### Handling each event type

**New request.** Try cheapest feasible insertion first (`P0`). If insertion cost exceeds
a threshold `θ_ins`, escalate to `P1`/`P2`. If still infeasible, either reject the
request (log it — rejection rate is a KPI) or serve it with a penalty. Decide the policy
up front and state it.

**Breakdown (total).** The vehicle's frozen prefix stands; its `planned` customers become
orphans. Orphans go into `pending_requests` and are redistributed within the scope. If
the vehicle was mid-arc, it stops there — you may want a "recovery vehicle" or simply
mark its remaining load lost. **Handle the payload:** orphaned customers' demand must
still fit within receiving vehicles' capacity, and the broken vehicle's undelivered goods
are stranded. State your assumption (most projects quietly ignore this; don't).

**Station outage.** Any route with a planned stop there is energy-infeasible. Two
responses: (a) re-run station insertion for that route only — fast and usually enough;
(b) if no alternative station is reachable with current SoC, the vehicle is *stranded* —
this is a hard failure and you should count and report it. Stranding rate under high
`λ_out` is a compelling result.

**Traffic surge.** Update the duration matrix for affected arcs, recompute arrival times,
and replan only if projected lateness exceeds a threshold. Don't replan on every
perturbation — you'd thrash.

---

## 5.6 Plan stability metrics

Define, between consecutive plans `S_prev` and `S_new`:

```
churn_assign = |{ i ∈ C : vehicle_new(i) ≠ vehicle_prev(i) }| / |C_replan|

churn_seq    = Σ_i | position_new(i) − position_prev(i) | / |C_replan|

churn_time   = Σ_i | t_new(i) − t_prev(i) | / |C_replan|          (seconds)

churn_edges  = broken_pairs_distance(S_prev, S_new)
```

Report `churn_assign` and `churn_time` as headline stability KPIs. `churn_time` is the
one operations people actually care about — it's how much customer promises move.

---

## 5.7 Validation of the dynamic layer

The dynamic layer is the easiest place to produce results that are subtly wrong. Build
these checks and run them on every experiment:

1. **Conservation.** `|served| + |rejected| + |unserved_at_horizon| = |C_initial| +
   |C_dynamic| − |cancelled|`. Assert at end of run.
2. **Causality.** No node's service time is earlier than the previous node's departure.
   No re-plan alters a node with `t_i < t_event`.
3. **Energy.** Replay every executed route through the energy model independently of the
   optimiser and confirm SoC never went below `σ_min·Q`. If it did, your plan was
   infeasible and the simulator let it through.
4. **Determinism.** Same seed → byte-identical KPI log. Run this as a CI test.
5. **Degenerate cases.** `λ = 0` for all events must reproduce the static solution
   exactly. If it doesn't, you have a bug in the state manager, not in the GA.

Check 5 is the highest-value test in the whole project. Write it first.

---

## 5.8 As implemented (December 2026)

Where the code differs from, or settles, what is written above.

**Results from before 2026-12-27 are not comparable and should not be cited.** `P0` used to
append a new order to the end of the route whose centre was nearest, instead of the cheapest
feasible insertion this document asks for. That made the baseline look bad and every
re-optimising policy look good. Lateness was not costed, a closed station was forgotten after
its own event, and final costs came from simulating the final routes afresh, which lost every
delay.

**Every event first gets a direct response** (`evrp.dynamic.reoptimise`), the same for all
policies, that makes the plan workable again. `P0` stops there; the others then re-optimise
their scope and keep the result only if it beats the direct response by more than the churn
penalty. So a rejected re-plan can no longer leave a plan that ignores the event.

| Event | Direct response |
|---|---|
| New order | Cheapest insertion over all vehicles that makes nobody (more) late; otherwise the order is **rejected** and counted. |
| Cancellation | Removed, unless its stop is already frozen. |
| Station outage | The station cannot start a charge until it reopens; the reopening time is taken as known. Affected routes get their stops placed anew, which may mean waiting for the repair. A charge already running is finished. |
| Breakdown, total | The vehicle finishes a stop it has reached and goes no further. Its customers go to other vehicles, late if need be; if none can take one, it is **unserved** and counted. What it had on board is assumed to be recovered. The leg it was driving is not counted. |
| Breakdown, partial | All its legs are driven at 0.6 of the speed for a while. |
| Traffic surge | Legs touching the area take `m` times as long while it lasts, and only the part of a leg driven inside that period. Vehicles are re-planned only if it makes someone late. |

`SERVICE_OVERRUN` is not implemented.

**Assumptions.** Orders are collections: load builds up along the route and is unloaded at the
depot, so a vehicle on the road has only its remaining capacity. A vehicle can come back to the
depot, unload and go out again with the charge it has. Such a stop is planned only right before
or after an order whose load does not fit otherwise. The single-vehicle GA of the decomposed
re-planning knows one trip only, so it leaves vehicles with a planned second trip as they are. The fleet is the vehicles of the initial plan. The
charge at a stop that is already frozen no longer changes. Slower driving does not change a leg's
energy use.

**One schedule.** `advance_fleet` writes every executed stop to the vehicle's log, using the
schedule the optimiser itself costs routes with. All figures come from that log
(`evrp.dynamic.kpi`), and `check_run` asserts checks 1-3 of sec 5.7 on it after every run. It
found two real errors while this was written: a second trip leaving before the first had ended,
and a van told to skip a closed charger that then ran dry on the already frozen stretch. The
first full E4 run showed a third: a re-plan took all customers from a van, which then came 0.011
kWh short of its charger, because a shortage was only a price and a shorter route could pay it.
A plan that runs dry now ranks behind every plan that does not, whatever it costs. Coming
home on the end reserve (docs/03 eq. 16) is allowed in an emergency and costed as a shortfall.

**Scope P2-P4** remains a decomposition: customers are moved between the scoped vehicles while
that lowers the cost as evaluated (before: by distance alone, ignoring windows and charge), then
each vehicle's sequence is re-solved by the GA, then the whole scope is accepted or rejected. It
is not a joint optimum. For P1, brute force over all visiting orders on 34 re-plans of up to six
customers found nothing better than the GA, and the direct response was already optimal in 33.

**Waiting first** (`wait_first`) is an anticipatory variant of any policy. A vehicle that would
arrive before a window opens waits where it is rather than at the customer's door. Service starts
at the same time, but its next leg stays open to change.

**Events that could not matter are not generated.** On the Bengaluru instances every window
closes within four hours of an eight-hour horizon, so events are drawn up to the last window's
end. A new order is a held-out customer whose window can still be met from the depot.

**Joint re-planning (31 December 2026).** With `replan_solver: joint` in
`configs/dynamic.yaml`, stage 2 searches over all vans of the scope together
(`evrp.dynamic.joint`): ruin and recreate, each van from its own place, time,
charge and load. Customers can change vans throughout, not only in a first
greedy step, and an order the direct response turned down is offered to it
once more. The decomposed procedure above stays the default. Why both exist,
and how they are compared, is in [11_research_design.md](11_research_design.md).

For vans that have to charge, costing one route with its best stops takes about
2 ms, far too long to do for every place an order could go. The search
therefore looks at `joint_station_candidates` stations between two stops, and
tries an order with the charging it needs only at the `joint_exact_trials`
places with the smallest detour (more only while none can be driven). The plan
it returns gets its stops from all candidate stations again.
