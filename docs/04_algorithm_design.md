# 04 — Algorithm Design: Memetic GA + LP

---

## 4.1 Why *memetic*, not plain GA

A canonical GA (random-key or permutation, one-point crossover, swap mutation) on a
100-customer VRPTW typically lands **15–30% above best-known**. That result will get you
a pass and nothing more. The same GA with a local-search step applied to offspring lands
**within 1–3%**. The extra code is roughly 200 lines.

Every serious evolutionary VRP result since Prins (2004) is memetic. Build the memetic
version; describe it as a *Hybrid Genetic Search* in the thesis and cite Vidal et al.
(2012). Then, if you want, ablate the local search to show its contribution — that's a
result, not a weakness.

---

## 4.2 Chromosome encoding

**Use a giant tour (TSP-style permutation of customers only) plus Split.**

```
chromosome = [c7, c3, c12, c1, c9, c4, ...]     # permutation of C, no delimiters
```

Advantages over the "one list per vehicle with separators" encoding:

- Crossover operators from the TSP literature apply directly (OX, PMX, EAX)
- No repair needed for the permutation itself
- **Split** finds the *optimal* partition of the giant tour into routes for that
  ordering — so the GA searches over orderings and gets vehicle assignment for free
- Station stops are not genes at all; they're inserted by the repair operator. This
  avoids the station-duplication mess of §01.4 entirely.

### Split with energy constraints

Classical Split builds an auxiliary DAG on `0…n` where arc `(i, j)` means "customers
`i+1 … j` form one route", with weight = that route's cost. Shortest path = optimal
split. `O(n²)` with early termination.

Your version: arc `(i,j)` exists only if the sub-sequence is **energy-feasible after
station insertion** and **payload-feasible**, and its weight comes from the T0 evaluator
(§02.4). Pseudocode:

```
def split(giant_tour, ctx):
    n = len(giant_tour)
    cost = [0] + [INF]*n
    pred = [0]*(n+1)
    for i in range(n):
        if cost[i] == INF: continue
        load = 0
        for j in range(i, n):
            load += demand[giant_tour[j]]
            if load > PSI: break
            sub = giant_tour[i:j+1]
            r = insert_stations(sub, ctx)        # §4.5
            if r is None: break                  # unfixable even with stations
            w = evaluate_T0(r, ctx)
            if w.violation > VIOL_CAP: break
            if cost[i] + w.cost < cost[j+1]:
                cost[j+1] = cost[i] + w.cost
                pred[j+1] = i
    return backtrack(pred), cost[n]
```

**As implemented (2026-12-26).** `insert_stations` inside Split tried one station at a
time and could reject segments that are feasible. Split now runs on
`evrp.optimise.kernel`: for each start `i` one labelling pass places stations optimally
(within a beam) for every end `j` at once, compiled with Numba. Segment weights, local
search and the final evaluation use the same cost, so a plan is never feasible in one and
late in another. With a fleet cap (`max_vehicles`) the DP gains a dimension for routes
used, and customers that do not fit are left out at `unserved_penalty` each.

**Complexity note for the thesis:** `O(n²)` Split calls × `O(m)` station insertion each →
`O(n³)` worst case, but the `break` on capacity keeps the inner loop at `O(Ψ/q̄)` in
practice. Measure and report the actual average.

---

## 4.3 Population and diversity management

Copy Vidal's biased-fitness scheme — it is the single highest-return design choice.

```
BF(i) = rank_cost(i) + (1 − n_elite/μ) · rank_diversity(i)
```

where `rank_diversity(i)` is the rank of individual `i` by its average **broken-pairs
distance** to its `n_close` nearest neighbours:

```
d_BP(A, B) = |{ (a,b) adjacent in A but not in B }| / n
```

Survivor selection: when population reaches `μ + λ`, remove the worst by `BF`, preferring
to remove clones (distance 0) first. This prevents the premature convergence that kills
most student GAs.

**Recommended parameters** (tune with `irace` in week 9 — see §08.6):

| Parameter | Default | Range to tune |
|---|---|---|
| `μ` population size | 25 | 10–50 |
| `λ` offspring per generation | 40 | 20–100 |
| `n_elite` | 8 | 2–15 |
| `n_close` | 5 | 3–10 |
| Local search probability | 0.20 | 0.05–1.0 |
| Generations without improvement → restart | 2000 | 500–5000 |
| Feasible-population target ratio | 0.20 | 0.1–0.5 |

**Two sub-populations:** feasible and infeasible. Keep both. Infeasible solutions are
valuable stepping stones in tightly-constrained E-VRPTW, and the adaptive penalty (§4.6)
steers the ratio toward the target.

---

## 4.4 Operators

### Crossover — **OX (Order Crossover)** as the default

```
P1 = [3 1 4 | 6 2 8 | 5 7]
P2 = [7 4 2 | 1 5 3 | 8 6]
                ↓
Child inherits P1's middle segment, fills remaining positions with P2's order:
C  = [4 1 5 | 6 2 8 | 3 7]
```

Implement **OX**, then optionally **EAX** (edge assembly) if you have time — EAX is the
best-known TSP crossover and adapts to VRP. OX is enough for a solid project.

Do **not** use PMX for routing. It preserves positions rather than edges, and in routing
it's edges that carry cost. This is a good sentence to have in your thesis.

### Mutation

Apply with probability `p_mut = 0.10`, choose uniformly:
- **Swap** two random customers
- **Or-opt shift** — move a segment of 1–3 customers to a random position
- **Inversion** — reverse a random sub-sequence (2-opt in giant-tour space)
- **Station reset** — not needed as implemented: stations are re-placed whenever a route
  changes

With probability `p_ruin` a child is made by **ruin-and-recreate** of one parent instead
of crossover: a customer and some of its nearest neighbours are taken out and fitted back
in without adding a vehicle. Crossover seldom produces a plan with a tight fleet, so
without this the best plans are hardly refined.

### Route elimination

Once per generation (`fleet_reduction_evals > 0`) one route of a best-fleet plan is taken
apart and its customers fitted into the others, ejecting one or two easier customers when
one fits nowhere (Nagata and Bräysy 2009). Cost-improving moves alone almost never empty
a route.

### Local search (the memetic part) — applied to offspring with prob. `p_ls`

Run in this order, first-improvement, until no move improves:

| Move | Description | Neighbourhood size |
|---|---|---|
| `relocate` | move one customer to another position (any route) | `O(n·Γ)` |
| `swap` | exchange two customers | `O(n·Γ)` |
| `2-opt` | reverse a segment within a route | `O(n·Γ)` |
| `2-opt*` | exchange route tails between two routes | `O(n·Γ)` |
| `station-relocate` | move a charging stop earlier/later on the route | `O(m²)` |
| `station-swap` | replace a station with a different nearby one | `O(m·|F_near|)` |

**Granular neighbourhoods:** restrict all moves to the `Γ = 20` geographically nearest
neighbours of each customer. This cuts local search from `O(n²)` to `O(n·Γ)` with almost
no quality loss and is standard practice (Toth & Vigo). Without it, your local search
will dominate runtime.

**As implemented:** `relocate` moves 1–3 customers and `swap` exchanges up to 2×2. The two
station moves have no operators of their own, because stations are re-placed optimally
whenever a route is costed. Moves are judged by full route cost, stations and charging
included, after a lower-bound filter that rejects most of them in constant time.

---

## 4.5 Station insertion (the repair operator)

Given a customer sub-sequence, walk it simulating SoC. When SoC would drop below
`σ_min·Q` before reaching node `v_{i+1}`:

```
def insert_stations(seq, ctx):
    route = list(seq)
    for guard in range(MAX_INSERTIONS):
        i = first_infeasible_index(route, ctx)
        if i is None: return route
        # candidate stations reachable from route[i-1] with current SoC,
        # and from which route[i] is reachable on a full-ish charge
        cands = ctx.reachable_stations(route[i-1], route[i], soc_at(i-1))
        if not cands: return None
        best = argmin(cands, key=lambda f: detour_cost(route, i, f, ctx))
        route.insert(i, best)
    return None
```

**Candidate scoring — four criteria, and you should compare them (mini-experiment):**

1. **Minimum detour** — `d(prev,f) + d(f,next) − d(prev,next)`. Simple baseline.
2. **Minimum detour + price** — weight by `ρ_f` and the kWh likely needed.
3. **Power-aware** — favour high `g_f` when the time window is tight; a 50 kW DC station
   beats a 7 kW AC one even at 3× the detour if you're time-constrained.
4. **Dual-guided** (§4.7) — insert at the node with the largest shadow price.

Precompute, for every ordered pair `(i, j) ∈ V²`, the set of stations `f` with
`d(i,f) + d(f,j) ≤ (1+δ)·d(i,j)` for `δ = 0.4`. This "station corridor" table makes
insertion `O(1)` lookups instead of `O(|F|)` scans. Build it once per instance.

---

## 4.6 Fitness function and adaptive penalties

```
fitness(S) = c^d·D(S) + c^e·E(S) + c^t·T(S) + c^v·|K(S)|
           + ω_cap · Σ payload_excess
           + ω_tw  · Σ lateness_seconds
           + ω_soc · Σ soc_shortfall_kwh
           + κ_stab · churn(S, S_prev)          # dynamic mode only
```

`lateness` and `soc_shortfall` come straight out of the elastic LP's `ε⁻` and `ζ`
variables (§03.3). That's the whole point of making it elastic.

**Adaptive penalty schedule** — recompute every 100 generations:

```
if feasible_fraction < target − 0.05:   ω *= 1.2
if feasible_fraction > target + 0.05:   ω /= 1.2
clamp ω to [ω_min, ω_max]
```

Maintain separate `ω` for capacity, time windows, and SoC. Log them — the trajectory of
`ω_soc` over a run is an interesting figure showing how binding the energy constraint is.

---

## 4.7 Dual-guided station insertion — your contribution

Standard station insertion is myopic: it patches the *first* infeasibility with the
*cheapest detour*. That's greedy in two ways and often produces routes with four small
charging stops where two well-placed ones would do.

**The idea:** solve the elastic LP on the route *without* enough charging. The dual
`λ_i` of the SoC lower bound at each node quantifies the marginal value of energy there.
Then:

1. Solve elastic LP → get `λ = (λ_1, …, λ_m)` and total violation `Ζ`.
2. If `Ζ = 0`, done — no insertion needed.
3. Otherwise find `i* = argmax_i |λ_i|` — the point of greatest energy scarcity.
4. Insert the best station **just before** `i*` (not before the first violation).
5. Repeat.

**Why this is better:** the first violation may be a symptom of a shortage that started
much earlier. The duals localise the *cause*. Inserting at the cause typically resolves
several downstream violations at once.

**How to evaluate it:** ablation. Run identical GAs with insertion strategies
{min-detour, price-weighted, power-aware, dual-guided} across 30 seeds on Schneider's
large instances. Report mean gap and number of charging stops. If dual-guided wins even
marginally on stops-per-route, you have a defensible novelty claim for the paper.

> **Be honest about the cost:** dual-guided insertion needs an LP solve per insertion
> step, so it's ~50× slower than min-detour. The right framing is: use min-detour inside
> the GA loop, use dual-guided in a post-optimisation pass on elites. Report both.

---

## 4.8 The GA main loop

```python
def memetic_ga(instance, budget_s, seed_solution=None):
    pop = initialise(instance, mu, seed=seed_solution)   # seeded in dynamic mode
    best, gens_no_improve = min(pop), 0
    t0 = time.time()

    while time.time() - t0 < budget_s and gens_no_improve < MAX_STALL:
        p1, p2 = binary_tournament(pop, by=biased_fitness), binary_tournament(pop, ...)
        child  = order_crossover(p1, p2)
        if rand() < p_mut: child = mutate(child)

        routes, _ = split(child, instance)               # §4.2
        evaluation = evaluate(routes, tier=T0)           # §2.4

        if rand() < p_ls:
            routes = local_search(routes, instance)      # §4.4
            evaluation = evaluate(routes, tier=T1)

        insert_into_subpopulation(pop, child, evaluation)

        if len(pop) > mu + lam:
            survivor_selection(pop)                      # biased fitness, kill clones
        if gen % 100 == 0:
            adapt_penalties(pop)
        if improved(best, evaluation):
            best, gens_no_improve = ..., 0
        else:
            gens_no_improve += 1
        if gens_no_improve == RESTART_THRESHOLD:
            pop = diversify(pop, keep_elites=n_elite)

    return refine(best, tier=T2)                         # exact LP + duals on the winner
```

**Termination:** use a **wall-clock budget**, not a generation count. In static mode
give it 60 s; in dynamic repair mode 2 s. This makes your static/dynamic results directly
comparable and makes the runtime experiments honest.

---

## 4.9 Warm starting for dynamic repair

This is what makes 2-second re-optimisation possible. When a disruption fires:

```
seed_population = [
    incumbent_plan_restricted_to_scope,             # ×1  — the current plan
    *[perturb(incumbent, strength=k/mu) for k ...], # ×μ/2 — ruin-and-recreate variants
    *[greedy_insertion_random_order() for ...],     # ×μ/2 — fresh diversity
]
```

Perturbation = remove `⌈0.15·n⌉` random customers and reinsert greedily. This is
literally an ALNS ruin-and-recreate operator used as a GA initialiser — mention that in
the thesis; borrowing the good idea while keeping the GA framework is exactly the right
engineering judgement, and saying so pre-empts the "why not ALNS" question.

**Result to expect:** warm-started GA reaches within 2% of a cold 60-second run in about
1.5 seconds, because the search starts from an already-good basin. Measure this — it's
one of your headline figures.
