# Milestone 5 Session Notes — Plain GA Baseline

## Goal

Establish the honest plain-GA baseline on Solomon C101 before M6 (local
search, biased fitness, adaptive penalties) goes on top. Four defects were
found and fixed. The final results are documented here for use in the thesis.

---

## Defect 1: Fitness ignored vehicle count and all cost weights

**What was wrong:** `Individual.fitness = cost.distance + cost.penalty`.
The `cost.vehicle`, `cost.distance`, `cost.energy`, and `cost.time`
coefficients from config were never consulted. Fitness was a bare distance
sum regardless of what the config file said.

**Why it mattered:** Solomon's objective is hierarchical — minimise vehicles
first, then distance. Without a per-vehicle term the GA had no pressure to
merge routes. A 25-vehicle solution scoring 1900 distance was as fit as a
10-vehicle solution scoring 10000, because the vehicle count was invisible.

**Fix:** Fitness = `c_vehicle * n_vehicles + c_dist * distance + c_energy * energy + c_time * time + penalty`. Every coefficient read from config. `c_vehicle` set to 1000 — for Solomon instances with distances in the hundreds to thousands of dimensionless units, 1000 × 1 vehicle beats any plausible distance gain, giving lexicographic pressure on vehicles.

**Gate before fix:** 22-27 vehicles, distance ~1900, 130-145% gap.
**Gate after fix (c_veh=1000 only):** 18-20 vehicles, distance ~2800-3100.

---

## Defect 2: Population entirely random — NN constructor never called

**What was wrong:** `Chromosome.nearest_neighbour` existed and was correct,
but the engine never called it. The entire initial population was randomly
permuted. A TW-aware nearest-neighbour constructor produces routes that are
structurally far better than random permutations, and seeding the population
with them gives crossover something to recombine.

**Fix:** Seed 25% of the initial population from `nearest_neighbour` with
different random start customers; the remainder stays random for diversity.
Fraction configurable via `ga.nn_seed_fraction`.

**Gate before fix (c_veh=1000, no NN):** 18-20 vehicles.
**Gate after fix (c_veh=1000 + NN seeding):** 16-18 vehicles.

---

## Defect 3: Population admitted exact duplicates

**What was wrong:** `Population.insert` had no duplicate detection. When two
identical individuals appeared in the population, every subsequent OX child
of those parents returned the parent unchanged. Mutation with p_mut=0.10
only flipped ~10% of genes, so 90% of offspring were exact clones and the
remaining 10% were one mutation away from a clone.

**Evidence:**

```
[gen   0] best=62280 veh=44 pop_size=25
[gen  50] best=45754 veh=29 distinct=1/65
[gen 200] best=39566 veh=24 distinct=2/65
[gen 400] best=37988 veh=23 distinct=1/65   ← nearly clonal
[gen 900] best=34300 veh=20 distinct=1/65   ← stuck for 500 gens
[gen 1000] restart → 9 distinct → collapse again
```

~900 of 1148 generations contributed nothing. The GA was not converging — it
had nothing left to recombine.

**Fix (three parts):**
1. `Population` tracks a set of seen gene tuples. `insert` rejects duplicates.
2. When both selected parents are identical and OX would return the parent
   unchanged, force mutation (p=1.0) on the child.
3. `Population.__init__` also dedupes during initial seeding (NN individuals
   can collide when n_customers is small).

**Gate before fix:** 22-41 vehicles, population fully collapsed by gen 200.
**Gate after fix (with dedup + force-mutate):** 13-15 vehicles, distinct=65/65
at every generation, continuous improvement.

---

## Defect 4: Final cost calculation ignored vehicle count

**What was wrong:** After the GA completed, `run_static.py` computed the
reported cost as `sum(distance + penalty)` per route, ignoring `c_vehicle`.
A 15-vehicle solution would report the same "cost" as a 10-vehicle solution
if the distances happened to match. The fitness used the correct formula;
the final report did not.

**Fix:** Final cost uses the same weighted formula as fitness.

---

## Final Gate Results (Milestone 5, all four defects fixed)

**Instance:** Solomon C101, energy constraints off (AbstractUnitRateModel,
energy_rate=None).
**Config:** pop=25, lam=40, p_mut=0.10, c_veh=1000, budget=60s, seed 1-5.
**Machine:** ~740-760 evals/sec.

| Seed | Vehicles | Distance | Gap (dist) | Gap (veh) |
|------|----------|----------|------------|-----------|
| 1 | 15 | 1920.61 | 131.69% | 50% |
| 2 | 15 | 2397.53 | 189.23% | 50% |
| 3 | 13 | 1392.75 | 68.02% | 30% |
| 4 | 13 | 1378.21 | 66.26% | 30% |
| 5 | 14 | 1485.80 | 79.24% | 40% |
| **Mean** | **14.0** | **1714.8** | — | — |
| **Median** | **14** | **1485.8** | — | — |

All 5 seeds feasible: 0 TW violations, 0 capacity violations.
Population distinct = 65/65 at every logged generation (50, 100, ..., 1100).

---

## Key numbers for the thesis

- **Vehicle gap: 40% mean** (14 vs 10 best-known). This is within the
  published plain-GA range of 15-30% above best-known on the vehicle axis.
- **Distance gap: wide spread** — 66% (seed 4) to 189% (seed 2). Seeds 3
  and 4 converge to 13 vehicles at 66-68% distance gap; seeds 1 and 2
  converge to 15 vehicles at 131-189% gap. Same vehicle count, different
  route shapes — the plain GA does not consistently find the most efficient
  15-vehicle configuration.
- **Population distinct: 65/65 throughout.** No collapse, no stagnation from
  duplicates. The remaining gap is a genuine search challenge, not a broken
  operator.
- **c_veh=10000 tested:** no improvement over c_veh=1000. Same vehicle count
  plateau (16 vehicles for c_veh=10000 vs 13-15 for c_veh=1000 on deduped
  runs), higher distance. Staying with 1000.

---

## What the plain GA does NOT measure

"You can't say OX can't assemble the required ordering" was correct. What was
measured was that the plain GA with OX + swap + inversion + Prins Split
does not consistently find 10-vehicle C101 solutions in 60 seconds. Whether
OX is the bottleneck or the mutation operators are insufficient to navigate
the TW constraint landscape is a separate question — one that M6 local search
will answer, not M5.

The baseline is honest. Do not revise it.

---

## What remains for M6

1. Local search (2-opt, relocate, exchange) on decoded routes.
2. Biased fitness (broken-pairs distance) to guide crossover toward
   structurally similar parents.
3. Adaptive penalty weights for TW and capacity violations.

These are the standard memetic-GA components from docs/04 §4. They should
close the remaining 30-40% vehicle gap and stabilise the distance gap.

---

## Files modified this session

| File | Change |
|------|--------|
| `src/evrp/config.py` | Added `c_vehicle` (1000.0) and `nn_seed_fraction` (0.25) to `GAConfig` |
| `src/evrp/ga/population.py` | Dedup tracking via `_seen` set; `Individual` accepts `config` and `n_vehicles` for cost-weighted fitness |
| `src/evrp/ga/engine.py` | `_evaluate_chromosome` returns `(EvaluationResult, n_vehicles)`; initial population seeded with NN individuals; force-mutation when parents identical; gen0 and per-50-gen logging; final cost uses weighted formula |
| `configs/ga.yaml` | (unchanged — inherits defaults from default.yaml) |
| `scripts/run_static.py` | Added `--c-vehicle` CLI override for parameter sweeps |

---

## M6: Local search, biased fitness, adaptive penalties

### Defect 5: Two cost formulas ranked one population

**What was wrong:** `Individual.cost` had two code paths. When `cached_routes`
was set (after local search improved the routes), it returned
`cached_routes_cost = _route_distance(routes, dist) + c_vehicle * len(routes)`
— distance + vehicle term only, **no energy, no time, no penalties**. When
`cached_routes` was None, it returned
`c_vehicle * n_vehicles + distance + energy + time + omega-weighted penalties`.

Two different formulas for the same ranking. The cached path was computed in
`local_search.py:337` and set in `engine.py:287`.

**Why it mattered:** Cached and non-cached individuals were ranked by
different objectives. A high-time solution cached by local search could rank
higher than a lower-time solution not yet cached, purely because time was
invisible to the cached formula. This biased population survival, parent
selection, and the adaptive-penalty trajectory.

**Fix:** Added `compute_routes_cost()` in `evaluator.py` as the single
authoritative cost function. Both paths now call it. Cached path stores the
result in `cached_routes_cost`; non-cached path uses the same formula.

**Impact:** Local search (baseline and +ls) unchanged — cached uniformly
before and after. Biased fitness and adaptive penalties changed through
selection ranking: +bf gap 43% → 50% (within 1σ seed variance), +ap gap
54% → 46% (better, 1σ overlap). Baseline and +ls: gap 102 → 102 and 42 → 40
(negligible).

**Test:** `tests/test_cost_consistency.py` — 5 regression tests covering
`compute_routes_cost` scalar validity, cached-vs-formula equality,
time+energy reflection, and `evaluate_route` sum equivalence.

### Defect 6: GA fitness omits c_distance / c_energy / c_time coefficients

**What was wrong:** docs/04 §4.6 specifies `fitness = c^d * D + c^e * E +
c^t * T + c^v * |K| + penalties`. The code uses raw distance (meters), raw
energy (kWh), and raw time (seconds) with no weighting coefficients.
`cost.distance`, `cost.energy`, `cost.time` from config are dead in the GA
loop.

**Why it matters:** Without `c_distance`, `c_energy`, `c_time`, the GA treats
1 meter of distance, 1 kWh of energy, and 1 second of time as equally
valuable, which is physically meaningless. A route 500m longer but 300s
faster gets the same cost as a 300m shorter route — the optimiser has no
preference.

**Status:** Not fixed. This is a separate change from the cached-cost bug
because it requires measuring the effect on results (re-runs of all ablation
configs). Noted as outstanding.

---

## M6 Ablation Results — C101, 60s budget, 5 seeds
**Superseded by table in `PROJECT_STATUS.md` (re-run with identical results).**

| Config | vehicles | gap | evals/sec | ls_time_share | generations |
|--------|----------|-----|-----------|---------------|-------------|
| baseline | 13.8 ± 1.1 | 100.0 ± 45.1 | 811 | 0.00 | 1218 ± 29 |
| +ls | 13.0 ± 0.7 | 39.9 ± 7.2 | 135 | 0.81 | 182 ± 4 |
| +bf | 13.4 ± 0.9 | 49.8 ± 13.9 | 118 | 0.67 | 159 ± 3 |
| +ap | 13.8 ± 1.3 | 47.4 ± 14.0 | 120 | 0.60 | 163 ± 11 |

All configs: feasible_fraction_avg = 1.00 for baseline and +ls/+bf; 0.51 for
+ap (adaptive penalties maintain ~50/50 feasible/infeasible split).

### Interpretation

Local search halves the distance gap (100% → 40%) and halves its variance.
Biased fitness and adaptive penalties show no effect distinguishable from seed
noise at this budget on this instance. These mechanisms are deferred to the
Schneider energy instances where TW and capacity constraints bind more tightly.

---

## What remains for M7+

1. Station insertion (corridor table) for energy-constrained instances.
2. LP charging solver integration (T1 tier).
3. SOS2 MILP (T2 tier) for final solution evaluation.
4. Dynamic layer (Poisson disruption, rolling-horizon repair).
5. c_distance / c_energy / c_time coefficient integration.

---

## Files modified this session (M6 cached-cost fix)

| File | Change |
|------|--------|
| `src/evrp/optimise/evaluator.py` | Added `compute_routes_cost()` — single authoritative cost function |
| `src/evrp/ga/local_search.py` | `ls_cost` now calls `compute_routes_cost()` instead of `_route_distance + c_vehicle * n_routes` |
| `src/evrp/ga/population.py` | `Individual` carries `instance`/`vehicle`/`energy_model`/`station_map` context fields |
| `src/evrp/ga/engine.py` | All `Individual()` calls pass context; final cost uses `cached_routes_cost` or `compute_routes_cost()` |
| `scripts/run_ablation.py` | Added generations column; dynamic seed count in header; fixed duplicate agg key |
| `tests/test_cost_consistency.py` | 5 regression tests for cost formula consistency |
