# 09 — GA Code Audit

**Date:** 2026-08-13 (updated 2026-08-13 for cached cost fix)
**Scope:** All GA-related source files, configs, and their interactions.
**Method:** Read every source file, traced data flow end-to-end, ran live snippets to verify formulas and parameter values. Where code and `docs/04_algorithm_design.md` disagree, code is source of truth.

## Parameter summary table

| Parameter | Value | Source | Used at runtime? |
|---|---|---|---|
| `c_vehicle` | 1000.0 | `configs/ga.yaml`; `GAConfig.c_vehicle` default=1000.0 | **Yes** — LS scoring (`local_search.py:306`, `engine.py:268,373`), Individual.cost (`population.py:55`) |
| `c_distance` (CostConfig) | 0.05 | `configs/default.yaml` → `TopLevelConfig.cost` | **No** — dead in GA loop |
| `c_energy` (CostConfig) | 1.0 | `configs/default.yaml` → `TopLevelConfig.cost` | **No** — dead in GA loop |
| `c_time` (CostConfig) | 0.05 | `configs/default.yaml` → `TopLevelConfig.cost` | **No** — dead in GA loop |
| `c_battery` (CostConfig) | 0.5 | `configs/default.yaml` → `TopLevelConfig.cost` | **No** — dead in GA loop |
| `population_size` (mu) | 25 | `configs/ga.yaml`; `GAConfig.population_size` required | **Yes** — engine line 141 |
| `offspring_per_generation` (lambda) | 40 | `configs/ga.yaml`; `GAConfig.offspring_per_generation` required | **Yes** — engine line 142 |
| `p_mutation` | 0.10 | `configs/ga.yaml`; default=0.10 | **Yes** — engine line 143 |
| `crossover_rate` | 0.85 | `configs/ga.yaml`; default=0.85 | **Yes** — engine line 144 |
| `tournament_size` (k) | 3 | `configs/ga.yaml`; default=3 | **Yes** — engine line 145 |
| `elite_count` | 1 | `configs/ga.yaml`; default=1 | **Yes** — engine line 146 |
| `budget_seconds` | 60 | `configs/ga.yaml`; default=60.0 | **Yes** — engine line 147 |
| `restart_threshold` | 2000 | `configs/ga.yaml`; default=2000 | **Yes** — engine line 148 |
| `max_generations` | 100000 | `configs/ga.yaml`; default=100000 | **Yes** — engine line 149 |
| `seed` | 42 | `configs/ga.yaml`; default=42 | **Yes** — engine line 129 |
| `nn_seed_fraction` | 0.25 | `configs/ga.yaml`; default=0.25 | **Yes** — engine line 185 |
| `use_local_search` | false | `configs/ga.yaml`; default=False | **Yes** — engine line 150 |
| `p_ls` | 0.20 | `configs/ga.yaml`; default=0.20 | **Yes** — engine line 151 |
| `ls_max_evals` | 200 | `configs/ga.yaml`; default=200 | **Yes** — engine line 152 |
| `use_biased_fitness` | false | `configs/ga.yaml`; default=False | **Yes** — engine lines 207, 303 |
| `n_elite` (diversity) | 8 | `configs/ga.yaml`; default=8 | **Yes** — passed to `recompute_biased_fitness` |
| `n_close` | 5 | `configs/ga.yaml`; default=5 | **Yes** — passed to `recompute_biased_fitness` |
| `use_subpops_and_adaptive` | false | `configs/ga.yaml`; default=False | **Yes** — engine line 156, sets `relaxed` flag |
| `target_feasible_frac` | 0.20 | `configs/ga.yaml`; default=0.20 | **Yes** — engine line 157 |
| `omega_cap` | 500.0 | `configs/ga.yaml`; default=500.0 | **Yes** — engine line 163, applied in `_evaluate_chromosome` |
| `omega_tw` | 1.0 | `configs/ga.yaml`; default=1.0 | **Yes** — engine line 164, applied in `_evaluate_chromosome` |
| `omega_soc` | 500.0 | `configs/ga.yaml`; default=500.0 | **Yes** — engine line 165, applied in `_evaluate_chromosome` |
| `omega_min` | 1.0 | `configs/ga.yaml`; default=1.0 | **Yes** — engine line 159 |
| `omega_max` | 10000.0 | `configs/ga.yaml`; default=10000.0 | **Yes** — engine line 160 |
| `penalty_adapt_interval` | 100 | `configs/ga.yaml`; default=100 | **Yes** — engine line 158 |
| `cost.vehicle` (default.yaml) | 100.0 | `configs/default.yaml` → `TopLevelConfig.cost` | **No** — dead; GA reads `GAConfig.c_vehicle=1000.0` |
| `cost.penalty_late` | 1.0 | `configs/default.yaml` → `CostConfig` | **No** — dead in GA loop (used only in LP solver) |
| `cost.penalty_soc` | 500.0 | `configs/default.yaml` → `CostConfig` | **No** — dead in GA loop (used only in LP solver) |
| `cost.time` | 0.05 | `configs/default.yaml` → `CostConfig` | **No** — dead in GA loop |
| `cost.energy` | 1.0 | `configs/default.yaml` → `CostConfig` | **No** — dead in GA loop |
| `cost.distance` | 0.05 | `configs/default.yaml` → `CostConfig` | **No** — dead in GA loop |
| `cost.battery` | 0.5 | `configs/default.yaml` → `CostConfig` | **No** — dead in GA loop |
| `cost.stability` | 0.0 | `configs/default.yaml` → `CostConfig` | **No** — dead in GA loop |

---

## 1. Chromosome encoding and decoding to routes

### (a) File and line range
`src/evrp/ga/chromosome.py:18–115`

### (b) Formula
Chromosome = permutation of customer IDs 1..N_c, stored as `genes: list[int]`. No depot markers, no station genes.

Decoding: `prins_split()` (split.py:18–189) decomposes the giant tour into feasible routes via shortest-path on an auxiliary DAG. Each arc `(i, j)` in the DAG means "customers `i+1..j` form one route". The optimal split is the shortest path from 0 to n.

### (c) Worked example
Tour `[3, 1, 4, 2]` with capacity 10, demands `{1:3, 2:4, 3:2, 4:5}`.
- Segment `[3,1]`: load=5 ≤ 10, feasible. Cost = d(0,3)+d(3,1)+d(1,0).
- Segment `[3,1,4]`: load=10 ≤ 10, feasible. Cost = d(0,3)+d(3,1)+d(1,4)+d(4,0).
- Segment `[3,1,4,2]`: load=15 > 10, break (arc not created).
- Segment `[4,2]`: load=9 ≤ 10, feasible. Cost = d(0,4)+d(4,2)+d(2,0).
Split finds the path 0 → 2 → 4 (or 0 → 3 → 4, etc.) with minimum total arc cost.

### (d) Parameters
- `instance.distance_m`: distance matrix, from Instance dataclass
- `instance.duration_s`: duration matrix, from Instance dataclass
- `vehicle.payload_max_kg`: from Vehicle dataclass
- `energy_model`: if not None and stations exist, used for incremental SoC check

### (e) Surprises
- `Chromosome.nearest_neighbour()` builds a greedy TSP tour but does **not** respect energy constraints — it's purely distance + TW aware.
- `__post_init__` validates gene IDs ≥ 1, which catches depot contamination.

---

## 2. Ordered crossover (OX)

### (a) File and line range
`src/evrp/ga/operators.py:24–64`

### (b) Formula
1. Pick two cut points a < b (inclusive) uniformly at random.
2. Child[a..b] = parent_a.genes[a..b] (preserves sub-path).
3. Fill remaining positions with parent_b.genes in parent_b's order, skipping already-placed genes.

### (c) Worked example (from docs/04)
```
P1 = [3 1 4 | 6 2 8 | 5 7]
P2 = [7 4 2 | 1 5 3 | 8 6]
Cut after position 2 (0-indexed), so segment = [6, 2, 8]
Child = [_, _, _, 6, 2, 8, _, _]
Fill from P2 order: [7, 4, 2, 1, 5, 3, 8, 6] → skip 6,2,8 → [7, 4, 1, 5, 3]
Result: [7, 4, 1, 6, 2, 8, 5, 3]  (positions filled left to right)
```

### (d) Parameters
- `rng.integers(0, n, size=2)` — random cut points
- `p_cross` from GAConfig, default=0.85 (engine line 233)

### (e) Surprises
- Code matches docs/04 §4.4 exactly. PMX is correctly excluded (not implemented).
- Assertions at lines 58-62 verify validity of the permutation — good defensive code.

---

## 3. Mutation operators

### (a) File and line range
`src/evrp/ga/operators.py:72–132`

### (b) Formulas

**Swap** (line 72): Pick two distinct indices i, j; swap genes[i] ↔ genes[j].

**Or-opt shift** (line 81): Pick segment length 1–3. Remove segment. Insert at a random new position.

**Inversion** (line 98): Pick two indices i < j. Reverse genes[i..j].

**`mutate()` function** (line 112): With probability `rate`, choose one mutator uniformly from [_swap, _or_opt_shift, _inversion]. Apply. Resample up to 20 times if the mutation produces no change (e.g., inversion of a 1-element segment). Return original if cap hit.

### (c) Worked example
Chromosome = `[1, 3, 5, 2, 4]`

Swap (indices 1, 3): `[1, 2, 5, 3, 4]`
Or-opt shift (len=2, start=1, insert at 0): segment=[3,5], remaining=[1,2,4] → `[3, 5, 1, 2, 4]`
Inversion (indices 1, 3): `[1, 5, 3, 2, 4]`

### (d) Parameters
- `p_mut` from GAConfig, default=0.10
- 3 mutators chosen uniformly (`rng.choice(_MUTATORS)`)
- Retry cap: 20 attempts

### (e) Surprises
- **Missing: station reset mutation.** docs/04 §4.4 lists four mutations including "station reset — clear all inserted stations for one route, forcing re-insertion". Not implemented.
- **Missing: 2-opt* mutation** (docs mention it in local search but not as a separate mutation).
- The `_inversion` function handles `i == j` by setting `j = min(i+1, n-1)`, which means it always inverts at least 2 elements. Correct.

---

## 4. Prins Split — strict and relaxed modes

### (a) File and line range
`src/evrp/optimise/split.py:18–189`

### (b) Formulas

**Strict mode** (relaxed=False, default):
- For each segment start `i` in the giant tour, propagate load, distance, and TW incrementally.
- Break the inner loop (arc `(i,j)` not created) when:
  1. TW > 0 (time-window violation) — line 123
  2. load > payload_max_kg (capacity violation) — line 129
  3. soc < soc_min (energy violation, only when stations exist) — line 147
- Arc cost = seg_dist + return_arc (raw distance to depot)
- **With stations:** if corridor table exists, call `insert_stations()` then `evaluate_route()` on the repaired route. Arc cost = `result.cost.distance` (exact post-station-insertion distance). If `evaluate_route` returns infeasible, skip arc.

**Relaxed mode** (relaxed=True):
- Same incremental checks EXCEPT TW > 0 does NOT break the loop (line 123: `if TW > 0 and not relaxed: break`).
- If TW > 0 after the inner loop: `arc_cost += TW * omega_tw` (line 170-171).
- Capacity and SoC hard-floors still enforced in both modes.

### (c) Worked example (strict)
Tour = `[1, 2, 3]`, demands = [3, 4, 5], capacity = 10, d(0,1)=100, d(1,2)=50, d(2,3)=60, d(3,0)=80.
- i=0: load accumulates [3, 7, 12]. 12 > 10 → break after j=1.
  - Arc (0,1): cost = 100 + 50 + 80 = 230
  - Arc (0,2): cost = 100 + 50 + 60 + 80 = 290
- i=1: load = 5 ≤ 10. Arc (1,2): cost = 60 + 80 = 140
- Shortest path: 0 → 2 → 3, cost = 230 + 140 = 370. Routes: `[[0,1,2,0], [0,3,0]]`

### (d) Parameters
- `relaxed`: boolean, default=False (split.py:24)
- `omega_tw`: penalty weight for TW in relaxed mode (split.py:25)
- `vehicle.payload_max_kg`: from Vehicle
- `vehicle.soc_min_frac * capacity_kwh`: energy floor
- `corridor_delta`: 0.4 (build_corridor_table default)

### (e) Surprises
- **Strict mode is the default everywhere.** Relaxed Split is only used when `use_subpops_and_adaptive=True` in GAConfig.
- **Split's arc cost for station instances uses `evaluate_route().cost.distance`** — this is the exact post-station-insertion distance, NOT the raw segment distance. This is more precise than docs/04 which says "weight = route cost" without specifying.
- **Split does NOT use `c_distance`, `c_energy`, or `c_time` from CostConfig** — arc cost is purely distance. Energy and time are constraint checks only.
- **Split calls `evaluate_route()` for feasibility** (line 163-168) when corridor exists. This means Split re-evaluates routes that passed the cheap incremental check. The `result.feasible` check at line 166 discards infeasible station-insertion results.

---

## 5. Station insertion and corridor table

### (a) File and line range
`src/evrp/optimise/station_insertion.py:11–176`
`src/evrp/ga/neighbourhood.py:13–31`

### (b) Formulas

**Corridor table** (`build_corridor_table`, line 11): For each ordered pair (i,j) of nodes, precompute stations f where `d(i,f) + d(f,j) ≤ (1+δ) * d(i,j)` with δ=0.4. Complexity: O(N² * |F|).

**Station insertion** (`insert_stations`, line 38):
1. Walk the route simulating SoC. At each customer, compute arc energy using the energy model.
2. If `soc < soc_min_kwh`, record violation position.
3. At a station node: charge = min(soc_max - soc_kwh, needed_energy). SoC is restored.
4. At violation: look up corridor[violation_prev][violation_next]. Pick best station.
5. Insert station at violation_pos. Repeat up to `max_insertions=5` times.
6. Return None if no station in corridor or max insertions exceeded.

**Station scoring** (`_pick_station`, line 151):
- `min_detour`: `d(prev,f) + d(f,next) - d(prev,next)` (default)
- `power_aware`: detour / power_kw (normalizes by charger speed)
- `dual_guided`: NotImplementedError — requires LP duals (Milestone 7)

### (c) Worked example
Route = `[0, 1, 2, 0]`. SoC_init = 22.5 kWh (90% of 25), soc_min = 2.5 kWh.
Arc(0,1) uses 6 kWh → soc = 16.5. Arc(1,2) uses 18 kWh → soc = -1.5 < 2.5 → violation at pos=2.
corridor[1][2] = [station_A, station_B]. detour_A = 1.2km, detour_B = 2.5km. Pick station_A.
Insert: `[0, 1, station_A, 2, 0]`.

### (d) Parameters
- `delta`: 0.4 (corridor table threshold)
- `max_insertions`: 5
- `scorer`: "min_detour" (default)
- `energy_model`: used to compute arc energy during SoC simulation
- `vehicle.soc_min_frac`, `vehicle.soc_max_frac`: from Vehicle

### (e) Surprises
- **No station reset mutation is implemented** (see mechanism 3). The "station reset" listed in docs/04 §4.4 is absent.
- `insert_stations` resets SoC to `soc_init` at the start of each retry loop (line 74). This means each insertion attempt starts fresh — not accumulating from previous insertions. This is correct for the greedy repair but means the algorithm does a full walk from depot each time.
- `scorer="dual_guided"` raises NotImplementedError. Dual-guided station insertion (docs/04 §4.7) is **not implemented**.
- `insert_stations` only uses `energy_model.arc_energy()` for customer-to-customer arcs. It does not use the LP charging model for charging duration — charging is instant (`charge = needed` with `soc_kwh += charge`). The charging duration `refuel_time = charge / sta.power_kw` is only used in `evaluate_route` for time tracking.

---

## 6. Local search operators

### (a) File and line range
`src/evrp/ga/local_search.py:14–341`

### (b) Operators and scoring

**Relocate** (line 158): Move one customer from its current position to another position in another route (or same route). Delta distance computed by _relocate_delta. Feasibility checked by _quick_feasible.

**Swap** (line 211): Exchange two customers on different routes. Delta distance by _swap_delta.

**2-opt** (line 235): Reverse a segment within a single route. Delta distance by _two_opt_delta.

**2-opt*** (line 259): Exchange route tails between two routes. Delta distance by _two_opt_star_delta. Considers route-count change.

**Scoring** (`_improving`, line 153): `delta_dist + c_vehicle * delta_routes < 0`. This includes the vehicle term.

### (c) Worked example
Routes = `[[0,1,2,0], [0,3,4,0]]`, c_vehicle = 1000.
Relocate 2 from route 0 to after 3 in route 1:
- delta_dist = d(0,2)+d(2,0) + d(3,2)+d(2,4) - d(0,1)-d(1,0) - d(3,4)-d(4,1)
- delta_routes = 0 (route 0 still has 2+ nodes)
- Move is improving if delta_dist < 0.

If delta_dist = 50 and delta_routes = -1: 50 + 1000*(-1) = -950 < 0 → improving. Route consolidation is preferred over pure distance savings.

### (d) Parameters
- `c_vehicle`: from GAConfig (passed at engine.py:268)
- `max_evals`: from GAConfig.ls_max_evals, default=200
- `gamma` (granular neighbourhood): 20 (engine.py:172)
- First-improvement (not best-improvement): returns on first improving move found

### (e) Surprises
- **LS IS scored on the full GA objective** (distance + c_vehicle * route_delta), NOT distance alone. This matches the GA fitness formula's vehicle term. (Specific question answered.)
- **LS move selection** uses `delta_dist + c_vehicle * delta_routes` — a fast distance-based approximation for ranking neighbours within a single solution. This is intentional (one formula for selection, one for final scoring). The final `ls_cost` uses `compute_routes_cost()` (all terms).
- **LS scoring** uses `delta_dist + c_vehicle * delta_routes` for move selection — a distance-based approximation. The final `ls_cost` (returned after LS converges) now uses the full `compute_routes_cost()` formula including energy, time, and penalties. (Fixed 2026-08-13.)
- **No station-relocate or station-swap moves** are implemented (docs/04 §4.4 lists these).
- The `nn_lists` parameter is passed to all operators but only `relocate()` and `swap()` actually use it for granular neighbourhood restriction. `two_opt()` and `two_opt_star()` iterate over ALL routes, ignoring granular neighbourhoods.
- **First-improvement, not best-improvement**: each operator returns the first improving move found, then the outer loop retries.

---

## 7. Fitness function

### (a) File and line range
`src/evrp/ga/population.py:48–58` (Individual.cost)
`src/evrp/ga/engine.py:91–110` (_evaluate_chromosome)

### (b) Formula implemented (CODE)
```
fitness(individual) = c_vehicle * n_vehicles + distance_m + energy_kWh + time_s
                     + omega_tw * TW_lateness
                     + omega_soc * soc_shortfall
                     + omega_cap * capacity_excess
```

When cached_routes is set (LS improved): fitness = cached_routes_cost, computed by the shared `compute_routes_cost()` function (evaluator.py). This includes **all terms**: c_vehicle * n_routes + distance + energy + time + omega-weighted penalties. Identical formula to the non-cached path.

### (c) Formula from docs/04 §4.6
```
fitness(S) = c^d * D(S) + c^e * E(S) + c^t * T(S) + c^v * |K(S)|
           + ω_cap * Σ payload_excess
           + ω_tw * Σ lateness_seconds
           + ω_soc * Σ soc_shortfall_kwh
           + κ_stab * churn(S, S_prev)
```

### (d) Parameters
- `c_vehicle` = 1000.0 from GAConfig
- `omega_tw` = 1.0 default, adapted dynamically
- `omega_soc` = 500.0 default
- `omega_cap` = 500.0 default

### (e) Surprises — **MAJOR DISCREPANCY**
- **`c_distance`, `c_energy`, `c_time` from CostConfig are NOT used in the GA fitness.** Individual.cost adds raw distance (meters), raw energy (kWh), and raw time (seconds) without any weighting coefficient. The docs/04 formula specifies `c^d * D`, `c^e * E`, `c^t * T`. The code omits these coefficients entirely.
- **`c_battery` and `stability` from CostConfig are never used in the GA loop.**
- **`cost.vehicle` in default.yaml (100.0) is dead code.** The GA reads `GAConfig.c_vehicle` (default 1000.0). Two different vehicle cost values exist in the config system; the one actually used is 1000.0 from ga.yaml/Config.
- **Cached cost formula FIXED (2026-08-13).** Previously `_route_distance + c_vehicle * n_routes` dropped energy, time, and penalties. Now uses the shared `compute_routes_cost()` — identical formula to non-cached path. See section 16 for the before/after details.
- **`κ_stab` (stability/churn term) is not implemented.** It appears in the CostBreakdown.stability field but is never computed or used in GA fitness.

---

## 8. Adaptive penalties

### (a) File and line range
`src/evrp/ga/engine.py:306–319`

### (b) Adaptation rule
Every `penalty_adapt_interval` generations:
```
ff = feasible_fraction(population)
if ff < target - 0.05:
    omega_cap *= 1.2; omega_tw *= 1.2; omega_soc *= 1.2
elif ff > target + 0.05:
    omega_cap /= 1.2; omega_tw /= 1.2; omega_soc /= 1.2
clamp each to [omega_min, omega_max]
```

### (c) Worked example
target_ff = 0.20, interval = 100. At generation 100, ff = 0.10.
0.10 < 0.20 - 0.05 = 0.15 → increase all omegas by 1.2x.
If omega_tw was 1.0, now 1.2. Repeated increases will drive it toward omega_max = 10000.0.

### (d) Parameters
- `target_feasible_frac`: 0.20
- `penalty_adapt_interval`: 100
- `omega_min`: 1.0
- `omega_max`: 10000.0
- `omega_cap`/`omega_tw`/`omega_soc` initial values from GAConfig

### (e) Surprises
- **Adaptation is triggered only when `use_subpops_and_adaptive=True`** (engine line 307). This flag defaults to False in ga.yaml. So by default, penalties are **never adapted** — they stay at their initial values.
- All three penalty weights (cap, tw, soc) are adapted **together** with the same factor. The docs/04 §4.6 says "Maintain separate ω for capacity, time windows, and SoC" — this is implemented (they are separate variables) but they move in lockstep, not independently.
- The `0.05` margin in the adaptation condition is hardcoded, not from config.
- The `clamp` call uses `min`/`max` inline rather than a dedicated clamp function. Minor but functional.

---

## 9. Biased fitness and broken-pairs distance

### (a) File and line range
`src/evrp/ga/population.py:76–230`

### (b) Formulas

**Broken-pairs distance** (`_broken_pairs_distance`, line 76):
```
d_BP(A, B) = |adj(A) XOR adj(B)| / n
where adj(A) = {(A[i], A[(i+1) % n]) : i ∈ 0..n-1}
```
This uses cyclic adjacency (wraps last-to-first), matching docs/04 §4.3.

**Biased fitness** (`recompute_biased_fitness`, line 195):
```
BF(i) = rank_cost(i) + (1 - n_elite/mu) * rank_diversity(i)
where rank_cost = rank by cost ascending (1 = best)
      rank_diversity = rank by avg BPD ascending (1 = least diverse)
```

### (c) Worked example
Population of 4 individuals. Costs = [100, 200, 150, 300].
rank_cost = [1, 3, 2, 4].
BPD matrix computed. avg BPD to n_close=5 neighbours = [0.1, 0.2, 0.15, 0.05].
rank_diversity (1=most diverse) = [4, 1, 2, 3].
n_elite=2, mu=4: BF = rank_cost + (1 - 2/4) * rank_diversity = rank_cost + 0.5 * rank_diversity.
BF = [1+2, 3+0.5, 2+1, 4+1.5] = [3.0, 3.5, 3.0, 5.5].

### (d) Parameters
- `n_elite`: from GAConfig, default=8
- `n_close`: from GAConfig, default=5
- `use_biased_fitness`: from GAConfig, default=False

### (e) Surprises
- **Biased fitness is disabled by default.** `use_biased_fitness=False` in ga.yaml. When disabled, `recompute_biased_fitness` is never called. Survivor selection falls back to `cost` (raw Individual.cost comparison) at line 153.
- **`rank_diversity` ranks by ascending avg BPD** (line 224: `reverse=True` means highest BPD = rank 1 = most diverse). This is correct per docs/04.
- **BF recomputation happens every generation** (engine.py:303), not every N generations. The docs/04 §4.6 says recompute penalties every 100 generations, but biased fitness is re-evaluated every gen.
- **Survivor removal (lines 145–161) finds the worst BF individual across BOTH pools**, not within each pool separately. This is a global removal strategy — correct for maintaining the feasible/infeasible ratio.

---

## 10. Duplicate rejection

### (a) File and line range
`src/evrp/ga/population.py:136–140`

### (b) What is compared
**Chromosome genes** (the giant-tour permutation), NOT decoded routes. `self._seen` stores `tuple(ind.chromosome.genes)`. Insertion returns False and skips the individual if its gene tuple is already in `_seen`.

`Individual.__eq__` at line 63-66 compares `self.chromosome == other.chromosome`, which compares `genes` lists.

### (c) Worked example
Individual A has genes [1,2,3,4]. Individual B has genes [1,2,3,4].
A is inserted first (genes added to _seen). B's genes are in _seen → B rejected, even if B's fitness is better.

If A has genes [1,2,3,4] and B has genes [1,2,4,3] (different tour, same decoded routes) → B is accepted (different genes).

### (d) Parameters
- None — deterministic set lookup.

### (e) Surprises
- **Duplicate rejection compares chromosomes (genes), not decoded solutions.** Two different permutations that split into the same routes are treated as distinct. The `distinct_decoded_solutions()` function exists (line 117) but is only used for diagnostics (diversity_snapshots), not for duplicate rejection.
- `decoded_solution_hash()` at line 107 returns a frozenset of route tuples but is only usable when `cached_routes` is set. Most individuals don't have cached_routes.

---

## 11. Population management

### (a) File and line range
`src/evrp/ga/population.py:127–254`
`src/evrp/ga/engine.py:123–408`

### (b) Selection
Binary tournament via `tournament_select_mixed(k, rng)` (population.py:186). Draws k individuals from the combined pool (feasible + infeasible) and returns the one with lowest cost. The tournament size k = `tournament_size` from GAConfig (default 3).

In engine.py, the tournament draws from both pools separately using `tournament_select_mixed` (lines 229-230). Parents are selected from the merged pool.

### (c) Insertion
`pop.insert(ind)` adds the individual to the feasible or infeasible sub-population based on `ind.feasible`. If genes already in `_seen`, insertion is rejected (duplicate). If size exceeds `max_size = mu + lam`, survivor removal kicks in.

### (d) Survivor removal
When population exceeds `mu + lam`, find the individual with the **worst biased_fitness** across both pools. If BF is not computed (biased fitness disabled), fall back to `cost`. Remove it. (lines 146–161)

### (e) Restarts
When `gens_no_improve >= restart_threshold` (line 347):
1. Keep `elite_n` best individuals from the feasible pool (or infeasible if feasible is empty).
2. Replace the rest by mutating elite copies (two successive mutate calls at 0.5 probability each).
3. Re-evaluate and re-insert.

### (f) Surprises
- **`elite_count` (line 71: default=1) is different from `n_elite` (line 85: default=8).** `elite_count` is used only for the restart seeding of initial population (engine.py:439: `pop.feasible[:elite_n]`). `n_elite` is used for biased fitness computation. The names are confusing — `elite_count` and `n_elite` serve different purposes.
- **Restart uses `mutate(child, 0.5, rng)` twice** (engine.py:447-448). This is equivalent to a single mutate at rate ~0.75, but applied as two separate mutation events. The net effect is more aggressive diversification than a single mutation at the configured rate.
- **Survivor selection always removes from the worst BF** — not just from the pool that exceeded mu. If the feasible pool has 30 and infeasible has 35 (max_size=65), the removal scans both pools and removes the globally worst individual. This can thin the infeasible pool even when the feasible pool is the one that "overflows".
- **No explicit elite preservation during normal insertion.** Elites can be removed by the survivor-selection mechanism. Only during restarts are elites explicitly protected.

---

## 12. The T0 evaluator

### (a) File and line range
`src/evrp/optimise/evaluator.py:45–243`

### (b) SoC, load, and time propagation
For each arc in the route:
1. `arc_energy = energy_model.arc_energy(arc, payload_kg, temp_c)`
2. `soc_kwh -= arc_energy`
3. If `soc_kwh < soc_min_kwh`: record shortfall, clamp soc to soc_min_kwh.
4. **TW propagation** (same formula as Split's incremental check):
   - `delta = D - TW + arc_dur` (projected arrival)
   - At customer: `deltaWT = max(0, tw_start - delta - L)`, `deltaTW = max(0, E + delta - tw_end)`
   - `D += service_time + deltaWT + arc_dur`, `TW += deltaTW`
5. **At station**: charge = min(soc_max - soc_kwh, needed_energy). `soc_kwh += charge`. `refuel_time = charge / sta.power_kw`.
6. `payload_kg += customer.demand_kg`. If `payload_kg > payload_max_kg`: record excess.

### (c) Worked example
Route = [0, 1, 2, 0]. vehicle: soc_init=22.5, soc_min=2.5, capacity=25. demands=[5, 5], payload_max=10.
- Arc(0,1): energy=8 → soc=14.5. payload=5.
- Arc(1,2): energy=10 → soc=4.5. payload=10.
- Arc(2,0): energy=6 → soc=-1.5 → shortfall=2.5, soc clamped to 2.5.
Result: feasible=False, soc_shortfall=2.5, capacity_excess=0 (10 ≤ 10).

### (d) Parameters
- `energy_model`: ConstantRateModel or PhysicsModel, or None
- `vehicle`: from Vehicle dataclass
- `charge_policy`: "greedy" (default) or "full"
- `temp_c`: from instance.temperature_c, fallback 22.0

### (e) Surprises
- **SoC is allowed to go negative internally** (soc_kwh is decremented, then checked against soc_min). Shortfall is recorded but soc is clamped to soc_min for subsequent computation. This matches the known trap warning in the project notes.
- **When energy_model is None** (`_evaluate_no_energy`), energy/SoC tracking is skipped entirely. TW and payload are still tracked. This is used for Solomon-class benchmark instances.
- **The violations dict in `_evaluate_chromosome` is overwritten to {}** at engine.py:116. The violations computed at lines 98-100 (omega-weighted) are stored in `CostBreakdown.penalty_*` fields, not in the `violations` dict of the returned EvaluationResult. The violations dict at line 116 is empty — **dead code**.
- **`EvaluationResult.soc_arrival` is set to `[]`** (empty list) in `_evaluate_chromosome` at line 115. The actual SoC history from `evaluate_route` is discarded.

---

## 13. LP charging model

### (a) File and line range
`src/evrp/optimise/lp_charging.py:43–242`

### (b) Variables
6 blocks × N nodes each:
- Y: arrival SoC (kWh)
- Z: energy purchased at stations (kWh)
- T: service start time (s)
- D: charging duration (s)
- LAT: lateness slack (s)
- ZET: SoC shortfall slack (kWh)

### (c) Constraints
- SoC propagation: `y[i+1] = y[i] + z[i] - e[i]` (equality)
- Charging duration: `D[i] = z[i] * 3600 / power_kw` for stations
- Time propagation: `t[i] + s[i] + D[i] + tau[i] ≤ t[i+1]` (inequality, waiting is free)
- Time windows: `t[i] ≥ tw_start`; `t[i] - lat[i] ≤ tw_end`
- SoC bounds: `-y[i] - zet[i] ≤ -soc_min` (elastic); `y[i] + z[i] ≤ soc_max`
- End-of-route: `-y[N-1] - zet[N-1] ≤ -soc_end`
- Variable bounds: `y[0] = soc_init` (fixed); `y[i] ≥ -capacity` (negative allowed for elastic slack); `z[i] = 0` for non-stations

### (d) Objective
```
min Σ_{stations} (price + degradation) * z[i] + time_weight * t[N-1]
    + penalty_late * Σ lat[i] + penalty_soc * Σ zet[i]
```

### (e) Elastic slacks
- `zet[i]` for SoC shortfall — allows y[i] to go below soc_min at a penalty cost
- `lat[i]` for TW violation — allows t[i] to exceed tw_end at a penalty cost
- These ensure the LP always returns a finite cost, even for infeasible routes

### (f) Dual prices
Extracted from HiGHS inequality marginals. Flipped in sign so larger values mean "energy more valuable here". At the final node, dual is the max of the SoC floor dual and the end-of-route reserve dual (degeneracy handling).

### (g) Surprises
- **The LP solver is NOT called anywhere in the GA loop.** It's only imported in `src/evrp/viz/viewer.py:24`. The GA uses `evaluate_route()` (T0 greedy evaluator) and Split for all fitness evaluation. The LP solver (T1) is reachable only through tests, the viz viewer, and the M4 gate (standalone scripts).
- **`solve_charging_pwl` (SOS2 MILP)** is implemented but also not called in the GA loop. Only reachable from `lp_charging.py:526` (its own `__main__` demo) and viz/viewer.py.
- **The LP's CostWeights uses default values** (time=0.05, degradation=0.5, penalty_late=1.0, penalty_soc=500.0) when no weights are passed. These are defined in `optimise/types.py:68–73`.

---

## 14. Energy models

### (a) File and line range
`src/evrp/model/energy.py:44–165`

### (b) ConstantRateModel
```
e_ij = rate_kwh_per_km * distance_m / 1000.0
```
Default rate = 0.15 kWh/km. Payload and temperature ignored.

### (c) AbstractUnitRateModel
```
e_ij = rate * distance_m
```
For dimensionless benchmark instances. Default rate = 1.0. No unit conversion.

### (d) PhysicsModel
```
v = distance / duration
m = mass_curb + payload
F_roll = m * g * C_r * cos(θ)
F_grade = m * g * sin(θ)
F_aero = 0.5 * ρ_air * A_f * C_d * v²
F_total = F_roll + F_grade + F_aero
E_wheel = F_total * distance
if E_wheel >= 0: E_batt = E_wheel / (η_dt * η_inv)
else: recovered = -E_wheel * η_regen * η_dt * η_inv
      E_batt = -min(recovered, regen_cap)
E_aux = (P_aux + P_hvac) * duration
e_ij = (E_batt + E_aux) / 3.6e6
```
Regen cap: `regen_power_max_kw * 1000 * duration_s` (prevents free energy generation downhill).
Grade clamped to ±12%.

### (e) Surprises
- **PhysicsModel params come from VehicleParams dataclass** (line 45), which has hard-coded defaults matching docs/03 §3.4. These are NOT loaded from config — the VehicleConfig in config.py has matching fields but they're only used in TopLevelConfig, never passed to PhysicsModel.
- **`calibrate_constant_rate()`** exists but is never called in the GA pipeline. It's a standalone utility.
- **HVAC load uses ambient temperature** from `instance.temperature_c` (evaluator.py:129-133), with a fallback of 22.0°C if absent.

---

## 15. RNG streams and determinism

### (a) File and line range
`src/evrp/rng.py:10–20`
`src/evrp/ga/engine.py:30–33` (duplicate implementation)

### (b) Stream derivation
```
payload = f"{seed}:{stream}:{index}".encode()
digest = SHA256(payload)
seed_value = int(digest[0:16], 16)
rng = numpy.random.default_rng(seed_value)
```

### (c) Streams used in engine.py
- `"nn_init"`: nearest-neighbour seeds (line 195)
- `"init"`: random initial population (line 199)
- `"select"`: parent selection (lines 227-228)
- `"crossover"`: crossover + LS probability (lines 232, 259)
- `"force_mut"`: forced mutation when parents identical (line 244)
- `"mutation"`: normal mutation (line 248)
- `"restart_perturb"`: restart diversification (line 445)

### (d) Parameters
- `seed`: from GAConfig, default=42
- Stream names are hardcoded strings

### (e) Surprises
- **The RNG derivation function is duplicated.** `rng.py:10-20` defines `make_rng()`. `engine.py:30-33` defines `_rng()` with identical logic. They are separate functions — a maintenance risk if one is changed and the other is not.
- **Separate RNG streams for select, crossover, and mutation** ensure that the RNG state consumed by one operation doesn't affect the next. This is correct and avoids cross-contamination.
- **Determinism is guaranteed** as long as the same seed, same stream names, and same invocation order are maintained. The only source of non-determinism would be operations that depend on external state (e.g., OSRM network availability) — but within the GA loop itself, it's fully deterministic.

---

## 16. Termination and wall-clock budget

### (a) File and line range
`src/evrp/ga/engine.py:222`

### (b) Termination condition
```python
while generation < max_generations and (time.perf_counter() - t_ga_start) < budget:
```
Two conditions, AND: both must be satisfied. The wall-clock budget is the primary budget; `max_generations` is a safety ceiling.

### (c) Stall detection
`gens_no_improve` counts generations since the best cost improved. When `gens_no_improve >= restart_threshold` (default 2000), a restart is triggered (line 347).

### (d) Parameters
- `budget_seconds`: from GAConfig, default=60.0
- `max_generations`: from GAConfig, default=100000
- `restart_threshold`: from GAConfig, default=2000

### (e) Surprises
- Both conditions use `and` — the GA stops when **either** the wall-clock budget is exhausted **or** the generation ceiling is hit. The docs/04 §4.8 says "wall-clock budget (primary)" but the code treats them equally (both must be satisfied).
- The stall counter (`gens_no_improve`) is NOT part of the while-loop termination condition — it triggers a restart, not a stop. The GA will run until `budget` or `max_generations` regardless of stalling.

---

## Specific questions answered

### Which cost coefficient does the fitness ACTUALLY read at runtime?
**`GAConfig.c_vehicle = 1000.0`** (from `configs/ga.yaml` or default). The `cost.vehicle: 100.0` in `configs/default.yaml` is **dead code** — it lives in `TopLevelConfig.cost` but is never read by the GA engine. The GA reads `GAConfig` only. The fitness formula uses `c_vehicle * n_vehicles` + raw distance + raw energy + raw time + omega-weighted penalties. No `c_distance`, `c_energy`, or `c_time` coefficients are applied.

Live verification: `python3 -c "from evrp.config import GAConfig; gc = GAConfig(...); print(gc.c_vehicle)"` → 1000.0.

### Is local search scored on the same objective as the GA fitness?
**Yes, after fix (2026-08-13).** Both the LS final cost and the Individual.cost now use the shared `compute_routes_cost()` formula: `c_vehicle * n_routes + distance + energy + time + omega-weighted penalties`. The move-selection deltas within LS operators remain a fast distance-based approximation (`delta_dist + c_vehicle * delta_routes`), which is intentional — it ranks neighbours of one solution, not the final cost.

### Does duplicate rejection compare chromosomes or decoded solutions?
**Chromosomes** (gene permutations). `self._seen` stores `tuple(ind.chromosome.genes)` (population.py:137-138). Decoded routes are NOT compared. The `distinct_decoded_solutions()` function exists but is only used for diagnostics, not for duplicate rejection.

### Where is relaxed Split used, and is strict mode the default?
**Strict mode is the default everywhere.** Relaxed Split is used only when `use_subpops_and_adaptive=True` in GAConfig (engine.py:166: `relaxed = use_subpops`). This flag defaults to False in both ga.yaml and GAConfig. When relaxed, TW violations add a penalty to arc cost instead of breaking the arc. Capacity and SoC hard-floors remain strict in both modes.

### Is the LP charging solver called anywhere in the GA loop?
**No.** The LP solver (`solve_charging_lp`, `solve_charging_pwl`) is imported only in `src/evrp/viz/viewer.py:24`. It is NOT called in engine.py, split.py, evaluator.py, or any GA-related file. The GA uses the T0 greedy evaluator (`evaluate_route`) exclusively. The LP solver is reachable through tests, the viz viewer, and standalone scripts — but not the GA loop.

### Are cached local-search routes read back by the fitness function, or recomputed?
**Read back directly.** `Individual.cost` returns `self.cached_routes_cost` when set. As of 2026-08-13, this cost is computed by the shared `compute_routes_cost()` function — identical formula to the non-cached path: `c_vehicle * n_routes + distance + energy + time + omega-weighted penalties`. Both paths now use the same formula. Before this fix, the cached path used `distance + c_vehicle * n_routes` (dropping energy, time, penalties).

### Outstanding: missing c_distance / c_energy / c_time coefficients

The docs/04 formula specifies weighted coefficients (`c^d * D`, `c^e * E`, `c^t * T`). The code uses raw distance, energy, and time without any weighting. The `cost.distance`, `cost.energy`, `cost.time` values in `configs/default.yaml` are **dead in the GA loop**. This is a **separate change** from the cached cost fix — it would affect the GA's preference for faster vs shorter routes. Noted as outstanding per user request.

### SoC penalty demonstration — not reproducible on benchmark instances

The cached cost fix was originally motivated by the need to show cached-cost hiding on infeasible solutions with SoC penalties. All benchmark instances (Solomon, Schneider) have `soc_min_frac=0.0`, which means no SoC violations are ever reported — the evaluator never records a shortfall. The cached-vs-full formula discrepancy is real on instances where `soc_min_frac > 0.0` (e.g., Bengaluru instances with `soc_min_frac=0.10`). On standard benchmarks, the cached formula discrepancy was solely the time term (distance + energy were zero). The fix corrects the formula on all instances regardless.
