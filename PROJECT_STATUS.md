# Project Status

> Development log of milestones 5 and 6, kept for reference. For the current state see the
> [README](README.md) and [docs/10_results.md](docs/10_results.md).

## Milestone 5 (committed `0413701`) — GA core

Plain memetic GA with OX crossover, swap/or-opt/inversion mutations, Prins Split,
NN seeding, duplicate rejection, cost-weighted fitness (`c_vehicle * n_veh +
distance + energy + time + penalties`).

**C101 results (60s, 5 seeds):** 14.0 ± 0.8 vehicles, mean distance gap 87.7%.
All feasible. No population collapse (65/65 distinct throughout).

**Defects fixed:**
1. Fitness ignored vehicle count and all cost weights → now uses `c_vehicle * n_veh + raw distance + energy + time + omega-weighted penalties`
2. Population entirely random → 25% NN-seeded
3. No duplicate rejection → `_seen` set tracks gene tuples, rejects clones
4. Final cost calculation ignored vehicle count → now uses same formula as fitness

## Milestone 6 (working tree) — Local search, biased fitness, adaptive penalties

**Files changed:** 6 source (870 lines), 2 test (8 + 120 lines), 1 config, 1 script.

**Changes:**
- `engine.py` — Full GA loop with wall-clock termination, stall detection, adaptive
  penalties, biased fitness, two sub-populations, relaxed Split, diversity snapshots.
- `local_search.py` — Four first-improvement operators (relocate, swap, 2-opt, 2-opt*),
  granular neighbourhoods (gamma=20), shared cost function (`compute_routes_cost`).
- `population.py` — `BiasedFitnessPopulation` with feasible/infeasible pools, broken-pairs
  distance for diversity ranking, global survivor removal.
- `evaluator.py` — Added `compute_routes_cost()`: single authoritative cost function used
  by both the GA engine and local search. Fixed cached-vs-full formula mismatch (the cached
  path previously dropped energy, time, and penalties).
- `split.py` — Relaxed mode: TW violations add penalty to arc cost instead of breaking the
  arc. Only active when `use_subpops_and_adaptive=True`.
- `config.py` — Added `c_vehicle`, `nn_seed_fraction`, `use_local_search`, `p_ls`,
  `ls_max_evals`, `use_biased_fitness`, `n_elite`, `n_close`, `use_subpops_and_adaptive`,
  `target_feasible_frac`, `omega_cap`, `omega_tw`, `omega_soc`, `omega_min`, `omega_max`,
  `penalty_adapt_interval` to `GAConfig`.
- `tests/test_cost_consistency.py` — 5 regression tests for cost formula consistency.
- `scripts/run_ablation.py` — 4-config ablation runner (baseline/ls/bf/ap x N seeds),
  parquet output, per-seed detail tables.

**Defect 5 (fixed): Two cost formulas ranked one population.** Cached routes from local
search returned `distance + c_vehicle * n_routes` only, excluding energy/time/penalties.
Non-cached routes used the full formula. Both paths now call `compute_routes_cost()`.
Impact: +bf gap 43% → 50% (within 1σ), +ap gap 54% → 46% (better). Baseline and +ls:
unchanged — cached uniformly before and after, so the bias was applied evenly.

**M6 Ablation — C101, 60s, 5 seeds** (`results/ablation_m6.parquet`)

| Config | vehicles | gap | evals/sec | ls_time_share | generations |
|--------|----------|-----|-----------|---------------|-------------|
| baseline | 13.8 ± 1.1 | 100.0 ± 45.1 | 811 | 0.00 | 1218 ± 29 |
| +ls | 13.0 ± 0.7 | 39.9 ± 7.2 | 135 | 0.81 | 182 ± 4 |
| +bf | 13.4 ± 0.9 | 49.8 ± 13.9 | 118 | 0.67 | 159 ± 3 |
| +ap | 13.8 ± 1.3 | 47.4 ± 14.0 | 120 | 0.60 | 163 ± 11 |

Local search halves the distance gap (100% → 40%) and halves its variance. Biased fitness
and adaptive penalties show no effect distinguishable from seed noise at this budget on
this instance. These mechanisms are not harmful; they are deferred to the Schneider energy
instances where TW and capacity constraints bind more tightly.

**Previous ablation tables in any document are superseded by this table.**

**Defect 6 (outstanding): GA fitness omits c_distance / c_energy / c_time coefficients.**
docs/04 §4.6 specifies `c^d * D + c^e * E + c^t * T + c^v * |K| + penalties`. The code
uses raw distance, energy, and time with no weighting. `cost.distance`, `cost.energy`,
`cost.time` from config are dead in the GA loop. Separate change — requires measuring the
effect on results before committing.

**GA audit** (`docs/09_ga_code_audit.md`) — 16 mechanisms traced end-to-end, parameters
verified against config, formulas checked against docs/04, empirical verification of cost
ranking, LS improvement rate (1,643 improvements on C101), LP solver not called in GA
loop, SoC penalty hiding not reproducible on benchmark instances (soc_min_frac=0.0).

## Milestone 7 — Station insertion, LP charging (T1), SOS2 MILP (T2)

Not yet implemented. Station corridor table exists (`station_insertion.py`) but not wired
into the GA loop. LP solver (`lp_charging.py`) tested standalone but not called by Split
or the GA engine.

## Milestone 8 — Dynamic layer

Not yet implemented. Poisson simulator, fleet state management, rolling-horizon repair
planned.

## Milestone 9 — c_distance / c_energy / c_time integration, energy-constrained
benchmarks, real instance evaluation

Outstanding work from M6 defects and future milestones.

## Key files

| File | Purpose |
|------|---------|
| `src/evrp/ga/engine.py` | Main GA loop, termination, adaptive penalties |
| `src/evrp/ga/population.py` | BiFitnessPopulation, Individual, biased fitness, BPD |
| `src/evrp/ga/operators.py` | OX crossover, swap/or-opt/inversion mutations |
| `src/evrp/ga/local_search.py` | First-improvement LS operators |
| `src/evrp/ga/neighbourhood.py` | Granular neighbourhood lists |
| `src/evrp/optimise/split.py` | Prins Split (strict/relaxed) |
| `src/evrp/optimise/evaluator.py` | T0 greedy evaluator, `compute_routes_cost()` |
| `src/evrp/optimise/lp_charging.py` | LP solver (T1), SOS2 MILP (T2) — standalone only |
| `src/evrp/model/energy.py` | ConstantRateModel, PhysicsModel |
| `src/evrp/config.py` | GAConfig, CostConfig, TopLevelConfig |
| `scripts/run_static.py` | Static instance runner |
| `scripts/run_e2.py`, `run_e3.py`, `run_e4.py`, `run_e5.py` | Experiments of docs/08, one YAML each |
| `scripts/run_ablation.py` | M6 ablation: 4 configs x N seeds |
| `tests/test_milestone5.py` | GA core tests (chromosome, operators, engine) |
| `tests/test_cost_consistency.py` | Cost formula consistency regression tests |
| `tests/test_split.py` | Prins Split tests |
| `tests/test_lp_charging.py` | LP solver tests |
| `docs/09_ga_code_audit.md` | Full 16-mechanism audit report |
| `configs/ga.yaml` | GA-specific parameters |
| `configs/default.yaml` | Default vehicle, cost, solver, GA, simulator params |
| `results/ablation_m6.parquet` | M6 ablation data (5 seeds) |
