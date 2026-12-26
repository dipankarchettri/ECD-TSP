# 07 — Implementation Plan

---

## 7.1 Repository layout

```
evrp-dynamic/
├── README.md
├── pyproject.toml
├── configs/
│   ├── default.yaml              # all parameters — nothing hardcoded
│   ├── vehicle/ace_ev.yaml
│   ├── tariff/bescom_tod.yaml
│   ├── experiment/e1_ga_tuning.yaml
│   └── experiment/e4_scope_policy.yaml
├── src/evrp/
│   ├── domain/
│   │   ├── entities.py           # Customer, Station, Vehicle, Arc
│   │   ├── solution.py           # Route, Solution, CostBreakdown
│   │   └── state.py              # FleetState, executed/committed/planned
│   ├── data/
│   │   ├── osrm.py               # RoutingProvider impl
│   │   ├── ors.py                # RoutingProvider impl (fallback)
│   │   ├── ocm.py                # charging station fetch + parse
│   │   ├── elevation.py
│   │   ├── weather.py
│   │   ├── instance_builder.py
│   │   └── cache.py
│   ├── model/
│   │   ├── energy.py             # ConstantRateModel, PhysicsModel
│   │   ├── charging.py           # piecewise-linear curve
│   │   └── tariff.py
│   ├── optimise/
│   │   ├── lp_charging.py        # ⭐ the LP layer
│   │   ├── milp_exact.py         # baseline, small instances
│   │   ├── evaluator.py          # T0/T1/T2 cascade
│   │   ├── ga/
│   │   │   ├── chromosome.py
│   │   │   ├── split.py
│   │   │   ├── operators.py      # OX, mutations
│   │   │   ├── local_search.py
│   │   │   ├── population.py     # biased fitness, diversity
│   │   │   └── engine.py         # main loop
│   │   ├── station_insertion.py
│   │   └── baselines/
│   │       ├── ortools_baseline.py
│   │       └── alns_baseline.py  # optional, week 10+
│   ├── dynamic/
│   │   ├── events.py             # event types, Poisson/NHPP generators
│   │   ├── simulator.py          # discrete-event clock
│   │   ├── fleet_manager.py      # state, commit, invariant assertions
│   │   └── policies.py           # P0..P4 scope policies
│   ├── analysis/
│   │   ├── kpi.py
│   │   ├── stats.py              # Wilcoxon, Friedman, effect sizes
│   │   └── plots.py
│   └── viz/
│       ├── map_replay.py         # folium animation
│       └── dashboard.py          # superseded by api/ (FastAPI) + frontend/ (React)
├── scripts/
│   ├── build_instance.py
│   ├── run_static.py
│   ├── run_e2.py ... run_e5.py   # experiments of docs/08
│   └── run_experiment.py
├── tests/
│   ├── test_energy.py
│   ├── test_lp_charging.py       # ⭐ against hand-computed cases
│   ├── test_split.py
│   ├── test_invariants.py
│   └── test_determinism.py
├── notebooks/
│   └── 01_data_exploration.ipynb
├── data/                          # gitignored except instances/
└── results/                       # gitignored
```

**Config-driven everything.** Use Hydra or plain YAML + `pydantic`. Every number in your
thesis must be traceable to a config file. When your supervisor asks "what battery
capacity did you use in Table 4.2?", you should be able to point at a file, not grep
through code.

---

## 7.2 Tech stack

| Purpose | Choice | Why |
|---|---|---|
| Language | Python 3.11+ | Ecosystem; speed handled by numpy + Numba where needed |
| LP/MILP | **HiGHS** via `highspy`, Gurobi for exact baseline | Free, fast, no licence server |
| Numerics | numpy, pandas, pyarrow | Parquet for KPI logs, not CSV |
| Hot loops | Numba `@njit` on evaluation / Split | 20–50× on the inner loop; the only place you need it |
| Config | Hydra or pydantic-settings + YAML | Reproducibility |
| Experiments | joblib for parallel seeds; a plain `run_experiment.py` | Don't over-engineer |
| Parameter tuning | `irace` (R) or `optuna` | irace is the OR-community standard and reads better in a thesis |
| Simulation | plain `heapq` | SimPy's abstraction fights you here |
| Stats | scipy.stats, `scikit-posthocs` (Nemenyi) | |
| Plots | matplotlib for the thesis, plotly for exploration | Thesis figures must be vector PDF |
| Maps | folium (static + animated), kepler.gl (wow-factor demo) | |
| Dashboard | FastAPI (`api/`) + React/Vite (`frontend/`) | Replaced Streamlit: the live demo needs a WebSocket stream and separate depot / driver / simulation / research screens |
| Testing | pytest, hypothesis for property tests | |
| Env | `uv` or `venv` + `pyproject.toml`; Docker for OSRM | |

**Do not use DEAP.** It's a fine library but its abstractions don't fit a memetic GA with
a custom evaluator cascade; you'll fight it. Write the GA yourself — it's ~400 lines and
you understand every one of them, which matters in a viva.

`pymoo` is worth it **only** if you go multi-objective (NSGA-II for cost vs. stability vs.
emissions). That's a legitimate extension if you have time.

---

## 7.3 Twelve-week schedule

Adjust to your term length; the *ordering* is the important part.

| Week | Deliverable | Gate — don't proceed until |
|---|---|---|
| **1** | Literature review draft; problem formalised; repo skeleton; OSRM running in Docker | You can compute a 50×50 real distance matrix offline |
| **2** | Data pipeline: OCM stations, elevation, weather, instance builder. First real Bengaluru instance rendered on a folium map | A map showing depot, 100 customers, 21 real stations |
| **3** | Energy model (both variants) + unit tests. Charging curve. Tariff module | `test_energy.py` passes against hand-computed physics |
| **4** | **LP charging solver + tests.** Elastic slacks, duals extracted | LP matches a hand-solved 3-node example to 1e-6 |
| **5** | GA core: encoding, Split, OX, mutation, T0 evaluator. No local search yet | GA solves Solomon C101 (no energy) within 10% |
| **6** | Local search + biased fitness + adaptive penalties. Station insertion | Within 2% on Solomon; within 10% on Schneider small |
| **7** | Exact MILP baseline. Validate GA on Schneider 5/10/15-customer instances | GA finds proven optimum on ≥90% of small instances |
| **8** | **Static results complete.** Full run on Schneider large + Bengaluru | Table of gaps to best-known; first thesis results section written |
| **9** | Parameter tuning (irace). Freeze the configuration | Tuned config committed; no further parameter changes |
| **10** | Disruption simulator + fleet state manager + invariant tests | `λ=0` reproduces static solution exactly (§05.7 check 5) |
| **11** | Rolling horizon: policies P0–P4, warm-start seeding, acceptance test | 2-second re-optimisation demonstrably works |
| **12** | Full dynamic experiment grid, statistical analysis, figures, dashboard | All figures generated by script from parquet logs |

**Buffer weeks 13–14:** writing, ALNS baseline if time permits, viva prep.

**The gate column is the point.** Each is a binary check. If week 5's gate fails, do not
start week 6 — a broken GA foundation contaminates every downstream result and you won't
find the bug in week 11.

---

## 7.4 Build order within the optimiser (this order specifically)

1. `CostBreakdown` and `Solution` dataclasses
2. `ConstantRateModel` energy (trivial, gives you something to test against)
3. T0 greedy evaluator — **no LP yet**
4. Station insertion with min-detour
5. Split
6. GA with OX + swap mutation
7. → **Validate on Solomon.** Stop here until it works.
8. Local search
9. Biased fitness / diversity
10. LP charging solver, wired in as T1
11. `PhysicsModel` energy
12. Duals + dual-guided insertion
13. Exact MILP baseline
14. → **Validate on Schneider small.** Stop here until it works.
15. Simulator, state manager
16. Rolling horizon policies

Steps 7 and 14 are the two hard stops. Most failed projects skipped them.

---

## 7.5 Risk register

| Risk | Likelihood | Impact | Mitigation |
|---|---|---|---|
| GA quality plateaus far above best-known | High | High | Local search + diversity management from week 6, not week 11. Validate on Solomon first (step 7). |
| LP evaluation too slow, experiments infeasible | High | High | T0/T1/T2 cascade (§02.4) designed in from day one; memoise by route hash |
| ToU pricing bilinearity discovered late | Medium | Medium | Already handled — §03.6, fixed-point iteration |
| OCM data sparse / missing power ratings for your city | Medium | Medium | Imputation rule documented; Overpass cross-check; fall back to a synthetic-station variant |
| OSRM build fails / .pbf too large | Low | Medium | Clip with `osmium` to a city bbox; ORS as fallback |
| Regenerative braking produces energy-positive routes | Medium | High | Clamp regen per arc; assertion test that route energy ≥ 0 |
| Dynamic layer silently re-plans executed nodes | Medium | Very High | The invariant assertions in §02.6, on in every run |
| Non-reproducible results (RNG leakage across workers) | High | Very High | Per-individual seeds; `test_determinism.py` in CI |
| Scope creep (multi-depot, heterogeneous fleet, V2G...) | Very High | High | The out-of-scope list in §01.3. Re-read it monthly. |
| Running out of time before dynamic experiments | High | High | Weeks 10–12 are the *contribution*. If behind at week 8, cut the physics energy model, not the dynamic layer. |

The last row deserves emphasis: **the dynamic layer is what makes this project
interesting.** A beautifully-tuned static GA on benchmark instances is a well-trodden
exercise. If you must sacrifice something, sacrifice RQ3 (physics energy model), keep
RQ2 (re-optimisation scope).

---

## 7.6 Reproducibility checklist

Print this and tick it before submission.

- [ ] Every experiment runs from a single command with a config file path
- [ ] All random seeds explicit in configs; no bare `random.seed()` anywhere
- [ ] `test_determinism.py` passes: same seed → identical KPI parquet
- [ ] OSM extract date and OCM fetch date recorded in the instance metadata
- [ ] All figures regenerate from `results/*.parquet` via `scripts/make_figures.py`
- [ ] `requirements.txt` / `pyproject.toml` pins exact versions
- [ ] Generated instances committed to the repo
- [ ] A `RESULTS.md` mapping every thesis table/figure → the script that made it
- [ ] Solver versions (HiGHS, Gurobi) logged in every run's metadata
- [ ] Hardware and core count recorded alongside all runtime numbers
