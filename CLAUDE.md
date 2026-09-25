# EVRP-Dynamic — project instructions

Research codebase for a dissertation on the **Dynamic Electric Vehicle Routing Problem
with Time Windows and Partial Recharging**. Solved with a memetic GA (routing) layered
over an LP (charging), driven by a Poisson disruption simulator with rolling-horizon
repair.

**The design is already specified in `docs/`. Do not invent architecture.** If something
in `docs/` is wrong or underspecified, say so and propose a change — do not silently
deviate.

## Read before you write

| Working on | Read first |
|---|---|
| Anything at all | `docs/02_system_architecture.md` |
| Models, LP, MILP, energy physics | `docs/03_mathematical_model.md` |
| GA, Split, operators, local search | `docs/04_algorithm_design.md` |
| Simulator, fleet state, re-optimisation | `docs/05_dynamic_layer.md` |
| Data fetching, APIs, instance building | `docs/06_data_and_apis.md` |
| Where a file belongs, what's next | `docs/07_implementation_plan.md` |
| KPIs, experiment scripts, stats | `docs/08_experiments_evaluation.md` |

`code/lp_charging.py` and `code/energy_model.py` are **already written and tested**.
Port them into `src/evrp/` rather than rewriting. They contain two subtle fixes that are
easy to lose: state of charge must be allowed to go negative internally so elastic slacks
work, and the CC-CV charging model needs SOS2 binaries (see `docs/03` §3.5).

## Commands

```bash
pip install -e ".[perf,viz,data]"   # first-time setup
pytest -q                            # full suite
pytest tests/test_lp_charging.py -q
ruff check src tests                 # lint
python scripts/run_static.py --config configs/experiment/<name>.yaml
python scripts/run_dynamic.py  --config configs/experiment/<name>.yaml
```

## Non-negotiable conventions

- **Nothing hardcoded.** Every parameter lives in a YAML file under `configs/`. If you
  need a new constant, add it to a config and load it.
- **`CostBreakdown`, never a bare float.** Cost is always returned with its distance,
  energy, time, vehicle and penalty components separated. Results tables need them.
- **Explicit seeds.** No bare `random.seed()` or global RNG. Pass a
  `numpy.random.Generator` down; seed per individual, not per process. Parallel workers
  that share a global RNG destroy reproducibility.
- **Wall-clock budgets, not generation counts,** for all termination conditions.
- **Parquet for results**, not CSV. Write to `results/`.
- **Type hints and dataclasses** throughout. `from __future__ import annotations`.
- Raw API responses under `data/raw/` are **immutable and date-stamped**. Never
  overwrite one; fail loudly instead.

## Working style

- Propose a plan before implementing anything that spans more than one file.
- Write the test before the implementation for anything numerical (LP, energy model,
  Split, invariants). Tests come from the gate conditions in `docs/07` §7.3.
- One milestone per session. Stop at the gate, report whether it passed, and wait.
- Do not add features that are on the out-of-scope list in `docs/01` §1.3
  (multi-depot, split deliveries, V2G, heterogeneous fleet, driver-hours rules).
- Prefer 200 lines of clear code over a clever abstraction. This code is read by
  examiners, not shipped to production.
- If a benchmark result looks too good, assume a bug and check the invariants in
  `docs/05` §5.7 before celebrating.

## Known traps (these have already bitten us)

- Bounding SoC below at zero makes the LP return plain "infeasible" and starves the GA of
  gradient. It must be able to go negative, with the shortfall absorbed by slack.
- A concave CC-CV charging curve is **not** LP-representable — charging time is a
  difference of convex functions. Use the SOS2 formulation. If a "nonlinear" charging
  model reports *shorter* times than the constant-power model, it is wrong.
- Regenerative braking without a power cap lets the optimiser route downhill to
  "generate" energy. Cap it.
- Time-of-use pricing depends on arrival time, which depends on charging duration, which
  is a variable. That is bilinear. Use the fixed-point iteration in `docs/03` §3.6.
- Big-M values must be tightened per-arc. `M = 1e6` will stop the MILP ever closing.
- Comparing a physics energy model against an uncalibrated constant-rate model measures
  calibration error, not model fidelity. Calibrate first.
- `power_kw` turns kWh into *hours*; `duration_s` on real instances is seconds. Every
  charging-time site multiplies by `Instance.time_units_per_hour` (metadata key, 3600
  on Bengaluru instances, default 1.0 = the dimensionless benchmark convention). Before
  2026-09-25 real instances charged in ~1/3600 of the true time — results on Bengaluru
  instances from before then assumed near-instant charging.
- Dynamic runs must advance the fleet (`evrp.dynamic.rolling.advance_fleet`) before each
  re-plan. Before 2026-09-25 nothing did, so every re-plan (live dashboard *and*
  `run_dynamic` / E4) restarted each vehicle's whole route from the depot at t=0,
  already-served customers included. Dynamic results from before then are invalid.
- The Bengaluru instance never charges at 25 kWh (routes are payload-capped at ~50 km).
  `bengaluru_n100_seed42_cap5` (5 kWh, `scripts/make_battery_variant.py`) is the demo
  instance that exercises charging.

## Deferred feature ideas (not started, not scheduled)

- **Hard fleet-size cap (limited-fleet scenario).** Today `Split`
  (`src/evrp/optimise/split.py`) is unconstrained-fleet: the DP's number of
  segments (=vehicles) is a free variable, only discouraged via the soft
  `c_vehicle` cost — there is no `max_vehicles` anywhere in the codebase, so a
  "customer only has N vehicles available" scenario cannot currently be
  expressed, soft or hard. Not on the out-of-scope list in `docs/01` §1.3; the
  documented MILP in `docs/03` already frames the fleet as a bounded index set
  `K`, so this is a real gap in the heuristic layer, not a deliberate
  exclusion. Fix sketched (not yet implemented): extend `Split`'s DP from
  `dist_table[j]` to `dist_table[k][j]` (cost using *exactly* `k` segments,
  `O(n²·K)`), take the best `k ≤ K` at the end; if `K` vehicles genuinely can't
  cover every customer, follow the project's elastic-slack convention
  (penalize unserved customers, don't hard-fail) rather than rejecting the
  individual outright; thread `max_vehicles` through `GAConfig` → `engine.py`
  → every `prins_split` call site; add a regression test asserting the GA
  respects a cap set below the unconstrained optimum's vehicle count.
  Deliberately deferred — revisit when asked. Note (2026-09-25): on
  `bengaluru_n100_seed42` the fleet is bound by **payload**, not by this
  missing cap: 7,982 kg of demand on 600 kg single-trip vans needs ≥14
  vans, so a cap at the instance's 5 vehicles just leaves ~65 customers
  unserved. A cap will not by itself make vans charge there.

## Resolved scope decisions (for the record)

- **P2-P4 rolling-horizon scope is a decomposed approximation, not a joint
  multi-vehicle solve.** docs/05 §5.5's pseudocode builds one `SubInstance`
  spanning several vehicles, each with its own current position/SoC/time,
  and solves it jointly — but `Split` only knows how to divide one giant
  tour into interchangeable, identical-start segments; giving a segment a
  vehicle identity with its own start conditions is a per-vehicle
  heterogeneous-fleet extension, which is explicitly out of scope
  (`docs/01` §1.3). Explicit user decision (2026-08-25): approximate
  P2-P4 instead as (1) one greedy cheapest-insertion rebalance of the
  scoped vehicles' pooled customers across those same vehicles, using real
  distances only, then (2) an independent single-vehicle GA re-solve per
  vehicle (the same P1 mechanism, budget split evenly across the scope),
  then (3) one joint accept/reject test over the whole scope's total cost
  and churn — a rejected replan leaves every vehicle's plan untouched.
  Implemented in `src/evrp/dynamic/reoptimise.py::_reoptimise_multi`. This
  is a real approximation: customers can only move vehicle-to-vehicle in
  the initial rebalance, never mid-GA. State this limitation plainly in
  the thesis rather than presenting P2-P4 results as a joint optimum.
