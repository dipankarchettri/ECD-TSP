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
python scripts/run_e2.py --config configs/experiment/e2_static.yaml   # static benchmark
python scripts/run_e4.py --config configs/experiment/e4_dynamic.yaml  # dynamic policies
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

- Dynamic results from before 2026-12-27 are invalid for a second reason: `P0` appended
  new orders to the end of the nearest route instead of inserting them at the cheapest
  feasible place, and lateness was never costed (docs/05 sec 5.8).
- Until 2026-12-27 only the LP enforced the end reserve (docs/03 eq. 16); the evaluator,
  the compiled kernel and the exact MILP did not, and the MILP also ignored charge bought at
  a last stop before the depot. Bengaluru results from before then came home with too little
  charge. `evaluate_route` continues from the floor after a shortage, so read
  `shortfall_kwh`, never `soc_arrival`, to find one.
- Final figures of a dynamic run come from the vehicles' logs (`evrp.dynamic.kpi`). Never
  re-simulate the final routes: that loses every delay.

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
  Update (2026-12-27): step (1) now judges moves by the plan's true cost
  (windows, charge, load) instead of distance alone; the function is
  `rebalance`. The decomposition itself is unchanged.
- **Fleet-size cap: done** (2026-12-26), as an elastic constraint:
  `GAConfig.max_vehicles` with `unserved_penalty` per customer left out,
  handled by Split's capped DP. On `bengaluru_n100_seed42` the fleet is
  bound by payload (7,982 kg on 600 kg vans needs at least 14), so a cap
  at the instance's 5 vehicles leaves about 65 customers unserved.
