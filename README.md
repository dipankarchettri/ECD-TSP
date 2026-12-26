# Energy-Constrained Dynamic Vehicle Routing for EV Fleets
### GA → LP → Disruption Simulation → Rolling-Horizon Re-optimisation

A complete academic project package: problem definition, architecture, mathematical
model, algorithm specifications, real-data pipeline, implementation plan, and
experiment design.

---

## The 60-second version

You are building a **four-layer system**:

| Layer | Job | Method | Decision type |
|---|---|---|---|
| **L1 Router** | Which vehicle serves whom, in what order, stopping at which stations | Memetic Genetic Algorithm | Combinatorial (discrete) |
| **L2 Charger** | How much energy to buy at each station stop, and when | Linear Program | Continuous |
| **L3 Chaos** | Breakdowns, new orders, station outages, traffic | Poisson discrete-event simulator | Stochastic |
| **L4 Repair** | Fix the plan locally when chaos hits, under a 2-second budget | Rolling horizon + warm-started GA | Combinatorial (small) |

The **key structural insight** that makes this a clean, defensible design:

> Once a route sequence and its station stops are fixed, deciding *how much to charge
> where* is a **Linear Program**. Sequencing is NP-hard; charging is not. So let the GA
> own the discrete decisions and hand the continuous ones to an exact solver.

This decomposition is what elevates the project above "we ran a GA on a VRP."

---

## Read the docs in this order

| # | Document | What it gives you |
|---|---|---|
| 01 | [Problem Definition & Scope](docs/01_problem_definition.md) | Correct academic naming, assumptions, what's in/out of scope, literature anchors |
| 02 | [System Architecture](docs/02_system_architecture.md) | Component diagram, data flow, module contracts, interfaces |
| 03 | [Mathematical Model](docs/03_mathematical_model.md) | Full notation, MILP master model, the LP sub-model, energy physics |
| 04 | [Algorithm Design: GA + LP](docs/04_algorithm_design.md) | Chromosome encoding, operators, fitness, Split, LP integration, duals |
| 05 | [Dynamic Layer](docs/05_dynamic_layer.md) | Event generation, state machine, freeze/commit horizon, repair scopes |
| 06 | [Data & Real APIs](docs/06_data_and_apis.md) | Every free API, exact endpoints, quotas, self-hosting, caching strategy |
| 07 | [Implementation Plan](docs/07_implementation_plan.md) | Repo layout, tech stack, 12-week schedule, risk register |
| 08 | [Experiments & Evaluation](docs/08_experiments_evaluation.md) | KPIs, baselines, ablations, statistical tests, figure list, thesis chapter map |

Reference code lives in [`code/`](code/) — an energy model, a working LP charging
solver, and a script that pulls real charging stations from Open Charge Map.

---

## Quickstart (day 1)

```bash
# 1. Environment
python -m venv .venv && source .venv/bin/activate
pip install -r code/requirements.txt

# 2. Get free API keys (5 minutes, no credit card)
#    - openrouteservice.org/dev/#/signup   -> ORS_API_KEY
#    - openchargemap.org (My Apps)          -> OCM_API_KEY
export ORS_API_KEY=...  OCM_API_KEY=...

# 3. Pull real charging infrastructure for your city
python code/ocm_fetch.py --lat 12.9716 --lon 77.5946 --radius 25 --out data/stations_blr.json

# 4. Sanity-check the LP layer on a toy route
python code/lp_charging.py --demo
```

---

## Run it

```bash
pip install -e ".[dev,data,api]" && npm --prefix frontend ci

scripts/demo.sh start    # dashboard on http://127.0.0.1:8702
scripts/demo.sh share    # the same on a public ngrok URL, behind a password
scripts/demo.sh stop

make check                      # Python tests and lint
npm --prefix frontend test      # dashboard logic
python scripts/run_e4.py --config configs/experiment/e4_dynamic.yaml   # E2 to E5 alike
```

`share` prints the password: `EVRP_PASSWORD` if set, else one it generates and
keeps in `.demo/password`. Setting `EVRP_PASSWORD` protects `start` as well.
Benchmark and city instances (`data/instances/`) are not in git; tests that
need a missing one are skipped.

---

## Three things that will make examiners take this seriously

1. **Elastic LP for graded infeasibility.** Don't let the LP return
   "infeasible" — add slack variables so it returns *how badly* infeasible.
   A GA fed a binary feasible/infeasible signal is blind; one fed a continuous
   violation measure has a gradient to climb. (§04.6)

2. **LP dual prices steer the GA.** The shadow price on each state-of-charge
   constraint tells you the marginal value of a kWh at that point in the route.
   Use it to decide *where* to insert a charging station instead of guessing.
   This is a genuine, publishable contribution for a GA paper. (§04.7)

3. **Plan stability as a first-class objective.** In dynamic routing, a plan that
   is 3% cheaper but reassigns 40% of customers is operationally worthless.
   Measure and penalise churn. Most student projects miss this entirely. (§05.6, §08.3)

4. **Get the nonlinear charging model right.** There is a widely-repeated argument that
   the concave CC-CV curve stays an LP. It doesn't — charging duration is a *difference*
   of convex functions, and any inequality-only formulation is exploitable. §03.5
   explains the trap and gives the correct SOS2 formulation, which costs about 6 binaries
   per charging stop and solves in ~20 ms. Knowing this and saying so is worth more than
   quietly getting it wrong.

---

## What's already built and tested in `code/`

| File | Status |
|---|---|
| `lp_charging.py` | **Working.** Elastic LP with duals, exact SOS2 MILP for CC-CV charging, time-of-use fixed-point iteration. Run `--demo`. Measured: 3.5 ms (LP) / 21 ms (MILP) on a 21-node route. |
| `energy_model.py` | **Working.** Constant-rate and physics models, payload linearisation, regen power cap, calibration helper. |
| `ocm_fetch.py` | **Working.** Open Charge Map pull with filtering, imputation, and provenance metadata. Needs a free API key. |

Everything else — GA, simulator, rolling horizon — is specified in the docs and is yours
to write. That is deliberate: those are the parts that constitute your contribution.

---

## On the GA-vs-ALNS question

You're right that ALNS is the stronger method for E-VRP, and your examiners may
say so. Two moves protect you:

- **Frame it honestly in the thesis.** State that ALNS/HGS dominates the recent
  literature, cite it, and position the GA as the study subject — the research
  question is *"can a population-based method be made competitive when paired with
  an exact continuous sub-solver and a stability-aware rolling horizon?"* not
  *"is GA the best?"*
- **Build a memetic GA, not a textbook GA.** A plain GA on VRP is genuinely weak.
  Add local search (2-opt*, Or-opt, relocate) inside the evaluation loop and a
  diversity-preserving selection scheme, and you land within a few percent of
  best-known on Schneider's benchmarks. §04 specifies exactly this.

If you have spare time in week 10, implementing a bare-bones ALNS as a *baseline*
(not a replacement) turns a weakness into a strength: you can then report
"our memetic GA is within X% of ALNS at Y% of the runtime."
