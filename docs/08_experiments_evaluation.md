# 08 — Experiments & Evaluation

Results so far: [10_results.md](10_results.md).

---

## 8.1 KPIs — log all of these, every run, to parquet

**Solution quality**

| KPI | Unit | Notes |
|---|---|---|
| Total cost | ₹ | And every component separately |
| Total distance | km | |
| Total energy consumed | kWh | Traction + aux, net of regen |
| Total energy purchased | kWh | ≠ consumed, because of initial SoC and end SoC |
| Charging cost | ₹ | The LP's objective contribution |
| Number of charging stops | count | Per route and total |
| Total charging time | min | |
| Number of vehicles used | count | |
| Makespan | h | Time last vehicle returns |
| Gap to best-known | % | Benchmark instances only |

**Feasibility & service**

| KPI | Unit |
|---|---|
| Time-window violations | count, total seconds late |
| Customers served / rejected / unserved | count |
| Stranding events (SoC exhausted, no reachable station) | count |
| Mean SoC at route end | % |
| Minimum SoC across fleet | % |

**Dynamic-specific**

| KPI | Unit |
|---|---|
| Re-optimisation latency | ms, per event: mean / p50 / p95 / max |
| Re-optimisations accepted vs. rejected | count |
| `churn_assign`, `churn_seq`, `churn_time` | §05.6 |
| Response time to new request (arrival → committed) | min |
| Cost degradation vs. clairvoyant offline optimum | % |

**Computational**

| KPI |
|---|
| Wall-clock time, GA generations, evaluations |
| LP solves at each tier (T0/T1/T2), cache hit rate |
| Time split: evaluation / local search / LP / overhead |

The **clairvoyant offline optimum** deserves explanation: solve the full instance
*after the fact*, knowing all dynamic requests and disruptions from the start. This is
the lower bound on any online policy. Reporting `cost_online / cost_clairvoyant` is
called the *value of information* or *competitive ratio* and it's a much more meaningful
number than raw cost. Almost no student project computes it. Compute it.

---

## 8.2 Experiment grid

### E1 — Parameter tuning
- **Method:** irace, budget 5000 runs, on a *training* subset of instances
- **Output:** frozen configuration used everywhere after week 9
- **Critical:** tune on instances you do **not** report results on. Tuning and testing on
  the same instances is the single most common methodological error in metaheuristic
  papers and a reviewer will catch it.

### E2 — Validation against literature (static)
- Instances: Schneider small (36) + large (56)
- Report: gap to best-known, per class (C / R / RC), 30 seeds each
- Also: exact MILP on the 5- and 10-customer instances; report optimality gap and proof
  time
- **This table is your credibility.** Everything else is unbelievable without it.

### E3 — RQ1: Does the LP layer help?
Ablation, 4 configurations × 30 seeds × all large instances:

| Config | Charging decision |
|---|---|
| A0 | Full recharge always (Schneider 2014 assumption) |
| A1 | Greedy: charge only what's needed to reach next node |
| A2 | Greedy + cheapest-station preference |
| A3 | **LP-optimal partial recharging** (yours) |

Report: total cost, charging cost, charging time, and **runtime**. The expected story is
"A3 improves charging cost by X% at a Y× runtime penalty, and the T0/T1/T2 cascade
recovers most of Y."

### E4 — RQ2: Re-optimisation scope × disruption intensity
The main dynamic experiment. Full factorial:

- **Scope policy**: P0-INSERT, P1-LOCAL, P2-NEIGHBOUR(k=2), P3-REGION, P4-FULL
- **Disruption intensity**: Low / Medium / High (§05.2 table)
- **Degree of dynamism**: 0.0, 0.1, 0.25, 0.5
- **Seeds**: 30, with common random numbers across policies

5 × 3 × 4 × 30 = **1800 runs**. At 10 min each that's 300 core-hours — feasible on a
16-core machine over a weekend. Budget for it.

Primary response variables: total cost, p95 latency, `churn_time`, rejected requests.

Expected result (and a nice one): P1 is near-optimal at low disruption, P2/P3 pull ahead
as intensity rises, P4 never justifies its latency. If that's what you find, you have a
clean, defensible recommendation.

### E5 — RQ3: Energy model fidelity
- Configurations: `ConstantRate(0.15 kWh/km)` vs. `Physics(flat terrain)` vs.
  `Physics(real elevation)` vs. `Physics(real elevation + real temperature)`
- Instances: Bengaluru real instances (needs real elevation — benchmark instances have
  none)
- Report: how much do routes *differ* (broken-pairs distance between solutions), and
  what is the *realised* energy cost of a route optimised under the naive model when
  evaluated under the physics model? That second number is the punchline: "planning with
  a constant-rate model under-estimates energy by X% and causes Y stranding events per
  100 routes."

### E6 — Stability trade-off
Sweep `κ_stab ∈ {0, 1, 10, 100, 1000}` under medium disruption. Plot cost vs.
`churn_time` as a Pareto front. One figure, high impact.

### E7 — Time budget sensitivity
Sweep `τ_budget ∈ {0.25, 0.5, 1, 2, 5, 10} s`. Plot cost vs. budget. Shows deployability.

### E8 — Real-world case study
The Bengaluru instance, one full day, animated map replay, narrative walkthrough of two
or three disruptions and how the system responded. This is what makes the viva
memorable and what goes in your presentation.

---

## 8.3 Statistical protocol

**Never report a single run.** 30 seeds minimum per configuration.

**Reporting format** for every comparison table: `mean ± std (best)`, plus median.

**Tests:**

| Situation | Test |
|---|---|
| Two algorithms, same instances (paired) | **Wilcoxon signed-rank** |
| >2 algorithms, same instances | **Friedman test**, then **Nemenyi** post-hoc |
| Effect size | **Vargha–Delaney Â₁₂** (report alongside p-values) |
| Multiple comparisons | Holm–Bonferroni correction |

Use non-parametric tests. Metaheuristic result distributions are not normal, and a
reviewer who sees a t-test on 30 GA runs will assume you don't know that.

**Report Â₁₂, not just p.** With 30 seeds you can get `p < 0.001` on a 0.2% difference
that nobody cares about. Â₁₂ tells you whether the difference matters:
`0.5` = no effect, `>0.71` = large.

**Convergence plots:** best-so-far cost vs. wall-clock time, median across seeds with
IQR band. Log-scale x-axis. One per instance class.

---

## 8.4 Baselines you must include

| Baseline | Purpose |
|---|---|
| Exact MILP (Gurobi, ≤15 customers) | Proves correctness, gives true optimality gaps |
| Best-known from literature | Positions you against the field |
| Nearest-neighbour + station insertion | Trivial lower bar; shows the GA earns its keep |
| Google OR-Tools routing | "Off-the-shelf industrial solver" comparison — very persuasive |
| Clairvoyant offline optimum | Upper bound on any online policy (§08.1) |
| ALNS (optional, week 10+) | Pre-empts the obvious criticism |
| Random restart hill-climbing | Shows the *population* contributes, not just the local search |

That last one is underrated. If a simple multi-start local search matches your GA, your
GA isn't doing anything — better to discover that yourself than have an examiner ask.

---

## 8.5 Figure list (target: 12–15 for the thesis)

1. System architecture diagram (from §02.1)
2. Real Bengaluru instance map: depot, customers, real charging stations
3. Energy model comparison: kWh/km vs. gradient, for three payloads
4. Piecewise-linear charging curve vs. true CC-CV curve
5. GA convergence: best-so-far vs. time, by instance class
6. Gap to best-known: box plots by instance class (E2)
7. Charging strategy ablation: cost breakdown stacked bars (E3)
8. Scope policy × disruption intensity: heatmap of mean cost (E4)
9. Re-optimisation latency: violin plots per policy (E4)
10. Cost vs. churn Pareto front (E6)
11. Cost vs. time budget curve (E7)
12. SoC profile over time for one vehicle, annotated with charging stops and one
    disruption — **this is the single best figure for explaining your project**
13. Map animation stills: before/after a breakdown
14. Critical-difference diagram from the Friedman/Nemenyi test
15. Realised vs. planned energy under naive vs. physics model (E5)

Figure 12 is worth extra effort. A time-series showing state of charge dropping, a
charging stop bringing it back up, a station outage firing, and the re-planned trajectory
diverging — that one image communicates the entire project.

---

## 8.6 Thesis chapter mapping

| Chapter | Content | Source doc |
|---|---|---|
| 1 Introduction | Motivation, EV logistics context, RQs | §01.7 |
| 2 Literature Review | E-VRP, dynamic VRP, GA for routing, charging models | §01.6 |
| 3 Problem Definition | Formal statement, assumptions, notation | §01, §03.1 |
| 4 Mathematical Model | MILP, LP decomposition, energy physics, charging curve | §03 |
| 5 Solution Method | GA design, Split, operators, LP integration, duals | §04 |
| 6 Dynamic Framework | Simulator, state management, rolling horizon, policies | §05 |
| 7 Experimental Setup | Data sources, instances, parameters, protocol | §06, §08.1–8.3 |
| 8 Results | E2–E7 | §08.2 |
| 9 Case Study | Bengaluru, E8 | §08.2 |
| 10 Conclusions | Findings per RQ, limitations, future work | — |

**Write chapters 3 and 4 in weeks 3–4**, not at the end. They're the parts that clarify
your own thinking, and writing them early catches modelling errors before you've built on
top of them.

---

## 8.7 Limitations to state proactively

Examiners find these anyway. Stating them yourself converts a weakness into evidence of
critical thinking.

- Charging-station queueing is approximated by a waiting-time distribution rather than
  simulated as a coupled queueing system; under high fleet density this under-estimates
  delay.
- Travel times are deterministic between disruption events; real traffic is continuously
  stochastic.
- The GA is not competitive with state-of-the-art ALNS/HGS on pure static E-VRPTW; the
  contribution is the LP decomposition and the dynamic framework, not raw static
  performance.
- The battery degradation term is a linear throughput proxy and ignores calendar ageing,
  temperature effects on ageing, and depth-of-discharge nonlinearity.
- Energy consumption is calibrated from published vehicle parameters, not measured
  telemetry; absolute kWh figures should be read as indicative.
- The fixed-point treatment of time-of-use tariffs is a heuristic; §03.6's experiment
  quantifies but does not eliminate the gap to the exact MILP treatment.
- Real charging-station data has incomplete power ratings; imputation affects a reported
  fraction of stations.
- Single-city case study; generalisation to other topographies and tariff structures is
  untested.
