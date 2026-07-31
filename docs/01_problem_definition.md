# 01 — Problem Definition & Scope

## 1.1 Give it the right name

You called it "Energy-Constrained Dynamic TSP." That's a fine working title but it will
cost you marks in a literature review, because with a *fleet* it isn't a TSP. The
precise name in the literature is:

> **Dynamic Electric Vehicle Routing Problem with Time Windows, Partial Recharging and
> Nonlinear Charging Functions** — D-E-VRPTW-PR-NL.

Use "Energy-Constrained Dynamic TSP" nowhere in the thesis except perhaps as a
parenthetical. Position yourself in the E-VRP family and the reviewer immediately knows
which 40 papers you should have cited.

**Decomposition of the name:**

| Component | Meaning | Why you have it |
|---|---|---|
| Electric VRP | Vehicles have finite battery, must detour to recharge | Core premise |
| Time Windows | Customers have `[earliest, latest]` service windows | Makes the LP non-trivial; standard in benchmarks |
| Partial Recharging | You may charge *any* amount, not just to full | Full-recharge-only is the 2014 assumption; partial is modern and is exactly what your LP decides |
| Nonlinear Charging | Charging power falls as SoC rises (CC-CV curve) | Realism; keeps LP tractable via concave piecewise-linear approximation |
| Dynamic | Information arrives during execution | Your disruption simulator + rolling horizon |

---

## 1.2 Formal problem statement

Given:

- A directed graph `G = (V, A)` where `V = {0} ∪ C ∪ F ∪ {n+1}`
  - `0`, `n+1` — depot (start / end, same physical location)
  - `C` — customers, each with demand `d_i`, service time `s_i`, time window `[a_i, b_i]`
  - `F` — charging stations, each with a set of connectors (power ratings), an
    availability calendar, and a time-of-use energy tariff
- A homogeneous fleet `K` of EVs with battery capacity `Q` kWh, payload capacity `Ψ` kg,
  and a consumption model `e: A × payload × conditions → kWh`
- A planning horizon `[0, T]`

**Static objective** — find a set of routes, one per used vehicle, each starting and
ending at the depot, such that every customer is served exactly once inside its time
window, vehicle payload never exceeds `Ψ`, state of charge never leaves
`[SoC_min·Q, SoC_max·Q]`, and total cost is minimised:

```
min   c_dist·(total distance)
    + c_energy·(total kWh purchased, at station- and time-specific prices)
    + c_time·(total driver-hours)
    + c_veh·(number of vehicles used)
    + c_deg·(battery degradation proxy)
```

**Dynamic extension** — the instance is revealed over time. At `t = 0` only a subset
`C_0 ⊂ C` is known. Events arrive during execution and change the instance. After each
event, a new plan must be produced within a **wall-clock budget** `τ_budget` (target:
2 seconds), respecting everything already executed and everything already committed.

---

## 1.3 Assumptions (state these explicitly in your thesis — examiners ask)

**Accepted as given:**

| # | Assumption | Justification / how to relax |
|---|---|---|
| A1 | Homogeneous fleet | Simplifies GA encoding. Relax: add vehicle-type gene. |
| A2 | Deterministic travel time between events | Stochasticity enters via disruption events instead. Relax: time-dependent travel-time matrices per hour bucket. |
| A3 | Each charging station has finite connectors; queueing is modelled as a waiting time drawn from a distribution | Full queue modelling would need a coupled simulation; this is the standard compromise. |
| A4 | A vehicle may visit a station more than once, and may visit a station between any two customers | Standard in E-VRP since Schneider et al. (2014). Requires station *duplication* in the graph. |
| A5 | Energy consumption depends on distance, gradient, payload, speed and ambient temperature — but not on driver behaviour | Physics model in §03.4 |
| A6 | SoC operating band restricted to `[0.10, 0.90]` of nameplate capacity | Battery-health practice; makes the problem tighter and more realistic |
| A7 | Charging price is piecewise-constant in time (ToU tariff) and known in advance | True for most Indian/EU commercial tariffs |
| A8 | Once a vehicle departs for a node, that leg cannot be aborted | This is what makes "frozen prefix" well-defined |

**Explicitly out of scope** (say so — a bounded scope reads as maturity, not laziness):

- Charging-station *location* planning (that's a facility-location problem)
- Vehicle-to-grid / bidirectional charging
- Multi-depot, split deliveries, pickup-and-delivery
- Driver labour regulations (breaks, shift limits)
- Battery ageing dynamics beyond a linear throughput proxy

---

## 1.4 Station duplication (a detail that trips up most implementations)

A vehicle can plausibly visit the same charging station twice on one route, and
different vehicles certainly can. Standard node-based MILP formulations forbid revisits.

**The fix used in the literature:** replicate each station `f ∈ F` into `β` dummy nodes
`f¹, f², …, f^β`, all at the same coordinates with the same attributes, and allow each
dummy to be visited at most once. Choose `β ≈ ⌈|K| · 1.5⌉` or tune it.

**In your GA you can sidestep this entirely.** Because station stops are inserted by a
repair operator rather than encoded as permutation genes, you never need dummy nodes —
the chromosome only permutes customers. This is a real implementation advantage of the
GA approach and worth a paragraph in the thesis. You only need duplication for the exact
MILP baseline you'll run on small instances.

---

## 1.5 Degree of dynamism

Quantify how dynamic your instances are. Use Larsen's measure:

```
dod = n_dynamic / (n_static + n_dynamic)
```

and the **effective degree of dynamism** which also accounts for *when* requests arrive:

```
edod = (1/n_dyn) · Σ_i (t_i / T)      where t_i = arrival time of request i
```

Report `dod ∈ {0.0, 0.1, 0.25, 0.5}` as an experimental factor. `dod = 0` recovers the
static problem, which is your benchmark-validation case.

---

## 1.6 Literature anchors — the papers to cite

**Foundational (must cite):**

- Erdoğan & Miller-Hooks (2012), *A Green Vehicle Routing Problem* — the origin of
  alternative-fuel VRP with refuelling stations.
- Schneider, Stenger & Goeke (2014), *The Electric Vehicle-Routing Problem with Time
  Windows and Recharging Stations*, Transportation Science 48(4) — **the** benchmark
  paper. Full-recharge assumption, hybrid VNS/TS. Instances on Mendeley Data
  (`data.mendeley.com/datasets/h3mrm5dhxw`): 36 small (5/10/15 customers, 2–8 stations)
  and 56 large (100 customers, 21 stations), derived from Solomon (1987).
- Montoya, Guéret, Mendoza & Villegas (2017), *The E-VRP with nonlinear charging
  function*, TR-B 103 — the piecewise-linear concave charging curve you will use.
- Keskin & Çatay (2016), *Partial recharge strategies for the EVRPTW* — justifies
  partial recharging; also an ALNS paper you should cite when defending your GA choice.
- Felipe et al. (2014) — multiple charging technologies, partial recharge; instances at
  100/200/400 customers.

**Dynamic routing:**

- Psaraftis, Wen & Kontovas (2016), *Dynamic vehicle routing problems: three decades and
  counting*, Networks — the survey to cite for taxonomy.
- Larsen, Madsen & Solomon — degree of dynamism.
- Pillac, Gendreau, Guéret & Medaglia (2013), *A review of dynamic vehicle routing
  problems*, EJOR 225 — rolling-horizon and periodic-reoptimisation taxonomy.

**GA / metaheuristic:**

- Prins (2004), *A simple and effective evolutionary algorithm for the VRP* — the Split
  procedure you will implement.
- Vidal et al. (2012), *A hybrid genetic algorithm for multi-depot and periodic VRPs* —
  biased fitness / diversity management. This is the GA design you should be copying.
- Nagata & Bräysy — edge-assembly crossover, if you want a stronger crossover.

**For your defence of GA over ALNS:**

- Ropke & Pisinger (2006) — original ALNS. Cite it, acknowledge it, and explain your
  positioning.

---

## 1.7 The research questions

Write these down now; every experiment in §08 maps to one.

- **RQ1** — Does decomposing charging decisions into an exact LP sub-solver improve
  solution quality over embedding charging heuristically inside the GA, and at what
  computational cost?
- **RQ2** — How does re-optimisation *scope* (affected vehicle only vs. affected
  vehicle plus `k` neighbours vs. full fleet) trade solution quality against response
  time and plan stability under increasing disruption rates?
- **RQ3** — How much does a physically-grounded energy model (gradient, payload,
  temperature) change the resulting routes compared with the constant-rate
  `kWh/km` assumption dominant in the benchmark literature?

RQ3 is your cheapest strong contribution: it requires only real elevation and weather
data, and almost nobody in the benchmark-instance world has done it.
