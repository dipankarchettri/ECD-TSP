---
paths:
  - "src/evrp/optimise/**/*.py"
  - "tests/test_lp*.py"
  - "tests/test_split.py"
---

# Optimiser rules

Read `docs/04_algorithm_design.md` before changing anything here, and
`docs/03_mathematical_model.md` before touching the LP or MILP.

## Evaluation cascade — do not collapse it
Fitness evaluation is three-tier (`docs/02` §2.4). Calling the LP on every individual
makes experiments computationally infeasible.

- T0 greedy sweep (~10 us) — every individual, every generation
- T1 elastic LP with duals (~3.5 ms) — top 20% only
- T2 SOS2 MILP (~21 ms) — elites every 10 generations, and the final solution

Memoise T1/T2 on `(node sequence, station set, SoC bucket, departure-time bucket)`.

## GA specifics
- Chromosome is a permutation of **customers only**. Charging stations are inserted by
  the repair operator, never encoded as genes. This is deliberate — it avoids station
  node duplication entirely.
- Vehicle assignment comes from Split, not from delimiters in the chromosome.
- Crossover is OX. Do not substitute PMX: it preserves positions, and in routing it is
  edges that carry cost.
- Local search must use granular neighbourhoods (20 nearest neighbours). Without it,
  local search dominates runtime.
- Two sub-populations, feasible and infeasible, with adaptive penalty weights.

## The LP is the load-bearing piece
It must always return a finite cost. Elastic slacks (`eps_late`, `zeta_soc`) exist so an
energy-infeasible route gets a *graded* penalty rather than an exception. Never let an
infeasible LP propagate as `inf` into the GA.

Duals from the SoC floor constraints are used to choose *where* to insert a station.
Watch for degeneracy at the final node, where the floor and the end-of-route reserve
constrain the same variable — take the larger dual.
