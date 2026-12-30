# 10 - Results, December 2026

Current results of experiments E2 to E5. Results produced before 27 December 2026 are not
comparable: sec 10.5 lists the errors fixed since.

Raw results are in `results/` (not in git). Each table can be rebuilt with the command given.
Time budgets are wall-clock, so a rerun gives close but not identical numbers.

| Experiment | Code | Runs | Errors or failed checks |
|---|---|---|---|
| E2 static benchmark | `5473ee7` | 92 instances x 30 seeds | 0 of 2,760 |
| E3 charging (RQ1) | `65771aa` | 10 instances x 5 seeds | 0 |
| E4 re-planning (RQ2) | `558f295` | 40 days x 8 policies | 0 of 320 |
| E5 energy model (RQ3) | `65771aa` | 2 instances x 10 seeds x 5 models | 0 |

E1, E6, E7 and E8 of docs/08 were not run. E3-E5 are smaller than docs/08 asks for.

## 10.1 E2: static solver against the literature

`python scripts/run_e2.py --config configs/experiment/e2_static.yaml` (60 s per large run, 10 s
per small one). A separate checker that shares no code with the solver confirmed every solution.
The objective is fewest vehicles, then distance.

**Small instances (36):** all 30 seeds reach the best-known distance on 34. The other two:
`r202C15` (one vehicle, 507.32; listed 358.00) and `rc204C15` (one vehicle, 382.22; listed 403.38).
Our source lists no fleet sizes for small instances, so whether the fleets match is unknown.

**Large instances (56).** GA settings were chosen on 9 of them; the other 47 are the honest test.

| | Test (47) | Training (9) |
|---|---|---|
| Vehicles, mean over seeds | 7.31 | 10.54 |
| Vehicles, published | 7.34 | 10.78 |
| Best of 30 seeds: fewer / same / more vehicles than published | 10 / 34 / 3 | 3 / 6 / 0 |
| Distance gap where every seed has the published fleet: mean | 1.71% (29 instances) | 1.06% (6) |
| Same instances, best of 30 seeds | 0.42% | 0.17% |

Distances are only comparable at equal fleet size: a larger fleet can drive less. That is why the
gap is given for instances with the published fleet only; over all 56 it would read 1.1%.

"Published" fleets are Keskin and Catay's (2016, working paper) alone. Fewer vehicles than theirs
is **not** a claim of a new best: later papers were not checked. The weak spot is `r204`, `r207`
and `r211`, where the solver never finds the published 2 vehicles and uses 3.

## 10.2 E3 / RQ1: does the charging LP help?

`python scripts/run_e3.py --config configs/experiment/e3_charging.yaml`. No, not at the prices used.

| Rule, on the same 50 plans | Feasible | LP is cheaper by (plans where the rule is feasible) |
|---|---|---|
| Full recharge | 8% | 9.49% (n = 4) |
| Greedy | 30% | 0.15% (n = 15) |
| Greedy, also charging in idle time | 100% | 0.00%, at most 0.06% (n = 50) |
| LP | 100% | |

The LP takes about 25 times as long as the idle-time rule. Used inside the GA for the same total
time, it changed neither fleet size nor cost significantly (p = 1.0 and 0.125, n = 10).

- The plans were made under the idle-time rule, so that rule is feasible by construction and the
  others are at a disadvantage in the "feasible" column.
- Station prices are 0 in all instances (none are published); energy bought costs only battery
  wear, the same everywhere. The LP can only gain by choosing *where* or *when* to buy, so this says nothing about differing or time-of-use tariffs.

## 10.3 E4 / RQ2: how much of the fleet should be re-planned?

`python scripts/run_e4.py --config configs/experiment/e4_dynamic.yaml`. Policies are compared on
the same plan and the same disruptions; saving is against P0 (direct repair only).

| Policy | Mean saving | Median | Range | Holm-adjusted p | Response, mean |
|---|---|---|---|---|---|
| P1 | 0.34% | 0.00% | 0.0 to 5.7% | 0.023 | 0.3 s |
| P2 | 1.29% | 0.56% | 0.0 to 7.0% | 0.0001 | 0.9 s |
| P3 | 0.99% | 0.13% | -0.3 to 6.5% | 0.0001 | 1.6 s |
| P4 | 1.18% | 0.60% | -0.3 to 5.4% | 0.0001 | 13.1 s |
| P0, waiting first | -0.11% | 0.00% | -4.6 to 3.6% | 0.52 | 0 s |
| P2, waiting first | 1.32% | 0.63% | -2.8 to 8.9% | 0.0004 | 1.0 s |
| P4, waiting first | 1.58% | 0.80% | -2.1 to 9.0% | 0.0001 | 14.0 s |

- Re-planning helps reliably but little. P2 to P4 do not differ significantly from each other
  (Nemenyi), so P2 is the practical choice: the same saving as P4 in a fraction of the time.
- It matters more when more goes wrong: P2 saves 1.7-2.4% at high intensity, 0.4-0.7% at medium.
- Waiting first shows no clear benefit and makes some days worse.
- No van was stranded. Per day about 1.2-1.5 customers were served late, 0.5-0.6 new orders
  rejected and 0.4 promised customers not served, much the same under every policy.
- A re-plan is judged on what is known at the time, so a later event can turn it into a loss.
- Limits: one 100-customer instance with two battery sizes, 10 seeds, 2 intensities. P2-P4 are a
  decomposition, not a joint optimum (docs/05 sec 5.8).

## 10.4 E5 / RQ3: does the energy model matter?

`python scripts/run_e5.py --config configs/experiment/e5_energy_model.yaml`. Each model plans; the
full physics model then says what the plan really uses. That model is itself the yardstick and
has not been checked against measured consumption.

| Planner | Energy error, 25 kWh / 5 kWh | Vans home below reserve, 5 kWh |
|---|---|---|
| Textbook 0.15 kWh/km | +33.1% / +33.9% | 0.0 of 14.2 |
| Calibrated 0.1297 kWh/km | +15.0% / +15.7% | 0.4 of 14.3 |
| Physics, flat, no temperature | -4.5% / -4.8% | 5.8 of 14.4 |
| Physics, elevation, no temperature | -4.3% / -4.4% | 6.5 of 14.2 |
| Full physics | 0 / 0 | 0.0 of 14.6 |

- With 25 kWh nobody has to charge and the model makes no practical difference.
- With 5 kWh, a small underestimate does more harm than a large overestimate: models that leave
  temperature out bring about 40% of the vans home below the reserve. None was stranded, so the
  reserve did its job.
- Elevation adds little here. Distance driven did not differ significantly (p = 0.96 and 0.13).

## 10.5 Errors fixed before these runs

- Local search used wrong distance changes for two of its moves and stopped after four.
- The greedy rule bought more charge than needed, which flattered the LP.
- `P0` appended new orders to the end of a route instead of inserting them, which made every
  other policy look good. Lateness was not costed and delays were lost from the final figures.
- The reserve on returning home was enforced by the LP only.
- The exact MILP ignored charge bought at a last stop before the depot.
- A re-plan could trade a small charge shortage for a shorter route. The checks caught this in the
  first full E4 run (3 of 320 runs); it was fixed and all of E4 was run again.
