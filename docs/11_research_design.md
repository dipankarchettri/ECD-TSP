# 11. Research design: when is re-planning an electric fleet worth it?

Written before the main experiment. The pilot (sec 11.7) may change sample
sizes and time budgets, not hypotheses or measures; changes after the first
main run are listed in sec 11.8 with their reason.

## 11.1 Question

A delivery day of an electric fleet is disrupted: orders come in or are
cancelled, vans break down, chargers fail, roads slow down. After each event a
dispatcher can repair the plan as cheaply as possible, or re-plan one van, a
few, or all of them.

1. How much of a disrupted day's extra cost could be avoided at all?
2. How much of that does each re-planning scope recover?
3. What does it cost in changed plans for the drivers?
4. Under which conditions (disruptions, spare time, battery size) does the
   answer change?

## 11.2 What is known

Read in full or in the relevant parts, December 2026. The search was not
exhaustive.

| Work | Fleet and disruptions | Reference with full knowledge | Compares scopes | Measures plan changes |
|---|---|---|---|---|
| [Basso et al. 2022](http://dx.doi.org/10.1016/j.tre.2021.102496) | one electric van; orders, energy use | yes: 10.2 % below re-optimisation, 7.1 % below their learned policy (energy, 20 customers) | no | no |
| [Shi, Cheng, Liu 2026](https://www.mdpi.com/2071-1050/18/23/12214) | electric fleet with grid feed-in; prices only | yes | no: whole fleet, at set times or on events | no |
| [Rahmanifar et al. 2026](https://arxiv.org/abs/2612.41342) | electric fleet; traffic | yes | no re-planning on the road | no |
| [Cokyasar et al. 2026](https://arxiv.org/abs/2607.18453) | charging schedule; delays | no | affected vehicles only | no |
| [Zhang et al. 2022](https://arxiv.org/abs/2202.12983) | not electric; orders | no | one route at a time | no |

Outside electric fleets, plan stability is an established concern of
disruption management (Eglese and Zambirinis, 2018, *TOP* 26, 1-17), and a
recent study of dynamic routing with a mixed fleet reports plans of similar
cost with about eight times fewer reassignments when the old plan is the
starting point (seen in summary only:
[Applied Sciences 16(17) 8572](https://www.mdpi.com/2076-3417/16/17/8572)).

**Gap.** References with full knowledge exist for electric vans for prices,
traffic and single vans. We found no study of an electric fleet that splits
the loss of a disrupted day into what re-planning can and cannot recover,
compares scopes under one search and one time budget, and counts the changes
that drivers see. That is the claim, and no more than that.

Two weaknesses of such comparisons, ours of December 2026 included
(docs/10), are dealt with here:

* *Scope is mixed up with effort.* Larger scopes usually get more time and a
  different algorithm. Here every scope uses the same search for the same
  time.
* *Re-planning is credited with finishing the first plan.* If the morning plan
  is not very good, any further search improves it, disruption or not. A
  **placebo** day measures this: the same re-plans at the same times, but
  nothing has happened.

## 11.3 Measures

All costs are in rupees (`configs/costs_inr.yaml`) and come from what the vans
did (docs/05 sec 5.7). The vans are booked for the day, so their fixed cost
only decides the size of the fleet in the morning. A broken-down van is
charged its way home.

For one day, with C(x) the cost of driving it under policy x:

    loss        = C(P0) - C(hindsight)
    recovered   = C(P0) - C(x)
    missed      = C(x) - C(best)
    unavoidable = C(best) - C(hindsight)

* **P0** repairs the plan by cheapest insertion and re-optimises nothing.
* **best** is the joint re-plan of the whole fleet with five times the time.
  It stands for what a planner without foresight can reach.
* **hindsight** (`evrp.dynamic.hindsight`) knows every event from the morning
  on. Orders cannot be served before they come in; promised orders must be
  served; a van that will break down keeps what it has collected by then, and
  bringing it home is paid for, as for the policies. It is the best
  plan found by the same search, started from the morning plan and from the
  best policy's day. So it is an upper bound on the cost of perfect
  information, and `unavoidable` may be understated. On cases small enough to
  enumerate, the search finds the optimum (`tests/test_joint.py`).

`unavoidable` means unavoidable for planners that react. A planner with a
forecast could recover part of it.

Plan changes: customers moved to another van, and new lists sent to vans.

## 11.4 Policies

| Name | Scope after an event | Search |
|---|---|---|
| P0 | none | cheapest insertion |
| J1 | vans concerned | joint |
| J2 | and the 2 nearest | joint |
| J3 | and all with a stop within 5 km | joint |
| J4 | whole fleet | joint |
| J4-long | whole fleet, five times the time | joint |
| D2, D4 | as J2, J4 | decomposed (docs/05 sec 5.5) |
| J4-wait | whole fleet; vans that would be early wait before they set off | joint |

J4-wait was added after the pilot and is exploratory: no hypothesis is about
it. It asks whether part of the `unavoidable` loss can be had without a
forecast, only by deciding later.

The joint search (`evrp.dynamic.joint`) is ruin and recreate over all scoped
vans, each from its own place, time, charge and load. It lifts the limitation
recorded for the decomposed one, where customers change vans only in a first
greedy step. That is a change to docs/05 sec 5.5; the decomposed version stays
the default and is kept for comparison.

### Instances

100 orders each at real shops, restaurants and offices, with driving times from
OpenStreetMap: Bengaluru (180 mapped chargers), Chennai (17 mapped) and
Hyderabad (5 mapped). In the last two, chargers of 30 kW, the median in
Bengaluru, are assumed at randomly drawn fuel stations until there are 150.
Results on small batteries there describe such a network, not today's.

Each city comes with 25 and 5 kWh vans, and with the original delivery windows
(15 to 120 minutes) and windows twice as long. 25 kWh vans hardly ever charge
on these days; 5 kWh is not a van on sale but a way to make charging matter.
Events come at the same rate per hour until the last window closes. With wide
windows that is later, so those days have more of them (18 against 11 on one
trial day): between window widths, compare shares of the loss, not rupees.

### The morning plan and the vans

The GA plans one trip per van. The joint search then goes on from its plan with
second trips and the daily price of a van, and only the vans it uses are booked:
about 7 for 25 kWh and 8 or 9 for 5 kWh in Bengaluru. Spare vans would make
reacting look free. Lateness is ruled out at this point by a very high price;
during the day it costs what `configs/costs_inr.yaml` says.

### Outside check of the morning plan

If the morning plan were poor, re-planning would look good. On 12 days with
25 kWh vans, OR-Tools got the same orders, vans, prices (that of a van included)
and 40 seconds, and could send vans on second trips too
(`scripts/run_ortools_check.py`). It found a plan on 10. Ours cost less on each,
by 7.7 to 15.2 %: it needs 7 or 8 vans, OR-Tools 8 or 9. This is OR-Tools with
its standard guided local search, not tuned, so it shows that our plans are not
weak, not how good OR-Tools can be. On the largest difference our plan charges
2 kWh on the way, which OR-Tools cannot. One of our plans is late, by half a
second. On cases small enough to enumerate, both find the optimum. Charging has
no direct counterpart in its routing library, so there is no such check for
5 kWh vans.

## 11.5 Hypotheses

* **H1** Most of the loss is unavoidable: `unavoidable / loss` is above one half
  on average.
* **H2** Under equal time, wider scopes recover more, with diminishing
  returns: J2 recovers at least 80 % of what J4 does.
* **H3** The placebo gain is a noticeable part of what J4 recovers, at least
  10 %.
* **H4** Small batteries raise the loss, and the share that is unavoidable.
* **H5** Joint search recovers more than the decomposed one (J4 against D4).

H1 was written after a four-day smoke test had hinted at it. They may all turn
out wrong; that is reported either way.

## 11.6 Analysis

The unit is a day. Policies face the same day, so all comparisons are paired.

* Main table: mean recovered cost per day in rupees and as a share of the
  loss, with 95 % bootstrap intervals over days, by setting. Shares are ratios
  of sums, not means of ratios: on quiet days the loss is close to zero.
* Tests: Wilcoxon signed-rank against P0 with Holm correction over the
  policies; effect size Vargha-Delaney A12 (docs/08 sec 8.3).
* Days of one instance share its map and customers. Results are therefore given
  per instance, and a claim about "electric fleets" needs the same sign on the
  instances of more than one city.
* Sensitivity: driver time, lateness, public charging price and battery wear
  at the low and high ends of their ranges, on a subset of days.
* A day on which any policy fails an audit is reported and left out for all.

Settings are tuned on seeds from 101 up; the main experiment uses seeds 1 to 30.

## 11.7 Pilot

`configs/experiment/replanning_pilot.yaml`: 40 days on the Bengaluru instances,
25 and 5 kWh, medium and high disruption, seeds 101 to 110. No run failed, and
hindsight was the cheapest on every day. Costs in rupees per day; 7 to 9 vans.
The table predates the fix of driver time in hindsight (sec 11.8): it overstates
what is unavoidable on days with a breakdown, and so understates the loss.

| | All | 25 kWh | 5 kWh |
|---|---|---|---|
| Cost under P0 | 3581 | 3206 | 3956 |
| Loss | 536 | 556 | 517 |
| Unavoidable, share of the loss | 30 % [24, 37] | 22 % [16, 30] | 38 % [29, 50] |
| Recovered by J4 | 66 % [59, 72] | 73 % [64, 80] | 59 % [48, 67] |
| Recovered by J2 | 57 % [49, 63] | 64 % [53, 71] | 49 % [38, 58] |
| Recovered by J1 | 29 % [21, 37] | 36 % [26, 45] | 23 % [9, 35] |
| Recovered by D4 | 15 % [7, 23] | 16 % [4, 27] | 14 % [4, 27] |
| Placebo gain of J4 | 20 [12, 29] | 13 [8, 18] | 26 [12, 44] |

So far this speaks against H1 and H3 and for H5. Of H4, small batteries went
with a larger unavoidable share, but not with a larger loss. J2 recovers 86 % [78, 92]
of what J4 does (H2), with 11 instead of 32 changed lists for drivers a day.
The hypotheses stay as they were written; these are training seeds.

**The main experiment** (`configs/experiment/replanning_main.yaml`) is fixed as
of this section: three cities, two batteries, two window widths, two levels of
disruption, seeds 1 to 30, so 720 days, with the time budgets of the pilot. From
the pilot's spread, shares over 120 days come with an interval of about plus or
minus 4 points. Results are not looked at before all days are done, other than
for failures and for days on which hindsight is not the cheapest.

**Budgets are seconds of computing** (`budget_clock: cpu`, `evrp.clock`), not
seconds on the wall. On an idle machine the two are the same. The experiments
share theirs with other programs, which would otherwise take search away from
some days and policies and not from others. Every day records the share of a core
it got (`cpu_share`).

## 11.8 Limits and changes

* One van type, one depot; orders are collected, not delivered.
* Disruption rates are assumptions (docs/05 sec 5.2), not measured data.
* Drivers follow plans exactly, and the clock does not run while planning.
* Several prices are assumptions; each is marked in the file.
* Found while building this, and fixed: the quick cost check in local search
  overlooked the end reserve, and a van charged exactly enough for the next
  station was taken not to reach it when re-planned. Both hurt the search on
  5 kWh vans, not the validity of its plans. Results in docs/10 predate the
  fixes.
* A first pilot was stopped after 11 days: hindsight came out dearer than the
  policies on four of them. It planned one trip per van and turned down orders
  the policies served on a second one. All searches can now plan a stop at the
  depot in between (docs/05 sec 5.8), and hindsight is also started from the
  cheapest day a policy drove. A second pilot was stopped too: with second
  trips 7 of the 12 vans booked were enough, and the rest stood by for free.
  While fixing that, the search was also taught to price lateness that comes
  from charging. No figure of either pilot is used.
* The third pilot (40 days) ended without a failed run, but hindsight was
  dearer than a policy on two days. It had to have a doomed van home before it
  broke down, while a policy keeps the orders collected until then and pays for
  the way home; now both follow the same rule. Looking for the reason also
  showed that the joint search made only about ten steps a second for 5 kWh
  vans, against 600 or more for 25 kWh. With two shortcuts (docs/05 sec 5.5) it
  makes about 300. On five training days hindsight became 4 % cheaper on
  average for the same 60 seconds, and 120 seconds no longer improve it. The
  pilot was repeated, as the policies use the same search.
* The main experiment was stopped after 291 of 720 days and started again from
  the first. On one day hindsight was dearer than a policy: the evaluator
  counted driver time only up to the last visit to the depot, so the last trip
  of a van that breaks down on its way looked free, and hindsight gave it too
  much to do. Costs were reported correctly, but the plans behind them were not
  the best that could be found, on any day with a van that did not come home (61
  of the 291). The policies never price such a route. Hindsight now also
  checks that its plan costs what driving it costs. The same run had lost up to
  half of its search time to other programs, hence the budgets in seconds of
  computing. Of the stopped run, only the costs of the day in question were
  looked at; nothing else was changed, and none of its figures is used.
