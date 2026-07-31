---
paths:
  - "src/evrp/dynamic/**/*.py"
  - "tests/test_invariants.py"
  - "tests/test_determinism.py"
---

# Dynamic layer rules

Read `docs/05_dynamic_layer.md` first.

## The state split is load-bearing
Every vehicle's node list is partitioned into **executed / committed / planned**.
Re-optimisation may only touch `planned`. Getting this wrong produces results that look
excellent and are invalid.

Assert these on every commit, and leave the assertions enabled during experiments:

1. `executed` is a prefix of the previous plan and never shrinks.
2. Every customer is in exactly one of: some vehicle's executed/committed/planned,
   `pending_requests`, or `unserved`.
3. SoC stays within bounds at every node of every executed prefix.
4. No node in `committed` changes vehicle or position across a re-optimisation.

## Determinism
Disruption events are **pre-generated per seed** and replayed identically across
re-optimisation policies (common random numbers). Never sample events during a run.
Resolve state-dependence at consumption time without advancing the clock differently.

Break timestamp ties in a fixed order: SERVICE_END < ARRIVAL < DISRUPTION.

## The test that matters most
With all disruption rates set to zero, the dynamic run must reproduce the static solution
**exactly**. Write `test_determinism.py` and this degenerate case before building the
rolling-horizon policies. If it fails, the bug is in the state manager, not the GA.
