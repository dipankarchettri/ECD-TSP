# 02 — System Architecture

## 2.1 Layered view

```mermaid
flowchart TB
    subgraph L0["L0 · DATA ACQUISITION (offline, cached)"]
        A1[OpenStreetMap extract<br/>Geofabrik .pbf]
        A2[Open Charge Map API<br/>real stations, connectors, kW]
        A3[SRTM / OpenTopoData<br/>elevation per node]
        A4[Open-Meteo<br/>hourly temperature]
        A5[Tariff table<br/>time-of-use ₹/kWh]
    end

    subgraph L0b["L0b · ROUTING ENGINE"]
        B1[OSRM self-hosted<br/>Docker + .pbf]
        B2[ORS public API<br/>fallback + elevation]
        B3[(Matrix Cache<br/>SQLite / parquet)]
    end

    subgraph L1["L1 · PROBLEM INSTANCE"]
        C1[Instance Builder]
        C2[Energy Model<br/>e_ij = f dist,grade,load,T]
        C3[(instance.json)]
    end

    subgraph L2["L2 · STATIC OPTIMISER"]
        D1[Memetic GA<br/>sequencing + assignment]
        D2[Station Insertion<br/>repair operator]
        D3[LP Charging Solver<br/>HiGHS]
        D4[Local Search<br/>2-opt*, Or-opt, relocate]
    end

    subgraph L3["L3 · DYNAMIC ENGINE"]
        E1[Discrete-Event Simulator<br/>Poisson event streams]
        E2[Fleet State Manager<br/>positions, SoC, executed prefix]
        E3[Rolling-Horizon Controller<br/>freeze / scope / budget]
        E4[Warm-started GA<br/>repair only]
    end

    subgraph L4["L4 · OUTPUT"]
        F1[KPI Logger → parquet]
        F2[Folium / Kepler map replay]
        F3[Statistical analysis<br/>Wilcoxon, Friedman]
        F4[Live dashboard<br/>FastAPI + React]
    end

    A1 --> B1
    A2 --> C1
    A3 --> C2
    A4 --> C2
    A5 --> D3
    B1 --> B3
    B2 --> B3
    B3 --> C1
    C1 --> C3
    C2 --> C3
    C3 --> D1
    D1 <--> D2
    D2 --> D3
    D3 -->|cost + duals| D1
    D1 <--> D4
    D1 -->|initial plan| E2
    E1 -->|event| E3
    E2 <--> E3
    E3 --> E4
    E4 -->|repaired plan| E2
    E2 --> F1
    F1 --> F2
    F1 --> F3
    F1 --> F4
```

---

## 2.2 The core control loop

```mermaid
sequenceDiagram
    participant Sim as Event Simulator
    participant FSM as Fleet State Manager
    participant RH as Rolling-Horizon Controller
    participant GA as Warm-started GA
    participant LP as LP Charging Solver

    Sim->>FSM: advance clock to t_e
    Sim->>RH: event(type, payload, t_e)
    RH->>FSM: snapshot()
    FSM-->>RH: positions, SoC, frozen prefixes
    RH->>RH: determine affected set A
    RH->>RH: determine scope S ⊇ A  (policy)
    RH->>GA: sub-instance(S, frozen, budget=2s)
    loop each generation
        GA->>GA: crossover / mutate / local search
        GA->>LP: evaluate(route) → cost, feasibility, duals
        LP-->>GA: charging plan + shadow prices
    end
    GA-->>RH: repaired routes for S
    RH->>FSM: commit(new plan)
    FSM->>Sim: resume execution
```

---

## 2.3 Module contracts

Design these interfaces first and everything else becomes replaceable. Write them as
Python `Protocol` / ABC classes so you can swap a GA for an ALNS baseline without
touching the rest of the system.

### `RoutingProvider`
```python
class RoutingProvider(Protocol):
    def matrix(self, coords: list[LatLon]) -> tuple[Matrix, Matrix]:
        """Return (distance_m, duration_s) matrices. MUST be cached."""
    def path(self, a: LatLon, b: LatLon) -> Geometry:
        """Polyline for visualisation + elevation sampling."""
```
Implementations: `OSRMProvider`, `ORSProvider`, `HaversineProvider` (fallback/tests).

### `EnergyModel`
```python
class EnergyModel(Protocol):
    def arc_energy(self, arc: Arc, payload_kg: float, t: float) -> float:
        """kWh consumed. May be negative (regeneration) on downhill arcs."""
```
Implementations: `ConstantRateModel` (literature baseline), `PhysicsModel` (yours).
Having both is what makes RQ3 answerable.

### `Solution`
```python
@dataclass
class Route:
    vehicle_id: int
    nodes: list[NodeId]            # customers AND stations, in visit order
    charge_kwh: dict[int, float]   # station index in `nodes` -> kWh bought
    arrival: list[float]           # service start times, filled by LP
    soc_arrival: list[float]       # kWh on arrival at each node

@dataclass
class Solution:
    routes: list[Route]
    unserved: list[NodeId]
    cost: CostBreakdown            # never a bare float — you need the components
```

**Insist on `CostBreakdown`, not a scalar.** You will need distance/energy/time/penalty
components separately for every table in your results chapter, and retrofitting this
later is painful.

### `Evaluator`
```python
class Evaluator(Protocol):
    def evaluate(self, routes: list[list[NodeId]], ctx: Context) -> Evaluation:
        """Runs station insertion + LP. Returns cost, violation vector, duals."""
```

### `DisruptionSource`
```python
class DisruptionSource(Protocol):
    def next_event(self, t_now: float, state: FleetState) -> Event | None: ...
```

### `ReoptimisationPolicy`
```python
class ReoptimisationPolicy(Protocol):
    def scope(self, event: Event, state: FleetState) -> set[VehicleId]:
        """Which vehicles are re-planned. This IS your RQ2 experiment knob."""
    def freeze_horizon(self, state: FleetState) -> float: ...
    def budget_seconds(self, event: Event) -> float: ...
```

---

## 2.4 Why the LP sits *inside* the GA loop (and how not to let it kill you)

The LP is exact but costs ~3–20 ms per route (measured, see `code/lp_charging.py`). A GA with population 100 running 500
generations evaluates ~50 000 individuals × ~8 routes = **400 000 LP solves**. At 3.5 ms
that is over 20 minutes per run. Unacceptable for 30-seed experiments.

**Three-tier evaluation cascade** — implement this from day one:

| Tier | Method | Cost | Used for |
|---|---|---|---|
| T0 | Greedy charge-to-feasible sweep (minimum needed to reach the next station or depot, plus whatever fits into time otherwise spent waiting, if that serves the route better) | ~10 µs | Every individual, every generation |
| T1 | Linear-power LP (elastic, with duals) | ~3.5 ms measured, 21-node route | Top 20% of population, every generation |
| T2 | SOS2 MILP (exact CC-CV curve) + ToU fixed-point iteration | ~21 ms measured, 21-node route | Elites only, every `k=10` generations; and the final solution |

T0 gives correct *feasibility* and a good cost estimate; T1/T2 give the exact charging
cost and the duals. Report the cascade in your thesis — it's a legitimate engineering
contribution and it is the difference between a project that runs and one that doesn't.

**Caching:** memoise the LP by a hash of `(route node sequence, station set, initial
SoC bucket, departure-time bucket)`. Hit rates above 60% are typical late in a GA run
because populations converge.

---

## 2.5 Concurrency model

- GA fitness evaluation is embarrassingly parallel → `multiprocessing.Pool` or `joblib`
  over individuals. Pin the number of workers and **fix RNG seeds per individual**, not
  globally, or your experiments will not be reproducible.
- The LP solver (HiGHS) is single-threaded per model — that's fine and preferred; don't
  let it spawn threads inside worker processes.
- The simulator is strictly sequential (it's a clock).
- Never parallelise across experimental *seeds* and *individuals* simultaneously; pick
  one level or you'll oversubscribe cores and your timing results become meaningless.

---

## 2.6 Data flow contract for the dynamic loop

```
FleetState @ t_now
├── for each vehicle k:
│   ├── status: IDLE | IN_TRANSIT | SERVING | CHARGING | BROKEN
│   ├── current_position: LatLon (interpolated if IN_TRANSIT)
│   ├── soc_kwh: float
│   ├── payload_kg: float
│   ├── executed: list[NodeId]        # immutable history
│   ├── committed: list[NodeId]       # inside freeze horizon — cannot be changed
│   └── planned: list[NodeId]         # free to re-optimise
├── pending_requests: list[Customer]  # arrived, not yet assigned
├── station_status: dict[StationId, Available | OutOfService(until)]
└── clock: float
```

The **executed / committed / planned** three-way split is the single most important
data-structure decision in the project. Get it wrong and your rolling horizon will
silently re-plan things that already happened, producing beautiful, invalid results.

**Invariants to assert on every commit** (write these as `assert`s, keep them on in
experiments — the cost is nothing compared to a corrupted results chapter):

1. `executed` is a prefix of the previous plan and never shrinks.
2. Every customer appears in exactly one of: some vehicle's `executed ∪ committed ∪
   planned`, or `pending_requests`, or `unserved`.
3. `soc_kwh ∈ [SoC_min·Q, SoC_max·Q]` at every node of every executed prefix.
4. No node in `committed` changes vehicle or position across a re-optimisation.
