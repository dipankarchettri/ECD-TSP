# Dynamic Electric Vehicle Routing

Route planning for electric delivery fleets, and re-planning while the vans are on the road.

The system solves the **Dynamic Electric Vehicle Routing Problem with Time Windows and Partial
Recharging**: which van serves which customer, in what order, where it stops to charge and for how
long. When an order arrives late, a charger fails, a van breaks down or traffic builds up, it
repairs the plan and re-optimises part of the fleet within seconds.

## Features

- **Static planner:** a memetic genetic algorithm with an exact, compiled route evaluator that
  places charging stops and checks time windows, load and battery together.
- **Charging optimiser:** a linear program for partial recharging, and a mixed-integer version for
  non-linear charging curves.
- **Energy models:** constant rate, or physics-based with load, elevation, temperature and
  regenerative braking.
- **Disruption simulator:** reproducible days with new orders, cancellations, breakdowns, station
  outages and traffic surges.
- **Rolling-horizon re-planning:** five policies, from local repair to the whole fleet.
- **Web dashboard:** live maps, vehicle itineraries and an event feed, with optional password login.
- **Real city data:** instances built from OpenStreetMap, OSRM and Open Charge Map.

## How it works

```mermaid
flowchart LR
    A[Instance<br/>customers, stations, travel times] --> B[Genetic algorithm<br/>routes and order]
    B <--> C[Route evaluator<br/>charging stops, feasibility]
    C --> D[Day plan]
    D --> E[Simulator<br/>vans drive, disruptions occur]
    E --> F[Direct repair]
    F --> G[Re-optimise the affected scope]
    G --> E
```

Stops already made or committed are frozen; only the rest of a route can change. A re-plan is kept
only if it beats the direct repair by more than the cost of changing the plan.

| Policy | What is re-planned after a disruption |
|---|---|
| P0 | Nothing beyond the direct repair |
| P1 | The affected van |
| P2 | The affected van and its two nearest neighbours |
| P3 | All vans within 5 km |
| P4 | The whole fleet |

## Results

| Experiment | Finding |
|---|---|
| Static benchmark, 36 small instances | Best-known distance reached on 34, with every one of 30 seeds |
| Static benchmark, 47 large test instances | 7.31 vans on average against 7.34 published; 1.7% mean distance gap on the 29 instances where every seed used the published number of vans |
| Re-planning after disruptions | P2 costs 1.3% less than direct repair, about the same as P4, and responds in 0.9 s instead of 13 s |
| Linear program for charging | No measurable gain over a greedy rule that also charges in idle time, at uniform energy prices |
| Energy model | Matters for small batteries: ignoring temperature brings about 40% of 5 kWh vans home below their reserve |

Published fleet sizes are from Keskin and Çatay (2016). The re-planning results come from one
100-customer Bengaluru instance with two battery sizes. Methods, statistics and limitations are in
[docs/10_results.md](docs/10_results.md).

## Installation

Requires Python 3.11 or later, and Node.js 22 for the dashboard.

```bash
git clone https://github.com/dipankarchettri/ECD-TSP.git
cd ECD-TSP
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,data,api]"
npm --prefix frontend ci
```

### Data

Instances are not stored in the repository.

**Benchmark:** download the
[E-VRPTW instances](https://data.mendeley.com/datasets/h3mrm5dhxw/1) of Schneider, Stenger and
Goeke and put the `.txt` files in `data/instances/benchmark/schneider/`. The experiments also read
the best-known values from `data/instances/benchmark/best_known.yaml`, which is not included.

**Bengaluru:** needs Docker, `osmium`, `wget` and a free
[Open Charge Map](https://openchargemap.org) API key.

```bash
BBOX="77.35,12.75,77.85,13.20" scripts/setup_osrm.sh    # road network and routing server
scripts/fetch_dem.sh                                    # elevation
export OCM_API_KEY=...
python scripts/build_instance.py configs/bengaluru.yaml
python scripts/make_variant.py \
    --base data/instances/bengaluru_n100_seed42.json --suffix cap5 --capacity-kwh 5
```

**Chennai and Hyderabad:** the same with `REGION`, `CONTAINER`, `PORT` and the bounding box of
`configs/cities/<city>.yaml`, then `scripts/build_instance.py configs/cities/<city>.yaml
--no-elevation`. Orders come from the local map file. Few public chargers are mapped there, so
more are assumed at fuel stations.

## Usage

### Dashboard

```bash
scripts/demo.sh start     # http://127.0.0.1:8702
scripts/demo.sh status
scripts/demo.sh stop
```

It needs at least one city instance. Set `EVRP_PASSWORD` to require a login. `scripts/demo.sh share`
opens a public ngrok address, always behind a password, which it prints.

### Experiments

Each experiment has a script and a YAML configuration. Runs can be interrupted and resumed, and
write to `results/`.

```bash
python scripts/run_e2.py --config configs/experiment/e2_static.yaml         # static benchmark
python scripts/run_e3.py --config configs/experiment/e3_charging.yaml       # charging rules
python scripts/run_e4.py --config configs/experiment/e4_dynamic.yaml        # re-planning policies
python scripts/run_e5.py --config configs/experiment/e5_energy_model.yaml   # energy models
```

Time budgets are wall-clock, so set `workers` in the configuration to no more than the number of
idle cores. E2 takes about 6.5 hours on 5 cores.

## Tests

```bash
make check                       # Python tests and lint
npm --prefix frontend test       # dashboard tests
```

Tests whose instance files are missing are skipped.

## Project structure

```
src/evrp/
  ga/          genetic algorithm, local search, fleet reduction
  optimise/    route evaluator, Split, charging LP, exact MILP
  dynamic/     events, simulator, re-planning policies, run checks
  model/       energy, charging and tariff models
  data/        benchmark parsers, map and charger data
  analysis/    independent solution checker, statistics
api/           FastAPI server and live simulation stream
frontend/      React dashboard
configs/       all parameters and experiment settings
scripts/       data preparation, experiments, demo launcher
docs/          design and results
tests/         Python test suite
```

## Documentation

| Document | Contents |
|---|---|
| [Problem definition](docs/01_problem_definition.md) | Scope, assumptions, related work |
| [System architecture](docs/02_system_architecture.md) | Components, data flow, interfaces |
| [Mathematical model](docs/03_mathematical_model.md) | MILP, charging LP, energy physics |
| [Algorithm design](docs/04_algorithm_design.md) | Encoding, operators, Split, local search |
| [Dynamic layer](docs/05_dynamic_layer.md) | Events, frozen stops, re-planning, checks |
| [Data and APIs](docs/06_data_and_apis.md) | Sources and instance building |
| [Experiments](docs/08_experiments_evaluation.md) | Measures, design, statistics |
| [Results](docs/10_results.md) | Current results and limitations |
| [Research design](docs/11_research_design.md) | When is re-planning worth it: question, measures, hypotheses |

## Limitations

- P2 to P4 move customers between vans first and then optimise each van separately. This is not a
  joint optimum over all vans.
- Queues at charging stations are not simulated.
- Energy use comes from published vehicle parameters, not from measured consumption.
- Single depot and identical vehicles only.

## References

- M. Schneider, A. Stenger, D. Goeke (2014). The electric vehicle-routing problem with time windows
  and recharging stations. *Transportation Science* 48(4), 500-520.
- M. Keskin, B. Çatay (2016). Partial recharge strategies for the electric vehicle routing problem
  with time windows. *Transportation Research Part C* 65, 111-127.

## Author

Dipankar Chettri ([@dipankarchettri](https://github.com/dipankarchettri))

## License

Released under the [MIT License](LICENSE). The solution verifier in `tools/evrptw-verifier` is
third-party software under the Apache License 2.0.
