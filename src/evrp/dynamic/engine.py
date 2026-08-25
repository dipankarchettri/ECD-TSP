"""Dynamic engine orchestrator -- dod=0 static-equivalence path only.

Wires: initial static GA solve -> FleetManager.commit -> Simulator.run with
an empty event stream -> return the same routes/cost run_ga would have
returned. Any disruption_rate != 0.0 requires the rolling-horizon
re-optimisation loop and the P1-P4 scope policies, none of which exist
yet (thesis sec:future-work item 1); calling this with a nonzero rate is a
deliberate NotImplementedError rather than a silent no-op.
"""

from __future__ import annotations

from evrp.config import GAConfig
from evrp.domain.entities import Instance, Vehicle
from evrp.dynamic.fleet_manager import FleetManager
from evrp.dynamic.simulator import Simulator
from evrp.ga.engine import run_ga
from evrp.model.energy import EnergyModel


def run_dynamic(
    instance: Instance,
    vehicle: Vehicle,
    energy_model: EnergyModel | None,
    stations: dict[int, object],
    config: GAConfig,
    seed: int = 42,
    disruption_rate: float = 0.0,
) -> tuple[list[list[int]], float, int, int, dict]:
    """Run the dynamic engine. Returns the same tuple shape as run_ga.

    At disruption_rate=0.0 this must reproduce run_ga's result exactly
    (the dod=0 validation invariant, .claude/rules/dynamic.md).
    """
    if disruption_rate != 0.0:
        raise NotImplementedError(
            "Only disruption_rate=0.0 (dod=0) is implemented; the "
            "rolling-horizon re-optimisation loop and scope policies "
            "P1-P4 are not yet built."
        )

    routes, cost, generations, evaluations, diagnostics = run_ga(
        instance, vehicle, energy_model, stations, config, seed=seed
    )

    manager = FleetManager()
    manager.commit(routes)
    customer_ids = {c.id for c in instance.customers}
    manager.assert_invariants(customer_ids)

    sim = Simulator(horizon_s=instance.metadata.get("horizon_s", 0.0))
    sim.run()

    return routes, cost, generations, evaluations, diagnostics
