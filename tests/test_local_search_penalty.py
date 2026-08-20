"""Regression test: local_search() must price penalties in its accepted cost.

Found via a real energy-calibration investigation (m7.md): local_search's
final compute_routes_cost call omitted omega_cap/omega_tw/omega_soc, so they
silently defaulted to 0.0. Under an energy model where SoC violations are
rare (this project's Schneider-instance test fixtures used one, by an
unrelated calibration bug, for most of a session), this never mattered --
there was nothing to under-penalize. Under a genuinely energy-constrained
instance, it let local search accept moves that reduced distance while
making a route grossly SoC-infeasible, because the "improvement" comparison
(`ls_cost < ind.cost`) used an unpenalized cost that looked artificially
cheap.
"""

from __future__ import annotations

from evrp.domain.entities import (
    Customer,
    Depot,
    Instance,
    LatLon,
    Vehicle,
)
from evrp.ga.chromosome import Chromosome
from evrp.ga.local_search import local_search
from evrp.model.energy import AbstractUnitRateModel
from evrp.optimise.evaluator import compute_routes_cost


def _tight_energy_instance():
    """Two customers far enough apart that combining their routes into one
    vehicle blows the SoC budget, but distance-only scoring would prefer it.
    """
    depot = Depot(coords=LatLon(lat=0.0, lon=0.0), tw_start_s=0.0, tw_end_s=100000.0)
    customers = (
        Customer(id=1, demand_kg=1.0, service_time_s=0.0, tw_start=0.0, tw_end=100000.0,
                 coords=LatLon(lat=1.0, lon=0.0)),
        Customer(id=2, demand_kg=1.0, service_time_s=0.0, tw_start=0.0, tw_end=100000.0,
                 coords=LatLon(lat=-1.0, lon=0.0)),
    )
    vehicle = Vehicle(
        id=0, capacity_kwh=1.5, payload_max_kg=100.0,
        soc_min_frac=0.0, soc_max_frac=1.0, soc_init_frac=1.0, soc_end_frac=0.0,
    )
    dist = [[0.0, 1.0, 1.0], [1.0, 0.0, 2.0], [1.0, 2.0, 0.0]]
    import numpy as np
    dist_m = np.array(dist)
    dur_s = dist_m.copy()
    inst = Instance(
        metadata={"routing_provider": "euclidean"},
        depot=depot, customers=customers, stations=(), vehicles=(vehicle,),
        distance_m=dist_m, duration_s=dur_s,
        elevation_m=None, elevation_delta_m=None, temperature_c=None,
    )
    energy_model = AbstractUnitRateModel(rate=1.0)  # 1 unit distance = 1 kWh
    return inst, vehicle, energy_model


def test_local_search_prices_soc_penalty_in_accepted_cost():
    inst, vehicle, energy_model = _tight_energy_instance()
    # Two separate routes: [0,1,0] costs 1.0 kWh (feasible, cap=1.5), [0,2,0]
    # costs 1.0 kWh (feasible). Combining into [0,1,2,0] costs 1+2+1=4.0 kWh
    # (grossly SoC-infeasible, cap=1.5) but has lower raw distance
    # (1+2+1=4 vs 1+1+1+1=4 -- tied on distance here; use omega large enough
    # that any nonzero shortfall must dominate a small distance edge).
    routes_in = [[0, 1, 0], [0, 2, 0]]
    chrom = Chromosome([1, 2])

    omega_soc = 1000.0
    improved_routes, ls_cost, ls_time = local_search(
        chrom, routes_in, inst, vehicle, energy_model, {}, nn_lists={},
        c_vehicle=1.0, max_evals=50,
        omega_cap=0.0, omega_tw=0.0, omega_soc=omega_soc,
    )

    # Whatever local search returns, its reported cost must match
    # compute_routes_cost with the SAME penalty weights -- not a silently
    # unpenalized number.
    expected = compute_routes_cost(
        improved_routes, inst, {}, energy_model, vehicle,
        c_vehicle=1.0, omega_cap=0.0, omega_tw=0.0, omega_soc=omega_soc,
    )
    assert ls_cost == expected

    # And if local search did merge into the SoC-infeasible single route,
    # its cost must reflect the large penalty, not look artificially cheap.
    if len(improved_routes) == 1:
        assert ls_cost > 1000.0  # the omega_soc*shortfall term must dominate
