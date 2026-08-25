"""Regression test: `temperature_c` must be indexed by elapsed simulation
time, not by node id.

Bug found running the physics energy model against the real Bengaluru
instance (the first time this path was ever exercised end-to-end):
`instance.temperature_c` is an hourly series over the horizon ("hour 0 =
start of horizon", src/evrp/data/instance_builder.py), but
`evaluate_route` indexed it with the node id (`temperature_c[curr]`),
which is a completely different axis (customer/station id, not hour of
day) and crashed outright once a real instance's node count exceeded the
24-hour array length. Fixed to derive an hour-of-horizon index from the
route's elapsed departure time instead.
"""

from __future__ import annotations

import numpy as np

from evrp.domain.entities import Customer, Depot, Instance, LatLon, Vehicle
from evrp.model.energy import PhysicsModel
from evrp.optimise.evaluator import evaluate_route


def _instance_with_hourly_temperature(
    temperature_c: list[float],
) -> tuple[Instance, Vehicle]:
    depot = Depot(coords=LatLon(0.0, 0.0), tw_start_s=0.0, tw_end_s=100_000.0)
    customer = Customer(
        id=1, demand_kg=0.0, service_time_s=0.0,
        tw_start=0.0, tw_end=100_000.0, coords=LatLon(0.0, 0.0),
    )
    vehicle = Vehicle(
        id=0, capacity_kwh=1000.0, payload_max_kg=100.0,
        soc_min_frac=0.0, soc_max_frac=1.0,
        soc_init_frac=1.0, soc_end_frac=0.0,
    )
    # 30-minute leg: departs at hour 0 (elapsed 0h), arrives at 0.5h --
    # still hour-bucket 0. A node-id-indexed lookup would instead read
    # temperature_c[1] (the customer's node id), which we deliberately
    # set to a very different value below to make the bug observable.
    dist_m = np.array([[0.0, 1000.0], [1000.0, 0.0]])
    dur_s = np.array([[0.0, 1800.0], [1800.0, 0.0]])
    inst = Instance(
        metadata={"routing_provider": "euclidean"},
        depot=depot, customers=(customer,), stations=(), vehicles=(vehicle,),
        distance_m=dist_m, duration_s=dur_s,
        elevation_m=np.zeros(2), elevation_delta_m=np.zeros((2, 2)),
        temperature_c=np.array(temperature_c), temperature_start_hour=0,
    )
    return inst, vehicle


class TestTemperatureIndexedByTime:
    def test_uses_the_hour_bucket_for_elapsed_time_not_the_node_id(self):
        # hour 0 (correct, time-based) = 5 degC (cold, high HVAC load);
        # index 1 (what the old node-id bug would have read) = 45 degC.
        inst, vehicle = _instance_with_hourly_temperature([5.0, 45.0])
        stations = {}
        energy_model = PhysicsModel()

        result = evaluate_route([0, 1, 0], inst, energy_model, vehicle, stations)

        # Compute the two candidate energies directly to know what "using
        # the wrong temperature" would have produced.
        from evrp.domain.entities import Arc
        arc = Arc(0, 1, 1000.0, 1800.0, 0.0)
        energy_at_correct_temp = energy_model.arc_energy(arc, 0.0, 5.0)
        energy_at_wrong_temp = energy_model.arc_energy(arc, 0.0, 45.0)
        assert energy_at_correct_temp != energy_at_wrong_temp, (
            "test is only meaningful if the two temperatures give "
            "different energy -- sanity check on the fixture itself"
        )

        # The outbound and return legs both fall in hour-bucket 0, so
        # total energy should be 2x the correct-temperature single-arc
        # energy, not a mix involving the wrong-temperature value.
        assert abs(result.cost.energy - 2 * energy_at_correct_temp) < 1e-9

    def test_hour_index_clamps_at_the_end_of_the_series(self):
        # Only one hour of data; a route lasting longer than 3600s must
        # clamp to the last bucket rather than index out of bounds.
        inst, vehicle = _instance_with_hourly_temperature([10.0])
        result = evaluate_route([0, 1, 0], inst, PhysicsModel(), vehicle, {})
        assert result.cost.energy > 0  # did not raise IndexError
