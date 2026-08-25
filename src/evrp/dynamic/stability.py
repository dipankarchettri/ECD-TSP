"""Plan stability metrics (docs/05 sec 5.6).

`churn_time` is computed from a cumulative travel-duration + service-time
walk along each route, ignoring time-window waiting -- a defensible
approximation, not the LP's exact wait-aware timing, since exposing exact
per-node arrival times would require extending `EvaluationResult`
(evrp.optimise.evaluator) to carry them, which is out of scope for this
milestone. Documented here rather than silently assumed exact.
"""

from __future__ import annotations

from evrp.domain.entities import Instance


def _customer_vehicle_and_position(
    routes: list[list[int]], customer_ids: set[int]
) -> dict[int, tuple[int, int]]:
    """customer_id -> (vehicle_index, position_in_route)."""
    out: dict[int, tuple[int, int]] = {}
    for vidx, route in enumerate(routes):
        for pos, node in enumerate(route):
            if node in customer_ids:
                out[node] = (vidx, pos)
    return out


def _customer_arrival_times(
    instance: Instance, route: list[int], service_times: dict[int, float]
) -> dict[int, float]:
    """Cumulative (duration + service time) walk, no time-window waiting."""
    times: dict[int, float] = {}
    t = 0.0
    for k in range(len(route) - 1):
        i, j = route[k], route[k + 1]
        t += float(instance.duration_s[i, j])
        if j in service_times:
            times[j] = t
            t += service_times[j]
    return times


def churn_assign(
    routes_prev: list[list[int]], routes_new: list[list[int]], customer_ids: set[int]
) -> float:
    prev = _customer_vehicle_and_position(routes_prev, customer_ids)
    new = _customer_vehicle_and_position(routes_new, customer_ids)
    replanned = set(prev) | set(new)
    if not replanned:
        return 0.0
    changed = sum(
        1
        for c in replanned
        if prev.get(c, (None, None))[0] != new.get(c, (None, None))[0]
    )
    return changed / len(replanned)


def churn_seq(
    routes_prev: list[list[int]], routes_new: list[list[int]], customer_ids: set[int]
) -> float:
    prev = _customer_vehicle_and_position(routes_prev, customer_ids)
    new = _customer_vehicle_and_position(routes_new, customer_ids)
    replanned = set(prev) | set(new)
    if not replanned:
        return 0.0
    total = 0.0
    for c in replanned:
        p_pos = prev.get(c, (None, 0))[1] or 0
        n_pos = new.get(c, (None, 0))[1] or 0
        total += abs(n_pos - p_pos)
    return total / len(replanned)


def churn_time(
    instance: Instance,
    routes_prev: list[list[int]],
    routes_new: list[list[int]],
    customer_ids: set[int],
) -> float:
    service_times = {c.id: c.service_time_s for c in instance.customers}

    prev_times: dict[int, float] = {}
    for route in routes_prev:
        prev_times.update(_customer_arrival_times(instance, route, service_times))
    new_times: dict[int, float] = {}
    for route in routes_new:
        new_times.update(_customer_arrival_times(instance, route, service_times))

    replanned = set(prev_times) | set(new_times)
    replanned &= customer_ids
    if not replanned:
        return 0.0
    total = sum(
        abs(new_times.get(c, 0.0) - prev_times.get(c, 0.0)) for c in replanned
    )
    return total / len(replanned)


def churn_edges(routes_prev: list[list[int]], routes_new: list[list[int]]) -> float:
    """Broken-pairs distance between two solutions' directed edge sets."""

    def edges(routes: list[list[int]]) -> set[tuple[int, int]]:
        out = set()
        for route in routes:
            for k in range(len(route) - 1):
                out.add((route[k], route[k + 1]))
        return out

    e_prev, e_new = edges(routes_prev), edges(routes_new)
    denom = max(len(e_prev), 1)
    return len(e_prev.symmetric_difference(e_new)) / denom


def churn(
    instance: Instance,
    routes_prev: list[list[int]],
    routes_new: list[list[int]],
    customer_ids: set[int],
) -> dict[str, float]:
    return {
        "assign": churn_assign(routes_prev, routes_new, customer_ids),
        "seq": churn_seq(routes_prev, routes_new, customer_ids),
        "time": churn_time(instance, routes_prev, routes_new, customer_ids),
        "edges": churn_edges(routes_prev, routes_new),
    }
