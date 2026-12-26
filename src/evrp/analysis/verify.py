"""Independent check of E-VRPTW solutions with partial recharging.

Reads the raw Schneider file with its own parser and re-simulates each route
from explicit charge amounts. It shares no code with the parser, the evaluator
or the solver, so a mistake in one of those cannot also hide here. (The Java
verifier in tools/ assumes every stop recharges to full, so it cannot judge
partial-recharge plans.)
"""

from __future__ import annotations

import math
import re
from pathlib import Path

TOL = 1e-6


def read_raw(path: str | Path) -> tuple[list[dict], dict[str, float]]:
    """Nodes in this project's order (depot, customers, stations), and Q/C/r/g."""
    nodes, params = [], {}
    for line in Path(path).read_text().splitlines()[1:]:
        value = re.search(r"/([\d.]+)/", line)
        if value:
            params[line.split()[0]] = float(value.group(1))
        elif line.strip():
            name, kind, *numbers = line.split()
            x, y, demand, ready, due, service = map(float, numbers)
            nodes.append(dict(name=name, kind=kind, x=x, y=y, demand=demand,
                              ready=ready, due=due, service=service))
    nodes.sort(key=lambda n: "dcf".index(n["kind"]))
    return nodes, params


def verify(
    path: str | Path,
    routes: list[list[int]],
    charges: list[dict[int, float]],
) -> tuple[list[str], float]:
    """(problems found, total distance). charges[r][pos] is the energy bought
    at position pos of route r. An empty problem list means feasible."""
    nodes, params = read_raw(path)
    problems, total = [], 0.0
    served: list[int] = []
    for r, (route, bought) in enumerate(zip(routes, charges, strict=True)):
        if route[0] != 0 or route[-1] != 0:
            problems.append(f"route {r}: does not start and end at the depot")
        clock, battery, load = nodes[0]["ready"], params["Q"], 0.0
        for pos in range(1, len(route)):
            a, b = nodes[route[pos - 1]], nodes[route[pos]]
            leg = math.hypot(a["x"] - b["x"], a["y"] - b["y"])
            total += leg
            battery -= params["r"] * leg
            clock = max(clock + leg, b["ready"])
            where = f"route {r}, stop {pos} ({b['name']})"
            if battery < -TOL:
                problems.append(f"{where}: battery {battery:.4f}")
            if clock > b["due"] + TOL:
                problems.append(f"{where}: {clock - b['due']:.4f} late")
            if b["kind"] == "c":
                served.append(route[pos])
                load += b["demand"]
                clock += b["service"]
            elif b["kind"] == "f":
                kwh = bought.get(pos, 0.0)
                battery += kwh
                clock += kwh * params["g"]
                if kwh < 0 or battery > params["Q"] + TOL:
                    problems.append(f"{where}: battery overfilled")
        if load > params["C"] + TOL:
            problems.append(f"route {r}: load {load} over {params['C']}")
    want = [i for i, n in enumerate(nodes) if n["kind"] == "c"]
    if sorted(served) != want:
        problems.append("customers not served exactly once")
    return problems, total


__all__ = ["read_raw", "verify"]
