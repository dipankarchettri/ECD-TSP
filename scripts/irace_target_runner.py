"""irace target-runner (docs/08 sec E1).

Called by irace as:
    target-runner <config-id> <instance-id> <seed> <instance-name> <params...>

Runs the GA once with the given parameter overrides on the given Schneider
instance and seed, at a shortened tuning budget (20s, vs. 60s for the E2
runs actually reported -- a scoped-down tuning cost, matching this
project's established pattern of documenting scope-down decisions rather
than silently running the full 60s x maxExperiments). Prints the gap to
best-known (%) to stdout -- irace minimises this -- rather than raw
distance, so instances of different scale contribute comparably to one
tuning objective.
"""

from __future__ import annotations

import contextlib
import io
import os
import sys

import yaml

from evrp.config import GAConfig
from evrp.data.benchmark import parse_schneider
from evrp.ga.engine import run_ga
from evrp.model.energy import AbstractUnitRateModel

TUNING_BUDGET_S = float(os.environ.get("IRACE_TUNING_BUDGET_S", "20.0"))
BASE_CONFIG_PATH = "configs/experiment/e2_static_pilot.yaml"
SCHNEIDER_DIR = "data/instances/benchmark/schneider"
BEST_KNOWN_PATH = "data/instances/benchmark/best_known.yaml"


def _parse_params(argv: list[str]) -> dict:
    """argv is ['--flag', 'value', '--flag2', 'value2', ...]."""
    out = {}
    i = 0
    while i < len(argv):
        flag = argv[i].lstrip("-")
        value = argv[i + 1]
        out[flag] = value
        i += 2
    return out


def _coerce(cfg_dict: dict, key: str, raw: str) -> None:
    if raw in ("true", "false"):
        cfg_dict[key] = raw == "true"
        return
    try:
        cfg_dict[key] = int(raw)
    except ValueError:
        cfg_dict[key] = float(raw)


def main() -> None:
    # argv[1]=config_id, argv[2]=instance_id, argv[3]=seed, argv[4]=instance_name
    seed = int(sys.argv[3])
    instance_name = sys.argv[4]
    param_args = sys.argv[5:]

    base = yaml.safe_load(open(BASE_CONFIG_PATH))
    overrides = _parse_params(param_args)
    for key, raw in overrides.items():
        _coerce(base, key, raw)
    # use_local_search stays as the frozen baseline's value (true) -- not tuned,
    # since the E2 pilot already established it's never the worst option.
    cfg_dict = dict(base)
    cfg_dict["budget_seconds"] = TUNING_BUDGET_S
    cfg = GAConfig(**cfg_dict)

    inst = parse_schneider(f"{SCHNEIDER_DIR}/{instance_name}.txt")
    energy_model = AbstractUnitRateModel(rate=inst.metadata["energy_rate"])
    vehicle = inst.vehicles[0]
    stations = {s.id: s for s in inst.stations}

    best_known = yaml.safe_load(open(BEST_KNOWN_PATH))
    bk_entry = best_known["schneider"].get(instance_name, {})
    bk_obj = bk_entry.get("objective")

    with contextlib.redirect_stdout(io.StringIO()):
        routes, cost, gens, evals, diag = run_ga(
            inst, vehicle, energy_model, stations, cfg, seed=seed
        )
    total_distance = sum(
        float(inst.distance_m[route[k], route[k + 1]])
        for route in routes
        for k in range(len(route) - 1)
    )
    if bk_obj:
        gap_pct = 100.0 * (total_distance - bk_obj) / bk_obj
    else:
        gap_pct = total_distance  # fallback, should not happen for TRAIN set

    print(gap_pct)


if __name__ == "__main__":
    main()
