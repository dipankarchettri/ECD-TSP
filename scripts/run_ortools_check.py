"""Is the morning plan any good? This project's search against OR-Tools on the
same orders, vans, prices and time (docs/11 sec 11.6).

    python scripts/run_ortools_check.py --config configs/experiment/ortools_check.yaml
"""

from __future__ import annotations

import argparse
import contextlib
import io
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd
import yaml

from evrp.paths import project_root

ROOT = project_root()


def run_case(path: str, seed: int, cfg: dict) -> dict:
    from evrp.config import GAConfig, load_dynamic_config
    from evrp.costs import load_costs
    from evrp.domain.entities import Instance
    from evrp.dynamic.engine import initial_plan
    from evrp.dynamic.hindsight import book_vans
    from evrp.dynamic.kpi import executed_cost
    from evrp.model.energy import ConstantRateModel
    from evrp.optimise.baselines.ortools_baseline import solve_without_charging
    from evrp.optimise.evaluator import evaluate_route
    from evrp.rng import make_rng

    costs, rate = load_costs(), cfg["constant_rate_kwh_per_km"]
    inst = costs.price_stations(Instance.from_json(ROOT / path))
    vehicle, model = inst.vehicles[0], ConstantRateModel(rate)
    ga = GAConfig(**cfg["ga"])
    unbooked = costs.ga_config(ga, vans_booked=False)
    dynamic = costs.dynamic_config(load_dynamic_config())
    with contextlib.redirect_stdout(io.StringIO()):
        one_trip, held_out, _ = initial_plan(
            inst, vehicle, model, unbooked, seed, cfg["held_out_fraction"])
        routes, state = book_vans(
            inst, one_trip, held_out, vehicle, model, unbooked, dynamic,
            cfg["morning_lateness_per_hour"] / 3600.0, cfg["polish_seconds"],
            make_rng(seed, "polish"))
    ours, kpi = executed_cost(state, inst, unbooked, dynamic)
    orders = sorted({c.id for c in inst.customers} - set(held_out))
    other = solve_without_charging(
        inst, orders, vehicle, len(one_trip), costs.objective, rate,
        costs.van_per_day, len(one_trip),
        cfg["ga"]["budget_seconds"] + cfg["polish_seconds"])
    row = dict(instance=Path(path).stem, seed=seed, ours=ours.total,
               ours_vans=len(routes), one_trip_vans=len(one_trip),
               lateness=kpi["lateness"], charged_kwh=kpi["charged_kwh"], ortools=None)
    if other is not None:
        checked = [evaluate_route(r, inst, model, vehicle, {}) for r in other]
        served = sorted(n for r in other for n in r if n)
        if not all(r.feasible for r in checked) or served != orders:
            raise AssertionError("OR-Tools' plan breaks a rule of the model")
        row |= dict(
            ortools_vans=len(other),
            ortools=sum(costs.objective.apply(r.cost) for r in checked)
            + costs.van_per_day * len(other))
    return row


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", type=Path, required=True)
    cfg = yaml.safe_load(ap.parse_args().config.read_text())
    out = ROOT / f"{cfg['output']}.parquet"
    if out.exists():
        raise FileExistsError(f"{out} exists; results are never overwritten")
    cases = [(p, s) for p in cfg["instances"] for s in cfg["seeds"]]
    with ProcessPoolExecutor(cfg["workers"]) as pool:
        rows = list(pool.map(
            run_case, *zip(*cases, strict=True), [cfg] * len(cases)))
    df = pd.DataFrame(rows)
    df["ours_dearer_pct"] = 100 * (df["ours"] / df["ortools"] - 1)
    out.parent.mkdir(exist_ok=True)
    df.to_parquet(out, index=False)
    print(df.round(2).to_string())
    print(df.groupby("instance")["ours_dearer_pct"].describe().round(2).to_string())


if __name__ == "__main__":
    main()
