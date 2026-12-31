"""When is re-planning worth it? (docs/11): policies, hindsight and placebo.

    python scripts/run_replanning.py --config configs/experiment/<name>.yaml

One job is one day: an (instance, intensity, seed) with one initial plan and
one set of disruptions that every policy faces. On top of the policies each
day gets

* a hindsight plan (evrp.dynamic.hindsight), the best found by a search that
  knows the whole day. It also starts from what the policies drove;
* placebo runs: as many re-plans at the same times, but nothing happened.
  What a policy saves there is not a reaction to anything.

Resumable: finished days are skipped. Every run is checked by
evrp.dynamic.kpi.check_run.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
import yaml

from evrp.paths import project_root

ROOT = project_root()
PARTS = ("distance", "energy", "time", "battery", "penalty_tw", "penalty_unserved")


def _replans(outcomes: list) -> dict:
    ran = [o for o in outcomes if o.old_cost is not None]
    kept = [o for o in ran if o.accepted]
    return dict(
        n_events=len(outcomes), n_replans=len(ran), n_kept=len(kept),
        # What drivers notice: customers given to another van, and how many
        # times some van got a new list.
        n_moved=sum(o.n_moved for o in kept),
        n_van_changes=sum(len(o.scope) for o in kept if o.churn["edges"] > 0),
        churn_edges=sum(o.churn["edges"] for o in kept),
        wall_mean_s=sum(o.wall_s for o in ran) / len(ran) if ran else 0.0,
        wall_max_s=max((o.wall_s for o in ran), default=0.0),
    )


def run_day(path: str, level: str, seed: int, cfg: dict) -> list[dict]:
    from evrp import clock
    from evrp.config import GAConfig, load_dynamic_config
    from evrp.costs import load_costs
    from evrp.domain.entities import Instance
    from evrp.dynamic.engine import day_events, initial_plan, run_dynamic
    from evrp.dynamic.events import DisruptionRates, Event, EventType
    from evrp.dynamic.hindsight import book_vans, known_day, solve_hindsight
    from evrp.dynamic.kpi import executed_cost, recovery_cost
    from evrp.model.energy import ConstantRateModel
    from evrp.rng import make_rng

    clock.use(cfg["budget_clock"])
    t_wall, t_cpu = time.perf_counter(), time.process_time()
    costs = load_costs(**cfg.get("costs", {}))
    inst = costs.price_stations(Instance.from_json(ROOT / path))
    model = ConstantRateModel(cfg["constant_rate_kwh_per_km"])
    vehicle = inst.vehicles[0]
    ga = GAConfig(**cfg["ga"])
    booked = costs.ga_config(ga, vans_booked=True)
    base = costs.dynamic_config(load_dynamic_config(**cfg.get("dynamic", {})))
    key = dict(instance=Path(path).stem, intensity=level, seed=seed)

    def figures(state, instance):
        cost, kpi = executed_cost(state, instance, booked, base)
        towing = recovery_cost(state, instance, booked)
        return dict(
            cost=cost.total + towing, cost_recovery=towing,
            **{f"cost_{k}": getattr(cost, k) for k in PARTS}, **kpi)

    rows: list[dict] = []
    with contextlib.redirect_stdout(io.StringIO()):
        routes, held_out, stats = initial_plan(
            inst, vehicle, model, costs.ga_config(ga, vans_booked=False), seed,
            cfg["held_out_fraction"])
        # Go on with the search the joint policies use, so that they do not win
        # by finishing its work. Only the vans it needs are booked: spare ones
        # would make reacting look free.
        t0 = time.perf_counter()
        routes, state = book_vans(
            inst, routes, held_out, vehicle, model,
            costs.ga_config(ga, vans_booked=False), base,
            cfg["morning_lateness_per_hour"] / 3600.0, cfg["polish_seconds"],
            make_rng(seed, "polish"))
        plan = routes, held_out, stats
        rows.append({
            **key, "day": "undisturbed", "policy": "plan", **figures(state, inst),
            "wall_mean_s": time.perf_counter() - t0,
            "routes": json.dumps(routes), "held_out": json.dumps(list(held_out))})

        rates = DisruptionRates(**cfg["intensities"][level])
        events = day_events(
            rates, inst, held_out, len(routes), base.surge_area_share, seed)
        rng = make_rng(seed, "placebo")
        reviews = [
            Event(EventType.REVIEW, e.time, {"vehicle_id": int(v)})
            for e, v in zip(
                events, rng.integers(0, len(routes), len(events)), strict=True)]

        driven = []
        for day_kind, stream in (("disrupted", events), ("placebo", reviews)):
            for name, policy in cfg["policies"].items():
                if day_kind == "placebo" and not policy.get("placebo"):
                    continue
                row = {**key, "day": day_kind, "policy": name, "error": None}
                dyn = base.model_copy(update=dict(
                    wait_first=policy.get("wait_first", base.wait_first),
                    replan_solver=policy.get("solver", "joint"),
                    policy_budget_s={
                        **base.policy_budget_s,
                        policy["scope"]: policy.get("budget_s", 0.0)}))
                try:
                    done, cost, _g, _e, diag = run_dynamic(
                        inst, vehicle, model, {s.id: s for s in inst.stations},
                        booked, seed=seed, policy_name=policy["scope"], plan=plan,
                        dynamic=dyn, events=stream)
                    parts = diag["cost_breakdown"]
                    row |= dict(
                        cost=cost + diag["recovery_cost"],
                        cost_recovery=diag["recovery_cost"],
                        **{f"cost_{k}": getattr(parts, k) for k in PARTS},
                        **diag["kpi"], **_replans(diag["reoptimise_outcomes"]),
                        routes=json.dumps(done))
                    if day_kind == "disrupted":
                        driven.append((row["cost"], done))
                except Exception as exc:  # one bad run must not end the batch
                    row["error"] = f"{type(exc).__name__}: {exc}"
                rows.append(row)

        row = {**key, "day": "disrupted", "policy": "hindsight", "error": None}
        try:
            driven.sort(key=lambda d: d[0])
            day = known_day(inst, events, held_out, base)
            t0 = time.perf_counter()
            state = solve_hindsight(
                day, [routes, driven[0][1]], vehicle, model, booked, base,
                cfg["hindsight_seconds"], make_rng(seed, "hindsight"))
            found = figures(state, day.instance)
            found["wall_mean_s"] = time.perf_counter() - t0
            row |= found
            row["routes"] = json.dumps(
                [vs.executed for vs in state.vehicles.values()])
            # It starts from this very day, so it can only be cheaper. Kept, not
            # dropped: such a day is a bug to be understood.
            if found["cost"] > driven[0][0] + 0.01:
                row["warning"] = f"dearer than a policy: {found['cost']:.1f}"
        except Exception as exc:
            row["error"] = f"{type(exc).__name__}: {exc}"
        rows.append(row)
    # How much of a core the day got: low when other programs were busy.
    rows[0]["cpu_share"] = (time.process_time() - t_cpu) / (
        time.perf_counter() - t_wall)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", type=Path, required=True)
    cfg = yaml.safe_load(ap.parse_args().config.read_text())
    jsonl = ROOT / f"{cfg['output']}.jsonl"
    jsonl.parent.mkdir(exist_ok=True)
    rows = (
        [json.loads(x) for x in jsonl.read_text().splitlines()]
        if jsonl.exists() else [])
    done = {(r["instance"], r["intensity"], r["seed"]) for r in rows}
    todo = [
        (path, level, seed) for seed in cfg["seeds"] for path in cfg["instances"]
        for level in cfg["intensities"] if (Path(path).stem, level, seed) not in done]
    print(f"{len(todo)} days to do, {len(done)} done", flush=True)

    os.environ["OMP_NUM_THREADS"] = "1"
    start = time.perf_counter()
    with jsonl.open("a") as f, ProcessPoolExecutor(cfg["workers"]) as pool:
        futures = [pool.submit(run_day, *day, cfg) for day in todo]
        for i, future in enumerate(as_completed(futures), 1):
            new = future.result()
            rows += new
            f.write("".join(json.dumps(r) + "\n" for r in new))
            f.flush()
            for r in new:
                trouble = r.get("error") or r.get("warning")
                if trouble:
                    print("PROBLEM", r["instance"], r["intensity"], r["seed"],
                          r["day"], r["policy"], trouble, flush=True)
            rate = (time.perf_counter() - start) / i
            print(f"{i}/{len(todo)}, {rate * (len(todo) - i) / 3600:.1f} h left",
                  flush=True)
    pd.DataFrame(rows).to_parquet(ROOT / f"{cfg['output']}.parquet", index=False)


if __name__ == "__main__":
    main()
