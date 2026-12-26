"""SUPERSEDED by scripts/run_e4.py; kept for the record of the first E4.

E4 -- RQ2: re-optimisation scope x disruption intensity (docs/08 sec
E4, Week 12). See configs/experiment/e4_dynamic_grid.yaml for the scoped-
down grid design and why it differs from the full 1800-run spec.

Resumable: each (policy, intensity, seed) cell already present in
output_path is skipped, so a crash or interruption doesn't lose completed
work. Results are appended and written back as one Parquet file per run
(small grid, no need for a streaming writer).
"""

from __future__ import annotations

import time

import pandas as pd
import yaml

from evrp.config import GAConfig
from evrp.domain.entities import Instance
from evrp.dynamic.engine import run_dynamic
from evrp.model.energy import ConstantRateModel
from evrp.paths import project_root

ROOT = project_root()
CONFIG_PATH = ROOT / "configs/experiment/e4_dynamic_grid.yaml"


def _load_config() -> dict:
    return yaml.safe_load(CONFIG_PATH.read_text())


def _ga_config(cfg: dict) -> GAConfig:
    ga_cfg = dict(cfg["ga"])
    ga_cfg["budget_seconds"] = cfg["static_budget_seconds"]
    return GAConfig(**ga_cfg)


def _summarise_outcomes(outcomes: list) -> dict:
    n = len(outcomes)
    accepted = sum(1 for o in outcomes if o.accepted and o.reason != "p0_direct")
    skip_reasons = ("p0_direct", "no_affected_vehicle")
    real_reopt = [o for o in outcomes if o.reason not in skip_reasons]
    wall_times = [o.wall_s for o in real_reopt]
    churn_times = [o.churn["time"] for o in real_reopt if o.churn is not None]
    return dict(
        n_events=n,
        n_accepted=accepted,
        n_real_reoptimisations=len(real_reopt),
        mean_wall_s=(sum(wall_times) / len(wall_times)) if wall_times else 0.0,
        p95_wall_s=(
            sorted(wall_times)[max(0, int(0.95 * len(wall_times)) - 1)]
            if wall_times else 0.0
        ),
        mean_churn_time_s=(sum(churn_times) / len(churn_times)) if churn_times else 0.0,
    )


def main():
    cfg = _load_config()
    inst = Instance.from_json(ROOT / cfg["instance_path"])
    vehicle = inst.vehicles[0]
    stations = {s.id: s for s in inst.stations}
    energy_model = ConstantRateModel(cfg["constant_rate_kwh_per_km"])
    ga_cfg = _ga_config(cfg)

    output_path = ROOT / cfg["output_path"]
    done = set()
    rows: list[dict] = []
    if output_path.exists():
        existing = pd.read_parquet(output_path)
        rows = existing.to_dict("records")
        done = {(r["policy"], r["intensity"], r["seed"]) for r in rows}
        print(f"Resuming: {len(done)} cells already done.")

    cells = [
        (policy, intensity_name, seed)
        for policy in cfg["policies"]
        for intensity_name in cfg["intensities"]
        for seed in cfg["seeds"]
    ]
    total = len(cells)
    print(f"E4 grid: {total} cells ({total - len(done)} remaining).")

    for i, (policy, intensity_name, seed) in enumerate(cells, 1):
        if (policy, intensity_name, seed) in done:
            continue
        rates = cfg["intensities"][intensity_name]
        print(
            f"[{i}/{total}] policy={policy} intensity={intensity_name} seed={seed}",
            flush=True,
        )

        t0 = time.perf_counter()
        _routes, cost, _gens, _evals, diagnostics = run_dynamic(
            inst, vehicle, energy_model, stations, ga_cfg, seed=seed,
            disruption_rate=rates["new_request_rate"],
            customer_cancel_rate=rates["customer_cancel_rate"],
            station_outage_rate=rates["station_outage_rate"],
            policy_name=policy, held_out_fraction=cfg["held_out_fraction"],
        )
        wall_total = time.perf_counter() - t0

        summary = _summarise_outcomes(diagnostics["reoptimise_outcomes"])
        rows.append(dict(
            policy=policy, intensity=intensity_name, seed=seed,
            final_cost=cost, wall_total_s=wall_total,
            n_cancelled=len(diagnostics["cancelled_customer_ids"]),
            **summary,
        ))

        pd.DataFrame(rows).to_parquet(output_path, index=False)

    print(f"\nWrote {len(rows)} rows to {output_path}")


if __name__ == "__main__":
    main()
