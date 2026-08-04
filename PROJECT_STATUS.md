# Project Status

## Audit snapshot

- Clean-venv install now succeeds with `pip install -e ".[dev]"`; `requests` is in core dependencies and `dev` is defined for `pytest`, `ruff`, and `rasterio`.
- The OSRM backend is running again on `127.0.0.1:5000` with `--restart unless-stopped`.
- The no-elevation Bengaluru build passes feasibility (`100/100`) and is deterministic across reruns.
- The full elevation-backed Bengaluru build is currently blocked by missing DEM tiles under `data/raw/dem`.
- The documented invariant traps are test-backed: SoC floor slacks, CC-CV tail factor, benchmark SoC band, and cache-key ordering all fail when broken.
- The Schneider r205 published solution still matches the instance matrix and evaluates with `penalty_soc = 0.0`.