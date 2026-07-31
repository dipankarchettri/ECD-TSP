"""Project-root path resolver.

Walks up from __file__ until it finds pyproject.toml.  Every data path in
the project must go through project_root() so raw responses never land
inside src/.
"""

from __future__ import annotations

from pathlib import Path


def project_root() -> Path:
    """Return the directory containing pyproject.toml."""
    here = Path(__file__).resolve()
    for parent in [here, *here.parents]:
        if (parent / "pyproject.toml").exists():
            return parent
    # Fallback: CWD if it contains pyproject.toml.
    cwd = Path.cwd()
    if (cwd / "pyproject.toml").exists():
        return cwd
    raise FileNotFoundError("pyproject.toml not found — cannot resolve project root")


def data_raw_dir() -> Path:
    return project_root() / "data" / "raw"


def data_cache_dir() -> Path:
    return project_root() / "data" / "cache"


def data_instances_dir() -> Path:
    return project_root() / "data" / "instances"


# One-shot sanity check on import — fails loudly if resolver points at
# the package instead of the repo root.
_root = project_root()
assert _root.name == "ECD-TSP", f"project_root() resolved to {_root}, expected ECD-TSP"
assert (_root / "src").exists(), (
    f"project_root() {_root} has no src/ — resolver is wrong"
)
