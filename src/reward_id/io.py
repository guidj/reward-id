"""Paths, seeds, and JSON bookkeeping shared by the experiments and drivers.

The output directories are read from this module at call time.  To redirect them,
rebind `reward_id.io.RESULTS_DIR` / `reward_id.io.FIGURES_DIR`, or set the
environment variables `REWARD_ID_RESULTS` / `REWARD_ID_FIGURES`.
"""
from __future__ import annotations

import json
import os
import platform
from pathlib import Path

import numpy as np

from ._numba import HAVE_NUMBA
from .rank import PRIME

ROOT = Path(__file__).resolve().parents[2]

RESULTS_DIR = Path(os.environ.get("REWARD_ID_RESULTS", ROOT / "results"))
FIGURES_DIR = Path(os.environ.get("REWARD_ID_FIGURES", ROOT / "figures"))

SEED = 20261114


def seed_sequence(*keys) -> np.random.Generator:
    """Deterministic generator indexed by a tuple of integers."""
    return np.random.default_rng(np.random.SeedSequence([int(k) for k in keys]))


def meta(**extra) -> dict:
    info = dict(seed=SEED, numba=HAVE_NUMBA, numpy=np.__version__,
                python=platform.python_version(), prime=PRIME)
    if HAVE_NUMBA:
        import numba

        info["numba_version"] = numba.__version__
    info.update(extra)
    return info


def _jsonable(x):
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return _jsonable(x.tolist())
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, (np.bool_,)):
        return bool(x)
    return x


def save_json(name: str, obj) -> str:
    os.makedirs(RESULTS_DIR, exist_ok=True)
    path = os.path.join(RESULTS_DIR, name)
    with open(path, "w") as f:
        json.dump(_jsonable(obj), f, indent=1, sort_keys=True)
        f.write("\n")
    return path


def load_json(name: str):
    with open(os.path.join(RESULTS_DIR, name)) as f:
        return json.load(f)


def quantiles(x, qs=(0.05, 0.25, 0.5, 0.75, 0.95)) -> dict:
    x = np.asarray(x, dtype=float)
    return {f"q{int(round(100 * q)):02d}": float(np.quantile(x, q)) for q in qs}
