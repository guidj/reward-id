"""Reward identification from windowed observations of a Markov reward process.

A Markov reward process on states ``0 .. n-1`` with transition matrix ``P`` pays
reward ``r_i`` at each visit to state ``i``.  The trajectory is observed only through
windows: window ``j`` covers ``tau_j`` consecutive steps and the observer receives
only the aggregate ``<v, r>``, where ``v`` counts visits per state inside the window.
The reward is identifiable from a set of windows whose visit-count vectors span
``R^n``; the identification time is the first ``m`` at which the first ``m`` windows
span ``R^n``.

Submodules: ``chains`` (transition matrices), ``structure`` (reachability, period,
stationary distribution, the window second-moment matrix), ``bounds`` (sufficient
numbers of windows), ``rank`` (exact and modular rank), ``simulate`` (the sampling
kernels), ``exact`` (path enumeration), ``io`` (paths, seeds, JSON bookkeeping),
``cli``/``figures``/``numbers``/``verify`` (drivers), ``experiments`` (the four
studies).

States are 0-based throughout the code.
"""
from . import bounds, chains, exact, io, rank, simulate, structure
from ._numba import HAVE_NUMBA, njit
from .bounds import finite_sample_bounds
from .chains import (
    cooccurrence_chain,
    dense_chain,
    failure_chain,
    failure_chain_variant,
    lazy_ring,
    path_walk,
    periodic_chain,
    ring,
    sparse_chain,
)
from .exact import enumerate_paths
from .io import (
    FIGURES_DIR,
    ROOT,
    RESULTS_DIR,
    SEED,
    load_json,
    meta,
    quantiles,
    save_json,
    seed_sequence,
)
from .rank import PRIME, ModRank, rank_exact, rank_float, rank_jumps, rank_mod
from .simulate import (
    RULE_FIXED,
    RULE_IID,
    RULE_RANDOMISED,
    RULE_STATE,
    cumulative,
    draw_start,
    identification_time,
    identification_times,
    windows_fixed,
    windows_rule,
)
from .structure import (
    M_matrix,
    gram_matrix,
    inf_norm,
    is_irreducible,
    min_entry_profile,
    period,
    primitivity_exponent,
    reach,
    stationary,
)

__all__ = [
    "HAVE_NUMBA", "njit",
    "ring", "lazy_ring", "failure_chain", "failure_chain_variant", "sparse_chain", "dense_chain",
    "path_walk", "cooccurrence_chain", "periodic_chain",
    "reach", "is_irreducible", "period", "stationary", "M_matrix", "primitivity_exponent",
    "gram_matrix", "inf_norm", "min_entry_profile", "finite_sample_bounds",
    "PRIME", "rank_exact", "rank_float", "ModRank", "rank_mod", "rank_jumps",
    "cumulative", "draw_start", "identification_time", "identification_times",
    "windows_fixed", "windows_rule",
    "RULE_STATE", "RULE_IID", "RULE_RANDOMISED", "RULE_FIXED",
    "enumerate_paths",
    "SEED", "ROOT", "RESULTS_DIR", "FIGURES_DIR", "seed_sequence", "meta",
    "save_json", "load_json", "quantiles",
]
