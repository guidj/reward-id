"""Sufficient numbers of windows for exact identification, as base-10 logarithms."""
from __future__ import annotations

import math

import numpy as np

from .structure import inf_norm, M_matrix, min_entry_profile, primitivity_exponent


def _log10_ceil(log10_x):
    """log10(ceil(x)) given log10(x), elementwise; exact when x < 1e15."""
    log10_x = np.asarray(log10_x, dtype=float)
    small = log10_x < 15
    out = log10_x.copy()
    xs = np.ceil(10.0 ** np.where(small, log10_x, 0.0) - 1e-12)
    out[small] = np.log10(np.maximum(xs[small], 1.0))
    return out


def finite_sample_bounds(P: np.ndarray, tau: int, delta: float, t=None, profile=None) -> dict:
    """Sufficient numbers of windows for exact identification, as base-10 logarithms.

    For every integer t >= T (all of them if t is None, up to the end of `profile`),
    with L_t = ceil(t/tau) + 1, q_t = p_t p_min^(tau-1),
    kappa_t = p_t max{p_min, 1/(tau ||M_tau^{-1}||_inf)}:

      (a)  L_t * ceil(log(n/delta) / q_t)
      (b)  L_t * ceil(2 (n + log(1/delta)) / kappa_t)
      (c)  ceil(2 (n + log(1/delta)) / (p_t p_min))      only if tau >= 2t + 1

    Returns the value of each bound minimised over t (and the minimising t), the
    overall minimum, and the quantities at t = T.  `profile` = (T, p_t array) from
    `min_entry_profile`; computed here if omitted (t_max = T + 2000).
    """
    n = len(P)
    if profile is None:
        T0 = primitivity_exponent(P)
        if T0 is None:
            raise ValueError("P is not primitive")
        profile = min_entry_profile(P, T0 + 2000)
    T, pt = profile
    ts = np.arange(T, T + len(pt))
    if t is not None:
        keep = ts == int(t)
        if not keep.any():
            raise ValueError("t outside the profile")
        ts, pt = ts[keep], pt[keep]
    p_min = float(P[P > 0].min())
    Minv_norm = inf_norm(np.linalg.inv(M_matrix(P, tau)))
    L = np.ceil(ts / tau) + 1
    log_pt = np.log10(pt)
    log_q = log_pt + (tau - 1) * math.log10(p_min)
    log_kappa = log_pt + math.log10(max(p_min, 1.0 / (tau * Minv_norm)))
    log_kc = log_pt + math.log10(p_min)
    A = math.log10(math.log(n / delta))
    Bc = math.log10(2.0 * (n + math.log(1.0 / delta)))
    bound_a = np.log10(L) + _log10_ceil(A - log_q)
    bound_b = np.log10(L) + _log10_ceil(Bc - log_kappa)
    bound_c = np.where(tau >= 2 * ts + 1, _log10_ceil(Bc - log_kc), np.inf)
    out = dict(n=n, tau=tau, delta=delta, T=T, p_min=p_min, p_star=float(profile[1][0]),
               Minv_norm=Minv_norm)
    for name, arr in (("a", bound_a), ("b", bound_b), ("c", bound_c)):
        k = int(np.argmin(arr))
        out[f"log10_bound_{name}"] = float(arr[k])
        out[f"t_{name}"] = int(ts[k]) if np.isfinite(arr[k]) else None
    best = min(("a", "b", "c"), key=lambda k: out[f"log10_bound_{k}"])
    out["log10_bound_best"] = out[f"log10_bound_{best}"]
    out["best"] = best
    # quantities at the smallest t considered (t = T unless t was given)
    out["t0"] = int(ts[0])
    out["p_t0"] = float(pt[0])
    out["L_t0"] = int(L[0])
    out["log10_q_t0"] = float(log_q[0])
    out["log10_kappa_t0"] = float(log_kappa[0])
    return out
