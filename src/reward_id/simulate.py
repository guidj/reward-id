"""Simulation kernels for windowed observations of a Markov chain.

Optionally compiled with numba; identical results either way, because all random
numbers are drawn by a NumPy Generator outside the kernels.
"""
from __future__ import annotations

import numpy as np

from ._numba import njit
from .rank import _rank_add, PRIME


def cumulative(P: np.ndarray) -> np.ndarray:
    C = np.cumsum(np.asarray(P, dtype=float), axis=1)
    C[:, -1] = 1.0
    return np.ascontiguousarray(C)


@njit(cache=True)
def _next_state(C, s, u):
    k = 0
    while C[s, k] <= u:
        k += 1
    return k


@njit(cache=True)
def _advance_fixed(C, tau, U, s, B, piv, visited, st, p):
    """Run len(U)//tau windows of fixed length tau, or stop when the rank is n.

    st = [rank, windows, states visited, steps, m_star, cover time]; updated in place.
    """
    n = C.shape[0]
    nwin = U.shape[0] // tau
    v = np.zeros(n, np.int64)
    pos = 0
    for _ in range(nwin):
        if st[0] == n:
            break
        for k in range(n):
            v[k] = 0
        for _h in range(tau):
            v[s] += 1
            if not visited[s]:
                visited[s] = True
                st[2] += 1
                if st[2] == n:
                    st[5] = st[3] + 1
            st[3] += 1
            s = _next_state(C, s, U[pos])
            pos += 1
        st[1] += 1
        st[0] = _rank_add(v, B, piv, st[0], p)
        if st[0] == n:
            st[4] = st[1]
    return s


@njit(cache=True)
def _windows_fixed(C, tau, U, s, V):
    """Fill V (m x n) with the visit counts of m consecutive windows of length tau."""
    pos = 0
    for j in range(V.shape[0]):
        for _h in range(tau):
            V[j, s] += 1
            s = _next_state(C, s, U[pos])
            pos += 1
    return s


@njit(cache=True)
def _windows_rule(C, s, U, V, starts, lens, mode, tau_state, support, eps, l0):
    """Windows whose lengths follow a rule.

    mode 0: tau_j = tau_state[S_{t_j}]                      (state-dependent rule)
    mode 1: tau_j i.i.d. uniform on `support`               (exogenous)
    mode 2: tau_j = l0 with probability eps, else mode 0    (randomised rule)
    mode 3: tau_j = l0                                      (fixed length)
    """
    pos = 0
    for j in range(V.shape[0]):
        if mode == 0:
            ell = tau_state[s]
        elif mode == 1:
            ell = support[int(U[pos] * support.shape[0])]
            pos += 1
        elif mode == 2:
            if U[pos] < eps:
                ell = l0
            else:
                ell = tau_state[s]
            pos += 1
        else:
            ell = l0
        starts[j] = s
        lens[j] = ell
        for _h in range(ell):
            V[j, s] += 1
            s = _next_state(C, s, U[pos])
            pos += 1
    return s


def draw_start(P: np.ndarray, rng: np.random.Generator, s0=None) -> int:
    """State at the first window start t_1 = 1: S_0 (uniform unless given), one step."""
    n = len(P)
    s = int(rng.integers(n)) if s0 is None else int(s0)
    return int(rng.choice(n, p=P[s]))


def identification_time(P, tau, rng, s=None, mmax=10 ** 7, C=None, init=None):
    """First m such that the first m windows of length tau span R^n, and cover time.

    The first window starts at s if given; otherwise at a state drawn from `init`
    (a probability vector, e.g. the stationary distribution) if given; otherwise
    S_0 is uniform and the first window starts one step later (t_1 = 1).
    Returns (m_star, t_cov); m_star = -1 if the rank is still deficient after mmax
    windows.  t_cov is the number of steps, counted from the first window start,
    needed to visit every state (-1 if not reached).
    """
    n = len(P)
    if C is None:
        C = cumulative(P)
    if s is None:
        s = int(rng.choice(n, p=init)) if init is not None else draw_start(P, rng)
    B = np.zeros((n, n), dtype=np.int64)
    piv = np.zeros(n, dtype=np.int64)
    visited = np.zeros(n, dtype=np.bool_)
    st = np.zeros(6, dtype=np.int64)
    st[4] = -1
    st[5] = -1
    chunk = max(64, 8 * n)
    while st[0] < n and st[1] < mmax:
        nwin = int(min(chunk, mmax - st[1]))
        s = _advance_fixed(C, tau, rng.random(nwin * tau), s, B, piv, visited, st, PRIME)
        chunk = min(2 * chunk, 1 << 16)
    return int(st[4]), int(st[5])


def identification_times(P, tau, runs, rng, mmax=10 ** 7, init=None):
    """`runs` independent identification times and cover times (see identification_time)."""
    C = cumulative(P)
    m = np.empty(runs, dtype=np.int64)
    cov = np.empty(runs, dtype=np.int64)
    for i in range(runs):
        m[i], cov[i] = identification_time(P, tau, rng, mmax=mmax, C=C, init=init)
    return m, cov


def windows_fixed(P, tau, m, rng, s=None, C=None):
    """Visit-count matrix (m x n) of m consecutive windows of fixed length tau."""
    if C is None:
        C = cumulative(P)
    if s is None:
        s = draw_start(P, rng)
    V = np.zeros((m, len(P)), dtype=np.int64)
    _windows_fixed(C, tau, rng.random(m * tau), int(s), V)
    return V


RULE_STATE, RULE_IID, RULE_RANDOMISED, RULE_FIXED = 0, 1, 2, 3


def windows_rule(P, m, rng, mode, tau_state=None, support=None, eps=0.0, l0=1, s=None, C=None):
    """Visit counts, start states and lengths of m windows generated by a rule."""
    n = len(P)
    if C is None:
        C = cumulative(P)
    if s is None:
        s = draw_start(P, rng)
    tau_state = np.ones(n, dtype=np.int64) if tau_state is None else np.asarray(tau_state, dtype=np.int64)
    support = np.ones(1, dtype=np.int64) if support is None else np.asarray(support, dtype=np.int64)
    tmax = int(max(tau_state.max(), support.max(), l0))
    V = np.zeros((m, n), dtype=np.int64)
    starts = np.zeros(m, dtype=np.int64)
    lens = np.zeros(m, dtype=np.int64)
    _windows_rule(C, int(s), rng.random(m * (tmax + 1)), V, starts, lens,
                  int(mode), tau_state, support, float(eps), int(l0))
    return V, starts, lens
