"""Structural quantities of a Markov chain: reachability, period, stationary
distribution, and the window second-moment matrix.
"""
from __future__ import annotations

import math

import numpy as np


def reach(A: np.ndarray) -> np.ndarray:
    """Boolean reachability matrix (reflexive-transitive closure of the support of A)."""
    n = len(A)
    B = ((np.asarray(A) > 0) | np.eye(n, dtype=bool)).astype(float)
    return np.linalg.matrix_power(B, n) > 0


def is_irreducible(A: np.ndarray) -> bool:
    return bool(reach(A).all())


def period(P: np.ndarray) -> int:
    """Period of an irreducible chain (gcd of the lengths of its closed walks)."""
    n = len(P)
    level = [-1] * n
    level[0] = 0
    queue = [0]
    g = 0
    while queue:
        u = queue.pop()
        for v in range(n):
            if P[u, v] > 0:
                if level[v] < 0:
                    level[v] = level[u] + 1
                    queue.append(v)
                else:
                    g = math.gcd(g, level[u] + 1 - level[v])
    return abs(g)


def stationary(P: np.ndarray) -> np.ndarray:
    """Stationary distribution of an irreducible chain."""
    n = len(P)
    A = np.vstack([(np.eye(n) - P).T, np.ones((1, n))])
    b = np.zeros(n + 1)
    b[-1] = 1.0
    d = np.linalg.lstsq(A, b, rcond=None)[0]
    return d / d.sum()


def M_matrix(P: np.ndarray, ell: int) -> np.ndarray:
    """M_ell = I + P + ... + P^(ell-1)."""
    M = np.zeros_like(P, dtype=float)
    Q = np.eye(len(P))
    for _ in range(ell):
        M += Q
        Q = Q @ P
    return M


def primitivity_exponent(P: np.ndarray):
    """Smallest T with P^T > 0 entrywise (None if P is not primitive)."""
    n = len(P)
    Q = np.array(P, dtype=float)
    for t in range(1, (n - 1) ** 2 + 2):  # Wielandt's bound
        if (Q > 0).all():
            return t
        Q = Q @ P
    return None


def gram_matrix(P: np.ndarray, tau: int) -> np.ndarray:
    """Closed form of G = E[v v^T] for one window of length tau started from d.

    G = tau D + sum_{k=1}^{tau-1} (tau-k) (D P^k + (P^k)^T D),  D = diag(d).
    """
    d = stationary(P)
    D = np.diag(d)
    G = tau * D
    Pk = np.eye(len(P))
    for k in range(1, tau):
        Pk = Pk @ P
        G = G + (tau - k) * (D @ Pk + Pk.T @ D)
    return G


def inf_norm(A: np.ndarray) -> float:
    return float(np.abs(A).sum(axis=1).max())


def min_entry_profile(P: np.ndarray, t_max: int):
    """T and the array p_t = min_{i,k} (P^t)_{ik} for t = T, T+1, ..., t_max.

    p_t is non-decreasing in t, p_T = p_star, and p_t <= min_k d_k.
    """
    T = primitivity_exponent(P)
    if T is None:
        raise ValueError("P is not primitive")
    Q = np.linalg.matrix_power(np.asarray(P, dtype=float), T)
    out = []
    for _ in range(T, max(T, t_max) + 1):
        out.append(float(Q.min()))
        Q = Q @ P
    return T, np.array(out)
