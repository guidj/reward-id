"""Markov-chain constructors used by the experiments."""
from __future__ import annotations

import numpy as np


def ring(n: int) -> np.ndarray:
    """Deterministic cycle 0 -> 1 -> ... -> n-1 -> 0 (period n)."""
    P = np.zeros((n, n))
    for i in range(n):
        P[i, (i + 1) % n] = 1.0
    return P


def lazy_ring(n: int, eps: float) -> np.ndarray:
    """Ring with a self-loop of probability eps at every state (aperiodic for eps > 0)."""
    return (1.0 - eps) * ring(n) + eps * np.eye(n)


def failure_chain(rho: float = 0.5) -> np.ndarray:
    """Three-state ergodic chain 0 -> 1 -> 2 -> 0 with a self-loop at state 0.

    State 0 stays with probability rho and otherwise moves to 1; 1 moves to 2 and 2
    to 0.  Under the state rule tau = (1, 2, 1) a window started at 0 is the vector
    e_0 and a window started at 1 the vector e_1 + e_2, so the rank stays at 2.
    """
    return np.array([[rho, 1.0 - rho, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]])


def failure_chain_variant(rho: float = 0.5) -> np.ndarray:
    """`failure_chain` with state 1 moving to 0 or 2 with probability 1/2 each.

    Under the state rule tau = (1, 2, 1) state 2 still never starts a window, but the
    windows started at 1 are now e_1 + e_2 or e_0 + e_1, so the three vectors
    e_0, e_0 + e_1, e_1 + e_2 span R^3 and the reward is identifiable.
    """
    return np.array([[rho, 1.0 - rho, 0.0], [0.5, 0.0, 0.5], [1.0, 0.0, 0.0]])


def sparse_chain(n: int, rng: np.random.Generator, degree: int = 3) -> np.ndarray:
    """Ring + self-loop + (degree-2) random extra edges, uniform probabilities.

    Irreducible (ring) and aperiodic (self-loops) by construction.
    """
    P = np.zeros((n, n))
    for i in range(n):
        nb = {i, (i + 1) % n}
        while len(nb) < min(degree, n):
            nb.add(int(rng.integers(n)))
        for k in nb:
            P[i, k] = 1.0 / len(nb)
    return P


def dense_chain(n: int, rng: np.random.Generator) -> np.ndarray:
    """Rows drawn independently from a flat Dirichlet distribution."""
    return rng.dirichlet(np.ones(n), size=n)


def path_walk(n: int) -> np.ndarray:
    """Lazy random walk on a path: stay / left / right with probability 1/3 each."""
    P = np.zeros((n, n))
    for i in range(n):
        P[i, i] += 1.0 / 3.0
        P[i, min(i + 1, n - 1)] += 1.0 / 3.0
        P[i, max(i - 1, 0)] += 1.0 / 3.0
    return P


def cooccurrence_chain(n: int, eps: float) -> np.ndarray:
    """Co-occurrence chain: every visit to x = n-2 is followed by a visit to z = n-1,
    and x is the only predecessor of z.

    States 0..n-3 form a lazy ring (stay or advance with probability 1/2 each).
    From state 0 the chain moves with probability eps to x = n-2; x moves surely
    to z = n-1, and z moves surely to state 1.  Irreducible and aperiodic.
    """
    nb = n - 2
    if nb < 2:
        raise ValueError("need n >= 4")
    x, z = nb, nb + 1
    P = np.zeros((n, n))
    for i in range(nb):
        P[i, i] += 0.5
        P[i, (i + 1) % nb] += 0.5
    P[0] *= 1.0 - eps
    P[0, x] = eps
    P[x, z] = 1.0
    P[z, 1] = 1.0
    return P


def periodic_chain(class_sizes, rng: np.random.Generator, alpha: float = 1.0) -> np.ndarray:
    """Random irreducible chain whose period is len(class_sizes).

    States are grouped in cyclic classes C_0, ..., C_{p-1}; every state of C_c moves
    to a random state of C_{c+1} with strictly positive (Dirichlet(alpha)) probabilities.
    """
    p = len(class_sizes)
    offs = np.concatenate([[0], np.cumsum(class_sizes)])
    n = int(offs[-1])
    P = np.zeros((n, n))
    for c in range(p):
        nxt = (c + 1) % p
        for i in range(offs[c], offs[c + 1]):
            P[i, offs[nxt]:offs[nxt + 1]] = rng.dirichlet(alpha * np.ones(class_sizes[nxt]))
    return P
