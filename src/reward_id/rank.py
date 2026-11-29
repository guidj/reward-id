"""Exact and modular rank of integer visit-count vectors."""
from __future__ import annotations

from fractions import Fraction

import numpy as np

from ._numba import njit

PRIME = 2147483647  # 2^31 - 1; products of two residues fit in int64


def rank_exact(rows) -> int:
    """Rank over the rationals of a small integer matrix (exact, Fractions)."""
    A = [[Fraction(int(x)) for x in row] for row in rows]
    if not A:
        return 0
    ncol = len(A[0])
    rank = 0
    for c in range(ncol):
        piv = None
        for r in range(rank, len(A)):
            if A[r][c] != 0:
                piv = r
                break
        if piv is None:
            continue
        A[rank], A[piv] = A[piv], A[rank]
        pv = A[rank][c]
        A[rank] = [x / pv for x in A[rank]]
        for r in range(len(A)):
            if r != rank and A[r][c] != 0:
                f = A[r][c]
                A[r] = [x - f * y for x, y in zip(A[r], A[rank])]
        rank += 1
        if rank == len(A):
            break
    return rank


def rank_float(W, tol: float = 1e-9) -> int:
    W = np.atleast_2d(np.asarray(W, dtype=float))
    s = np.linalg.svd(W, compute_uv=False)
    return int((s > tol * max(1.0, s[0])).sum()) if s.size else 0


@njit(cache=True)
def _modinv(a, p):
    result = 1
    base = a % p
    e = p - 2
    while e > 0:
        if e & 1:
            result = (result * base) % p
        base = (base * base) % p
        e >>= 1
    return result


@njit(cache=True)
def _rank_add(v, B, piv, rank, p):
    """Insert the integer vector v into the reduced echelon basis B[:rank] (mod p).

    v (entries in [0, p)) is overwritten.  Returns the new rank.
    """
    n = v.shape[0]
    for r in range(rank):
        f = v[piv[r]]
        if f != 0:
            g = p - f
            for k in range(n):
                v[k] = (v[k] + g * B[r, k]) % p
    c = -1
    for k in range(n):
        if v[k] != 0:
            c = k
            break
    if c < 0:
        return rank
    inv = _modinv(v[c], p)
    for k in range(n):
        v[k] = (v[k] * inv) % p
    for r in range(rank):
        f = B[r, c]
        if f != 0:
            g = p - f
            for k in range(n):
                B[r, k] = (B[r, k] + g * v[k]) % p
    for k in range(n):
        B[rank, k] = v[k]
    piv[rank] = c
    return rank + 1


class ModRank:
    """Incremental rank of integer vectors over GF(PRIME).

    Rank over GF(p) never exceeds the rank over Q, so `rank == n` certifies that the
    vectors span R^n.  A vector that is independent over Q is misclassified as
    dependent with probability about 1/p (5e-10).
    """

    def __init__(self, n: int):
        self.n = n
        self.B = np.zeros((n, n), dtype=np.int64)
        self.piv = np.zeros(n, dtype=np.int64)
        self.rank = 0

    def add(self, v) -> bool:
        w = np.asarray(v, dtype=np.int64) % PRIME
        new = _rank_add(w.copy(), self.B, self.piv, self.rank, PRIME)
        grew = new > self.rank
        self.rank = int(new)
        return grew


def rank_mod(rows, n=None) -> int:
    rows = np.atleast_2d(np.asarray(rows))
    R = ModRank(rows.shape[1] if n is None else n)
    for v in rows:
        if R.rank == R.n:
            break
        R.add(v)
    return R.rank


def rank_jumps(V):
    """Indices (1-based window counts) at which the rank of the first m rows increases."""
    n = V.shape[1]
    R = ModRank(n)
    jumps = []
    seen = set()
    for j in range(V.shape[0]):
        key = V[j].tobytes()
        if key in seen:
            continue
        seen.add(key)
        if R.add(V[j]):
            jumps.append(j + 1)
            if R.rank == n:
                break
    return jumps
