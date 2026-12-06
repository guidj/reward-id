"""Exact enumeration of positive-probability paths (small chains; used by the tests)."""
from __future__ import annotations

import numpy as np


def enumerate_paths(P, i, ell):
    """All positive-probability paths of length ell from state i: (prob, counts, end state)."""
    n = len(P)
    out = []

    def rec(state, depth, prob, counts):
        counts = counts.copy()
        counts[state] += 1
        if depth == ell - 1:
            out.append((prob, counts, state))
            return
        for k in range(n):
            if P[state, k] > 0:
                rec(k, depth + 1, prob * P[state, k], counts)

    rec(i, 0, 1.0, np.zeros(n, dtype=np.int64))
    return out
