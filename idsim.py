"""Core utilities for the reward-identifiability experiments.

Everything the experiment scripts need lives here:

* Markov-chain constructors (rings, the chain of Proposition 1, random chains);
* exact linear algebra on integer visit-count vectors (rank over GF(p) and over Q);
* simulation kernels (optionally compiled with numba; identical results either way,
  because all random numbers are drawn by a NumPy Generator outside the kernels);
* the theoretical quantities that appear in the paper (M_tau, T, p_min, p_t,
  the three bounds of Theorem 2, the second-moment matrix G, ...).

States are 0-based in the code and 1-based in the paper.
"""
from __future__ import annotations

import math
from fractions import Fraction

import numpy as np

try:  # numba is optional: it only makes the kernels ~100x faster
    from numba import njit

    HAVE_NUMBA = True
except Exception:  # pragma: no cover - exercised only when numba is absent
    HAVE_NUMBA = False

    def njit(*args, **kwargs):
        if len(args) == 1 and callable(args[0]) and not kwargs:
            return args[0]
        return lambda f: f


PRIME = 2147483647  # 2^31 - 1; products of two residues fit in int64


# ----------------------------------------------------------------------------
# Markov chains
# ----------------------------------------------------------------------------
def ring(n: int) -> np.ndarray:
    """Deterministic cycle 0 -> 1 -> ... -> n-1 -> 0 (period n)."""
    P = np.zeros((n, n))
    for i in range(n):
        P[i, (i + 1) % n] = 1.0
    return P


def lazy_ring(n: int, eps: float) -> np.ndarray:
    """Ring with a self-loop of probability eps at every state (aperiodic for eps > 0)."""
    return (1.0 - eps) * ring(n) + eps * np.eye(n)


def prop1_chain(rho: float = 0.5) -> np.ndarray:
    """The three-state chain of Proposition 1 (ergodic)."""
    return np.array([[rho, 1.0 - rho, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]])


def prop1_variant(rho: float = 0.5) -> np.ndarray:
    """Proposition 1's chain with an extra transition 2 -> 1 (probability 1/2)."""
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
    """Chain of Proposition 3 (co-occurrence).

    States 0..n-3 form a lazy ring (stay or advance with probability 1/2 each).
    From state 0 the chain moves with probability eps to x = n-2; x moves surely
    to z = n-1, and z moves surely to state 1.  Every visit to x is followed by a
    visit to z, and x is the only predecessor of z.  Irreducible and aperiodic.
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


# ----------------------------------------------------------------------------
# Structure of a chain
# ----------------------------------------------------------------------------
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


def _log10_ceil(log10_x):
    """log10(ceil(x)) given log10(x), elementwise; exact when x < 1e15."""
    log10_x = np.asarray(log10_x, dtype=float)
    small = log10_x < 15
    out = log10_x.copy()
    xs = np.ceil(10.0 ** np.where(small, log10_x, 0.0) - 1e-12)
    out[small] = np.log10(np.maximum(xs[small], 1.0))
    return out


def finite_sample_bounds(P: np.ndarray, tau: int, delta: float, t=None, profile=None) -> dict:
    """Sufficient numbers of windows of Theorem 2, as base-10 logarithms.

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


# ----------------------------------------------------------------------------
# Exact rank
# ----------------------------------------------------------------------------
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


# ----------------------------------------------------------------------------
# Simulation kernels
# ----------------------------------------------------------------------------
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


# ----------------------------------------------------------------------------
# Exact path enumeration (small chains; used by the tests)
# ----------------------------------------------------------------------------
def enumerate_paths(P, i, ell):
    """All positive-probability paths of length ell from state i: (prob, counts, end+1 dist)."""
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


def seed_sequence(*keys) -> np.random.Generator:
    """Deterministic generator indexed by a tuple of integers."""
    return np.random.default_rng(np.random.SeedSequence([int(k) for k in keys]))


# ----------------------------------------------------------------------------
# Bookkeeping shared by the experiment scripts
# ----------------------------------------------------------------------------
SEED = 20261114
HERE = __import__("os").path.dirname(__import__("os").path.abspath(__file__))
RESULTS_DIR = __import__("os").path.join(HERE, "results")
FIGURES_DIR = __import__("os").path.join(HERE, "figures")


def meta(**extra) -> dict:
    import platform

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
    import json
    import os

    os.makedirs(RESULTS_DIR, exist_ok=True)
    path = os.path.join(RESULTS_DIR, name)
    with open(path, "w") as f:
        json.dump(_jsonable(obj), f, indent=1, sort_keys=True)
        f.write("\n")
    return path


def load_json(name: str):
    import json
    import os

    with open(os.path.join(RESULTS_DIR, name)) as f:
        return json.load(f)


def quantiles(x, qs=(0.05, 0.25, 0.5, 0.75, 0.95)) -> dict:
    x = np.asarray(x, dtype=float)
    return {f"q{int(round(100 * q)):02d}": float(np.quantile(x, q)) for q in qs}
