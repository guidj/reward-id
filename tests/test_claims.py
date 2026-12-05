"""Machine checks of the mathematical claims this package relies on.

Run with `python tests/test_claims.py` (or `pytest tests`).  Every test is
deterministic (fixed seeds).  Exact claims are checked with exact arithmetic.
"""
import itertools
import math

import numpy as np

import reward_id as ids

mp = np.linalg.matrix_power


def _random_stochastic(n, density, rng):
    while True:
        P = rng.random((n, n)) * (rng.random((n, n)) < density)
        if (P.sum(1) > 0).all():
            return P / P.sum(1, keepdims=True)


def _n_recurrent_classes(R):
    Rch = ids.reach(R)
    n = len(R)
    seen, count = set(), 0
    for i in range(n):
        cls = frozenset(j for j in range(n) if Rch[i, j] and Rch[j, i])
        if cls in seen:
            continue
        seen.add(cls)
        if all((not Rch[a, b]) or (b in cls) for a in cls for b in range(n)):
            count += 1
    return count


def _start_after_one_step(P, rng, s0=0):
    return int(rng.choice(len(P), p=P[s0]))


# ---------------------------------------------------------------------------
def test_rank_routines_agree():
    rng = np.random.default_rng(0)
    for _ in range(300):
        n = int(rng.integers(2, 7))
        A = rng.integers(0, 4, size=(int(rng.integers(1, 9)), n))
        assert ids.rank_mod(A) == ids.rank_exact(A) == ids.rank_float(A)
    # realistic visit-count vectors (n = 20, 40): modular rank = exact rational rank
    for n, tau in ((20, 4), (20, 16), (40, 8)):
        P = ids.sparse_chain(n, rng)
        V = ids.windows_fixed(P, tau, 2 * n, rng)
        for m in (n // 2, n - 1, n, 2 * n):
            assert ids.rank_mod(V[:m]) == ids.rank_exact(V[:m].tolist())


def test_ring_rank_is_n_over_gcd():
    """Deterministic ring, fixed window length: rank = n / gcd(tau, n) (exact)."""
    for n in range(2, 13):
        for tau in range(1, 13):
            rows, starts, s = [], set(), 0
            for _ in range(n):  # the start state is periodic with period <= n
                starts.add(s)
                v = np.zeros(n, dtype=int)
                for h in range(tau):
                    v[(s + h) % n] += 1
                rows.append(v)
                s = (s + tau) % n
            g = math.gcd(tau, n)
            assert ids.rank_exact(rows) == n // g
            assert len(starts) == n // g  # only n/g states ever start a window


def test_failure_chain_counterexample():
    P = ids.failure_chain(0.5)
    rng = np.random.default_rng(1)
    for _ in range(200):
        V, starts, _ = ids.windows_rule(P, 400, rng, ids.RULE_STATE, tau_state=[1, 2, 1],
                                        s=_start_after_one_step(P, rng))
        assert set(starts.tolist()) <= {0, 1}            # state 3 never starts a window
        assert {tuple(v) for v in V.tolist()} <= {(1, 0, 0), (0, 1, 1)}
        assert ids.rank_exact(np.unique(V, axis=0)) <= 2
        assert (V @ np.array([0, 1, -1]) == 0).all()     # u = (0,1,-1) is invisible
    # if the first window starts at state 3, it equals e_3 and the reward is identified
    V, _, _ = ids.windows_rule(P, 400, rng, ids.RULE_STATE, tau_state=[1, 2, 1], s=2)
    assert tuple(V[0]) == (0, 0, 1) and ids.rank_exact(np.unique(V, axis=0)) == 3


def test_window_recurrence_is_not_necessary():
    """A chain where state 2 never starts a window, yet the vectors span R^3.

    State 1 of `failure_chain_variant` moves to 0 or 2, so windows of the state rule
    tau = (1, 2, 1) include e_0 + e_1 as well as e_1 + e_2, while the window-start
    matrix R stays reducible.
    """
    P = ids.failure_chain_variant(0.5)
    rng = np.random.default_rng(2)
    for _ in range(200):
        V, starts, _ = ids.windows_rule(P, 400, rng, ids.RULE_STATE, tau_state=[1, 2, 1],
                                        s=_start_after_one_step(P, rng))
        assert set(starts.tolist()) <= {0, 1}
        assert {tuple(v) for v in V.tolist()} == {(1, 0, 0), (1, 1, 0), (0, 1, 1)}
        assert ids.rank_exact(np.unique(V, axis=0)) == 3
    R = np.array([mp(P, t)[i] for i, t in enumerate([1, 2, 1])])
    assert not ids.is_irreducible(R)


def test_strongly_connected_rule_spans():
    """Strongly connected window-start graph implies full rank.

    For a state-dependent rule, if the matrix whose row i is the sum of P^{tau(i)}[i]
    over the lengths offered at state i is irreducible, the achievable visit-count
    vectors span R^n.
    """
    rng = np.random.default_rng(3)
    checked = no_single_selection = 0
    for _ in range(6000):
        n = int(rng.integers(2, 6))
        P = _random_stochastic(n, rng.choice([0.2, 0.35, 0.5]), rng)
        lengths = [sorted(set(rng.integers(1, 6, int(rng.integers(1, 4))).tolist())) for _ in range(n)]
        Gamma = np.zeros((n, n))
        for i in range(n):
            for ell in lengths[i]:
                Gamma[i] += mp(P, ell)[i]
        if not ids.is_irreducible(Gamma):
            continue
        checked += 1
        assert ids.is_irreducible(P)  # strong connectivity of the graph forces irreducible P
        W = np.array([ids.M_matrix(P, ell)[i] for i in range(n) for ell in lengths[i]])
        assert ids.rank_float(W) == n
        if not any(ids.is_irreducible(np.array([mp(P, sel[i])[i] for i in range(n)]))
                   for sel in itertools.product(*lengths)):
            no_single_selection += 1
    assert checked > 1500
    assert no_single_selection > 0  # one length per state with irreducible R is strictly stronger


def test_single_selection_rank_formula():
    """One length per state, irreducible P: rank = n + 1 - #recurrent classes of R."""
    rng = np.random.default_rng(4)
    checked = 0
    for _ in range(6000):
        n = int(rng.integers(2, 7))
        P = _random_stochastic(n, rng.choice([0.25, 0.4, 0.6]), rng)
        if not ids.is_irreducible(P):
            continue
        tau = rng.integers(1, 6, n)
        R = np.array([mp(P, int(tau[i]))[i] for i in range(n)])
        W = np.array([ids.M_matrix(P, int(tau[i]))[i] for i in range(n)])
        assert ids.rank_float(W) == n + 1 - _n_recurrent_classes(R)
        checked += 1
    assert checked > 2000


def test_mixed_lengths_on_six_ring():
    """i.i.d. lengths {2,3} on the 6-ring identify r; no single length does, and no
    selection of one length per state has an irreducible window-start matrix."""
    P = ids.ring(6)
    assert not any(ids.is_irreducible(np.array([mp(P, sel[i])[i] for i in range(6)]))
                   for sel in itertools.product([2, 3], repeat=6))
    rng = np.random.default_rng(5)
    for _ in range(50):
        V, starts, _ = ids.windows_rule(P, 600, rng, ids.RULE_IID, support=[2, 3], s=0)
        assert ids.rank_exact(np.unique(V, axis=0)) == 6 and len(set(starts.tolist())) == 6
    for ell, rk in ((2, 3), (3, 2)):
        V, _, _ = ids.windows_rule(P, 600, rng, ids.RULE_FIXED, l0=ell, s=0)
        assert ids.rank_exact(np.unique(V, axis=0)) == rk


def test_gcd_criterion_for_iid_lengths():
    """On a chain of period p with i.i.d. lengths from L: identifiable iff gcd({p} U L) = 1."""
    rng = np.random.default_rng(6)
    supports = [[1], [2], [3], [4], [6], [2, 3], [2, 4], [3, 6], [4, 6], [2, 5], [3, 4], [6, 4, 3]]
    n_id = n_not = 0
    for _ in range(40):
        p = int(rng.integers(1, 7))
        sizes = rng.integers(1, 4, p).tolist()
        P = ids.periodic_chain(sizes, rng, alpha=5.0)
        n = len(P)
        assert ids.is_irreducible(P) and ids.period(P) == p
        for L in supports:
            g = math.gcd(p, *L)
            V, _, _ = ids.windows_rule(P, 3000, rng, ids.RULE_IID, support=L, s=int(rng.integers(n)))
            rk = ids.rank_exact(np.unique(V, axis=0))
            if g == 1:
                assert rk == n
                n_id += 1
            else:
                assert rk < n
                n_not += 1
            for ell in L:  # M_ell is invertible exactly when gcd(ell, p) = 1
                smin = np.linalg.svd(ids.M_matrix(P, ell), compute_uv=False)[-1]
                assert (smin > 1e-8) == (math.gcd(ell, p) == 1)
    assert n_id > 50 and n_not > 50


def test_randomised_windows_restore_identifiability():
    """A failing state rule becomes identifiable when each window is forced to length 1
    with probability 0.1 (`failure_chain`, tau = (1, 2, 1))."""
    P = ids.failure_chain(0.5)
    rng = np.random.default_rng(7)
    for _ in range(200):
        V, starts, _ = ids.windows_rule(P, 2000, rng, ids.RULE_RANDOMISED, tau_state=[1, 2, 1],
                                        eps=0.1, l0=1, s=_start_after_one_step(P, rng))
        assert set(starts.tolist()) == {0, 1, 2}
        assert ids.rank_exact(np.unique(V, axis=0)) == 3


def test_pstar_is_attained_at_T():
    rng = np.random.default_rng(8)
    checked = 0
    for _ in range(200):
        n = int(rng.integers(2, 8))
        P = _random_stochastic(n, 0.5, rng)
        T = ids.primitivity_exponent(P)
        if T is None:
            continue
        checked += 1
        Q = mp(P, T)
        pstar = Q.min()
        prev = Q.min(axis=0)
        for _t in range(40):
            Q = Q @ P
            cur = Q.min(axis=0)
            assert (cur >= prev - 1e-13).all()  # column minima are non-decreasing in t
            assert cur.min() >= pstar - 1e-13
            prev = cur
        assert pstar >= P[P > 0].min() ** T - 1e-15
        assert T <= (n - 1) ** 2 + 1
        T2, pt = ids.min_entry_profile(P, T + 60)       # p_t non-decreasing, p_T = p_star, p_t <= min d
        assert T2 == T and abs(pt[0] - pstar) < 1e-15
        assert (np.diff(pt) >= -1e-13).all() and pt[-1] <= ids.stationary(P).min() + 1e-12
    assert checked > 50


def test_gram_matrix_closed_form():
    rng = np.random.default_rng(9)
    checked = 0
    for _ in range(40):
        n = int(rng.integers(2, 5))
        P = _random_stochastic(n, 0.7, rng)
        if ids.primitivity_exponent(P) is None:
            continue
        checked += 1
        d = ids.stationary(P)
        assert np.allclose(d @ P, d) and (d > 0).all()
        for tau in (1, 2, 3, 5):
            G = np.zeros((n, n))
            for i in range(n):
                for prob, counts, _ in ids.enumerate_paths(P, i, tau):
                    G += d[i] * prob * np.outer(counts, counts)
            assert np.allclose(G, ids.gram_matrix(P, tau), atol=1e-10)
            assert np.linalg.eigvalsh(G)[0] > 0
    assert checked > 10


def test_expected_counts_and_rank_increment_inequality():
    """E_i[v] = e_i^T M_tau, and P_i(<v,u> != 0) >= |(M_tau u)_i| / (tau ||u||_inf)."""
    rng = np.random.default_rng(10)
    checked = 0
    for _ in range(60):
        n = int(rng.integers(2, 5))
        P = _random_stochastic(n, 0.7, rng)
        if ids.primitivity_exponent(P) is None:
            continue
        checked += 1
        for tau in (1, 2, 4):
            M = ids.M_matrix(P, tau)
            Minv_norm = ids.inf_norm(np.linalg.inv(M))
            paths = [ids.enumerate_paths(P, i, tau) for i in range(n)]
            for i in range(n):
                assert np.allclose(sum(pr * c for pr, c, _ in paths[i]), M[i])
            for _u in range(10):
                u = rng.integers(-3, 4, n).astype(float)
                if not u.any():
                    continue
                Mu = M @ u
                assert np.abs(Mu).max() >= np.abs(u).max() / Minv_norm - 1e-10
                for i in range(n):
                    p_nonzero = sum(pr for pr, c, _ in paths[i] if abs(c @ u) > 1e-12)
                    assert p_nonzero >= abs(Mu[i]) / (tau * np.abs(u).max()) - 1e-10
    assert checked > 20


def test_lower_bound_and_finite_sample_guarantee():
    """m_star >= max(n, ceil(t_cov / tau)) always; the sufficient-window bounds hold empirically."""
    rng = np.random.default_rng(11)
    P = ids.sparse_chain(8, rng)
    for tau in (1, 3, 7):
        m, cov = ids.identification_times(P, tau, 300, rng)
        assert (m >= np.maximum(len(P), np.ceil(cov / tau))).all()
    # chains on which the bounds are small enough to be tested by simulation
    for P in (np.array([[0.5, 0.5], [0.5, 0.5]]), np.array([[0.2, 0.8], [0.7, 0.3]])):
        for tau in (1, 2, 3, 5):
            for t in (None, ids.primitivity_exponent(P)):
                b = ids.finite_sample_bounds(P, tau, 0.05, t=t)
                for init in (None, ids.stationary(P)):
                    m, _ = ids.identification_times(P, tau, 2000, rng, init=init)
                    for key in ("log10_bound_a", "log10_bound_b", "log10_bound_c"):
                        if np.isfinite(b[key]):
                            assert (m > 10 ** b[key] + 1e-9).mean() <= 0.05


def test_history_dependent_rules_span():
    """History-dependent rules: the length of a window is a random function of the start
    state and of a three-valued memory.  Whenever every state keeps starting windows,
    the vectors of the recurring windows span R^n."""
    rng = np.random.default_rng(12)
    hypothesis_holds = hypothesis_fails = 0
    for _ in range(150):
        n = int(rng.integers(3, 6))
        while True:
            S = rng.random((n, n)) < rng.choice([0.3, 0.45])
            if S.any(1).all():
                break
        P = np.where(S, rng.dirichlet(3.0 * np.ones(n), size=n), 0.0)
        P = P / P.sum(1, keepdims=True)
        C = ids.cumulative(P)
        length = rng.integers(1, 4, size=(n, 3))       # length used at (state, memory)
        nextmem = rng.integers(0, 3, size=(n, 3))      # memory update
        s, mem = int(rng.integers(n)), 0
        n_windows = 6000
        U = rng.random(3 * n_windows)
        pos = 0
        pairs = {}
        for j in range(n_windows):
            ell = int(length[s, mem])
            if j >= n_windows // 2:
                pairs[(s, ell)] = pairs.get((s, ell), 0) + 1
            mem = int(nextmem[s, mem])
            for _h in range(ell):
                s = int(np.searchsorted(C[s], U[pos], side="right"))
                pos += 1
        recurrent = [pr for pr, cnt in pairs.items() if cnt >= 25]
        if {i for i, _ in recurrent} != set(range(n)):
            hypothesis_fails += 1                      # some state stops starting windows
            continue
        hypothesis_holds += 1
        expected = np.array([ids.M_matrix(P, ell)[i] for i, ell in recurrent])
        assert ids.rank_float(expected) == n
        vectors = {tuple(c) for i, ell in recurrent for _, c, _ in ids.enumerate_paths(P, i, ell)}
        assert ids.rank_exact(sorted(vectors)) == n
    assert hypothesis_holds > 30 and hypothesis_fails > 5


def test_lower_tail_of_bernoulli_sum():
    """Lower tail of a sum of independent Bernoulli variables, against the exact binomial tail."""
    for B in (1, 2, 5, 17, 60, 200):
        for kappa in (0.01, 0.07, 0.3, 0.5, 0.9, 1.0):
            pmf = [math.comb(B, j) * kappa ** j * (1 - kappa) ** (B - j) for j in range(B + 1)]
            cdf = np.cumsum(pmf)
            for k in range(B + 1):
                if k < B * kappa:
                    assert cdf[k] <= math.exp(-(B * kappa - k) ** 2 / (2 * B * kappa)) + 1e-12


def test_state_rule_keeps_every_state_starting():
    """With tau_j = tau(S_{t_j}), every state keeps starting windows iff the window-start
    matrix R (row i = P^{tau(i)}[i]) is irreducible; then the reward is identified."""
    rng = np.random.default_rng(13)
    n_irr = n_red = 0
    for trial in range(200):
        if trial % 2:                                  # periodic chains make reducible R common
            P = ids.periodic_chain(rng.integers(1, 3, int(rng.integers(2, 4))).tolist(), rng, alpha=3.0)
            n = len(P)
        else:
            n = int(rng.integers(3, 6))
            while True:
                S = rng.random((n, n)) < 0.4
                if S.any(1).all():
                    P = np.where(S, rng.dirichlet(3.0 * np.ones(n), size=n), 0.0)
                    P = P / P.sum(1, keepdims=True)
                    if ids.is_irreducible(P):
                        break
        tau = rng.integers(1, 4, n)
        R = np.array([mp(P, int(tau[i]))[i] for i in range(n)])
        V, starts, _ = ids.windows_rule(P, 6000, rng, ids.RULE_STATE, tau_state=tau, s=int(rng.integers(n)))
        late = set(starts[3000:].tolist())
        if ids.is_irreducible(R):
            n_irr += 1
            assert late == set(range(n))
            assert ids.rank_mod(np.unique(V[3000:], axis=0)) == n
        else:
            n_red += 1
            assert late != set(range(n))  # the start chain is absorbed in a proper closed class
    assert n_irr > 20 and n_red > 20


def test_forced_length_repairs_random_chains():
    """A state rule whose window-start matrix is reducible becomes identifiable when a
    fixed length is forced with probability eps, on random ergodic chains."""
    rng = np.random.default_rng(14)
    done = 0
    while done < 40:
        n = int(rng.integers(3, 6))
        S = rng.random((n, n)) < 0.4
        if not S.any(1).all():
            continue
        P = np.where(S, rng.dirichlet(3.0 * np.ones(n), size=n), 0.0)
        P = P / P.sum(1, keepdims=True)
        if ids.primitivity_exponent(P) is None:
            continue
        tau = rng.integers(1, 4, n)
        R = np.array([mp(P, int(tau[i]))[i] for i in range(n)])
        if ids.is_irreducible(R):
            continue                                   # keep only rules that fail on their own
        done += 1
        l0 = int(rng.integers(1, 4))
        V, starts, _ = ids.windows_rule(P, 20000, rng, ids.RULE_RANDOMISED, tau_state=tau, eps=0.2, l0=l0,
                                        s=int(rng.integers(n)))
        assert set(starts[10000:].tolist()) == set(range(n))
        assert ids.rank_mod(np.unique(V, axis=0)) == n


def test_rank_increment_probability_per_block():
    """Bounds (b) and (c) of the sufficient-window count: for every proper subspace V
    spanned by achievable visit-count vectors, a test window leaves V with probability
    at least kappa_t (block start at any state, t in {T, T+1, T+3}), and a window
    started at a fixed state with tau >= 2t+1 leaves V with probability at least
    p_t p_min (exact)."""
    rng = np.random.default_rng(15)
    checked = 0
    chains = [_random_stochastic(3, 0.75, rng) for _ in range(25)]
    chains += [ids.lazy_ring(3, 0.01), ids.lazy_ring(4, 0.05), ids.failure_chain(0.5),
               ids.failure_chain_variant(0.3), ids.path_walk(4), np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.5, 0.5, 0.0]])]
    for P in chains:
        n = len(P)
        T = ids.primitivity_exponent(P)
        if T is None:
            continue
        profile = ids.min_entry_profile(P, T + 3)
        for tau in ((1, 2, 3, 5) if n == 3 else (1, 2, 3)):
            paths = [ids.enumerate_paths(P, i, tau) for i in range(n)]
            vectors = sorted({tuple(c) for pl in paths for _, c, _ in pl})
            index = {v: k for k, v in enumerate(vectors)}
            W = np.zeros((n, len(vectors)))             # W[i, k] = P_i(window vector = vectors[k])
            for i in range(n):
                for pr, c, _ in paths[i]:
                    W[i, index[tuple(c)]] += pr
            bounds = [ids.finite_sample_bounds(P, tau, 0.05, t=t, profile=profile) for t in (T, T + 1, T + 3)]
            for size in range(0, n):
                for subset in itertools.combinations(vectors, size):
                    basis = np.array(subset, dtype=float).reshape(size, n)
                    rk = ids.rank_float(basis) if size else 0
                    if rk == n:
                        continue
                    out = np.array([ids.rank_float(np.vstack([basis, v])) > rk for v in vectors], dtype=float)
                    leave = W @ out                     # P_i(window leaves span(subset))
                    for b in bounds:
                        Q = mp(P, (b["L_t0"] - 1) * tau)  # law of the test-window start given the block start
                        assert (Q @ leave >= 10 ** b["log10_kappa_t0"] - 1e-12).all()
                        if tau >= 2 * b["t0"] + 1:        # every window is a test window
                            assert (leave >= b["p_t0"] * b["p_min"] - 1e-12).all()
                        checked += 1
    assert checked > 1000


def _ring_family(n, fam):
    """Window-start graph and visit-count vectors of a family of lengths on the n-ring."""
    Gamma = np.zeros((n, n))
    rows = []
    for i, lengths in enumerate(fam):
        for ell in lengths:
            Gamma[i, (i + ell) % n] = 1.0
            v = np.zeros(n, dtype=np.int64)
            for h in range(ell):
                v[(i + h) % n] += 1
            rows.append(v)
    return Gamma, np.array(rows)


def test_strongly_connected_rule_on_rings():
    """Strongly connected window-start graph implies full rank, on deterministic rings
    (all eigenvalues on the unit circle), in exact arithmetic: exhaustive for n <= 3
    with lengths 1..5, sampled for n = 4..8."""
    subsets = [c for r in range(1, 6) for c in itertools.combinations(range(1, 6), r)]
    connected = 0
    for n in (2, 3):
        for fam in itertools.product(subsets, repeat=n):
            Gamma, rows = _ring_family(n, fam)
            if ids.is_irreducible(Gamma):
                connected += 1
                assert ids.rank_mod(rows) == n
    rng = np.random.default_rng(16)
    for _ in range(15000):
        n = int(rng.integers(4, 9))
        fam = [sorted(set(rng.integers(1, 10, int(rng.integers(1, 4))).tolist())) for _ in range(n)]
        Gamma, rows = _ring_family(n, fam)
        if ids.is_irreducible(Gamma):
            connected += 1
            assert ids.rank_mod(rows) == n
    assert connected > 10000


def test_gcd_criterion_on_rings():
    """The gcd criterion on rings with n = 2..8 states and every set of at most three
    lengths from 1..7 (441 cases): identifiable iff gcd(n, lengths) = 1."""
    rng = np.random.default_rng(17)
    cases = 0
    for n in range(2, 9):
        P = ids.ring(n)
        for r in range(1, 4):
            for L in itertools.combinations(range(1, 8), r):
                V, _, _ = ids.windows_rule(P, 3000, rng, ids.RULE_IID, support=list(L), s=0)
                assert (ids.rank_mod(np.unique(V, axis=0)) == n) == (math.gcd(n, *L) == 1)
                cases += 1
    assert cases == 441


def _hyperplane_normals(vectors, n):
    """Normals of all hyperplanes spanned by n-1 of the given vectors (the worst-case u)."""
    out = {}
    for sub in itertools.combinations(vectors, n - 1):
        A = np.array(sub, float)
        if ids.rank_float(A) < n - 1:
            continue
        u = np.linalg.svd(A)[2][-1]
        u = u / u[np.argmax(np.abs(u) > 1e-9)]
        out[tuple(np.round(u, 9))] = u
    return list(out.values())


def test_every_direction_is_visible():
    """Every direction is visible, exact: a window started t >= T steps after any state
    sees every direction u != 0 with probability >= p_t max{p_min, 1/(tau ||M_tau^-1||)};
    a window started at a fixed state with tau >= 2t+1 sees it with probability at least
    p_t p_min.  Also checks the structural step K <= T-1 used in the proof."""
    rng = np.random.default_rng(18)
    chains = [_random_stochastic(3, 0.6, rng) for _ in range(10)] + [_random_stochastic(4, 0.5, rng) for _ in range(4)]
    chains += [ids.failure_chain(0.5), ids.failure_chain_variant(0.3), ids.lazy_ring(3, 0.02), ids.path_walk(4),
               np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.5, 0.5, 0.0]]), ids.cooccurrence_chain(4, 0.2)]
    checked = 0
    for P in chains:
        n = len(P)
        T = ids.primitivity_exponent(P)
        if T is None:
            continue
        support = P > 0
        for _ in range(100):                               # K <= T - 1 for every non-constant u
            u = rng.normal(size=n) * (rng.random(n) < 0.7)
            if np.ptp(u) < 1e-9:
                continue
            w, K = u.copy(), None
            for k in range(T):
                if any(np.ptp(w[support[b]]) > 1e-9 for b in range(n)):
                    K = k
                    break
                w = P @ w
            assert K is not None
        p_min = P[P > 0].min()
        for tau in range(1, 6):
            paths = [ids.enumerate_paths(P, i, tau) for i in range(n)]
            vecs = sorted({tuple(c) for pl in paths for _, c, _ in pl})
            if ids.rank_float(np.array(vecs)) < n:
                continue
            Minv = ids.inf_norm(np.linalg.inv(ids.M_matrix(P, tau)))
            for u in _hyperplane_normals(vecs, n) + [np.ones(n)]:
                see = np.array([sum(pr for pr, c, _ in paths[i] if abs(c @ u) > 1e-9) for i in range(n)])
                for t in (T, T + 2):
                    p_t = mp(P, t).min()
                    for s in (t, t + 1):
                        assert (mp(P, s) @ see >= p_t * max(p_min, 1 / (tau * Minv)) - 1e-12).all()
                        checked += 1
                    if tau >= 2 * t + 1:
                        assert (see >= p_t * p_min - 1e-12).all()
                        checked += 1
    assert checked > 3000


def test_cooccurrence_chain():
    """Co-occurrence chains: v_z - v_x = 1{window starts at z} - 1{window ends at x} for
    every window, and P(m_star <= m) <= 2 m d_x for every tau (stationary start)."""
    rng = np.random.default_rng(19)
    for n, eps in ((6, 0.2), (8, 0.05)):
        P = ids.cooccurrence_chain(n, eps)
        x, z = n - 2, n - 1
        d = ids.stationary(P)
        assert ids.is_irreducible(P) and ids.primitivity_exponent(P) is not None
        assert abs(d[x] - d[z]) < 1e-12                  # d_z = d_x
        C = ids.cumulative(P)
        for tau in (1, 2, 5, 17):
            s = int(rng.choice(n, p=d))
            path = [s]
            for _ in range(400 * tau - 1):
                path.append(int(np.searchsorted(C[path[-1]], rng.random(), side="right")))
            for j in range(400):
                w = path[j * tau:(j + 1) * tau]
                v = np.bincount(w, minlength=n)
                assert v[z] - v[x] == int(w[0] == z) - int(w[-1] == x)
            m_floor = int(1 / (4 * d[x]))
            m, _ = ids.identification_times(P, tau, 1500, rng, init=d)
            assert (m <= m_floor).mean() <= 0.5 + 0.05   # P(m_star <= m) <= 2 m d_x <= 1/2

TESTS = [v for k, v in sorted(globals().items()) if k.startswith("test_")]

if __name__ == "__main__":
    for t in TESTS:
        t()
        print(f"ok  {t.__name__}")
    print(f"{len(TESTS)} tests passed (numba: {ids.HAVE_NUMBA})")
