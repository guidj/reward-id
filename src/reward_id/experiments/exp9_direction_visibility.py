"""Experiment 13 - every direction is visible.

A window started t >= T steps after any state detects every direction u != 0 with
probability at least  p_t * max{p_min, 1/(tau ||M_tau^{-1}||_inf)}.  A window
started at a fixed state with tau >= 2t+1 detects u with probability at least
p_t * p_min.

The structural step K <= T-1 means: for every non-constant direction u, there
exists K < T such that P^K u has distinct values on the support of some row of P.

This experiment demonstrates both claims by exact path enumeration on small chains,
enumerating worst-case directions (normals of hyperplanes spanned by achievable
visit vectors).
"""
import argparse
import itertools

import numpy as np

import reward_id as ids

mp = np.linalg.matrix_power


def _hyperplane_normals(vectors, n):
    out = {}
    for sub in itertools.combinations(vectors, n - 1):
        A = np.array(sub, float)
        if ids.rank_float(A) < n - 1:
            continue
        u = np.linalg.svd(A)[2][-1]
        u = u / u[np.argmax(np.abs(u) > 1e-9)]
        out[tuple(np.round(u, 9))] = u
    return list(out.values())


def _random_stochastic(n, density, rng):
    while True:
        P = rng.random((n, n)) * (rng.random((n, n)) < density)
        if (P.sum(1) > 0).all():
            return P / P.sum(1, keepdims=True)


def run(runs: int = 2000):
    rng = ids.seed_sequence(ids.SEED, 13, 0)
    out = dict(meta=ids.meta(runs=runs))

    chains = ([_random_stochastic(3, 0.6, rng) for _ in range(10)]
              + [_random_stochastic(4, 0.5, rng) for _ in range(4)]
              + [ids.failure_chain(0.5), ids.failure_chain_variant(0.3),
                 ids.lazy_ring(3, 0.02), ids.path_walk(4),
                 ids.cooccurrence_chain(4, 0.2)])

    visibility_checks = 0
    structural_checks = 0
    results = []

    for ci, P in enumerate(chains):
        n = len(P)
        T = ids.primitivity_exponent(P)
        if T is None:
            continue
        support = P > 0
        p_min = float(P[P > 0].min())

        # Structural step: K <= T-1 for every non-constant u
        K_values = []
        for _ in range(100):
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
            K_values.append(K)
            structural_checks += 1

        # Visibility: check detection probability on worst-case directions
        for tau in range(1, 6):
            paths = [ids.enumerate_paths(P, i, tau) for i in range(n)]
            vecs = sorted({tuple(c) for pl in paths for _, c, _ in pl})
            if ids.rank_float(np.array(vecs)) < n:
                continue
            Minv = ids.inf_norm(np.linalg.inv(ids.M_matrix(P, tau)))
            for u in _hyperplane_normals(vecs, n) + [np.ones(n)]:
                see = np.array([sum(pr for pr, c, _ in paths[i] if abs(c @ u) > 1e-9)
                                for i in range(n)])
                for t in (T, T + 2):
                    p_t = mp(P, t).min()
                    for s in (t, t + 1):
                        result = mp(P, s) @ see
                        lower = p_t * max(p_min, 1 / (tau * Minv))
                        assert (result >= lower - 1e-12).all()
                        visibility_checks += 1
                    if tau >= 2 * t + 1:
                        assert (see >= p_t * p_min - 1e-12).all()
                        visibility_checks += 1

        if ci < 5:
            results.append(dict(n=n, T=T, p_min=p_min,
                                K_max=max(K_values) if K_values else -1,
                                K_less_than_T=all(k < T for k in K_values)))

    out["chains_tested"] = len([P for P in chains if ids.primitivity_exponent(P) is not None])
    out["visibility_checks"] = visibility_checks
    out["structural_checks"] = structural_checks
    out["sample_results"] = results
    print(f"[exp13] Direction visibility verified: {visibility_checks} checks, "
          f"structural step K<T: {structural_checks} checks, "
          f"across {out['chains_tested']} chains")

    return ids.save_json("exp9_direction_visibility.json", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=2000)
    print(run(ap.parse_args().runs))
