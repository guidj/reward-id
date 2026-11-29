"""Experiment 3 - how many windows are needed, and how tight are the guarantees?

For fixed window lengths tau on six ergodic chains (each started from its
stationary distribution) we record, per run,

  m_star : the identification time, i.e. the first m such that the first m
           visit-count vectors span R^n (exact rank);
  t_cov  : the cover time, i.e. the number of steps (from the first window start)
           needed to visit every state.

Any identification requires m >= n windows and requires every state to have been
visited, so m_star >= max(n, ceil(t_cov / tau)) on every trajectory.  For the
co-occurrence chain the further bound P(m_star <= m) <= 2 m d_x holds for every tau,
where x is the state with the unique successor z, so m_star exceeds 1/(4 d_x) in more
than half of the runs.  We compare m_star with these lower bounds and with the three
sufficient numbers of windows (a)-(c) of `reward_id.finite_sample_bounds`, each
minimised over the free parameter t >= T (delta = 0.05).
"""
import argparse

import numpy as np

import reward_id as ids

TAUS = [1, 2, 4, 8, 16, 32, 64]
DELTA = 0.05
T_EXTRA = 2000          # each bound is minimised over t in [T, T + T_EXTRA]
COOC_EPS = 0.01


def chains():
    return [
        ("sparse10", "sparse, $n=10$", ids.sparse_chain(10, ids.seed_sequence(ids.SEED, 3, 100, 10))),
        ("sparse20", "sparse, $n=20$", ids.sparse_chain(20, ids.seed_sequence(ids.SEED, 3, 100, 20))),
        ("sparse40", "sparse, $n=40$", ids.sparse_chain(40, ids.seed_sequence(ids.SEED, 3, 100, 40))),
        ("dense20", "dense, $n=20$", ids.dense_chain(20, ids.seed_sequence(ids.SEED, 3, 200, 20))),
        ("path20", "path, $n=20$", ids.path_walk(20)),
        ("cooc20", "co-occurrence, $n=20$", ids.cooccurrence_chain(20, COOC_EPS)),
    ]


def run(runs: int = 5000):
    out = dict(meta=ids.meta(runs=runs, delta=DELTA, t_extra=T_EXTRA, cooc_eps=COOC_EPS,
                             start="stationary distribution"),
               taus=TAUS, chains={})
    for ci, (key, label, P) in enumerate(chains()):
        n = len(P)
        d = ids.stationary(P)
        T = ids.primitivity_exponent(P)
        profile = ids.min_entry_profile(P, T + T_EXTRA)
        entry = dict(label=label, n=n, T=T, d_min=float(d.min()), p_min=float(P[P > 0].min()),
                     p_star=float(profile[1][0]), p_t_max=float(profile[1][-1]), configs={})
        if key.startswith("cooc"):
            x = n - 2
            entry["d_x"] = float(d[x])
            entry["cooc_floor"] = float(1.0 / (4.0 * d[x]))      # P(m_star <= floor) <= 1/2
        for ti, tau in enumerate(TAUS):
            rng = ids.seed_sequence(ids.SEED, 3, ci, ti)
            m, cov = ids.identification_times(P, tau, runs, rng, init=d)
            assert (m > 0).all() and (cov > 0).all()
            lb = np.maximum(n, np.ceil(cov / tau)).astype(np.int64)
            assert (m >= lb).all()                                  # m_star >= max(n, ceil(t_cov/tau)), every run
            ratio = m / lb
            b = ids.finite_sample_bounds(P, tau, DELTA, profile=profile)
            for k in ("a", "b", "c"):                               # the optimum is inside the range
                assert b[f"t_{k}"] is None or b[f"t_{k}"] < T + T_EXTRA
            vals, counts = np.unique(m, return_counts=True)
            c = dict(
                mstar_hist=[vals, counts], bounds=b,
                mstar_quantiles=ids.quantiles(m), mstar_mean=float(m.mean()), mstar_max=int(m.max()),
                steps_quantiles=ids.quantiles(m * tau),
                lower_bound_quantiles=ids.quantiles(lb), cover_quantiles=ids.quantiles(cov),
                ratio_mean=float(ratio.mean()), ratio_median=float(np.median(ratio)),
                ratio_q95=float(np.quantile(ratio, 0.95)), ratio_max=float(ratio.max()),
                fraction_equal_lower_bound=float((m == lb).mean()),
                fraction_equal_n=float((m == n).mean()),
                bound_holds_fraction=float((np.log10(m) <= b["log10_bound_best"]).mean()),
            )
            if "cooc_floor" in entry:
                c["fraction_above_cooc_floor"] = float((m > entry["cooc_floor"]).mean())
            entry["configs"][str(tau)] = c
            print(f"[exp3] {key:9s} tau={tau:2d}: m* median {c['mstar_quantiles']['q50']:7.0f} "
                  f"95% {c['mstar_quantiles']['q95']:7.0f} | lower bound median {c['lower_bound_quantiles']['q50']:6.0f} "
                  f"| ratio mean {c['ratio_mean']:5.2f} 95% {c['ratio_q95']:5.2f} | log10 bounds "
                  f"(a) {b['log10_bound_a']:6.1f} (b) {b['log10_bound_b']:5.1f} (c) {b['log10_bound_c']:5.1f}")
        out["chains"][key] = entry
    return ids.save_json("exp3_identification_time.json", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=5000)
    print(run(ap.parse_args().runs))
