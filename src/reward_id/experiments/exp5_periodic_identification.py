"""Experiment 5 - identification on general periodic chains.

Extends Experiment 2 from deterministic rings (one state per cyclic class) to
random periodic chains with multiple states per class.  For a chain of period p
and window length tau (the delay between consecutive window starts):

  (a)  Window starts on every state.  When gcd(tau, p) = 1, every state starts a
       window infinitely often: the per-state start frequency converges to the
       stationary probability.  When gcd(tau, p) > 1, some states never start and
       the window-start process is confined to a subset of the cyclic classes.
  (b)  M_tau = I + P + ... + P^{tau-1} is invertible iff gcd(tau, p) = 1.
       When gcd(tau, p) > 1 the visit-count vectors are confined to a proper
       subspace, and no number of windows identifies the reward.
  (c)  With i.i.d. lengths from L, identification holds iff gcd({p} | L) = 1.
  (d)  Identification times on periodic chains with gcd(tau, p) = 1, compared
       with the same chain made aperiodic (lazy version with self-loops).
"""
import argparse
import math

import numpy as np

import reward_id as ids


def _lazy(P, eps):
    return (1.0 - eps) * P + eps * np.eye(len(P))


CONFIGS = [
    dict(label="$p=2$, classes $(3,3)$", period=2, sizes=[3, 3], alpha=5.0),
    dict(label="$p=3$, classes $(2,2,2)$", period=3, sizes=[2, 2, 2], alpha=5.0),
    dict(label="$p=4$, classes $(2,1,2,1)$", period=4, sizes=[2, 1, 2, 1], alpha=5.0),
    dict(label="$p=5$, classes $(2,2,2,2,2)$", period=5, sizes=[2, 2, 2, 2, 2], alpha=5.0),
    dict(label="$p=6$, classes $(2,3,2,3,2,3)$", period=6, sizes=[2, 3, 2, 3, 2, 3], alpha=5.0),
]
TAUS_FIXED = list(range(1, 13))
IID_SUPPORTS = [[2, 3], [3, 4], [2, 5], [3, 6], [4, 6]]
LAZY_EPS = 0.05


def run(runs: int = 2000):
    out = dict(meta=ids.meta(runs=runs, lazy_eps=LAZY_EPS), chains={})

    for ci, cfg in enumerate(CONFIGS):
        rng_chain = ids.seed_sequence(ids.SEED, 5, 100, ci)
        P = ids.periodic_chain(cfg["sizes"], rng_chain, alpha=cfg["alpha"])
        n = len(P)
        p = ids.period(P)
        assert p == cfg["period"]
        assert ids.is_irreducible(P)

        d = ids.stationary(P)
        entry = dict(label=cfg["label"], n=n, period=p, stationary=d, fixed={}, iid={}, lazy={})

        mp = np.linalg.matrix_power
        m_long = 10000
        for tau in TAUS_FIXED:
            g = math.gcd(tau, p)
            M = ids.M_matrix(P, tau)
            sv_min = float(np.linalg.svd(M, compute_uv=False)[-1])
            R = mp(P, tau)
            R_irr = ids.is_irreducible(R)

            rng = ids.seed_sequence(ids.SEED, 5, ci, 0, tau)
            V, starts, _ = ids.windows_rule(P, m_long, rng, ids.RULE_FIXED, l0=tau,
                                            s=int(rng.choice(n, p=d)))
            rk = ids.rank_mod(np.unique(V, axis=0))
            start_counts = np.bincount(starts, minlength=n)
            states_started = int((start_counts > 0).sum())

            row = dict(tau=tau, gcd=g, sv_min=sv_min,
                       R_irreducible=R_irr, rank=rk,
                       states_started=states_started,
                       start_freq=start_counts / m_long)
            assert (R_irr == (g == 1))
            assert (rk == n) == (g == 1)
            assert (states_started == n) == (g == 1)
            assert (sv_min > 1e-8) == (g == 1)
            entry["fixed"][str(tau)] = row

        # (c) i.i.d. lengths from L: identifiable iff gcd({p} ∪ L) = 1
        for li, L in enumerate(IID_SUPPORTS):
            g = math.gcd(p, *L)
            rng = ids.seed_sequence(ids.SEED, 5, ci, 1, li)
            V, starts, _ = ids.windows_rule(P, 3000, rng, ids.RULE_IID, support=L, s=int(rng.integers(n)))
            rk = ids.rank_mod(np.unique(V, axis=0))
            m_star = []
            for rep in range(runs):
                rng_rep = ids.seed_sequence(ids.SEED, 5, ci, 1, li, rep)
                V2, _, _ = ids.windows_rule(P, 2000, rng_rep, ids.RULE_IID, support=L,
                                            s=int(rng_rep.integers(n)))
                jumps = ids.rank_jumps(V2)
                if len(jumps) == n:
                    m_star.append(jumps[-1])
            row = dict(support=L, gcd=g, rank=rk, identified=rk == n,
                       fraction_identified=len(m_star) / runs)
            if m_star:
                row["mstar_quantiles"] = ids.quantiles(m_star)
            assert (rk == n) == (g == 1)
            entry["iid"][str(L)] = row

        # (d) Identification times: periodic vs lazy (aperiodic)
        P_lazy = _lazy(P, LAZY_EPS)
        assert ids.primitivity_exponent(P_lazy) is not None
        for tau in [t for t in TAUS_FIXED if math.gcd(t, p) == 1][:4]:
            rng = ids.seed_sequence(ids.SEED, 5, ci, 2, tau)
            # periodic: draw starts from the stationary distribution
            d = ids.stationary(P)
            m_per, cov_per = ids.identification_times(P, tau, runs, rng, init=d)
            rng2 = ids.seed_sequence(ids.SEED, 5, ci, 3, tau)
            d_lazy = ids.stationary(P_lazy)
            m_lazy, cov_lazy = ids.identification_times(P_lazy, tau, runs, rng2, init=d_lazy)
            entry["lazy"][str(tau)] = dict(
                tau=tau,
                periodic=dict(mstar_quantiles=ids.quantiles(m_per),
                              mstar_mean=float(m_per.mean())),
                aperiodic=dict(mstar_quantiles=ids.quantiles(m_lazy),
                               mstar_mean=float(m_lazy.mean())),
            )

        # (a continued) Explicitly test that windows start on every state infinitely
        # often (coprime delay) or fail to reach some states (non-coprime delay).
        # Use 50,000 windows so the per-state frequencies are precise.
        tau_co = next(t for t in TAUS_FIXED if math.gcd(t, p) == 1)
        tau_no = next((t for t in TAUS_FIXED if math.gcd(t, p) > 1), None)
        convergence = {}
        m_conv = 50000
        for label, tau in [("coprime", tau_co), ("not_coprime", tau_no)]:
            if tau is None:
                continue
            rng_conv = ids.seed_sequence(ids.SEED, 5, ci, 4, tau)
            _, starts_conv, _ = ids.windows_rule(P, m_conv, rng_conv, ids.RULE_FIXED, l0=tau,
                                                 s=int(rng_conv.choice(n, p=d)))
            checkpoints = [100, 500, 1000, 5000, 10000, 50000]
            snapshots = []
            for cp in checkpoints:
                counts = np.bincount(starts_conv[:cp], minlength=n)
                freq = counts / cp
                snapshots.append(dict(windows=cp,
                                      states_active=int((counts > 0).sum()),
                                      start_freq=freq))
            g = math.gcd(tau, p)
            final_counts = np.bincount(starts_conv, minlength=n)
            if g == 1:
                assert (final_counts > 0).all()
                freq_final = final_counts / m_conv
                assert np.max(np.abs(freq_final - d)) < 0.02
            else:
                assert (final_counts == 0).any()
            convergence[label] = dict(tau=tau, gcd=g,
                                      stationary=d, snapshots=snapshots,
                                      every_state_starts=(final_counts > 0).all().item(),
                                      max_freq_deviation=float(np.max(np.abs(
                                          final_counts / m_conv - d))) if g == 1 else None)
        entry["convergence"] = convergence

        key = f"p{p}_n{n}"
        out["chains"][key] = entry
        coprime = [v for v in entry["fixed"].values() if v["gcd"] == 1]
        not_coprime = [v for v in entry["fixed"].values() if v["gcd"] > 1]
        print(f"[exp5] {cfg['label']}: gcd=1 ({len(coprime)} cases): all identified, "
              f"all R irreducible, all n states start; "
              f"gcd>1 ({len(not_coprime)} cases): none identified, R reducible, <n states start")

    return ids.save_json("exp5_periodic_identification.json", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=2000)
    print(run(ap.parse_args().runs))
