"""Experiment 2 - periodicity, the arithmetic criterion, and near-periodic chains.

(a) Deterministic ring with n states and a fixed window length tau: the rank of the
    visit-count vectors equals n / gcd(tau, n), so the reward is identifiable iff
    gcd(tau, n) = 1 (Corollary 3 with p = n and L = {tau}).
(b) Mixed lengths on the 6-ring: lengths 2 and 3 fail individually, but i.i.d.
    lengths drawn from {2, 3} identify the reward (gcd(6, 2, 3) = 1).
(c) Lazy ring (self-loop probability eps): the chain is ergodic, so every fixed
    window length identifies the reward, but the identification time blows up like
    1/eps when gcd(tau, n) > 1.  The slow-down is tracked by ||M_tau^{-1}||_inf.
"""
import argparse
import math

import numpy as np

import idsim as ids

N_RING = 6
TAUS = [2, 3, 4, 5, 6, 7]
EPSILONS = [0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3]


def ring_rank(n: int, tau: int) -> int:
    rows, s = [], 0
    for _ in range(n):
        v = np.zeros(n, dtype=int)
        for h in range(tau):
            v[(s + h) % n] += 1
        rows.append(v)
        s = (s + tau) % n
    return ids.rank_exact(rows)


def run(runs: int = 5000):
    out = dict(meta=ids.meta(runs=runs, n_ring=N_RING))

    # (a) rank table on deterministic rings
    ns, taus = list(range(2, 13)), list(range(1, 13))
    table = [[ring_rank(n, tau) for tau in taus] for n in ns]
    ok = all(table[a][b] == n // math.gcd(tau, n) for a, n in enumerate(ns) for b, tau in enumerate(taus))
    out["ring"] = dict(n=ns, tau=taus, rank=table, rank_equals_n_over_gcd=ok,
                       cases=len(ns) * len(taus),
                       identifiable_cases=sum(table[a][b] == n for a, n in enumerate(ns) for b in range(len(taus))))
    print(f"[exp2a] rank = n/gcd(tau,n) in all {len(ns) * len(taus)} cases: {ok}")

    # (b) mixed lengths on the 6-ring
    P = ids.ring(6)
    rng = ids.seed_sequence(ids.SEED, 2, 0)
    mixed = {}
    for name, kw in (("fixed2", dict(mode=ids.RULE_FIXED, l0=2)), ("fixed3", dict(mode=ids.RULE_FIXED, l0=3)),
                     ("iid23", dict(mode=ids.RULE_IID, support=[2, 3]))):
        ranks, mstar = [], []
        for _ in range(runs):
            V, _, _ = ids.windows_rule(P, 400, rng, s=0, **kw)
            jumps = ids.rank_jumps(V)
            ranks.append(len(jumps))
            if len(jumps) == 6:
                mstar.append(jumps[-1])
        mixed[name] = dict(rank_min=int(min(ranks)), rank_max=int(max(ranks)),
                           fraction_identified=len(mstar) / runs)
        if mstar:
            mixed[name]["mstar_quantiles"] = ids.quantiles(mstar)
            mixed[name]["mstar_max"] = int(max(mstar))
        print(f"[exp2b] {name}: rank in [{min(ranks)}, {max(ranks)}], identified {len(mstar) / runs:.0%}")
    out["mixed"] = mixed

    # (c) lazy ring
    lazy = []
    for ti, tau in enumerate(TAUS):
        for ei, eps in enumerate(EPSILONS):
            P = ids.lazy_ring(N_RING, eps)
            rng = ids.seed_sequence(ids.SEED, 2, 1, ti, ei)
            m, _ = ids.identification_times(P, tau, runs, rng)
            assert (m > 0).all()
            row = dict(tau=tau, eps=eps, gcd=math.gcd(tau, N_RING),
                       Minv_norm=ids.inf_norm(np.linalg.inv(ids.M_matrix(P, tau))),
                       mean=float(m.mean()), max=int(m.max()), **ids.quantiles(m))
            lazy.append(row)
        print(f"[exp2c] tau={tau} (gcd {math.gcd(tau, N_RING)}): median m* = "
              + ", ".join(f"{r['q50']:.0f}" for r in lazy[-len(EPSILONS):]))
    out["lazy"] = lazy
    # log-log slope of the median identification time against eps and against ||M^{-1}||
    slopes = {}
    for tau in TAUS:
        rows = [r for r in lazy if r["tau"] == tau and r["eps"] <= 0.02]
        x = np.log([r["eps"] for r in rows])
        y = np.log([r["q50"] for r in rows])
        slopes[str(tau)] = float(np.polyfit(x, y, 1)[0])
    out["lazy_slope_vs_eps"] = slopes
    rows = [r for r in lazy if r["gcd"] > 1]
    out["lazy_ratio_mstar_over_Minv"] = dict(
        min=float(min(r["q50"] / r["Minv_norm"] for r in rows)),
        max=float(max(r["q50"] / r["Minv_norm"] for r in rows)))
    x = np.log([r["Minv_norm"] for r in rows if r["eps"] <= 0.02])
    y = np.log([r["q50"] for r in rows if r["eps"] <= 0.02])
    out["lazy_slope_vs_Minv"] = float(np.polyfit(x, y, 1)[0])
    return ids.save_json("exp2_periodicity.json", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=5000)
    print(run(ap.parse_args().runs))
