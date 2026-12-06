"""Experiment 1 - failure and repair on an ergodic three-state chain.

Four window rules on the same chain, P = [[rho, 1-rho, 0], [0, 0, 1], [1, 0, 0]] with
rho = 0.5 (state 0 self-loops, 0 -> 1 -> 2 -> 0), observed through visit-count vectors:

  adversarial : tau_j = tau(S_{t_j}) with tau = (1, 2, 1).  Only e_0 and e_1 + e_2
                arise, so the rank stays at 2, the window starts never reach state 2,
                and the error plateaus at the distance from r to span{e_0, e_1+e_2}.
  randomised  : the same rule, but each window is forced to length 1 with
                probability 0.1, independently of everything else; every state then
                starts windows and the reward is identified exactly.
  iid         : tau_j i.i.d. uniform on {1, 2}, independent of the chain; identified.
  fixed       : tau_j = 2; identified.

For each run we record the windows at which the rank of the visit-count vectors
increases and the error of the minimum-norm least-squares estimate, which is the
distance from r to its projection on the span of the vectors seen so far.
"""
import argparse

import numpy as np

import reward_id as ids

RHO = 0.5
R_TRUE = np.array([1.0, -2.0, 3.0])
HORIZON = 1000
RULES = [
    ("adversarial", r"state rule $\tau(0,1,2)=(1,2,1)$", dict(mode=ids.RULE_STATE, tau_state=[1, 2, 1])),
    ("randomised", r"same rule, 10\% forced unit windows",
     dict(mode=ids.RULE_RANDOMISED, tau_state=[1, 2, 1], eps=0.1, l0=1)),
    ("iid", r"i.i.d. uniform on $\{1,2\}$", dict(mode=ids.RULE_IID, support=[1, 2])),
    ("fixed", r"fixed $\tau=2$", dict(mode=ids.RULE_FIXED, l0=2)),
]


def projection_error(rows, r):
    """|| r_hat - r ||_2 for the minimum-norm least-squares solution on `rows`."""
    A = np.asarray(rows, dtype=float)
    x = np.linalg.lstsq(A, A @ r, rcond=None)[0]
    return float(np.linalg.norm(x - r))


def run(runs: int = 5000):
    P = ids.failure_chain(RHO)
    C = ids.cumulative(P)
    n = 3
    grid = np.unique(np.round(np.logspace(0, np.log10(HORIZON), 60)).astype(int))
    out = dict(meta=ids.meta(runs=runs, rho=RHO, r=R_TRUE, horizon=HORIZON, S0=1, t1=1),
               grid=grid, plateau_theory=abs(R_TRUE[1] - R_TRUE[2]) / np.sqrt(2.0), rules={})
    for idx, (name, label, kw) in enumerate(RULES):
        rng = ids.seed_sequence(ids.SEED, 1, idx)
        mstar = np.full(runs, -1, dtype=np.int64)
        err = np.empty((runs, len(grid)))
        final_rank = np.zeros(n + 1, dtype=np.int64)
        state3_started = 0
        distinct = set()
        for i in range(runs):
            s = int(rng.choice(n, p=P[0]))               # S_0 = 1, first window starts at t_1 = 1
            V, starts, _ = ids.windows_rule(P, HORIZON, rng, s=s, C=C, **kw)
            jumps = ids.rank_jumps(V)
            errs = [projection_error(V[[j - 1 for j in jumps[:k + 1]]], R_TRUE) for k in range(len(jumps))]
            pos = np.searchsorted(jumps, grid, side="right") - 1   # last jump <= m
            err[i] = np.asarray(errs)[pos]
            final_rank[len(jumps)] += 1
            if len(jumps) == n:
                mstar[i] = jumps[-1]
            state3_started += int((starts == 2).any())
            distinct.update(tuple(v) for v in np.unique(V, axis=0).tolist())
        ident = mstar > 0
        res = dict(label=label, mstar=mstar, final_rank_counts=final_rank,
                   fraction_identified=float(ident.mean()),
                   fraction_runs_state3_starts=state3_started / runs,
                   distinct_vectors=sorted(distinct),
                   frac_identified_grid=[float((ident & (mstar <= m)).mean()) for m in grid],
                   err_median_grid=np.median(err, axis=0), err_q10_grid=np.quantile(err, 0.10, axis=0),
                   err_q90_grid=np.quantile(err, 0.90, axis=0), err_at_horizon_max=float(err[:, -1].max()),
                   err_at_horizon_min=float(err[:, -1].min()))
        if ident.any():
            res["mstar_quantiles"] = ids.quantiles(mstar[ident])
            res["mstar_max"] = int(mstar[ident].max())
            res["mstar_mean"] = float(mstar[ident].mean())
        out["rules"][name] = res
        print(f"[exp1] {name:12s} identified {ident.mean():6.1%}  "
              f"median m*={np.median(mstar[ident]) if ident.any() else float('nan'):6.1f}  "
              f"error at horizon in [{res['err_at_horizon_min']:.3g}, {res['err_at_horizon_max']:.3g}]")
    return ids.save_json("exp1_failure_repair.json", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=5000)
    print(run(ap.parse_args().runs))
