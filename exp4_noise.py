"""Experiment 4 - noisy aggregates and the second-moment matrix G.

Each step's reward is observed with independent N(0, sigma^2) noise, so a window of
length tau returns  Y = <v, r> + N(0, tau sigma^2).  For a horizon of N steps there
are m = N / tau windows, and least squares has (to first order)

    E || r_hat - r ||^2  ~  tau sigma^2 tr(G_tau^{-1}) / m  =  tau^2 sigma^2 tr(G_tau^{-1}) / N,

where G_tau = E[v v^T] is the second-moment matrix of a stationary window, for
which the paper gives the closed form
    G_tau = tau D + sum_{k=1}^{tau-1} (tau - k) (D P^k + (P^k)^T D),   D = diag(d).

(a) The closed form is compared with a Monte-Carlo estimate of G_tau.
(b) The mean squared error of least squares is compared with the prediction.
(c) The price of aggregation, tau^2 tr(G_tau^{-1}) / tr(D^{-1}), is the factor by
    which the error grows relative to per-step observations (tau = 1) at equal horizon.
"""
import argparse

import numpy as np

import idsim as ids

N_STATES = 10
SIGMA = 0.1
TAUS_G = [1, 2, 4, 8, 16, 32, 64]
TAUS_MSE = [1, 4, 16]
HORIZONS = [2000, 4000, 8000, 16000, 32000, 64000]


def run(reps: int = 2000, mc_windows: int = 20000):
    P = ids.sparse_chain(N_STATES, ids.seed_sequence(ids.SEED, 4, 100))
    n = len(P)
    C = ids.cumulative(P)
    d = ids.stationary(P)
    r = ids.seed_sequence(ids.SEED, 4, 101).normal(size=n)
    trDinv = float((1.0 / d).sum())
    out = dict(meta=ids.meta(reps=reps, sigma=SIGMA, n=n, mc_windows=mc_windows), P=P, d=d, r=r,
               horizons=HORIZONS, G=[], mse=[])

    # (a), (c): closed form of G, its spectrum, and the price of aggregation
    for ti, tau in enumerate(TAUS_G):
        rng = ids.seed_sequence(ids.SEED, 4, 0, ti)
        G = ids.gram_matrix(P, tau)
        V = ids.windows_fixed(P, tau, mc_windows, rng, s=int(rng.choice(n, p=d)), C=C).astype(float)
        Gm = V.T @ V / mc_windows
        lam = np.linalg.eigvalsh(G)
        row = dict(tau=tau, lambda_min=float(lam[0]), lambda_max=float(lam[-1]),
                   lambda_min_over_tau=float(lam[0] / tau), condition=float(lam[-1] / lam[0]),
                   trace_inv=float(np.trace(np.linalg.inv(G))),
                   price=float(tau ** 2 * np.trace(np.linalg.inv(G)) / trDinv),
                   mc_rel_error=float(np.linalg.norm(Gm - G) / np.linalg.norm(G)),
                   mc_lambda_min=float(np.linalg.eigvalsh(Gm)[0]))
        out["G"].append(row)
        print(f"[exp4] tau={tau:2d}: lambda_min={row['lambda_min']:.4f} (MC {row['mc_lambda_min']:.4f}), "
              f"rel. error of MC estimate {row['mc_rel_error']:.3f}, price of aggregation {row['price']:.2f}")
    taus = np.array([g["tau"] for g in out["G"] if g["tau"] >= 8], dtype=float)
    price = np.array([g["price"] for g in out["G"] if g["tau"] >= 8])
    out["price_slope"] = float(np.polyfit(np.log(taus), np.log(price), 1)[0])
    out["price_over_tau_at_max"] = float(out["G"][-1]["price"] / out["G"][-1]["tau"])

    # (b): least squares under per-step noise
    for ti, tau in enumerate(TAUS_MSE):
        rng = ids.seed_sequence(ids.SEED, 4, 1, ti)
        G = ids.gram_matrix(P, tau)
        m_max = HORIZONS[-1] // tau
        se = np.empty((reps, len(HORIZONS)))
        for rep in range(reps):
            V = ids.windows_fixed(P, tau, m_max, rng, s=int(rng.choice(n, p=d)), C=C).astype(float)
            Y = V @ r + np.sqrt(tau) * SIGMA * rng.normal(size=m_max)
            for hi, N in enumerate(HORIZONS):
                m = N // tau
                x = np.linalg.lstsq(V[:m], Y[:m], rcond=None)[0]
                se[rep, hi] = ((x - r) ** 2).sum()
        for hi, N in enumerate(HORIZONS):
            pred = tau ** 2 * SIGMA ** 2 * np.trace(np.linalg.inv(G)) / N
            row = dict(tau=tau, horizon=N, windows=N // tau, mse=float(se[:, hi].mean()),
                       mse_se=float(se[:, hi].std(ddof=1) / np.sqrt(reps)), predicted=float(pred),
                       ratio=float(se[:, hi].mean() / pred))
            out["mse"].append(row)
        print(f"[exp4] tau={tau:2d}: MSE / prediction = "
              + ", ".join(f"{r_['ratio']:.3f}" for r_ in out['mse'][-len(HORIZONS):]))
    big = [r_["ratio"] for r_ in out["mse"] if r_["horizon"] >= 16000]
    out["mse_ratio_range_large_horizon"] = [float(min(big)), float(max(big))]
    return ids.save_json("exp4_noise.json", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=2000)
    print(run(ap.parse_args().reps))
