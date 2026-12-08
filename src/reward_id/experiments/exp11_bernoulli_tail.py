"""Experiment 11 - Lemma 4: lower tail bound for dependent Bernoulli sums.

Lemma 4 (lem:lower-tail, main.tex lines 1152-1169): for B random variables
xi_b in {0,1} with P(xi_b=1 | H_b) >= kappa, the sum satisfies

    P(sum xi_b <= k) <= exp(-(B*kappa - k)^2 / (2*B*kappa))

for 0 <= k < B*kappa.  This experiment compares the bound with the exact
binomial tail (the i.i.d. case) over a grid of (B, kappa) values.
"""
import argparse
import math

import numpy as np

import reward_id as ids


def run(runs: int = 2000):
    out = dict(meta=ids.meta(runs=runs))

    B_values = [1, 2, 5, 10, 20, 50, 100, 200]
    kappa_values = [0.01, 0.05, 0.1, 0.3, 0.5, 0.9, 1.0]

    results = []
    total_checks = 0
    for B in B_values:
        for kappa in kappa_values:
            mu = B * kappa
            pmf = [math.comb(B, j) * kappa ** j * (1 - kappa) ** (B - j)
                   for j in range(B + 1)]
            cdf = np.cumsum(pmf)
            entries = []
            for k in range(B + 1):
                if k >= mu:
                    continue
                exact_tail = float(cdf[k])
                delta = 1.0 - k / mu
                bound = math.exp(-mu * delta ** 2 / 2)
                holds = exact_tail <= bound + 1e-12
                assert holds, (f"B={B}, kappa={kappa}, k={k}: "
                               f"exact={exact_tail} > bound={bound}")
                total_checks += 1
                entries.append(dict(
                    k=k, exact_tail=exact_tail, bound=bound,
                    tightness=exact_tail / bound if bound > 1e-15 else float('nan')))
            if entries:
                results.append(dict(
                    B=B, kappa=kappa, mu=mu, n_checked=len(entries),
                    tightest=max(e["tightness"] for e in entries
                                 if not math.isnan(e["tightness"])),
                    sample_entries=entries[:5]))

    out["results"] = results
    out["total_checks"] = total_checks
    tightness = [r["tightest"] for r in results]
    out["tightness_range"] = [float(min(tightness)), float(max(tightness))]
    print(f"[exp11] Lemma 4 verified: bound holds in all {total_checks} cases; "
          f"tightness ratio {min(tightness):.4f} to {max(tightness):.4f}")

    return ids.save_json("exp11_bernoulli_tail.json", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=2000)
    print(run(ap.parse_args().runs))
