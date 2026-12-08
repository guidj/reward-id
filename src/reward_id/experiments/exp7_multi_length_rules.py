"""Experiment 7 - multi-length rules and the aggregated window-start graph.

When each state i offers a set L_i of possible window lengths, the aggregated
window-start graph Gamma has row i = sum_{ell in L_i} P^ell[i,·].  If Gamma is
strongly connected (irreducible), the achievable visit-count vectors span R^n
and the reward is identifiable.

This criterion is strictly stronger than the single-selection criterion: there
exist cases where no fixed choice of one length per state makes R irreducible,
but the mixture of lengths makes Gamma irreducible.

(a) Random chains with random sets of lengths: Gamma irreducible implies full rank.
(b) The gap cases: identification via Gamma even when every single-selection R
    is reducible.
(c) Identification times under multi-length state rules, compared with the best
    single-length rule.
"""
import argparse
import itertools

import numpy as np

import reward_id as ids

mp = np.linalg.matrix_power


def _random_stochastic(n, density, rng):
    while True:
        P = rng.random((n, n)) * (rng.random((n, n)) < density)
        if (P.sum(1) > 0).all():
            return P / P.sum(1, keepdims=True)


def run(runs: int = 2000):
    out = dict(meta=ids.meta(runs=runs))

    rng = ids.seed_sequence(ids.SEED, 7, 0)

    # (a) + (b) Random chains: Gamma irreducible → full rank, plus gap cases
    gamma_irr_full_rank = 0
    no_single_works = 0
    gap_examples = []
    total_tested = 0

    for trial in range(8000):
        n = int(rng.integers(3, 6))
        P = _random_stochastic(n, rng.choice([0.25, 0.4, 0.6]), rng)
        if not ids.is_irreducible(P):
            continue

        lengths = [sorted(set(rng.integers(1, 6, int(rng.integers(1, 4))).tolist())) for _ in range(n)]
        Gamma = np.zeros((n, n))
        for i in range(n):
            for ell in lengths[i]:
                Gamma[i] += mp(P, ell)[i]

        if not ids.is_irreducible(Gamma):
            continue

        total_tested += 1
        W = np.array([ids.M_matrix(P, ell)[i] for i in range(n) for ell in lengths[i]])
        rk = ids.rank_float(W)
        assert rk == n
        gamma_irr_full_rank += 1

        any_single_irr = any(
            ids.is_irreducible(np.array([mp(P, sel[i])[i] for i in range(n)]))
            for sel in itertools.product(*lengths))

        if not any_single_irr:
            no_single_works += 1
            if len(gap_examples) < 10:
                gap_examples.append(dict(
                    n=n, lengths=lengths,
                    gamma_irreducible=True,
                    any_single_selection_irreducible=False,
                    rank=rk))

    out["gamma_test"] = dict(
        total_tested=total_tested,
        gamma_irr_full_rank=gamma_irr_full_rank,
        no_single_selection_works=no_single_works,
        gap_examples=gap_examples)
    print(f"[exp7a] Gamma irr → full rank: {gamma_irr_full_rank}/{total_tested}; "
          f"gap cases (Gamma ok, no single R ok): {no_single_works}")

    # (c) Identification times: multi-length vs best single-length
    id_time_study = []
    rng2 = ids.seed_sequence(ids.SEED, 7, 1)
    for ci in range(10):
        n = int(rng2.integers(4, 7))
        P = _random_stochastic(n, 0.5, rng2)
        while not ids.is_irreducible(P) or ids.primitivity_exponent(P) is None:
            P = _random_stochastic(n, 0.5, rng2)

        lengths = [sorted(set(rng2.integers(1, 5, int(rng2.integers(2, 4))).tolist())) for _ in range(n)]
        Gamma = np.zeros((n, n))
        for i in range(n):
            for ell in lengths[i]:
                Gamma[i] += mp(P, ell)[i]
        if not ids.is_irreducible(Gamma):
            continue

        # multi-length: use i.i.d. draws from each state's set via RULE_STATE with the minimum length,
        # then compare with individual fixed lengths
        # Actually, use windows_rule with RULE_IID using the union of all lengths
        all_lengths = sorted(set(ell for L in lengths for ell in L))
        rng_multi = ids.seed_sequence(ids.SEED, 7, 1, ci, 0)
        m_multi = []
        for rep in range(runs):
            V, _, _ = ids.windows_rule(P, 2000, rng_multi, ids.RULE_IID, support=all_lengths,
                                       s=int(rng_multi.choice(n, p=ids.stationary(P))))
            jumps = ids.rank_jumps(V)
            if len(jumps) == n:
                m_multi.append(jumps[-1])

        # best single fixed length
        best_single = None
        best_single_m = []
        for ell in all_lengths:
            rng_single = ids.seed_sequence(ids.SEED, 7, 1, ci, 1, ell)
            m_single = []
            for rep in range(runs):
                V, _, _ = ids.windows_rule(P, 2000, rng_single, ids.RULE_FIXED, l0=ell,
                                           s=int(rng_single.choice(n, p=ids.stationary(P))))
                jumps = ids.rank_jumps(V)
                if len(jumps) == n:
                    m_single.append(jumps[-1])
            if m_single and (not best_single_m or np.median(m_single) < np.median(best_single_m)):
                best_single = ell
                best_single_m = m_single

        row = dict(n=n, lengths=lengths, all_lengths=all_lengths)
        if m_multi:
            row["multi_mstar_quantiles"] = ids.quantiles(m_multi)
            row["multi_fraction_id"] = len(m_multi) / runs
        if best_single_m:
            row["best_single_length"] = best_single
            row["single_mstar_quantiles"] = ids.quantiles(best_single_m)
            row["single_fraction_id"] = len(best_single_m) / runs
        id_time_study.append(row)

    out["id_time_study"] = id_time_study
    for r in id_time_study[:3]:
        multi_med = r.get("multi_mstar_quantiles", {}).get("q50", float("nan"))
        single_med = r.get("single_mstar_quantiles", {}).get("q50", float("nan"))
        print(f"[exp7c] n={r['n']}: multi median m*={multi_med:.0f}, "
              f"best single (tau={r.get('best_single_length','?')}) median m*={single_med:.0f}")

    return ids.save_json("exp7_multi_length_rules.json", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=2000)
    print(run(ap.parse_args().runs))
