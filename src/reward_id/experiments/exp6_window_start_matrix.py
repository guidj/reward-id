"""Experiment 6 - the window-start matrix R and the rank formula (Corollary 2).

Corollary 2 gives R and predicts the rank as follows.  Given a state-dependent
window-length rule tau(·) on an irreducible chain P:

  R[i, :] = ( P^{tau(i)} )[i, :]

That is, the exponent on P is tau(i) — the window length assigned to state i.
P^{tau(i)} is the tau(i)-th matrix power of P, and row i of that matrix is the
distribution over states reached in exactly tau(i) steps from state i.  This row
becomes row i of R, so R[i] is the distribution of the NEXT window's start state
after a window that started at state i.

The rank of the expected-visit matrix W (row i = M_{tau(i)}[i]) is then
exactly  n + 1 - #{recurrent classes of R}.  Identification requires
rank(W) = n, which holds iff R is irreducible (one recurrent class).

(a) The failure chain and variant: explicit step-by-step R computation showing
    the exponent, the resulting R, and the distinction between formula rank
    (from all M-matrix rows) and simulated rank (from states that actually start).
(b) Random ergodic chains with random tau assignments: the formula holds in every case.
(c) The exponent in P^{tau(i)}: varying tau(0) and tau(1) on a fixed 5-state chain
    to see how the exponent controls R's class structure and rank.
"""
import argparse

import numpy as np

import reward_id as ids

mp = np.linalg.matrix_power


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


def _random_stochastic(n, density, rng):
    while True:
        P = rng.random((n, n)) * (rng.random((n, n)) < density)
        if (P.sum(1) > 0).all():
            return P / P.sum(1, keepdims=True)


def run(runs: int = 2000):
    out = dict(meta=ids.meta(runs=runs))

    # (a) Failure chain and variant: concrete R matrices
    #
    # From the paper's Corollary 2 (cor:state-rule, main.tex lines 594-618):
    #   "Let R be the row-stochastic matrix with entries R_{ik} := (P^{tau(i)})_{ik}."
    named = []
    for name, builder, rho in [("failure", ids.failure_chain, 0.5),
                                ("variant", ids.failure_chain_variant, 0.5)]:
        P = builder(rho)
        n = len(P)
        tau_state = [1, 2, 1]

        R_rows = []
        for i in range(n):
            R_rows.append(mp(P, tau_state[i])[i])
        R = np.array(R_rows)

        nc = _n_recurrent_classes(R)
        W = np.array([ids.M_matrix(P, tau_state[i])[i] for i in range(n)])
        formula_rank = ids.rank_float(W)
        assert formula_rank == n + 1 - nc

        rng = ids.seed_sequence(ids.SEED, 6, 0 if name == "failure" else 1)
        m_verify = 20000
        V, starts, _ = ids.windows_rule(P, m_verify, rng, ids.RULE_STATE, tau_state=tau_state,
                                        s=int(rng.choice(n, p=P[0])))
        sim_rank = ids.rank_mod(np.unique(V, axis=0))
        states_started = sorted(set(starts.tolist()))
        distinct_vectors = sorted({tuple(v) for v in np.unique(V, axis=0).tolist()})

        R_empirical = np.zeros((n, n))
        trans_counts = np.zeros((n, n))
        for j in range(len(starts) - 1):
            trans_counts[starts[j], starts[j + 1]] += 1
        row_sums = trans_counts.sum(1)
        for i in range(n):
            if row_sums[i] > 0:
                R_empirical[i] = trans_counts[i] / row_sums[i]
        R_match_error = 0.0
        for i in states_started:
            R_match_error = max(R_match_error, float(np.max(np.abs(R_empirical[i] - R[i]))))
        corollary2_verified = R_match_error < 0.05
        assert corollary2_verified, (
            f"Corollary 2 empirical verification failed on {name}: "
            f"empirical R deviates from theoretical R by {R_match_error:.4f}")

        row = dict(P=P, tau_state=tau_state,
                   R_computation=[dict(state=i, exponent=tau_state[i],
                                       P_to_exponent=mp(P, tau_state[i]),
                                       row_i_of_P_to_exponent=mp(P, tau_state[i])[i])
                                  for i in range(n)],
                   R=R,
                   R_empirical=R_empirical,
                   corollary2_match_error=R_match_error,
                   corollary2_verified=corollary2_verified,
                   R_irreducible=ids.is_irreducible(R),
                   n_recurrent_classes=nc,
                   formula_rank=formula_rank,
                   sim_rank=sim_rank,
                   states_started=states_started,
                   distinct_vectors=distinct_vectors,
                   identified=sim_rank == n)
        named.append((name, row))
        print(f"[exp6a] {name} chain — Corollary 2 computation:")
        print(f"        tau = {tau_state}")
        print(f"        R is computed as: R[i,:] = (P^tau(i))[i,:]")
        print(f"        The exponent on P is tau(i), the window length at state i.")
        for i in range(n):
            print(f"        state {i}: exponent = tau({i}) = {tau_state[i]}, "
                  f"R[{i},:] = P^{tau_state[i]}[{i},:] = {np.array2string(R[i], precision=3)}")
        print(f"        => R irreducible={ids.is_irreducible(R)}, "
              f"#classes={nc}, rank(W)=n+1-#classes={formula_rank}, sim rank={sim_rank}")
        print(f"        Corollary 2 verified: empirical R matches theoretical R "
              f"(max error {R_match_error:.4f}, verified={corollary2_verified})")

    out["named_chains"] = dict(named)
    assert out["named_chains"]["failure"]["formula_rank"] == 3
    assert out["named_chains"]["failure"]["sim_rank"] == 2
    assert out["named_chains"]["variant"]["formula_rank"] == 3
    assert out["named_chains"]["variant"]["sim_rank"] == 3
    assert not out["named_chains"]["variant"]["R_irreducible"]

    # (b) Random chains: the rank formula
    rng = ids.seed_sequence(ids.SEED, 6, 2)
    random_results = []
    formula_holds = 0
    total = 0
    n_irr = n_red = 0
    for trial in range(runs):
        n = int(rng.integers(3, 7))
        P = _random_stochastic(n, rng.choice([0.3, 0.5, 0.7]), rng)
        if not ids.is_irreducible(P):
            continue
        tau = rng.integers(1, 5, n).tolist()
        R = np.array([mp(P, tau[i])[i] for i in range(n)])
        nc = _n_recurrent_classes(R)
        predicted = n + 1 - nc
        W = np.array([ids.M_matrix(P, tau[i])[i] for i in range(n)])
        actual = ids.rank_float(W)
        assert actual == predicted
        formula_holds += 1
        total += 1
        if ids.is_irreducible(R):
            n_irr += 1
        else:
            n_red += 1
        if trial < 20:
            random_results.append(dict(
                n=n, tau=tau, R_irreducible=ids.is_irreducible(R),
                n_recurrent_classes=nc, formula_rank=predicted,
                identified=actual == n))

    out["random_chains"] = dict(
        total=total, formula_holds=formula_holds,
        n_irreducible_R=n_irr, n_reducible_R=n_red,
        examples=random_results)
    print(f"[exp6b] rank formula holds in all {formula_holds} tested chains "
          f"(R irreducible: {n_irr}, reducible: {n_red})")

    # (c) Changing the exponent: how tau(i) affects R and rank
    P = ids.sparse_chain(5, ids.seed_sequence(ids.SEED, 6, 3))
    n = len(P)
    exponent_study = []
    for t0 in range(1, 6):
        for t1 in range(1, 6):
            tau = [t0, t1] + [1] * (n - 2)
            R = np.array([mp(P, tau[i])[i] for i in range(n)])
            nc = _n_recurrent_classes(R)
            predicted = n + 1 - nc
            W = np.array([ids.M_matrix(P, tau[i])[i] for i in range(n)])
            actual = ids.rank_float(W)
            assert actual == predicted
            exponent_study.append(dict(
                tau_0=t0, tau_1=t1, R_irreducible=ids.is_irreducible(R),
                n_classes=nc, rank=actual))
    out["exponent_study"] = dict(n=n, results=exponent_study)
    irr = sum(1 for r in exponent_study if r["R_irreducible"])
    print(f"[exp6c] exponent study on n={n} chain: "
          f"{irr}/{len(exponent_study)} tau assignments give irreducible R (full rank)")

    return ids.save_json("exp6_window_start_matrix.json", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=2000)
    print(run(ap.parse_args().runs))
