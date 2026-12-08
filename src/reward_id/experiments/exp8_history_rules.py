"""Experiment 8 - history-dependent window-length rules.

The window length may depend on the current start state and on a finite memory
(e.g. a value updated after each window).  If every state keeps starting windows
in the long run, the recurring visit-count vectors span R^n and the reward is
identifiable.

(a) Random chains with a three-valued memory: the extended (state, memory) process
    determines which states keep starting windows.  Whenever every state appears
    among the recurrent window starts, the expected visit vectors span R^n.
(b) Identification times under history-dependent rules, compared with simple
    fixed-length windows.
"""
import argparse

import numpy as np

import reward_id as ids


def _random_stochastic(n, density, rng):
    while True:
        P = rng.random((n, n)) * (rng.random((n, n)) < density)
        if (P.sum(1) > 0).all():
            return P / P.sum(1, keepdims=True)


def _simulate_history_rule(P, length_table, nextmem_table, n_windows, rng, s=None):
    """Simulate a history-dependent rule.

    length_table[s, mem] = window length at (state s, memory mem).
    nextmem_table[s, mem] = next memory value after a window starts at (s, mem).
    """
    n = len(P)
    C = ids.cumulative(P)
    if s is None:
        s = int(rng.integers(n))
    mem = 0
    n_mem = length_table.shape[1]
    U = rng.random(n_windows * (int(length_table.max()) + 1))
    pos = 0
    V = np.zeros((n_windows, n), dtype=np.int64)
    starts = np.zeros(n_windows, dtype=np.int64)
    lens = np.zeros(n_windows, dtype=np.int64)

    for j in range(n_windows):
        ell = int(length_table[s, mem])
        starts[j] = s
        lens[j] = ell
        mem = int(nextmem_table[s, mem])
        for _h in range(ell):
            V[j, s] += 1
            k = 0
            while C[s, k] <= U[pos]:
                k += 1
            s = k
            pos += 1
    return V, starts, lens


def run(runs: int = 2000):
    out = dict(meta=ids.meta(runs=runs))

    rng = ids.seed_sequence(ids.SEED, 8, 0)
    n_mem = 3
    n_warmup = 2000
    n_windows = 6000

    # (a) Random chains with memory-dependent rules
    all_states_start = 0
    not_all_start = 0
    rank_full_when_all_start = 0
    examples = []

    for trial in range(300):
        n = int(rng.integers(3, 6))
        while True:
            S = rng.random((n, n)) < rng.choice([0.3, 0.45])
            if S.any(1).all():
                break
        P = np.where(S, rng.dirichlet(3.0 * np.ones(n), size=n), 0.0)
        P = P / P.sum(1, keepdims=True)
        if not ids.is_irreducible(P):
            continue

        length_table = rng.integers(1, 4, size=(n, n_mem))
        nextmem_table = rng.integers(0, n_mem, size=(n, n_mem))

        V, starts, lens = _simulate_history_rule(
            P, length_table, nextmem_table, n_windows, rng,
            s=int(rng.integers(n)))

        # check which states start in the second half (recurrent starts)
        late_starts = set(starts[n_warmup:].tolist())
        late_pairs = {}
        for j in range(n_warmup, n_windows):
            key = (int(starts[j]), int(lens[j]))
            late_pairs[key] = late_pairs.get(key, 0) + 1
        recurrent = [pr for pr, cnt in late_pairs.items() if cnt >= 25]

        if late_starts == set(range(n)):
            all_states_start += 1
            expected = np.array([ids.M_matrix(P, ell)[i] for i, ell in recurrent])
            rk = ids.rank_float(expected)
            if rk == n:
                rank_full_when_all_start += 1
            if len(examples) < 15:
                examples.append(dict(
                    n=n, n_mem=n_mem,
                    length_table=length_table,
                    all_states_start=True,
                    n_recurrent_pairs=len(recurrent),
                    rank=rk, identified=rk == n))
        else:
            not_all_start += 1
            if len(examples) < 20 and len([e for e in examples if not e["all_states_start"]]) < 5:
                examples.append(dict(
                    n=n, n_mem=n_mem,
                    length_table=length_table,
                    all_states_start=False,
                    states_started=sorted(late_starts),
                    n_recurrent_pairs=len(recurrent),
                    rank=ids.rank_float(np.array([ids.M_matrix(P, ell)[i] for i, ell in recurrent])) if recurrent else 0,
                    identified=False))

    out["memory_rules"] = dict(
        all_states_start=all_states_start,
        not_all_start=not_all_start,
        rank_full_when_all_start=rank_full_when_all_start,
        examples=examples)
    print(f"[exp8a] memory rules: all states start in {all_states_start} cases, "
          f"full rank in {rank_full_when_all_start}/{all_states_start} of those; "
          f"not all start in {not_all_start} cases")

    # (b) Identification times: memory rule vs fixed length
    id_comparison = []
    rng2 = ids.seed_sequence(ids.SEED, 8, 1)

    for ci in range(20):
        n = int(rng2.integers(3, 6))
        P = _random_stochastic(n, 0.5, rng2)
        while not ids.is_irreducible(P) or ids.primitivity_exponent(P) is None:
            P = _random_stochastic(n, 0.5, rng2)

        # find a memory rule where all states start
        found = False
        for _attempt in range(50):
            length_table = rng2.integers(1, 4, size=(n, n_mem))
            nextmem_table = rng2.integers(0, n_mem, size=(n, n_mem))
            V_test, starts_test, _ = _simulate_history_rule(
                P, length_table, nextmem_table, n_windows, rng2,
                s=int(rng2.integers(n)))
            if set(starts_test[n_warmup:].tolist()) == set(range(n)):
                found = True
                break
        if not found:
            continue

        # identification times under the memory rule
        m_hist = []
        for rep in range(runs):
            rng_rep = ids.seed_sequence(ids.SEED, 8, 1, ci, 0, rep)
            V, starts, lens = _simulate_history_rule(
                P, length_table, nextmem_table, 2000, rng_rep,
                s=int(rng_rep.choice(n, p=ids.stationary(P))))
            jumps = ids.rank_jumps(V)
            if len(jumps) == n:
                m_hist.append(jumps[-1])

        # fixed-length baseline (tau = 2)
        m_fixed = []
        for rep in range(runs):
            rng_rep = ids.seed_sequence(ids.SEED, 8, 1, ci, 1, rep)
            V, _, _ = ids.windows_rule(P, 2000, rng_rep, ids.RULE_FIXED, l0=2,
                                       s=int(rng_rep.choice(n, p=ids.stationary(P))))
            jumps = ids.rank_jumps(V)
            if len(jumps) == n:
                m_fixed.append(jumps[-1])

        row = dict(n=n, identified_hist=len(m_hist) / runs, identified_fixed=len(m_fixed) / runs)
        if m_hist:
            row["hist_mstar_quantiles"] = ids.quantiles(m_hist)
        if m_fixed:
            row["fixed_mstar_quantiles"] = ids.quantiles(m_fixed)
        id_comparison.append(row)

    out["id_comparison"] = id_comparison
    for r in id_comparison[:3]:
        h_med = r.get("hist_mstar_quantiles", {}).get("q50", float("nan"))
        f_med = r.get("fixed_mstar_quantiles", {}).get("q50", float("nan"))
        print(f"[exp8b] n={r['n']}: history median m*={h_med:.0f}, fixed(2) median m*={f_med:.0f}")

    return ids.save_json("exp8_history_rules.json", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=2000)
    print(run(ap.parse_args().runs))
