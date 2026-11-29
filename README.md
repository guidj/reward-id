# Experiments for "Reward Identification from Aggregated Observations in Markov Reward Processes"

Everything quoted in Section V of the paper is produced by this folder:
simulation -> `results/*.json` -> figures (`figures/*.pdf`) and LaTeX macros
(`results/numbers.tex`, `results/table_exp3.tex`). No number in the experimental
section is typed by hand.

## Quick start

```
pip install -r requirements.txt      # numba is optional
python run_all.py                    # tests, four experiments, figures, numbers (~3 min with numba)
python run_all.py --quick            # smoke test, 10x fewer repetitions, written to results_quick/
make paper                           # compile ../main_revised.tex
```

Individual stages: `python run_all.py --only tests,exp1,exp2,exp3,exp4,figures,numbers`
(any subset), or the `make` targets `test`, `experiments`, `figures`, `numbers`.

## What is here

| File | Purpose |
| --- | --- |
| `idsim.py` | Library: chains (incl. the co-occurrence chain of Proposition 3), exact rank, simulation kernels, theory quantities (`M_tau`, `T`, `p_theta`, the three bounds of Theorem 2 minimised over `theta`, closed form of `G`) |
| `tests/test_claims.py` | 22 machine checks of the mathematical claims (see below) |
| `exp1_failure_repair.py` | Chain of Proposition 1 under four window rules (Fig. 1) |
| `exp2_periodicity.py` | Rank on rings, mixed lengths, lazy ring and `||M_tau^{-1}||` (Fig. 2) |
| `exp3_identification_time.py` | Identification time vs. the lower bounds (Propositions 2, 3) and the three bounds of Theorem 2 (Fig. 3, Table I) |
| `exp4_noise.py` | Noisy rewards, closed form of `G`, price of aggregation (Fig. 4) |
| `make_figures.py` | JSON -> `figures/fig_exp{1,2,3,4}.pdf` (and `.png` previews) |
| `make_numbers.py` | JSON -> `results/numbers.tex` and `results/table_exp3.tex`; asserts the qualitative claims made in the text before writing |
| `verify_reproduction.py` | Re-runs everything and compares with the shipped results |
| `run_all.py`, `Makefile` | Drivers |

## Experiments and the claims they support

1. **Failure and repair** (Proposition 1, Corollaries 1, 3, 4). Same ergodic chain,
   four window rules. The state rule of Proposition 1 leaves the rank at 2 in every
   run and the least-squares error at `|r2 - r3| / sqrt(2)`; forcing 10% of the windows
   to unit length, i.i.d. lengths, or a fixed length all recover `r` exactly.
2. **Periodicity** (Example 1, Corollary 3, Theorem 2(b)). On the deterministic ring
   the rank is `n / gcd(tau, n)` in all 132 cases; lengths `{2,3}` identify the 6-ring
   although neither length does alone; on the lazy ring the identification time grows
   like `1/eps` exactly when `gcd(tau, n) > 1`, and is proportional to `||M_tau^{-1}||_inf`.
3. **Identification time** (Theorem 2, Propositions 2 and 3, Lemma 5). Six chains,
   window lengths 1..64, stationary start. For five chains the identification time
   decreases roughly like `1/tau` to its floor `n` and stays within a small factor of
   the lower bound `max(n, ceil(t_cov / tau))`. For the co-occurrence chain it does not
   decrease at all (about 1,250 windows for every `tau`), as Proposition 3 predicts.
   Bound (a) grows exponentially with `tau`; bounds (b) and (c) do not grow with `tau`
   unless `p_min` is tiny (dense chain); all are conservative (factor 10^0.8 to 10^4.3).
4. **Noise** (closed form of `G`, mean-squared-error prediction). Per-step noise,
   equal horizon: the prediction `tau^2 sigma^2 tr(G^-1) / N` is accurate, and
   aggregation inflates the error by a factor of about `0.8 tau`.

## Tests (`tests/test_claims.py`)

Each test checks one statement of the paper, with exact arithmetic where the
statement is exact:

* rank routines agree (modular, rational, floating point);
* Example 1 / Corollary 3 on rings: rank `= n / gcd(tau, n)` for `n, tau <= 12`;
* Proposition 1: only `e1` and `e2 + e3` are ever observed, state 3 never starts a window;
* Remark 1: the variant chain is identifiable although state 3 never starts a window;
* Lemma 2 on about 1,900 random families of (state, length) pairs, including cases
  in which no choice of one length per state gives an irreducible window-start matrix;
* rank formula `n + 1 - #recurrent classes` for one length per state;
* Lemma 2 on deterministic rings in exact arithmetic (exhaustive for `n <= 3`, sampled for `n = 4..8`);
* mixed lengths `{2,3}` on the 6-ring;
* Corollary 3 on rings with `n = 2..8` and every set of at most three lengths from `1..7` (441 cases);
* Corollary 3 on 40 random periodic chains x 12 length sets (480 cases), and
  `M_tau` invertible iff `gcd(tau, p) = 1`;
* Corollary 2 on 200 random chains with state rules: every state keeps starting
  windows exactly when the window-start matrix `R` is irreducible;
* Corollary 4 on Proposition 1's chain, and on 40 random ergodic chains with state
  rules that fail on their own;
* Theorem 1 under random history-dependent window rules;
* `p_star = min (P^T)` is attained at `T`, and `p_theta = min (P^theta)` is non-decreasing
  in `theta` and at most `min d` (column minima of `P^t` are non-decreasing);
* closed form of `G` against exact path enumeration;
* Lemma 5 (every direction is visible) by exact enumeration over all worst-case
  directions (normals of hyperplanes spanned by achievable visit vectors), including
  the structural step `K <= T - 1` of its proof;
* the two inequalities behind the first bound of Lemma 5, by exact enumeration, and the
  per-window probabilities `>= kappa_theta` (bound (b)) and `>= p_theta p_min`
  (bound (c)) of leaving any proper subspace spanned by achievable vectors;
* Proposition 2 on every simulated run, and the three bounds of Theorem 2 on chains
  small enough for the bounds to be testable;
* Proposition 3: the identity `v_z - v_x = 1{start = z} - 1{end = x}` on every window,
  and `P(m_star <= 1/(4 d_x)) <= 1/2` for several window lengths;
* Lemma 4 against the exact binomial tail.

## Checking that you get the same results

```
pip install -r requirements.txt
python verify_reproduction.py        # or: make verify   (~2.5 min with numba)
```

This re-runs all four experiments into `results_verify/` and compares them with the
shipped `results/`. With the pinned versions the JSON files and the LaTeX numbers are
byte-for-byte identical (checked from a fresh copy of this folder, with and without
numba compilation). With other NumPy versions or another CPU/BLAS, integer results
(identification times, ranks) should still match; floating-point entries may differ
in the last digits, which the script reports as "numerically equal". NumPy does not
promise identical random streams across versions, so if a file is reported as
different, install the pinned versions first.

## Reproducibility notes

* **Seeds.** Every configuration draws from its own `numpy` generator,
  `SeedSequence([SEED, experiment, configuration...])` with `SEED = 20261114`
  (`idsim.seed_sequence`), so results do not depend on the order of execution.
* **numba is optional.** All random numbers are drawn by NumPy outside the compiled
  kernels, so results are bit-for-bit identical with numba, with
  `NUMBA_DISABLE_JIT=1`, and without numba installed (only about 100x slower;
  use `--quick`).
* **Exact rank.** Visit-count vectors are small integers. Ranks are computed over
  GF(p), `p = 2^31 - 1` (`idsim.ModRank`). Rank over GF(p) never exceeds the rank over
  the rationals, so a reported full rank is certified; an independent vector is
  could in principle be found dependent modulo p (if p divides a minor); we know of
  no instance, the tests compare the modular rank with exact rational rank on
  simulated visit-count vectors, and such an error could only make a reported
  identification time too large, never too small. Small exact statements (rings,
  tests) use rational arithmetic (`idsim.rank_exact`).
* **Indexing and starts.** States are 0-based in the code and 1-based in the paper.
  The first window starts at `t_1 = 1`. Experiments 1 and 2 fix or draw `S_0`
  uniformly and take one step; experiments 3 and 4 draw the first window start from
  the stationary distribution (equivalent to `S_0 ~ d`).
* **Notation.** The free parameter `theta >= T` of Theorem 2 is called `t` in
  `idsim.finite_sample_bounds` and `idsim.min_entry_profile`.
* **Bounds.** `idsim.finite_sample_bounds` returns base-10 logarithms, because
  bound (a) exceeds `1e270` for long windows. Experiment 3 minimises each bound over
  `theta` in `[T, T + 2000]` and asserts that the minimiser lies inside this range.
* Results in `results/` were produced with the versions recorded in the `meta`
  field of each JSON file.
