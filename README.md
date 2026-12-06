# Reward identification from windowed observations

A Markov reward process on states $0,\dots,n-1$ with transition matrix $P$ pays reward
$r_i$ at each visit to state $i$. The trajectory is observed only through windows:
window $j$ covers $\tau_j$ consecutive steps and the observer receives only the
aggregate $Y_j = \langle v^{(j)}, r\rangle$, where $v^{(j)}$ counts visits per state
inside the window. The reward is identifiable from $m$ windows once
$v^{(1)},\dots,v^{(m)}$ span $\mathbb{R}^n$; the identification time $m_\star$ is the
first such $m$. This repository measures which window-length rules identify $r$, how
large $m_\star$ is, and how observation noise affects the least-squares estimate.

Companion paper: *Reward Identification from Aggregated Observations in Markov Reward
Processes*; every statement in this repository is self-contained.

## Notation

| Symbol | Meaning |
| --- | --- |
| $\tau$ | window length (may depend on the window's start state) |
| $m_\star$ | identification time: the first $m$ with $\mathrm{rank}\\{v^{(j)}\\}\_{j\le m} = n$ |
| $t_{\mathrm{cov}}$ | cover time: steps from the first window start until every state is visited |
| $M_\tau$ | $M_\tau = \sum_{k=0}^{\tau-1} P^k$, so $M_\tau[i,k]$ counts expected visits to $k$ from $i$ |
| $T$ | primitivity exponent: the smallest $T$ with $P^T > 0$ entrywise |
| $p_{\min}$ | smallest positive entry of $P$ |
| $p_t$ | $p_t = \min_{i,k} (P^t)_{ik}$ |
| $d$ | stationary distribution, $D = \mathrm{diag}(d)$ |
| $G_\tau$ | $G_\tau = \mathbb{E}[v v^\top]$ for one stationary window of length $\tau$ |
| $t$ | free parameter $\ge T$ of the sufficient-window counts, minimised over |

States are 0-based throughout.

## Quick start

```bash
uv sync                              # .venv with the package and its locked dependencies
source .venv/bin/activate            # or prefix the commands below with: uv run
python -m reward_id                  # tests, four experiments, figures, numbers (~3 min with numba)
python -m reward_id --quick          # smoke test, 10x fewer repetitions, written to results_quick/
```

Individual stages: `python -m reward_id --only tests,exp1,exp2,exp3,exp4,figures,numbers`
(any subset), or the `make` targets `test`, `experiments`, `figures`, `numbers`,
`verify`. The console script `reward-id`, installed with the package, runs the same
interface, and `pip install .` works without uv (the same versions are pinned in
`pyproject.toml`). The pipeline is simulation -> `results/*.json` -> figures
(`figures/*.pdf`) and LaTeX macros (`results/numbers.tex`, `results/table_exp3.tex`);
no exported number is typed by hand.

## Layout

| Path | Contents |
| --- | --- |
| `src/reward_id/chains.py` | chain constructors: rings, the failure chain, sparse, dense, path, co-occurrence, periodic |
| `src/reward_id/structure.py` | reachability, period, stationary distribution, $M_\tau$, $T$, the $p_t$ profile, $G_\tau$ |
| `src/reward_id/bounds.py` | the three sufficient-window counts (a)-(c), minimised over $t \ge T$ |
| `src/reward_id/rank.py` | exact rank over $\mathbb{Q}$, incremental rank over $\mathrm{GF}(2^{31}-1)$, rank jumps |
| `src/reward_id/simulate.py` | window samplers and identification-time kernels (optional numba) |
| `src/reward_id/exact.py` | enumeration of positive-probability paths |
| `src/reward_id/io.py` | repository paths, seeds, JSON bookkeeping |
| `src/reward_id/cli.py` | `python -m reward_id`, with `--quick` and `--only` |
| `src/reward_id/figures.py` | JSON -> `figures/fig_exp{1,2,3,4}.pdf` and `.png` previews |
| `src/reward_id/numbers.py` | JSON -> `results/numbers.tex`, `results/table_exp3.tex`; asserts the qualitative claims before writing |
| `src/reward_id/verify.py` | re-runs everything and compares with the saved results |
| `src/reward_id/experiments/exp{1..4}_*.py` | the four studies, each with `run(runs)` and a `--runs` flag |
| `tests/test_claims.py` | 22 machine checks of the claims below |

`reward_id` re-exports the public names of every submodule, so `import reward_id as ids`
gives `ids.failure_chain`, `ids.rank_exact`, `ids.windows_rule`, and so on.

## Experiments and what they show

The notebooks below include tables and plots from the saved JSON. To execute them
locally, run `uv sync --locked`, then `uv pip install jupyterlab` and
`.venv/bin/jupyter lab notebooks/` from the repository root. Select the Python 3
kernel from the project environment. Running all cells reads the results without
rerunning the simulations.

1. **[Failure and repair](notebooks/x01-failure-repair.ipynb).** On the three-state chain $0 \to 1 \to 2 \to 0$ with a
   self-loop at 0 (probability 1/2), the state rule $\tau = (1,2,1)$ makes a window
   started at 0 equal $e_0$ and a window started at 1 equal $e_1 + e_2$. The rank stays
   at 2 in all 5,000 runs, state 2 never starts a window, and the least-squares error
   plateaus at $\lvert r_1 - r_2\rvert/\sqrt{2} = 3.54$. Forcing 10% of the windows to unit length
   (independently of the chain), i.i.d. lengths uniform on $\\{1,2\\}$, and a fixed length
   $\tau = 2$ all recover $r$ exactly; the medians are 21, 3 and 3 windows.
2. **[Periodicity](notebooks/x02-periodicity.ipynb).** On the deterministic $n$-ring with a fixed window length $\tau$ the
   rank is $n/\gcd(\tau, n)$ in all 132 cases tested ($n, \tau \le 12$), so 79 of them
   identify the reward, exactly when $\gcd(\tau, n) = 1$. Lengths $\\{2,3\\}$ drawn i.i.d.
   identify the 6-ring (rank 6, median 9 windows) although neither length does alone and
   no fixed choice of one length per state gives an irreducible window-start matrix. On
   the lazy ring the identification time grows like $\varepsilon^{-0.92}$ to
   $\varepsilon^{-0.99}$ exactly when $\gcd(\tau, n) > 1$, and is proportional to
   $\\|M_\tau^{-1}\\|_\infty$ (ratio 1.4 to 4.8 across runs).
3. **[Identification time](notebooks/x03-identification-time.ipynb).** Six chains, $\tau \in \\{1,2,4,\dots,64\\}$, stationary start.
   For five chains $m_\star$ decreases roughly like $1/\tau$ towards its floor $n$ and
   stays within a factor 1.36 of the lower bound
   $\max(n, \lceil t_{\mathrm{cov}}/\tau\rceil)$ on average (95th percentile 2.85). The
   co-occurrence chain instead keeps $m_\star$ between 1,210 and 1,273 windows for every
   $\tau$, above $1/(4 d_x) = 455$ in 77% of runs. The sufficient-window counts are
   conservative by factors $10^{0.8}$ to $10^{4.3}$; count (a) grows exponentially in
   $\tau$, whereas (b) and (c) stay near 4.1 to 4.3 unless $p_{\min}$ is tiny (the dense
   chain has $p_{\min} = 6\times10^{-5}$).
4. **[Noise](notebooks/x04-noise.ipynb).** With per-step noise of standard deviation 0.1 and equal horizon, the
   prediction $\tau^2 \sigma^2 \mathrm{tr}(G_\tau^{-1})/N$ matches the mean squared
   error to within a factor 0.97 to 1.02 at large horizons, and aggregation inflates the
   error by $0.81\\,\tau$. The closed form of $G_\tau$ agrees with a Monte-Carlo estimate
   from 20,000 windows to within 2.1%.

## Tests

`tests/test_claims.py` holds 22 checks, run with `python -m reward_id --only tests` (or
`pytest tests`). Every test is deterministic (fixed seeds), and exact statements are
checked in exact arithmetic:

* the three rank routines (modular, rational, floating point) agree;
* ring rank $= n/\gcd(\tau, n)$ for $n, \tau \le 12$;
* the failure chain: only $e_0$ and $e_1 + e_2$ are ever observed, state 2 never starts
  a window, and the error plateau is $\lvert r_1 - r_2\rvert/\sqrt{2}$;
* the variant chain is identifiable although state 2 never starts a window;
* an irreducible window-start matrix implies full rank, on about 1,900 random families of
  (state, length) pairs, including families in which no fixed choice of one length per
  state is irreducible;
* rank formula $n + 1 - \\#\\{\text{recurrent classes}\\}$ for one length per state;
* the same implication on deterministic rings, exhaustive for $n \le 3$ and sampled for
  $n = 4..8$;
* mixed lengths $\\{2,3\\}$ on the 6-ring;
* the gcd criterion on rings with $n = 2..8$ and every set of at most three lengths from
  $1..7$ (441 cases);
* the gcd criterion on 40 random periodic chains $\times$ 12 length sets (480 cases),
  with $M_\tau$ invertible exactly when $\gcd(\tau, p) = 1$;
* state rules on 200 random chains: every state keeps starting windows exactly when the
  window-start matrix $R$ is irreducible;
* forced-length repair on the failure chain and on 40 random ergodic chains whose state
  rule fails on its own;
* history-dependent rules with a three-valued memory;
* $p_T = \min P^T$ is attained at $T$, and $p_t$ is non-decreasing in $t$ and at most
  $\min_k d_k$;
* the closed form of $G_\tau$ against exact path enumeration;
* every direction is visible: exact enumeration over all normals of hyperplanes spanned
  by achievable visit vectors, including the structural step $K \le T - 1$;
* the two inequalities behind the first sufficient-window count by exact enumeration, and
  the per-window escape probabilities $\ge \kappa_t$ (count (b)) and $\ge p_t p_{\min}$
  (count (c));
* the lower bound $\max(n, \lceil t_{\mathrm{cov}}/\tau\rceil)$ on every simulated run,
  and the three sufficient-window counts on chains small enough for them to be testable;
* the co-occurrence identity $v_z - v_x = \mathbb{1}\\{\text{start} = z\\} - \mathbb{1}\\{\text{end} = x\\}$ on every window, and
  $\mathbb{P}(m_\star \le 1/(4 d_x)) \le 1/2$ for several window lengths;
* the lower tail bound $\mathbb{P}(\sum X_i \le \lambda \mu) \le \exp(-\mu \delta^2/2)$
  for independent Bernoulli variables, against the exact binomial tail.

## Checking that you get the same results

```bash
uv sync
source .venv/bin/activate
python -m reward_id.verify           # or: make verify   (~2.5 min with numba)
```

This re-runs all four experiments into `results_verify/` and compares them with the
saved `results/`. With the versions pinned in `pyproject.toml` the integer results
(identification times, ranks) match exactly and the LaTeX macros are byte-for-byte
identical. With other NumPy
versions or another CPU/BLAS, floating-point entries may differ in the last digits,
which the script reports as "numerically equal". NumPy does not promise identical random
streams across versions, so if a file is reported as different, install the pinned
versions first.

## Reproducibility notes

* **Seeds.** Every configuration draws from its own generator,
  `SeedSequence([SEED, experiment, configuration...])` with `SEED = 20261114`
  (`reward_id.io.seed_sequence`), so results do not depend on the order of execution.
* **numba is optional.** All random numbers are drawn by NumPy outside the compiled
  kernels, so results are identical with numba, with `NUMBA_DISABLE_JIT=1`, and without
  numba installed (only about 100x slower; use `--quick`).
* **Exact rank.** Visit-count vectors are small integers. Ranks are computed over
  $\mathrm{GF}(p)$ with $p = 2^{31}-1$ (`reward_id.ModRank`). Rank over $\mathrm{GF}(p)$
  never exceeds the rank over $\mathbb{Q}$, so a reported full rank is certified; an
  independent vector could in principle be found dependent modulo $p$ if $p$ divides a
  minor, which would only make a reported identification time too large. The tests
  compare the modular rank with the exact rational rank (`reward_id.rank_exact`) on
  simulated visit-count vectors, and rings and small exact statements use rational
  arithmetic throughout.
* **Indexing and starts.** The first window starts at $t_1 = 1$. Experiments 1 and 2 fix
  or draw $S_0$ uniformly and take one step; experiments 3 and 4 draw the first window
  start from the stationary distribution.
* **Bounds.** `reward_id.finite_sample_bounds` returns base-10 logarithms, because count
  (a) exceeds $10^{270}$ for long windows. Experiment 3 minimises each count over
  $t \in [T, T+2000]$ and asserts that the minimiser lies inside this range.
* Results in `results/` were produced with the versions recorded in the `meta` field of
  each JSON file.
