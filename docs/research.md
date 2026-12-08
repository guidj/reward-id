# Research Context

This section frames the codebase as a research program: goal, main results, experiment campaign, open questions, and evaluation conventions. Code-level structure is in "High-Level Architecture" in `AGENTS.md`.

## Research Goal

A Markov reward process on states $0,\dots,n-1$ with transition matrix $P$ pays reward $r_i$ at each visit to state $i$. The trajectory is observed only through non-overlapping time windows: window $j$ covers $\tau_j$ consecutive steps and the observer receives only the aggregate $Y_j = \langle v^{(j)}, r\rangle$, where $v^{(j)}$ counts visits per state inside the window. The reward vector $r$ is identifiable from $m$ windows once $v^{(1)},\dots,v^{(m)}$ span $\mathbb{R}^n$; the identification time $m_\star$ is the first such $m$.

The paper establishes when aggregated observations identify the reward, how many windows are needed, and how observation noise affects recovery. Research questions:

1. **RQ1 — Identifiability.** Under what conditions on the chain and the window rule is the reward vector uniquely determined from aggregated observations?
2. **RQ2 — Sample complexity.** How many windows are needed before least squares recovers the reward exactly (or approximately, under noise)?
3. **RQ3 — Obstructions.** What structural features of the chain or window rule prevent identification, and how can they be repaired?

Companion paper: *Reward Identification from Aggregated Observations in Markov Reward Processes*.

## Main Results

The paper proves two obstructions and one main theorem, with corollaries and finite-sample bounds:

| Result | Statement | Status |
|---|---|---|
| Example 1 (periodic chain) | On the deterministic $n$-cycle with $\tau = n$, every window visits each state once; reward not identifiable | proved; exp1, exp2 |
| Proposition 1 (ergodicity not sufficient) | On a 3-state ergodic chain with state rule $\tau = (1,2,1)$, state 2 never starts a window; reward not identifiable | proved; exp1, exp6 |
| Theorem 1 (identifiability) | If every state starts infinitely many windows (Assumption 4), the reward is identifiable a.s. | proved |
| Corollary 1 (independent windows) | For ergodic chains with windows independent of the trajectory, identifiability holds | proved; exp10 |
| Corollary 2 (state rules) | With $\tau_j = \tau(S_{t_j})$, the window-start matrix $R_{ik} = (P^{\tau(i)})_{ik}$ governs recurrence; identifiability $\iff$ $R$ irreducible | proved; exp6 |
| Corollary 3 (gcd criterion) | For i.i.d. lengths from $\mathcal{L}$ on a chain of period $p$: identifiability $\iff$ $\gcd(\{p\} \cup \mathcal{L}) = 1$ | proved; exp2, exp5 |
| Corollary 4 (randomized windows) | Forcing a fraction of windows to a fixed length restores identifiability on ergodic chains | proved; exp1 |
| Theorem 2 (finite-sample bounds) | Three sufficient window counts (a), (b), (c) for $\mathbb{P}(m_\star \le m) \ge 1-\delta$ under fixed $\tau$ | proved; exp3 |
| Proposition 2 (lower bound) | $m_\star \ge \max(n, \lceil t_{\mathrm{cov}}/\tau \rceil)$ on every trajectory | proved; exp3 |
| Proposition 3 (co-occurrence) | If $x$ is the unique predecessor of $z$, then $\mathbb{P}(m_\star \le m) \le 2m d_x$; floor $1/(4d_x)$ independent of $\tau$ | proved; exp3 |

## Experiment Campaign

Experiments 1-4 are the original studies appearing in the paper. Experiments 5-13 extend the results to periodic chains, window-start matrices, multi-length rules, history-dependent rules, direction visibility, independent-time lemma verification, and tail bound verification.

| Experiment | Driver | JSON | Notebook | What it shows |
|---|---|---|---|---|
| exp1: Failure and repair | `experiments/exp1_failure_repair.py` | `exp1_failure_repair.json` | `x01-failure-repair.ipynb` | State rule $(1,2,1)$ on the failure chain: rank stays 2, error plateaus at $\|r_1-r_2\|/\sqrt{2}$; forced unit windows, i.i.d. $\{1,2\}$, and fixed $\tau=2$ all identify in median 21, 3, 3 windows |
| exp2: Periodicity | `experiments/exp2_periodicity.py` | `exp2_periodicity.json` | `x02-periodicity.ipynb` | Ring rank $= n/\gcd(\tau,n)$ in all 132 cases; mixed $\{2,3\}$ identifies the 6-ring; near-periodic $m_\star$ grows like $\varepsilon^{-0.92}$ to $\varepsilon^{-0.99}$ |
| exp3: Identification time | `experiments/exp3_identification_time.py` | `exp3_identification_time.json` | `x03-identification-time.ipynb` | Six chains, $\tau \in \{1,\dots,64\}$: $m_\star$ within factor 1.36 of lower bound on average; co-occurrence median 1210-1273 windows for all $\tau$; sufficient counts conservative by $10^{0.8}$-$10^{4.3}$ |
| exp4: Noise | `experiments/exp4_noise.py` | `exp4_noise.json` | `x04-noise.ipynb` | Prediction $\tau^2 \sigma^2 \mathrm{tr}(G_\tau^{-1})/N$ matches MSE to 0.97-1.02; aggregation inflates error by $0.81\tau$ |
| exp5: Periodic identification | `experiments/exp5_periodic_identification.py` | `exp5_periodic_identification.json` | `x05-periodic-identification.ipynb` | Extends exp2 to general periodic chains with multiple states per cyclic class |
| exp6: Window-start matrix | `experiments/exp6_window_start_matrix.py` | `exp6_window_start_matrix.json` | `x06-window-start-matrix.ipynb` | Window-start matrix $R$ and rank formula $n+1-\#\{\text{recurrent classes}\}$; random ergodic chains with random $\tau$ assignments |
| exp7: Multi-length rules | `experiments/exp7_multi_length_rules.py` | `exp7_multi_length_rules.json` | `x07-multi-length-rules.ipynb` | Aggregated window-start graph $\Gamma$ irreducible $\Rightarrow$ full rank; gap cases where no single-selection $R$ is irreducible |
| exp8: History rules | `experiments/exp8_history_rules.py` | `exp8_history_rules.json` | `x08-history-rules.ipynb` | History-dependent rules with three-valued memory; every state recurring $\Rightarrow$ span $= \mathbb{R}^n$ |
| exp9: Direction visibility | `experiments/exp9_direction_visibility.py` | `exp13_direction_visibility.json` | `x09-direction-visibility.ipynb` | Every direction visible: exact path enumeration on small chains; structural step $K \le T-1$ |
| exp10: Independent times | `experiments/exp10_independent_times.py` | `exp10_expected_counts.json` | — | Lemma 1 verification: every state appears at deterministic times $s_k = k \cdot \mathrm{gap}$ |
| exp11: Bernoulli tail | `experiments/exp11_bernoulli_tail.py` | `exp11_bernoulli_tail.json` | — | Lemma 4 verification: lower tail bound vs exact binomial tail |

### Pipeline

The simulation pipeline is: `python -m reward_id` (or `reward-id` CLI) → `results/*.json` → figures (`figures/*.png` committed, `figures/*.pdf` generated) and LaTeX macros (`results/numbers.tex`, `results/table_exp3.tex`). No exported number is typed by hand. `--quick` writes to `results_quick/` and `figures_quick/`.

### Runs and Seeds

Each configuration draws from its own generator, `SeedSequence([SEED, experiment, configuration...])` with `SEED = 20261114`. Results do not depend on execution order. Default runs: 5000 (exp1-4), 2000 (exp5-11); `--quick` uses 1/10.

### Current State

- **Experiments 1-4**: complete, results saved, figures generated, notebooks written.
- **Experiments 5-11**: complete, results saved, notebooks written (exp5-9).
- **Paper**: all sections written (Introduction, Problem Setup, Main Results, Proofs, Experimental Results, Conclusion). The experimental results section covers exp1-4; exp5-11 results have not been integrated into the paper text.
- **Figures**: `fig_exp{1,2,3,4}.png` committed; PDF versions generated from exp1-4 results.

## Open Questions

Ranked by paper-completion dependency: questions that complete the paper precede extensions.

1. **Paper completeness.** The Introduction section is a stub ("Motivation and related work."). Related work needs to be written. The experimental section covers only exp1-4; exp5-11 provide supporting evidence for the theoretical results but are not yet in the paper.
2. **Tightness of Assumption 4.** The recurrent-window-starts assumption is sufficient but not necessary (Remark 1). Can a weaker sufficient condition be found that covers the variant chain ($S_0 = 2$ gives identification without recurrence of state 2)?
3. **Variable-length finite-sample bounds.** Theorem 2 restricts to fixed $\tau$. Can the bounds be extended to i.i.d. or state-dependent lengths?
4. **Noise with dependent windows.** Experiment 4 studies i.i.d. noise under fixed $\tau$. How does the MSE prediction behave under state-dependent lengths or correlated noise?
5. **Connection to delayed-reward RL.** The window model abstracts delayed, aggregate, and anonymous feedback in MDPs. Bridging identification-time results to inform when reward models converge in the control setting is unexplored.

## Evaluation Conventions

- **Identification**: exact rank over $\mathrm{GF}(2^{31}-1)$ (`reward_id.ModRank`). Full rank is certified; a false negative (dependent vector found independent modulo $p$) is possible but vanishingly unlikely. The tests compare modular rank with exact rational rank on simulated vectors.
- **Estimation error**: least-squares $\hat{r}_m$ vs true $r$; squared error $\|\hat{r}_m - r\|_2^2$.
- **Noise prediction**: closed-form $G_\tau$ validated against Monte Carlo from 20,000 windows to within 2.1%.
- **Sufficient counts**: base-10 logarithms (count (a) exceeds $10^{270}$ for long windows); minimized over $t \in [T, T+2000]$.
- **Reproducibility**: `python -m reward_id.verify` re-runs everything and compares byte-for-byte with saved results. Integer results match exactly across platforms; floating-point may differ in last digits across NumPy versions.
