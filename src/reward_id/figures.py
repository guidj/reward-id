"""Regenerate the figures from the JSON results (no simulation here).

    python -m reward_id.figures    # writes figures/fig_exp{1,2,3,4}.pdf
"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import BoundaryNorm, ListedColormap  # noqa: E402

from . import io  # noqa: E402

# Okabe-Ito palette (colour-blind safe); line styles and markers also differ.
BLUE, ORANGE, GREEN, RED, PURPLE, SKY, BLACK, GREY = (
    "#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9", "#000000", "#7F7F7F")
FULL_WIDTH = 7.16  # IEEE two-column text width in inches

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["STIXGeneral", "Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
    "legend.fontsize": 6.8, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "axes.linewidth": 0.6, "lines.linewidth": 1.2, "lines.markersize": 3.5,
    "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.minor.width": 0.4, "ytick.minor.width": 0.4,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
    "axes.grid": True, "grid.linewidth": 0.3, "grid.alpha": 0.5,
})


def _save(fig, name):
    os.makedirs(io.FIGURES_DIR, exist_ok=True)
    path = os.path.join(io.FIGURES_DIR, name)
    fig.savefig(path)
    fig.savefig(path.replace(".pdf", ".png"), dpi=220)
    plt.close(fig)
    print("wrote", path)


def _panel_label(ax, text):
    ax.set_title(text, loc="left", pad=3)


# ----------------------------------------------------------------------------
def fig_exp1():
    R = io.load_json("exp1_failure_repair.json")
    grid = np.array(R["grid"])
    style = {"adversarial": (RED, "-", r"state rule $\tau=(1,2,1)$"),
             "randomised": (ORANGE, "--", "same rule + 10% forced unit windows"),
             "iid": (BLUE, "-.", r"i.i.d. lengths, uniform on $\{1,2\}$"),
             "fixed": (GREEN, ":", r"fixed length $\tau=2$")}
    fig, axes = plt.subplots(1, 2, figsize=(FULL_WIDTH, 2.15))
    ax = axes[0]
    for key, (col, ls, lab) in style.items():
        y = np.maximum(np.array(R["rules"][key]["err_median_grid"]), 1e-16)
        ax.step(grid, y, where="post", color=col, ls=ls, label=lab, lw=1.5 if key == "fixed" else 1.2)
    ax.axhline(R["plateau_theory"], color=GREY, lw=0.6, ls=(0, (1, 2)))
    ax.text(grid[-1], R["plateau_theory"] * 2.2, r"$|r_1-r_2|/\sqrt{2}$", ha="right", va="bottom", fontsize=7, color=GREY)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_ylim(1e-17, 1e3)
    ax.set_yticks([1e-16, 1e-12, 1e-8, 1e-4, 1e0])
    ax.set_xlabel("number of windows $m$")
    ax.set_ylabel(r"median error $\|\hat r_m-r\|_2$")
    _panel_label(ax, "(a) least-squares error")
    handles, labels = ax.get_legend_handles_labels()
    ax = axes[1]
    for key, (col, ls, lab) in style.items():
        ax.step(grid, R["rules"][key]["frac_identified_grid"], where="post", color=col, ls=ls,
                lw=1.5 if key == "fixed" else 1.2)
    ax.set_xscale("log")
    ax.set_ylim(-0.03, 1.03)
    ax.set_xlabel("number of windows $m$")
    ax.set_ylabel(r"fraction of runs with span $=\mathbb{R}^3$")
    _panel_label(ax, "(b) runs identified after $m$ windows")
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.97), ncol=4, handlelength=2.6,
               columnspacing=1.6)
    fig.subplots_adjust(wspace=0.28)
    _save(fig, "fig_exp1.pdf")


# ----------------------------------------------------------------------------
def fig_exp2():
    R = io.load_json("exp2_periodicity.json")
    fig, axes = plt.subplots(1, 3, figsize=(FULL_WIDTH, 2.3), gridspec_kw=dict(width_ratios=[1.12, 1, 1]))
    # (a) rank deficiency on deterministic rings
    ax = axes[0]
    ns, taus, rank = R["ring"]["n"], R["ring"]["tau"], np.array(R["ring"]["rank"])
    deficiency = np.array(ns)[:, None] - rank
    cmap = ListedColormap(["#FFFFFF", "#FDE0C5", "#F9B384", "#F0834F", "#D9532B", "#B02A12"])
    norm = BoundaryNorm([-0.5, 0.5, 2.5, 4.5, 6.5, 8.5, 11.5], cmap.N)
    ax.imshow(deficiency, cmap=cmap, norm=norm, aspect="auto", origin="upper")
    for a in range(len(ns)):
        for b in range(len(taus)):
            ax.text(b, a, str(rank[a, b]), ha="center", va="center", fontsize=5.6,
                    color="white" if deficiency[a, b] > 6 else "black")
    ax.set_xticks(range(len(taus)))
    ax.set_xticklabels(taus)
    ax.set_yticks(range(len(ns)))
    ax.set_yticklabels(ns)
    ax.set_xlabel(r"window length $\tau$")
    ax.set_ylabel("number of states $n$")
    ax.grid(False)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    _panel_label(ax, r"(a) ring: rank of $\{v^{(j)}\}$ (white: rank $n$)")
    # (b) lazy ring: identification time against the self-loop probability
    lazy = R["lazy"]
    tau_style = {2: (BLUE, "o", "-"), 3: (ORANGE, "s", "-"), 4: (SKY, "^", "-"), 6: (RED, "D", "-"),
                 5: (GREEN, "v", "--"), 7: (PURPLE, "P", "--")}
    ax = axes[1]
    for tau, (col, mk, ls) in tau_style.items():
        rows = sorted([r for r in lazy if r["tau"] == tau], key=lambda r: r["eps"])
        eps = [r["eps"] for r in rows]
        ax.fill_between(eps, [r["q25"] for r in rows], [r["q75"] for r in rows], color=col, alpha=0.15, lw=0)
        ax.plot(eps, [r["q50"] for r in rows], color=col, marker=mk, ls=ls,
                label=rf"$\tau={tau}$")
    xs = np.array([1e-3, 6e-3])
    ax.plot(xs, 0.06 / xs, color=GREY, lw=0.8, ls=(0, (1, 2)))
    ax.text(2.6e-3, 0.06 / 2.6e-3 * 1.25, r"$\propto 1/\varepsilon$", fontsize=7, color=GREY, ha="left")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"self-loop probability $\varepsilon$")
    ax.set_ylabel(r"identification time $m_\star$ (windows)")
    handles, labels = ax.get_legend_handles_labels()
    _panel_label(ax, "(b) lazy ring, $n=6$")
    # (c) identification time against ||M_tau^{-1}||
    ax = axes[2]
    for tau, (col, mk, ls) in tau_style.items():
        rows = [r for r in lazy if r["tau"] == tau]
        ax.plot([r["Minv_norm"] for r in rows], [r["q50"] for r in rows], color=col, marker=mk, ls="none")
    xs = np.array([1.5, 600.0])
    ax.plot(xs, 2.5 * xs, color=GREY, lw=0.7, ls=(0, (1, 2)))
    ax.text(230, 2.5 * 230 * 0.33, "slope 1", fontsize=7, color=GREY)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"$\|M_\tau^{-1}\|_\infty$")
    ax.set_ylabel(r"median $m_\star$ (windows)")
    _panel_label(ax, r"(c) lazy ring: $m_\star$ against $\|M_\tau^{-1}\|_\infty$")
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.69, -0.07), ncol=6, handlelength=2.4,
               columnspacing=1.4, handletextpad=0.5,
               title=r"solid: $\gcd(\tau,6)>1$;  dashed: $\gcd(\tau,6)=1$", title_fontsize=6.8)
    fig.subplots_adjust(wspace=0.36)
    _save(fig, "fig_exp2.pdf")


# ----------------------------------------------------------------------------
def fig_exp3():
    R = io.load_json("exp3_identification_time.json")
    taus = R["taus"]
    C = R["chains"]

    def q(key, t, name, field="mstar_quantiles"):
        return C[key]["configs"][str(t)][field][name]

    def logaxis2(ax):
        ax.set_xscale("log", base=2)
        ax.set_xticks(taus)
        ax.set_xticklabels(taus)
        ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        ax.set_xlabel(r"window length $\tau$")

    fig, axes = plt.subplots(2, 2, figsize=(FULL_WIDTH, 4.9))
    # (a) four chains with n = 20
    ax = axes[0, 0]
    fam = {"sparse20": (BLUE, "o", "sparse"), "dense20": (GREEN, "s", "dense"),
           "path20": (ORANGE, "^", "path"), "cooc20": (RED, "D", "co-occurrence")}
    for key, (col, mk, lab) in fam.items():
        ax.fill_between(taus, [q(key, t, "q05") for t in taus], [q(key, t, "q95") for t in taus],
                        color=col, alpha=0.13, lw=0)
        ax.plot(taus, [q(key, t, "q50") for t in taus], color=col, marker=mk, label=lab)
        ax.plot(taus, [q(key, t, "q50", "lower_bound_quantiles") for t in taus], color=col,
                ls=(0, (2, 1.5)), lw=0.9)
    floor = C["cooc20"]["cooc_floor"]
    ax.axhline(floor, color=RED, lw=0.7, ls=(0, (1, 1.5)))
    ax.text(taus[-1], floor * 0.78, r"$1/(4d_x)$ floor", color=RED, fontsize=6.6, ha="right", va="top")
    ax.axhline(20, color=GREY, lw=0.6, ls=(0, (1, 2)))
    ax.text(1.0, 20 * 0.86, "$m=n$", fontsize=7, color=GREY, va="top")
    ax.plot([], [], color=GREY, ls=(0, (2, 1.5)), lw=0.9, label=r"$\max(n,\lceil t_{\mathrm{cov}}/\tau\rceil)$")
    ax.set_yscale("log")
    ax.set_ylim(9, 2.5e4)
    logaxis2(ax)
    ax.set_ylabel(r"identification time $m_\star$")
    ax.legend(loc="upper right", ncol=2, handlelength=2.0, columnspacing=1.0)
    _panel_label(ax, "(a) four chains with $n=20$ (median, 5\u201395%)")
    # (b) scaling with n
    ax = axes[0, 1]
    for key, col, mk, n in (("sparse10", SKY, "v", 10), ("sparse20", BLUE, "o", 20), ("sparse40", PURPLE, "P", 40)):
        ax.plot(taus, [q(key, t, "q50") for t in taus], color=col, marker=mk, label=f"sparse, $n={n}$")
        ax.plot(taus, [q(key, t, "q50", "lower_bound_quantiles") for t in taus], color=col,
                ls=(0, (2, 1.5)), lw=0.9)
        ax.axhline(n, color=col, lw=0.5, ls=(0, (1, 2)))
    ax.plot([], [], color=GREY, ls=(0, (2, 1.5)), lw=0.9, label=r"$\max(n,\lceil t_{\mathrm{cov}}/\tau\rceil)$")
    ax.set_yscale("log")
    logaxis2(ax)
    ax.set_ylabel(r"median $m_\star$")
    ax.legend(loc="upper right", handlelength=2.0)
    _panel_label(ax, "(b) sparse chains: dependence on $n$")
    # (c) guarantees
    ax = axes[1, 0]
    for key, col, lab in (("sparse20", BLUE, "sparse"), ("cooc20", RED, "co-occurrence")):
        cf = C[key]["configs"]
        ax.plot(taus, [10 ** cf[str(t)]["bounds"]["log10_bound_a"] for t in taus], color=col, ls="--", lw=1.0)
        ax.plot(taus, [10 ** min(cf[str(t)]["bounds"]["log10_bound_b"], cf[str(t)]["bounds"]["log10_bound_c"])
                       for t in taus], color=col, marker="s", ls="-")
        ax.plot(taus, [q(key, t, "q95") for t in taus], color=col, marker="o", ls=":")
        ax.plot([], [], color=col, lw=4, label=lab)
    ax.plot([], [], color=GREY, ls="--", lw=1.0, label="sufficient windows, bound (a)")
    ax.plot([], [], color=GREY, marker="s", ls="-", label="best of bounds (b), (c)")
    ax.plot([], [], color=GREY, marker="o", ls=":", label=r"observed 95% quantile")
    ax.set_yscale("log")
    ax.set_ylim(5, 1e13)
    ax.set_yticks([1e1, 1e4, 1e7, 1e10, 1e13])
    logaxis2(ax)
    ax.set_ylabel("number of windows")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=3, handlelength=2.2, columnspacing=1.2)
    _panel_label(ax, r"(c) guarantees ($\delta=0.05$) and observations")
    # (d) tail
    ax = axes[1, 1]
    cf = C["sparse20"]["configs"]
    for t, col, ls in ((1, BLUE, "-"), (4, ORANGE, "--"), (16, GREEN, "-.")):
        vals, counts = cf[str(t)]["mstar_hist"]
        vals, counts = np.array(vals), np.array(counts)
        surv = 1.0 - np.cumsum(counts) / counts.sum()
        keep = surv > 0
        ax.step(vals[keep], surv[keep], where="post", color=col, ls=ls, label=rf"$\tau={t}$")
    ax.set_yscale("log")
    ax.set_xlabel("number of windows $m$")
    ax.set_ylabel(r"$\mathbb{P}(m_\star>m)$")
    ax.legend(loc="upper right")
    _panel_label(ax, "(d) tail of $m_\\star$, sparse chain, $n=20$")
    fig.subplots_adjust(wspace=0.28, hspace=0.55)
    _save(fig, "fig_exp3.pdf")


# ----------------------------------------------------------------------------
def fig_exp4():
    R = io.load_json("exp4_noise.json")
    fig, axes = plt.subplots(1, 3, figsize=(FULL_WIDTH, 2.15))
    ax = axes[0]
    for tau, col, mk in ((1, BLUE, "o"), (4, ORANGE, "s"), (16, GREEN, "^")):
        rows = [r for r in R["mse"] if r["tau"] == tau]
        N = [r["horizon"] for r in rows]
        ax.plot(N, [r["predicted"] for r in rows], color=col, lw=1.0)
        ax.errorbar(N, [r["mse"] for r in rows], yerr=[2 * r["mse_se"] for r in rows], color=col, marker=mk,
                    ls="none", capsize=1.5, elinewidth=0.6, label=rf"$\tau={tau}$")
    ax.plot([], [], color=GREY, lw=1.0, label="prediction")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks(R["horizons"])
    ax.set_xticklabels([f"{h // 1000}k" for h in R["horizons"]])
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_xlabel("horizon $N=m\\tau$ (time steps)")
    ax.set_ylabel(r"mean squared error $\mathbb{E}\|\hat r_m-r\|_2^2$")
    ax.set_ylim(6e-6, 3e-2)
    ax.legend(loc="lower left", handlelength=1.6)
    _panel_label(ax, "(a) least squares, noisy rewards")
    ax = axes[1]
    taus = [g["tau"] for g in R["G"]]
    ax.plot(taus, [g["lambda_min"] for g in R["G"]], color=BLUE, marker="o", label="closed form")
    ax.plot(taus, [g["mc_lambda_min"] for g in R["G"]], color=RED, marker="x", ls="none", markersize=5,
            label="simulation")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks(taus)
    ax.set_xticklabels(taus)
    ax.set_xlabel(r"window length $\tau$")
    ax.set_ylabel(r"$\lambda_{\min}(G)$")
    ax.legend(loc="upper left")
    _panel_label(ax, r"(b) margin $\lambda_{\min}(G)$")
    ax = axes[2]
    ax.plot(taus, [g["price"] for g in R["G"]], color=BLUE, marker="o", label="price of aggregation")
    ax.plot(taus, taus, color=GREY, lw=0.7, ls=(0, (1, 2)), label=r"$y=\tau$")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log", base=2)
    ax.set_xticks(taus)
    ax.set_xticklabels(taus)
    ax.set_yticks(taus)
    ax.set_yticklabels(taus)
    ax.set_xlabel(r"window length $\tau$")
    ax.set_ylabel(r"$\tau^2\,\mathrm{tr}(G^{-1})/\mathrm{tr}(D^{-1})$")
    ax.legend(loc="upper left")
    _panel_label(ax, "(c) error inflation at equal horizon")
    fig.subplots_adjust(wspace=0.4)
    _save(fig, "fig_exp4.pdf")


def main():
    fig_exp1()
    fig_exp2()
    fig_exp3()
    fig_exp4()


if __name__ == "__main__":
    main()
