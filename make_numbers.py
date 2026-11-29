"""Export every number quoted in the paper as a LaTeX macro (traceable to the JSON files).

    python make_numbers.py   # writes results/numbers.tex and results/table_exp3.tex

The paper does `\\input{experiments/results/numbers.tex}`; no number in the
experimental section is typed by hand.
"""
import math
import os

import idsim as ids


def fmt_int(x) -> str:
    return f"{int(round(x)):,}".replace(",", "{,}")


def fmt(x, digits=2) -> str:
    return f"{x:.{digits}f}"


def main():
    R1 = ids.load_json("exp1_failure_repair.json")
    R2 = ids.load_json("exp2_periodicity.json")
    R3 = ids.load_json("exp3_identification_time.json")
    R4 = ids.load_json("exp4_noise.json")
    M = {}

    # ---- experiment 1 -------------------------------------------------------
    r = R1["rules"]
    assert r["adversarial"]["fraction_identified"] == 0.0
    assert r["adversarial"]["final_rank_counts"][2] == R1["meta"]["runs"]
    assert r["adversarial"]["fraction_runs_state3_starts"] == 0.0
    assert abs(r["adversarial"]["err_at_horizon_min"] - R1["plateau_theory"]) < 1e-12
    assert abs(r["adversarial"]["err_at_horizon_max"] - R1["plateau_theory"]) < 1e-12
    for k in ("randomised", "iid", "fixed"):
        assert r[k]["fraction_identified"] == 1.0 and r[k]["err_at_horizon_max"] < 1e-12
    M["ExpOneRuns"] = fmt_int(R1["meta"]["runs"])
    M["ExpOneHorizon"] = fmt_int(R1["meta"]["horizon"])
    M["ExpOnePlateau"] = fmt(R1["plateau_theory"], 2)
    for k, name in (("randomised", "Rand"), ("iid", "Iid"), ("fixed", "Fixed")):
        M[f"ExpOne{name}Med"] = fmt_int(r[k]["mstar_quantiles"]["q50"])
        M[f"ExpOne{name}Q"] = fmt_int(r[k]["mstar_quantiles"]["q95"])

    # ---- experiment 2 -------------------------------------------------------
    assert R2["ring"]["rank_equals_n_over_gcd"]
    mixed = R2["mixed"]
    assert mixed["fixed2"]["rank_min"] == mixed["fixed2"]["rank_max"] == 3
    assert mixed["fixed3"]["rank_min"] == mixed["fixed3"]["rank_max"] == 2
    assert mixed["iid23"]["rank_min"] == 6 and mixed["iid23"]["fraction_identified"] == 1.0
    M["ExpTwoRuns"] = fmt_int(R2["meta"]["runs"])
    M["ExpTwoRingCases"] = fmt_int(R2["ring"]["cases"])
    M["ExpTwoRingIdent"] = fmt_int(R2["ring"]["identifiable_cases"])
    M["ExpTwoMixMed"] = fmt_int(mixed["iid23"]["mstar_quantiles"]["q50"])
    lazy = R2["lazy"]

    def lz(tau, eps):
        return next(x for x in lazy if x["tau"] == tau and abs(x["eps"] - eps) < 1e-12)

    M["ExpTwoLazySixA"] = fmt_int(lz(6, 0.1)["q50"])
    M["ExpTwoLazySixB"] = fmt_int(lz(6, 0.01)["q50"])
    M["ExpTwoLazySixC"] = fmt_int(lz(6, 0.001)["q50"])
    cop = [x for x in lazy if x["gcd"] == 1]
    M["ExpTwoCoprimeMedMin"] = fmt_int(min(x["q50"] for x in cop))
    M["ExpTwoCoprimeMedMax"] = fmt_int(max(x["q50"] for x in cop))
    exps = [-v for k, v in R2["lazy_slope_vs_eps"].items() if lz(int(k), 0.01)["gcd"] > 1]
    M["ExpTwoExpLo"] = fmt(min(exps), 2)
    M["ExpTwoExpHi"] = fmt(max(exps), 2)
    ratios = [x["q50"] / x["Minv_norm"] for x in lazy]
    M["ExpTwoRatioLo"] = fmt(min(ratios), 1)
    M["ExpTwoRatioHi"] = fmt(max(ratios), 1)

    # ---- experiment 3 -------------------------------------------------------
    taus = R3["taus"]
    chains3 = R3["chains"]
    benign = [k for k in chains3 if not k.startswith("cooc")]
    cfgs = [(key, t, chains3[key]["configs"][str(t)]) for key in chains3 for t in taus]
    M["ExpThreeRuns"] = fmt_int(R3["meta"]["runs"])
    M["ExpThreeRunsTotal"] = fmt_int(R3["meta"]["runs"] * len(cfgs))
    M["ExpThreeDelta"] = fmt(R3["meta"]["delta"], 2)
    M["ExpThreeTExtra"] = fmt_int(R3["meta"]["t_extra"])
    M["ExpThreeTauMax"] = fmt_int(taus[-1])
    assert all(c["ratio_max"] == 1.0 for _, t, c in cfgs if t == 1)      # tau = 1: m_star = cover time
    assert all(c["bound_holds_fraction"] == 1.0 for _, _, c in cfgs)      # no run exceeds the best bound
    # benign chains: steps, closeness to the lower bound, scaling with n
    sp = chains3["sparse20"]["configs"]
    for t, name in ((1, "One"), (2, "Two"), (4, "Four"), (8, "Eight")):
        M[f"ExpThreeSpSteps{name}"] = fmt_int(sp[str(t)]["steps_quantiles"]["q50"])
    for key, name in (("sparse10", "Ten"), ("sparse20", "Twenty"), ("sparse40", "Forty")):
        M[f"ExpThreeSp{name}Med"] = fmt_int(chains3[key]["configs"]["1"]["mstar_quantiles"]["q50"])
    phrase = {"sparse10": r"the sparse chain with $n=10$", "sparse20": r"the sparse chain with $n=20$",
              "sparse40": r"the sparse chain with $n=40$", "dense20": "the dense chain", "path20": "the path chain"}
    key_m, tau_m, c_m = max(((k, t, chains3[k]["configs"][str(t)]) for k in benign for t in taus),
                            key=lambda z: z[2]["ratio_mean"])
    M["ExpThreeRatioMeanMax"] = fmt(c_m["ratio_mean"], 2)
    M["ExpThreeRatioMeanWhere"] = phrase[key_m] + f" and $\\tau={tau_m}$"
    M["ExpThreeRatioQMax"] = fmt(max(chains3[k]["configs"][str(t)]["ratio_q95"] for k in benign for t in taus), 2)
    # co-occurrence chain
    co = chains3["cooc20"]
    cc = co["configs"]
    assert all(cc[str(t)]["fraction_above_prop3_floor"] >= 0.5 for t in taus)   # Proposition 3
    M["ExpThreeCoocEps"] = fmt(R3["meta"]["cooc_eps"], 2)
    M["ExpThreeCoocFloor"] = fmt_int(co["prop3_floor"])
    M["ExpThreeCoocMedLo"] = fmt_int(min(cc[str(t)]["mstar_quantiles"]["q50"] for t in taus))
    M["ExpThreeCoocMedHi"] = fmt_int(max(cc[str(t)]["mstar_quantiles"]["q50"] for t in taus))
    M["ExpThreeCoocLBOne"] = fmt_int(cc["1"]["lower_bound_quantiles"]["q50"])
    M["ExpThreeCoocRatio"] = fmt(cc[str(taus[-1])]["ratio_mean"], 0)
    M["ExpThreeCoocAbove"] = fmt_int(100 * min(cc[str(t)]["fraction_above_prop3_floor"] for t in taus))
    # guarantees
    def bc(c):
        return min(c["bounds"]["log10_bound_b"], c["bounds"]["log10_bound_c"])
    for key, name in (("sparse20", "Sp"), ("path20", "Path")):
        ch = chains3[key]["configs"]
        M[f"ExpThree{name}BCOne"] = fmt(bc(ch["1"]), 1)
        M[f"ExpThree{name}BCMax"] = fmt(bc(ch[str(taus[-1])]), 1)
        assert bc(ch[str(taus[-1])]) < bc(ch["1"])
    # co-occurrence chain: (b,c) rises slightly for short windows, then levels off
    bco = [bc(cc[str(t)]) for t in taus]
    M["ExpThreeCoocBCOne"] = fmt(bco[0], 1)
    M["ExpThreeCoocBCMax"] = fmt(max(bco), 1)
    assert max(bco) > bco[0] and max(bco) - min(bco[2:]) < 0.15        # rises, then (nearly) flat
    dn = chains3["dense20"]
    mant, expo = f"{dn['p_min']:.0e}".split("e")
    M["ExpThreeDensePmin"] = f"{mant}\\times10^{{{int(expo)}}}"
    gaps = [c["bounds"]["log10_bound_best"] - math.log10(c["mstar_quantiles"]["q95"]) for _, _, c in cfgs]
    M["ExpThreeGapLo"] = fmt(min(gaps), 1)
    M["ExpThreeGapHi"] = fmt(max(gaps), 1)

    # ---- experiment 4 -------------------------------------------------------
    M["ExpFourReps"] = fmt_int(R4["meta"]["reps"])
    M["ExpFourSigma"] = fmt(R4["meta"]["sigma"], 1)
    M["ExpFourWindows"] = fmt_int(R4["meta"]["mc_windows"])
    M["ExpFourGErr"] = fmt(100 * max(g["mc_rel_error"] for g in R4["G"]), 1)
    lo, hi = R4["mse_ratio_range_large_horizon"]
    M["ExpFourRatioLo"] = fmt(lo, 2)
    M["ExpFourRatioHi"] = fmt(hi, 2)
    M["ExpFourRatioSmall"] = fmt(max(x["ratio"] for x in R4["mse"]), 2)
    M["ExpFourSmallWindows"] = fmt_int(min(x["windows"] for x in R4["mse"]))
    M["ExpFourPriceMax"] = fmt(R4["G"][-1]["price"], 1)
    M["ExpFourPriceOverTau"] = fmt(R4["price_over_tau_at_max"], 2)
    M["ExpFourTauMax"] = fmt_int(R4["G"][-1]["tau"])

    path = os.path.join(ids.RESULTS_DIR, "numbers.tex")
    with open(path, "w") as f:
        f.write("% Auto-generated by experiments/make_numbers.py from results/*.json. Do not edit.\n")
        for k in sorted(M):
            assert k.isalpha(), k
            f.write(f"\\newcommand{{\\{k}}}{{{M[k]}}}\n")
    print("wrote", path, f"({len(M)} macros)")

    # ---- table for experiment 3 --------------------------------------------
    names = {k: rf"\shortstack[l]{{{name}\\$n={n}$}}" for k, name, n in (
        ("sparse10", "sparse", 10), ("sparse20", "sparse", 20), ("sparse40", "sparse", 40),
        ("dense20", "dense", 20), ("path20", "path", 20), ("cooc20", "co-occ.", 20))}
    table_taus = [1, 4, 16, 64]
    lines = [r"{\footnotesize\setlength{\tabcolsep}{3.2pt}",
             r"\begin{tabular}{@{}lrrrrrrrr@{}}", r"\toprule",
             r" & & \multicolumn{2}{c}{$m_\star$} & & \multicolumn{2}{c}{$m_\star/\mathrm{LB}$}"
             r" & \multicolumn{2}{c}{$\log_{10}$ bound} \\",
             r"\cmidrule(lr){3-4}\cmidrule(lr){6-7}\cmidrule(l){8-9}",
             r"chain & $\tau$ & med. & 95\% & LB & mean & 95\% & (a) & (b,c) \\",
             r"\midrule"]
    for key in ("sparse10", "sparse20", "sparse40", "dense20", "path20", "cooc20"):
        ch = R3["chains"][key]["configs"]
        for i, t in enumerate(table_taus):
            c = ch[str(t)]
            lines.append(" & ".join([
                (rf"\multirow{{{len(table_taus)}}}{{*}}{{{names[key]}}}" if i == 0 else ""), str(t),
                fmt_int(c["mstar_quantiles"]["q50"]), fmt_int(c["mstar_quantiles"]["q95"]),
                fmt_int(c["lower_bound_quantiles"]["q50"]), fmt(c["ratio_mean"], 2), fmt(c["ratio_q95"], 2),
                fmt(c["bounds"]["log10_bound_a"], 1),
                fmt(min(c["bounds"]["log10_bound_b"], c["bounds"]["log10_bound_c"]), 1)]) + r" \\")
        lines.append(r"\midrule")
    lines[-1] = r"\bottomrule"
    lines += [r"\end{tabular}}"]
    path = os.path.join(ids.RESULTS_DIR, "table_exp3.tex")
    with open(path, "w") as f:
        f.write("% Auto-generated by experiments/make_numbers.py. Do not edit.\n")
        f.write("\n".join(lines) + "\n")
    print("wrote", path)

if __name__ == "__main__":
    main()
