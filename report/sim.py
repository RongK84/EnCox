"""Simulation study: Figures 1 and 2, Tables 2, 3, 4 and 10 to 12, and the simulation results quoted in the text."""
import re

import numpy as np
import pandas as pd

from .common import plt, COL, TEXTW, read_csv, read_json, ratios, ratio_se, ratio_diff_se, save, write_table

TITLE = "Simulation study (Section 5, Appendices A.6 to A.8)"
INPUTS = (["sim_exp1.csv", "sim_exp2.csv", "sim_exp3.csv", "sim_exp4.csv", "sim_settings.csv",
           "stein_rho.json"]
          + [f"sim_baseline_{k}.csv" for k in range(6)])

STY = {"pooled": dict(color=COL["pool"], ls="--", marker="s", label="Stratified pooling"),
       "EnCox-CV": dict(color=COL["cv"], ls="-", marker="o", label="EnCox-CV"),
       "EnCox-PI": dict(color=COL["pi"], ls="-.", marker="^", label="EnCox-PI"),
       "oracle": dict(color=COL["oracle"], ls=":", marker="", label="Oracle $\\lambda$")}
METH = ["pooled", "EnCox-CV", "EnCox-PI", "oracle"]
EXTRA = ["TTP", "JS"]


def make(mac):
    acc = [experiment1(mac), experiment2(mac), experiment3(mac), experiment4(mac), baseline_problem(mac)]
    stein_condition(mac)
    further_settings()
    # Monte Carlo accuracy over all experiments (ratios of paired means): largest standard error of a risk
    # ratio of the penalised estimators and the two benchmarks, and largest standard error of stratified
    # pooling relative to its risk ratio
    mac("maxSE", f"{max(a[0] for a in acc):.3f}")
    mac("poolSErel", f"{100 * max(a[1] for a in acc if a[1] is not None):.1f}")


def best_fixed(g, prefix, last):
    """Best fixed lambda of one setting: the candidate (grid values and lam = inf) with the smallest mean
    loss over the replications. Returns its column name, its risk ratio and the paired standard error.
    The grid columns are <prefix>00, <prefix>01, ...; `last` is the column of lam = inf."""
    cols = sorted(c for c in g.columns if re.fullmatch(prefix + r"\d\d", c)) + [last]
    j = g[cols].mean().idxmin()
    return j, g[j].mean() / g["small"].mean(), ratio_se(g[j], g["small"])


def big(n):
    """Integer with a thin space between groups of three digits when it has five or more digits."""
    return f"{n:,}".replace(",", "\\,") if n >= 10000 else str(n)


def experiment1(mac):
    """Figure 1 and Table 10."""
    e1 = read_csv("sim_exp1.csv")
    rx, sx = ratios(e1, ["d", "tau"], METH + EXTRA)
    r1, s1 = rx[METH], sx[METH]
    ds = sorted(e1.d.unique())
    # best fixed lambda of each setting (finite-sample counterpart of the smallest risk in Corollary 1)
    fx = pd.DataFrame({k: best_fixed(g_, "L", "pooled") for k, g_ in e1.groupby(["d", "tau"])},
                      index=["col", "ratio", "se"]).T
    fx.index = rx.index
    fx[["ratio", "se"]] = fx[["ratio", "se"]].astype(float)

    # Figure 1: risk ratios by discrepancy size, one panel per dimension
    fig, axes = plt.subplots(2, 2, figsize=(TEXTW, 3.6), sharex=True, sharey=True)
    for ax, d in zip(axes.ravel(), ds):
        sub = r1.loc[d]
        for m in METH:
            ax.plot(sub.index, sub[m].clip(upper=2.0), markersize=3, lw=1.1, **STY[m])
        ax.axhline(1, color="k", lw=0.6)
        ax.set_title(f"$p={d}$"); ax.set_ylim(0, 2.0)
    for ax in axes[1]: ax.set_xlabel(r"$\|\gamma\|_2$")
    for ax in axes[:, 0]: ax.set_ylabel("Risk ratio")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, ncol=4, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.07, 1, 1)); save(fig, "fig_sim_bias")

    # Table 10: all settings
    rows, prev = [], None
    for (d, t), row in rx.iterrows():
        if prev is not None and d != prev: rows.append(r"\addlinespace")
        cells = [f"{row[m]:.2f}" for m in METH] + [f"{fx.loc[(d, t), 'ratio']:.2f}"] + [f"{row[m]:.2f}" for m in EXTRA]
        rows.append(f"{d if d != prev else ''} & {t:.1f} & " + " & ".join(cells) + r" \\")
        prev = d
    write_table("tab_sim_exp1", rows)

    # design and accuracy
    mac("simR", int(e1.groupby(["d", "tau"]).size().min()))
    mac("censS", f"{100*e1.cens_S.mean():.0f}")
    # Monte Carlo standard errors (ratios of paired means)
    mac("maxSEaddon", f"{sx[EXTRA].max().max():.3f}")
    # largest standard error of a difference between the risk ratios of two methods other than stratified
    # pooling (the best fixed lambda included)
    sed = []
    for k_, g_ in e1.groupby(["d", "tau"]):
        cols = ["small", "EnCox-CV", "EnCox-PI", "oracle", fx.loc[k_, "col"]] + EXTRA
        sed += [ratio_diff_se(g_[a_], g_[b_], g_["small"]) for i_, a_ in enumerate(cols) for b_ in cols[i_ + 1:]]
    mac("maxSEdiff", f"{max(sed):.3f}")
    mac("gamSEtwo", f"{e1.loc[e1.d == min(ds), 'se_gamma'].mean():.2f}")   # mean SE of gamma-tilde, p = 2

    # EnCox-CV, EnCox-PI, stratified pooling and the oracle
    dmax = max(ds)
    mac("dmax", dmax)
    mac("cvZeroD", f"{r1.loc[(dmax, 0.0), 'EnCox-CV']:.2f}")
    mac("piZeroD", f"{r1.loc[(dmax, 0.0), 'EnCox-PI']:.2f}")
    mac("piZeroMax", f"{r1.xs(0.0, level=1)['EnCox-PI'].max():.2f}")           # largest over the dimensions
    mac("poolZeroD", f"{r1.loc[(dmax, 0.0), 'pooled']:.2f}")
    mac("cvZeroTwo", f"{r1.loc[(min(ds), 0.0), 'EnCox-CV']:.2f}")
    mac("piZeroTwo", f"{r1.loc[(min(ds), 0.0), 'EnCox-PI']:.2f}")
    mac("cvWorst", f"{r1['EnCox-CV'].max():.2f}"); mac("piWorst", f"{r1['EnCox-PI'].max():.2f}")
    mac("poolWorst", f"{r1['pooled'].max():.1f}"); mac("oracleWorst", f"{r1['oracle'].max():.2f}")
    mac("cvMaxFive", f"{r1.loc[5, 'EnCox-CV'].max():.2f}"); mac("piMaxFive", f"{r1.loc[5, 'EnCox-PI'].max():.2f}")
    c5 = r1.loc[5, "EnCox-CV"]                                               # largest ratio of EnCox-CV for p = 5
    mac("cvMaxFiveSE", f"{s1.loc[(5, c5.idxmax()), 'EnCox-CV']:.3f}")
    mac("piMaxFiveSE", f"{s1.loc[(5, r1.loc[5, 'EnCox-PI'].idxmax()), 'EnCox-PI']:.3f}")
    big = r1[r1.index.get_level_values(0) >= 10]
    mac("cvMaxTen", f"{big['EnCox-CV'].max():.2f}"); mac("piMaxTen", f"{big['EnCox-PI'].max():.2f}")
    # best fixed lambda: the largest ratio and its standard error
    kfx = fx["ratio"].idxmax()
    mac("fixedWorst", f"{fx.loc[kfx, 'ratio']:.2f}"); mac("fixedWorstSE", f"{fx.loc[kfx, 'se']:.3f}")

    # test-then-pool and James-Stein
    rr = rx.round(2)                                                         # compare as printed in the table
    big5 = rx[rx.index.get_level_values(0) >= 5]
    dW, tW = rx["TTP"].idxmax()
    for k, v in [("ttpWorst", f"{rx['TTP'].max():.2f}"), ("ttpWorstD", int(dW)), ("ttpWorstTau", f"{tW:.1f}"),
                 ("ttpAboveOne", int((rr["TTP"] > 1).sum())),
                 ("ttpBeatsBoth", int(((rr["TTP"] < rr["EnCox-CV"]) & (rr["TTP"] < rr["EnCox-PI"])).sum())),
                 ("jsMaxFive", f"{big5['JS'].max():.2f}"),
                 ("nSetFive", len(big5)), ("nSetAll", len(rx)),
                 ("jsBeatsCV", int((rr["JS"] < rr["EnCox-CV"]).sum())), ("jsBeatsPI", int((rr["JS"] < rr["EnCox-PI"]).sum()))]:
        mac(k, v)
    return max(s1[["EnCox-CV", "EnCox-PI", "oracle"]].max().max(), fx["se"].max()), (sx["pooled"] / rx["pooled"]).max()


def experiment2(mac):
    """Figure 2."""
    e2 = read_csv("sim_exp2.csv"); e2["ratio"] = e2.nB / e2.nS
    r2, s2 = ratios(e2, ["tau", "ratio"], METH)
    taus = sorted(e2.tau.unique())
    fig, axes = plt.subplots(1, len(taus), figsize=(TEXTW, 2.5), sharey=True)
    for ax, t in zip(np.atleast_1d(axes), taus):
        sub = r2.loc[t]
        for m in METH:
            ax.plot(sub.index, sub[m].clip(upper=2.0), markersize=3, lw=1.1, **STY[m])
        ax.axhline(1, color="k", lw=0.6); ax.set_xscale("log")
        ax.set_xticks(list(sub.index)); ax.set_xticklabels([f"{v:g}" for v in sub.index]); ax.minorticks_off()
        ax.set_title(rf"$\|\gamma\|_2={t:.1f}$, $p=5$"); ax.set_xlabel(r"$n_B/n_S$"); ax.set_ylim(0, 2.0)
    np.atleast_1d(axes)[0].set_ylabel("Risk ratio")
    h, l = np.atleast_1d(axes)[0].get_legend_handles_labels()
    fig.legend(h, l, ncol=4, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.1, 1, 1)); save(fig, "fig_sim_ratio")

    mac("cvRatioTwenty", f"{r2.loc[(0.0, r2.loc[0.0].index.max()), 'EnCox-CV']:.2f}")
    mac("cvRatioOne", f"{r2.loc[(0.0, r2.loc[0.0].index.min()), 'EnCox-CV']:.2f}")
    r23 = r2.loc[max(taus)]                                                  # with heterogeneity
    g_cv, g_pi = 100 * (1 - r23["EnCox-CV"]), 100 * (1 - r23["EnCox-PI"])
    for k, v in [("poolMaxTwo", f"{r23['pooled'].max():.2f}"),
                 ("cvGainTwoMin", f"{g_cv.min():.0f}"), ("cvGainTwoMax", f"{g_cv.max():.0f}"),
                 ("piGainTwoMin", f"{g_pi.min():.0f}"), ("piGainTwoMax", f"{g_pi.max():.0f}")]:
        mac(k, v)
    return s2[["EnCox-CV", "EnCox-PI", "oracle"]].max().max(), (s2["pooled"] / r2["pooled"]).max()


def experiment3(mac):
    """Table 2: stratified estimator and shared-baseline variant."""
    e3 = read_csv("sim_exp3.csv")
    r3, s3 = ratios(e3, ["same_baseline", "tau"], ["pooled", "EnCox-CV", "shared-CV", "oracle"])
    lines = []
    for sb in [True, False]:
        for t in sorted(e3.tau.unique()):
            row = r3.loc[(sb, t)]
            lab = "Equal" if sb else "Different"
            lines.append(f"{lab if t == 0 else ''} & {t:.1f} & {row['pooled']:.2f} & {row['EnCox-CV']:.2f} & "
                         f"{row['shared-CV']:.2f} & {row['oracle']:.2f} \\\\")
        if sb: lines.append(r"\addlinespace")
    write_table("tab_sim_exp3", lines)
    tt = max(e3.tau.unique())                                                # largest discrepancy
    mac("tauThree", f"{tt:.1f}")
    # equal baselines: largest difference between the two risk ratios as printed in the table
    same = r3.loc[True].round(2)
    mac("sharedMaxSame", f"{(same['shared-CV'] - same['EnCox-CV']).abs().max():.2f}")
    mac("sharedDiffLarge", f"{r3.loc[(False, tt), 'shared-CV']:.2f}"); mac("stratDiffLarge", f"{r3.loc[(False, tt), 'EnCox-CV']:.2f}")
    return s3[["EnCox-CV", "shared-CV", "oracle"]].max().max(), (s3["pooled"] / r3["pooled"]).max()


def experiment4(mac):
    """Table 4."""
    e4 = read_csv("sim_exp4.csv")
    r4, s4 = ratios(e4, ["pattern", "tau"], ["pooled", "EnCox-CV", "EnCox-AR", "oracle"])
    lines = []
    for pt in ["sparse", "dense"]:
        for t in sorted(e4.tau.unique()):
            row = r4.loc[(pt, t)]
            lines.append(f"{pt.capitalize() if t == 0 else ''} & {t:.1f} & {row['pooled']:.2f} & "
                         f"{row['EnCox-CV']:.2f} & {row['EnCox-AR']:.2f} & {row['oracle']:.2f} \\\\")
        if pt == "sparse": lines.append(r"\addlinespace")
    write_table("tab_sim_exp4", lines)
    tt = 0.6 if 0.6 in e4.tau.values else sorted(e4.tau.unique())[-2]
    mac("tauFour", f"{tt:.1f}")
    mac("arSparse", f"{r4.loc[('sparse', tt), 'EnCox-AR']:.2f}"); mac("cvSparse", f"{r4.loc[('sparse', tt), 'EnCox-CV']:.2f}")
    mac("arDenseWorst", f"{(r4.loc['dense','EnCox-AR'] / r4.loc['dense','EnCox-CV']).max():.2f}")
    return s4[["EnCox-CV", "EnCox-AR", "oracle"]].max().max(), (s4["pooled"] / r4["pooled"]).max()


def baseline_problem(mac):
    """The construction of Section 2.2 (target-cohort Breslow estimator as compensator for both cohorts).

    Table 12: root of the estimating equation of the auxiliary cohort with beta_0 known (Proposition 1),
    compared with the partial-likelihood estimate. Table 3: the joint estimator against EnCox on the data of
    Experiment 3, both at the best fixed lambda of the setting."""
    p = 5
    summ = []
    for k in range(6):
        d = read_csv(f"sim_baseline_{k}.csv")
        row = dict(same=bool(d.same_baseline.iloc[0]), nS=int(d.nS.iloc[0]), nB=int(d.nB.iloc[0]), reps=len(d))
        for est in ["naive", "pl"]:
            E = d[[f"{est}{j + 1}" for j in range(p)]].values
            n, b, C = len(E), E.mean(axis=0), np.cov(E.T)
            row[est + "_bias"] = float(np.linalg.norm(b))
            row[est + "_bias_se"] = float(np.sqrt(b @ C @ b / n) / np.linalg.norm(b))
            row[est + "_chi2"] = float(n * b @ np.linalg.solve(C, b))
            row[est + "_sd"] = float(E.std(axis=0, ddof=1).mean())
            row[est + "_rmse"] = float(np.sqrt((E ** 2).mean()))
        summ.append(row)
    s = pd.DataFrame(summ)
    lines = []
    for same in [False, True]:
        for i, r in enumerate(s[s.same == same].itertuples()):
            lab = ("Equal" if same else "Different") if i == 0 else ""
            lines.append(f"{lab} & {big(r.nS)} & {big(r.nB)} & {r.naive_bias:.3f} & {r.naive_sd:.3f} & "
                         f"{r.pl_bias:.3f} & {r.pl_sd:.3f} \\\\")
        if not same: lines.append(r"\addlinespace")
    write_table("tab_sim_base_root", lines)

    dif, eq = s[~s.same].sort_values("nB"), s[s.same].sort_values("nB")
    mac("baseReps", int(s.reps.max())); mac("baseRepsLarge", int(s.reps.min()))
    mac("naiveBiasMax", f"{dif.naive_bias.max():.2f}")
    mac("plBiasMax", f"{dif.pl_bias.max():.3f}")
    mac("naiveSDfirst", f"{eq.naive_sd.iloc[0]:.3f}"); mac("naiveSDlast", f"{eq.naive_sd.iloc[-1]:.3f}")
    mac("plSDfirst", f"{eq.pl_sd.iloc[0]:.3f}"); mac("plSDlast", f"{eq.pl_sd.iloc[-1]:.3f}")
    # change between the smallest and the largest auxiliary cohort, printed with the summary
    drop_naive = 1 - eq.naive_sd.iloc[-1] / eq.naive_sd.iloc[0]
    drop_pl = 1 - eq.pl_sd.iloc[-1] / eq.pl_sd.iloc[0]
    print("baseline problem, estimating equation (beta_0 known):")
    print(s.round(4).to_string(index=False))
    print(f"  different baselines, bias of the construction: {dif.naive_bias.iloc[0]:.3f} for n_B = {dif.nB.iloc[0]}, "
          f"{dif.naive_bias.iloc[-1]:.3f} for n_B = {dif.nB.iloc[-1]}")
    print(f"  equal baselines, drop of the standard deviation from n_B = {eq.nB.iloc[0]} to {eq.nB.iloc[-1]}: "
          f"construction {100 * drop_naive:.0f}%, partial likelihood {100 * drop_pl:.0f}%")

    # joint estimator against EnCox, both at the best fixed lambda of the setting (data of Experiment 3)
    e3 = read_csv("sim_exp3.csv")
    lines, rec = [], {}
    for sb in [False, True]:
        for t in sorted(e3.tau.unique()):
            g = e3[(e3.same_baseline == sb) & (e3.tau == t)]
            jn, rn, sn = best_fixed(g, "N", "Ninf")
            je, re_, se_ = best_fixed(g, "L", "pooled")
            ncols = sorted(c for c in g.columns if re.fullmatch(r"N\d\d", c)) + ["Ninf"]
            lcols = sorted(c for c in g.columns if re.fullmatch(r"L\d\d", c)) + ["pooled"]
            rec[(sb, t)] = dict(naive=rn, encox=re_, diff=rn - re_, se=ratio_diff_se(g[jn], g[je], g["small"]),
                                naive_se=sn, encox_se=se_,
                                naive_rep=g[ncols].min(axis=1).mean() / g["small"].mean(),
                                encox_rep=g[lcols].min(axis=1).mean() / g["small"].mean(),
                                fail=int(g["N_fail"].sum()), solves=len(g) * len(ncols))
            lab = ("Equal" if sb else "Different") if t == 0 else ""
            lines.append(f"{lab} & {t:.1f} & {rn:.2f} & {re_:.2f} \\\\")
        if not sb: lines.append(r"\addlinespace")
    write_table("tab_sim_base_joint", lines)
    r0, q0 = rec[(False, 0.0)], rec[(True, 0.0)]
    mac("naiveDiffZero", f"{r0['naive']:.2f}"); mac("fixedDiffZero", f"{r0['encox']:.2f}")
    mac("naiveSameZero", f"{q0['naive']:.2f}"); mac("fixedSameZero", f"{q0['encox']:.2f}")
    print("baseline problem, joint estimator against EnCox (risk ratios at the best fixed lambda):")
    print(pd.DataFrame(rec).T.round(4).to_string())
    print(f"  different baselines, equal effects: difference {r0['diff']:.3f}, standard error {r0['se']:.3f}")
    return max(max(v["naive_se"], v["encox_se"]) for v in rec.values()), None


def further_settings():
    """Table 11: the additional settings, p = 2 in the left block and p = 5 in the right block."""
    e = read_csv("sim_settings.csv")
    r, s = ratios(e, ["setting", "d", "tau"], METH)
    labels = [("reference", "Reference"), ("nS=100", "$n_S=100$"), ("nS=400", "$n_S=400$"), ("mixed", "Mixed"),
              ("skewed", "Skewed"), ("cens50", r"50\% censoring")]
    lines = []
    for name, lab in labels:
        if lines: lines.append(r"\addlinespace")
        for i, t in enumerate(sorted(e.tau.unique())):
            cells = [f"{r.loc[(name, d, t), m]:.2f}" for d in (2, 5) for m in METH]
            lines.append(f"{lab if i == 0 else ''} & {t:.1f} & " + " & ".join(cells) + r" \\")
    write_table("tab_sim_settings", lines)
    enc, pool = ["EnCox-CV", "EnCox-PI"], r.xs(e.tau.max(), level="tau")["pooled"]
    print("additional settings:")
    print(f"  censored in the target cohort: {100 * e[e.setting != 'cens50'].cens_S.mean():.0f}%, "
          f"cens50 {100 * e[e.setting == 'cens50'].cens_S.mean():.0f}%")
    for d in (2, 5):
        top = r.xs(d, level="d")[enc].max()
        print(f"  largest risk ratio for p = {d}: EnCox-CV {top.iloc[0]:.3f}, EnCox-PI {top.iloc[1]:.3f}")
    print(f"  stratified pooling at the largest discrepancy: {pool.min():.1f} to {pool.max():.1f}; "
          f"largest standard error of the EnCox ratios {s[enc].max().max():.3f}")


def stein_condition(mac):
    """rho of Proposition 3 for the prediction loss in the design of Section 5 (computed by stein_rho.py)."""
    rho = read_json("stein_rho.json")["rho"]
    for name, d in [("rhoFive", 5), ("rhoTen", 10), ("rhoTwenty", 20)]:
        mac(name, f"{rho[str(d)]:.1f}")
    ok = [d for d in rho if 0 < int(d) - 2 < 2 * (rho[d] - 2)]
    print(f"Proposition 3 with the prediction loss: c = p - 2 is allowed for p in {ok}; rho = "
          + ", ".join(f"{d}: {rho[d]:.3f}" for d in rho))
