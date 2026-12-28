"""GBSG <- Rotterdam: Figures 3 and 4, Tables 5 to 7, and the numbers quoted in Sections 1 and 6.1."""
import math

import numpy as np
from lifelines import KaplanMeierFitter

import datasets
from applications import gains
from .common import plt, PAL9, TEXTW, LABELS, SHORT, read_csv, read_json, save, write_table, minus, forest, cv_curves

TITLE = "GBSG <- Rotterdam (Sections 1 and 6.1)"
ANALYSES = ["gbsg_primary", "gbsg_all_rotterdam", "gbsg_no_truncation"]
INPUTS = [f"app_{a}{s}" for a in ANALYSES for s in [".json", "_perf.csv"]] + \
         ["app_gbsg_primary_coef.csv", "app_gbsg_primary_curve.csv", "app_gbsg_primary_path.csv"]


def make(mac):
    J = {a: read_json(f"app_{a}.json") for a in ANALYSES}
    s = J["gbsg_primary"]["summary"]
    coef = read_csv("app_gbsg_primary_coef.csv").set_index("covariate")
    perf = read_csv("app_gbsg_primary_perf.csv")
    P = {a: gains(read_csv(f"app_{a}_perf.csv")) for a in ANALYSES}

    # ---- Table 5: cohort characteristics (raw scale, all follow-up)
    rot = datasets.add_rotterdam_rfs(datasets.read_csv("rotterdam")); gb = datasets.read_csv("gbsg")
    rotp = rot[rot.nodes > 0]

    def char(df, sizecol):
        km = KaplanMeierFitter().fit(df.rfstime / 365.25, 1 - df.status)  # reverse KM
        big = (df["size"] == ">50") if sizecol == "cat" else (df["size"] > 50)
        mid = (df["size"] == "20-50") if sizecol == "cat" else ((df["size"] > 20) & (df["size"] <= 50))
        return [f"{len(df)}", f"{int(df.status.sum())}", f"{km.median_survival_time_:.1f}",
                f"{df.age.median():.0f} ({df.age.quantile(.25):.0f}--{df.age.quantile(.75):.0f})",
                f"{100*df.meno.mean():.0f}", f"{100*mid.mean():.0f} / {100*big.mean():.0f}",
                f"{100*(df.grade == 3).mean():.0f}", f"{df.nodes.median():.0f} ({df.nodes.quantile(.25):.0f}--{df.nodes.quantile(.75):.0f})",
                f"{df.pgr.median():.0f} ({df.pgr.quantile(.25):.0f}--{df.pgr.quantile(.75):.0f})",
                f"{df.er.median():.0f} ({df.er.quantile(.25):.0f}--{df.er.quantile(.75):.0f})",
                f"{100*df.hormon.mean():.0f}"]
    names = ["Patients", "RFS events (all follow-up)", "Median follow-up, years", "Age, median (IQR)",
             "Postmenopausal, \\%", "Size 21--50 / $>$50 mm, \\%", "Grade 3, \\%", "Positive nodes, median (IQR)",
             "PgR fmol/l, median (IQR)", "ER fmol/l, median (IQR)", "Hormonal therapy, \\%"]
    cg, cr, ca = char(gb, "num"), char(rotp, "cat"), char(rot, "cat")
    write_table("tab_rd_char", [f"{n} & {a} & {b} & {c} \\\\" for n, a, b, c in zip(names, cg, cr, ca)])
    mac("gradeThreeS", cg[6]); mac("gradeThreeB", cr[6])
    mac("gbsgMaxFU", f"{gb.rfstime.max() / 365.25:.1f}")
    mac("chemoB", f"{100 * rotp.chemo.mean():.0f}")                        # node-positive Rotterdam, chemotherapy

    # ---- Table 6: coefficients (the discrepancies and their z-statistics are shown in Figure 3)
    lines = []
    for c, row in coef.iterrows():
        lines.append(minus(f"{LABELS[c]} & {row.beta_small:.3f} & {row.beta_pooled:.3f} & {row.beta_encox:.3f} & "
                           f"{row.beta_ar:.3f} & {row.w_adapt:.2f} \\\\"))
        lines.append(f" & ({row.se_small:.3f}) & ({row.se_pooled:.3f}) & ({row.se_encox:.3f}) & ({row.se_ar:.3f}) & "
                     f"\\\\[1pt]")
    write_table("tab_rd_coef", lines)

    # ---- Table 7: performance (primary analysis and the two sensitivity analyses)
    order = [("small", "Small-cohort analysis"), ("pooled-naive", "Naive pooling"),
             ("pooled-strat", "Stratified pooling"), ("EnCox-CV", "EnCox-CV"), ("EnCox-PI", "EnCox-PI"),
             ("EnCox-AR", "EnCox-AR")]
    lines = []
    for m, lab in order:
        a = P["gbsg_primary"].loc[m]
        cells = [lab, f"{a.C:.4f}", f"{a.brier:.4f}",
                 "0 (--)" if m == "small" else f"{a.gain:.2f} ({100*a.win:.0f}\\%)"]
        for n in ["gbsg_all_rotterdam", "gbsg_no_truncation"]:
            b = P[n].loc[m]
            cells.append("0 (--)" if m == "small" else f"{b.gain:.2f} ({100*b.win:.0f}\\%)")
        lines.append(minus(" & ".join(cells) + r" \\"))
    write_table("tab_rd_perf", lines)

    # ---- Figure 3: discrepancies, forest plot
    fig, ax = plt.subplots(figsize=(3.2, 2.3))
    y = np.arange(len(coef))[::-1]
    forest(ax, coef.gamma_unpen, coef.se_gamma, coef.z_gamma, y)
    ax.axvline(0, color="k", lw=0.6); ax.set_yticks(y); ax.set_yticklabels([SHORT[c] for c in coef.index])
    ax.set_xlabel(r"$\tilde\gamma_j$ (Rotterdam $-$ GBSG), 95% CI")
    fig.tight_layout(); save(fig, "fig_rd_gamma")

    # ---- Figure 4: coefficient paths and CV curves
    path, cur = read_csv("app_gbsg_primary_path.csv"), read_csv("app_gbsg_primary_curve.csv")
    fig, axes = plt.subplots(1, 2, figsize=(TEXTW, 3.1), gridspec_kw=dict(width_ratios=[1.2, 1]))
    fig.subplots_adjust(left=0.1, right=0.985, bottom=0.14, top=0.92, wspace=0.9)
    ax = axes[0]; LS3 = ["-", "--", "-."]; xr = path.lam.max() * 3; ends = []
    for j, c in enumerate(coef.index):
        ax.plot(path.lam, path[c], color=PAL9[j], ls=LS3[j % 3], lw=1.2)
        ax.scatter([xr], [coef.loc[c, "beta_pooled"]], color=PAL9[j], marker=">", s=14, zorder=3)
        ends.append((coef.loc[c, "beta_pooled"], SHORT[c], PAL9[j]))
    ax.set_xscale("log"); ax.axvline(s["lam_cv"], color="k", ls="--", lw=0.7)
    ax.set_xlabel(r"$\lambda$"); ax.set_ylabel("Log hazard ratio")
    ax.set_title("Coefficient paths")
    # direct labels to the right of the axes, spread apart and joined to the end markers by thin leaders
    ends.sort(key=lambda e: e[0]); y0, y1 = ax.get_ylim(); gap = 0.052 * (y1 - y0); pos = [e[0] for e in ends]
    for _ in range(500):
        moved = False
        for i in range(1, len(pos)):
            if pos[i] - pos[i - 1] < gap - 1e-12:
                m_ = (pos[i] + pos[i - 1]) / 2; pos[i - 1], pos[i] = m_ - gap / 2, m_ + gap / 2; moved = True
        if not moved:
            break
    for (yv, lab, col), yp in zip(ends, pos):
        ax.annotate(lab, xy=(xr, yv), xycoords="data", xytext=(1.04, yp), textcoords=("axes fraction", "data"),
                    va="center", ha="left", fontsize=7, color="black", annotation_clip=False,
                    arrowprops=dict(arrowstyle="-", color=col, lw=0.7, shrinkA=0, shrinkB=3))
    cv_curves(axes[1], cur, loc="upper left"); axes[1].set_ylim(top=axes[1].get_ylim()[1] * 1.4)
    save(fig, "fig_rd_path")

    # ---- numbers quoted in the text
    for k, v in [("nS", s["nS"]), ("eventsS", s["eventsS"]), ("nB", s["nB"]), ("eventsB", s["eventsB"]),
                 ("hetstat", f"{s['wald_stat']:.1f}"), ("hetdf", s["wald_df"]), ("hetp", f"{s['wald_p']:.3f}"),
                 ("lamcv", f"{s['lam_cv']:.0f}"), ("lamar", f"{s['lam_ar']:.0f}"),
                 ("dfcv", f"{s['focused_df']:.2f}"), ("pcov", s["p"])]:
        mac(k, v)
    # discrepancy in PgR and the coefficients of PgR (Section 1 and Table 6)
    pg = coef.loc["lpgr"]
    mac("zpgr", f"{pg.z_gamma:.1f}")
    mac("zOtherBound", f"{math.floor(coef.drop(index='lpgr').z_gamma.abs().max() * 10) / 10 + 0.1:.1f}")
    mac("wpgr", f"{pg.w_adapt:.2f}")
    mac("bpgrS", f"{pg.beta_small:.2f}"); mac("bpgrB", f"{pg.beta_small + pg.gamma_unpen:.2f}")
    mac("bpgrAR", f"{pg.beta_ar:.2f}"); mac("bpgrCV", f"{pg.beta_encox:.2f}")
    mac("bpgrP", f"{pg.beta_pooled:.2f}")
    mac("pgrShrinkPool", f"{100 * (1 - pg.beta_pooled / pg.beta_small):.0f}")
    mac("pgrKeepAR", f"{100 * pg.beta_ar / pg.beta_small:.0f}")
    # median reduction of the standard errors
    mac("seRedAR", f"{100*(1 - coef.se_ar / coef.se_small).median():.0f}")
    mac("seRedCV", f"{100*(1 - coef.se_encox / coef.se_small).median():.0f}")
    # nested cross-validation (Table 7)
    pr = P["gbsg_primary"]
    for m, tag in [("EnCox-AR", "ar"), ("EnCox-CV", "cv"), ("EnCox-PI", "pi"), ("pooled-strat", "pool")]:
        mac(f"{tag}gain", f"{pr.loc[m,'gain']:.2f}"); mac(f"{tag}win", f"{100*pr.loc[m,'win']:.0f}")
    mac("nrepPrimary", int(pr.loc["small", "nrep"])); mac("nrepSA", int(P["gbsg_all_rotterdam"].loc["small", "nrep"]))
    lam_ = perf.drop_duplicates("rep")                                     # median selected lambda per repetition
    mac("lamcvRepMin", f"{lam_.lam_cv_median.min():.0f}"); mac("lamcvRepMax", f"{lam_.lam_cv_median.max():.0f}")
    lp_ = {f"{v:.0f}" for v in lam_.lam_pi_median}
    assert len(lp_) == 1, "plug-in lambda differs between repetitions"
    mac("lampiRep", lp_.pop())
    # sensitivity analyses
    for n, tag in [("gbsg_all_rotterdam", "All"), ("gbsg_no_truncation", "NT")]:
        mac(f"sa{tag}hetp", f"{J[n]['summary']['wald_p']:.3f}")
    mac("saAllnB", J["gbsg_all_rotterdam"]["summary"]["nB"])
