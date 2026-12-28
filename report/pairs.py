"""The four pairs together and PBC: Figure 5, Tables 8 and 9, and the numbers quoted in Sections 6.2 and 6.3."""
import numpy as np

from applications import gains
from .common import plt, TEXTW, LABELS, SHORT, read_csv, read_json, save, write_table, minus, forest, cv_curves

TITLE = "PBC, MGUS, NWTS and the four pairs together (Sections 6.2 and 6.3)"
PAIRS = ["gbsg_primary", "pbc", "mgus", "nwts"]          # the columns of Table 9
INPUTS = [f"app_{a}{s}" for a in PAIRS for s in [".json", "_perf.csv", "_coef.csv"]] + ["app_pbc_curve.csv"]
NAMES = {"EnCox-CV": "EnCox-CV", "EnCox-PI": "EnCox-PI", "EnCox-AR": "EnCox-AR", "small": "Small-cohort analysis"}


def make(mac):
    J = {a: read_json(f"app_{a}.json") for a in PAIRS}
    G = {a: gains(read_csv(f"app_{a}_perf.csv")) for a in PAIRS}
    C = {a: read_csv(f"app_{a}_coef.csv").set_index("covariate") for a in PAIRS}

    # ---- Table 9: one column per pair, one row per quantity
    cell = lambda a, m: f"{G[a].loc[m,'gain']:.2f} ({100*G[a].loc[m,'win']:.0f})"
    row = lambda name, f: minus(name + " & " + " & ".join(f(a, J[a]["summary"]) for a in PAIRS) + " \\\\")
    lines = [row("Target $n$ (events)", lambda a, s: f"{s['nS']} ({s['eventsS']})"),
             row("Auxiliary $n$ (events)", lambda a, s: f"{s['nB']} ({s['eventsB']})"),
             row("Wald $p$", lambda a, s: f"{s['wald_p']:.3f}"),
             r"\addlinespace", r"\multicolumn{5}{l}{$\Delta$CVPL (win \%)} \\"]
    for m, name in [("EnCox-CV", "EnCox-CV"), ("EnCox-PI", "EnCox-PI"), ("EnCox-AR", "EnCox-AR"),
                    ("pooled-strat", "Strat.\\ pooling"), ("pooled-naive", "Naive pooling")]:
        lines.append(row(r"\quad " + name, lambda a, s, m=m: cell(a, m)))
    lines += [r"\addlinespace", row("Selected estimator", lambda a, s: NAMES[J[a]["selected"]])]
    write_table("tab_pairs", lines)

    # ---- Table 8: PBC coefficients (the discrepancies and z-statistics are shown in Figure 5, left)
    pc = C["pbc"]
    write_table("tab_pbc_coef", [
        minus(f"{LABELS[c]} & {r.beta_small:.3f} & {r.beta_pooled:.3f} & {r.beta_ar:.3f} \\\\") + "\n" +
        f" & ({r.se_small:.3f}) & ({r.se_pooled:.3f}) & ({r.se_ar:.3f}) \\\\[1pt]"
        for c, r in pc.iterrows()])

    # ---- Figure 5: PBC discrepancies and CV curves
    cur = read_csv("app_pbc_curve.csv")
    fig, axes = plt.subplots(1, 2, figsize=(TEXTW, 2.5), gridspec_kw=dict(width_ratios=[1, 1.1]))
    ax = axes[0]; y = np.arange(len(pc))[::-1]
    forest(ax, pc.gamma_unpen, pc.se_gamma, pc.z_gamma, y)
    ax.axvline(0, color="k", lw=0.6); ax.set_yticks(y)
    ax.set_yticklabels([SHORT[c] for c in pc.index])
    ax.set_xlabel(r"$\tilde\gamma_j$ (trial $-$ non-trial), 95% CI"); ax.set_title("Discrepancies")
    cv_curves(axes[1], cur); axes[1].get_legend().remove(); h, l = axes[1].get_legend_handles_labels()
    fig.legend(h, l, ncol=3, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.09, 1, 1)); save(fig, "fig_pbc")

    # ---- numbers quoted in the text
    # PBC (Section 6.2)
    sp, tp = J["pbc"]["summary"], G["pbc"]
    for k, v in [("pbcnS", sp["nS"]), ("pbcevS", sp["eventsS"]), ("pbcnB", sp["nB"]), ("pbcevB", sp["eventsB"]),
                 ("pbchetp", f"{sp['wald_p']:.3f}"), ("pbchetstat", f"{sp['wald_stat']:.1f}"),
                 ("pbcdf", f"{sp['focused_df']:.2f}"), ("pbclampi", f"{sp['lam_pi']:.0f}"),
                 ("pbccvgain", f"{tp.loc['EnCox-CV','gain']:.2f}"), ("pbccvwin", f"{100*tp.loc['EnCox-CV','win']:.0f}"),
                 ("pbcpigain", f"{tp.loc['EnCox-PI','gain']:.2f}"), ("pbcpiwin", f"{100*tp.loc['EnCox-PI','win']:.0f}"),
                 ("pbcargain", f"{tp.loc['EnCox-AR','gain']:.2f}"),
                 ("pbcCsmall", f"{tp.loc['small','C']:.3f}"), ("pbcCcv", f"{tp.loc['EnCox-CV','C']:.3f}"),
                 ("pbcBrsmall", f"{tp.loc['small','brier']:.3f}"), ("pbcBrcv", f"{tp.loc['EnCox-CV','brier']:.3f}")]:
        mac(k, v)
    mac("pbcseRedPool", f"{100*(1 - pc.se_pooled / pc.se_small).median():.0f}")
    red_p = 100 * (1 - pc.se_pooled / pc.se_small)
    mac("pbcseRedMin", f"{red_p.min():.0f}"); mac("pbcseRedMax", f"{red_p.max():.0f}")
    mac("pbcalbS", f"{pc.loc['lalb','beta_small']:.2f}"); mac("pbcalbSe", f"{pc.loc['lalb','se_small']:.2f}")
    mac("pbcalbP", f"{pc.loc['lalb','beta_pooled']:.2f}"); mac("pbcalbPe", f"{pc.loc['lalb','se_pooled']:.2f}")
    # MGUS (Section 6.3)
    sm, tm = J["mgus"]["summary"], G["mgus"]
    for k, v in [("mgushetp", f"{sm['wald_p']:.2f}"), ("mgusnS", sm["nS"]), ("mgusevS", sm["eventsS"]),
                 ("mgusnB", sm["nB"]), ("mgusOverlap", sm["removed_overlap"]),
                 ("mguspigain", f"{tm.loc['EnCox-PI','gain']:.2f}"), ("mguspiwin", f"{100*tm.loc['EnCox-PI','win']:.0f}"),
                 ("mgusargain", f"{tm.loc['EnCox-AR','gain']:.2f}"), ("mgusarwin", f"{100*tm.loc['EnCox-AR','win']:.0f}"),
                 ("mguspoolgain", f"{tm.loc['pooled-strat','gain']:.2f}"),
                 ("mguspoolwin", f"{100*tm.loc['pooled-strat','win']:.0f}"),
                 ("mgusnaivegain", f"{tm.loc['pooled-naive','gain']:.2f}"),
                 ("mgusnaivewin", f"{100*tm.loc['pooled-naive','win']:.0f}"),
                 ("mguszage", f"{C['mgus'].loc['age10','z_gamma']:.1f}")]:
        mac(k, v)
    # NWTS (Section 6.3)
    sn, tn = J["nwts"]["summary"], G["nwts"]
    for k, v in [("nwtshetp", f"{sn['wald_p']:.3f}"), ("nwtspoolgain", f"{tn.loc['pooled-strat','gain']:.2f}"),
                 ("nwtspigain", f"{tn.loc['EnCox-PI','gain']:.2f}"), ("nwtspiwin", f"{100*tn.loc['EnCox-PI','win']:.0f}"),
                 ("nwtszstage", f"{C['nwts'].loc['stage2','z_gamma']:.1f}")]:
        mac(k, v)
    # the four pairs together
    mac("piwinmin", f"{min(100 * G[a].loc['EnCox-PI', 'win'] for a in PAIRS):.0f}")
