"""
The four two-cohort applications (Section 6 of the paper), all analysed with the same pipeline.

Full-data fit : small-cohort analysis, stratified pooling, EnCox-CV (focused CV curve averaged
                over 10 random partitions), EnCox-PI, EnCox-AR (adaptive ridge, same partitions),
                Wald test of transportability, focused degrees of freedom, coefficient path.
Evaluation    : 20 repetitions of 5-fold cross-validation over the target cohort (outer loop);
                within each training set lambda is chosen by focused cross-validation averaged
                over 3 random 5-fold partitions (inner loop), so the evaluation is not
                optimistically biased. Criteria: cross-validated partial log-likelihood (CVPL),
                C-index and Brier score.
Selection rule: Section 6.1.1 (selection_rule below).

The GBSG <- Rotterdam pair (Section 6.1) has two sensitivity analyses, all Rotterdam patients
and no administrative censoring, with half the outer repetitions. The data are described in
datasets.py.

Usage: python applications.py gbsg 20   (also pbc, mgus, nwts)
Writes results/app_<analysis>.json and results/app_<analysis>_{coef,perf,curve,path}.csv.
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from lifelines import KaplanMeierFitter
from lifelines.utils import concordance_index

import datasets
from encox import (Stratum, fit_cox, fit_pooled, fit_enriched, adaptive_weights, default_grid, cv_lambda,
                   plugin_lambda, focused_df, transportability_test, sandwich_se)
from paths import RESULTS

COMMANDS = {"gbsg": ["gbsg_primary", "gbsg_all_rotterdam", "gbsg_no_truncation"],
            "pbc": ["pbc"], "mgus": ["mgus"], "nwts": ["nwts"]}
SENSITIVITY = {"gbsg_all_rotterdam", "gbsg_no_truncation"}     # half the outer repetitions (at least 5)


def full_fit(data, seed=7, G=30):
    """Fits on all data. Returns the coefficient table, a summary, the CV and plug-in curves and the path."""
    ZS, tS, dS, ZB, tB, dB, covs = data.ZS, data.tS, data.dS, data.ZB, data.tB, data.dB, data.covariates
    S, B = Stratum(tS, dS, ZS), Stratum(tB, dB, ZB)
    grid = default_grid(S.n, B.n, G)
    bS, IS = fit_cox(S); eB, IB = fit_cox(B)
    stat, wald_df, pval, g, se_g = transportability_test(bS, IS, eB, IB)
    # CV curve averaged over 10 random fold assignments for stability
    lam_cv, cands, cv_mean = cv_lambda(S, B, grid, K=5, rng=np.random.default_rng(seed + 1), return_curve=True, repeats=10)
    lam_pi, risks = plugin_lambda(IS, IB, eB - bS, np.cov(ZS.T), grid)
    if np.isinf(lam_cv):
        bE, _ = fit_pooled([S, B]); gE = np.zeros_like(bE); seE = np.full_like(bE, np.nan)
    else:
        bE, gE, H = fit_enriched(S, B, lam_cv, beta0=bS, eta0=eB)
        seE = sandwich_se(H, S, B, bE, gE)[:S.p]
    bP, HP = fit_pooled([S, B])
    w_ad = adaptive_weights(bS, IS, eB, IB)
    lam_ar, _, cv_ar = cv_lambda(S, B, grid, K=5, rng=np.random.default_rng(seed + 1), return_curve=True, w=w_ad, repeats=10)
    if np.isinf(lam_ar):
        bAR, gAR = bP, np.zeros_like(bP); seAR = np.full_like(bP, np.nan)
    else:
        bAR, gAR, HAR = fit_enriched(S, B, lam_ar, beta0=bS, eta0=eB, w=w_ad)
        # sandwich with weighted penalty: same formula (H already contains the penalty)
        seAR = sandwich_se(HAR, S, B, bAR, gAR)[:S.p]
    # coefficient path
    path = []
    bw, ew = bS, eB
    for lam in grid:
        b, gg, _ = fit_enriched(S, B, lam, beta0=bw, eta0=ew); bw, ew = b, b + gg
        path.append(dict(lam=lam, **{c: b[j] for j, c in enumerate(covs)},
                         gnorm=float(np.linalg.norm(gg))))
    coef = pd.DataFrame(dict(covariate=covs, beta_small=bS, se_small=np.sqrt(np.diag(np.linalg.inv(IS))),
                             beta_pooled=bP, se_pooled=np.sqrt(np.diag(np.linalg.inv(HP))),
                             beta_encox=bE, se_encox=seE, beta_ar=bAR, se_ar=seAR, w_adapt=w_ad,
                             gamma_unpen=g, se_gamma=se_g, z_gamma=g / se_g))
    summary = dict(nS=int(S.n), eventsS=int(dS.sum()), nB=int(B.n), eventsB=int(dB.sum()),
                   wald_stat=stat, wald_df=wald_df, wald_p=pval, lam_cv=float(lam_cv), lam_pi=float(lam_pi),
                   focused_df=focused_df(IS, IB, lam_cv), p=int(S.p), lam_ar=float(lam_ar),
                   gamma_norm_encox=float(np.linalg.norm(gE)))
    curve = pd.DataFrame(dict(lam=cands, cvpl=cv_mean, cvpl_ar=cv_ar, pi_risk=risks))
    return coef, summary, curve, pd.DataFrame(path)


def brier(bhat, St, Zte, tte, dte, Gkm, horizon):
    """Brier score at the horizon with inverse-probability-of-censoring weights (Kaplan-Meier Gkm)."""
    ut, H = St.breslow(bhat)
    H0 = H[ut <= horizon][-1] if np.any(ut <= horizon) else 0.0
    Sx = np.exp(-H0 * np.exp(Zte @ bhat))
    Gi = np.clip(Gkm.survival_function_at_times(tte - 1e-8).values, 1e-3, None)
    G0 = max(float(Gkm.survival_function_at_times([horizon]).values[0]), 1e-3)
    ev = (tte <= horizon) & (dte == 1)
    val = np.sum(Sx[ev] ** 2 / Gi[ev]) + np.sum((1 - Sx[tte > horizon]) ** 2 / G0)
    return val / len(tte)


def evaluate(data, n_rep=20, K=5, seed=2026, G=18):
    """Nested cross-validation over the target cohort. Returns one row per outer repetition and method."""
    ZS, tS, dS, ZB, tB, dB = data.ZS, data.tS, data.dS, data.ZB, data.tB, data.dB
    rng = np.random.default_rng(seed)
    B = Stratum(tB, dB, ZB)
    Sfull = Stratum(tS, dS, ZS)
    eB, IB = fit_cox(B)
    Gkm = KaplanMeierFitter().fit(tS, 1 - dS)
    grid = default_grid(len(tS), len(tB), G)
    methods = ["small", "pooled-strat", "pooled-naive", "EnCox-CV", "EnCox-PI", "EnCox-AR"]
    rec = []
    for r in range(n_rep):
        fold = rng.permutation(np.arange(len(tS)) % K)
        cvpl = {m: 0.0 for m in methods}
        preds = {m: np.zeros(len(tS)) for m in methods}
        bri = {m: [] for m in methods}
        lams = []
        for k in range(K):
            tr, te = fold != k, fold == k
            Str = Stratum(tS[tr], dS[tr], ZS[tr])
            bS, IS = fit_cox(Str)
            lam_cv = cv_lambda(Str, B, grid, K=K, rng=rng, repeats=3)
            Sig = np.cov(ZS[tr].T)
            lam_pi, _ = plugin_lambda(IS, IB, eB - bS, Sig, grid)
            lams.append((lam_cv, lam_pi))
            est = {"small": bS, "pooled-strat": fit_pooled([Str, B], b0=bS)[0]}
            # naive pooling: common baseline, gamma = 0 (ignores source)
            Snaive = Stratum(np.r_[tS[tr], tB], np.r_[dS[tr], dB], np.vstack([ZS[tr], ZB]))
            est["pooled-naive"] = fit_cox(Snaive)[0]
            for name, lam in [("EnCox-CV", lam_cv), ("EnCox-PI", lam_pi)]:
                est[name] = (est["pooled-strat"] if np.isinf(lam)
                             else fit_enriched(Str, B, lam, beta0=bS, eta0=eB)[0])
            w = adaptive_weights(bS, IS, eB, IB)
            lam_ar = cv_lambda(Str, B, grid, K=K, rng=rng, w=w, repeats=3)
            est["EnCox-AR"] = (est["pooled-strat"] if np.isinf(lam_ar)
                               else fit_enriched(Str, B, lam_ar, beta0=bS, eta0=eB, w=w)[0])
            for m, b in est.items():
                cvpl[m] += Sfull.loglik(b) - Str.loglik(b)
                preds[m][te] = ZS[te] @ b
                Sbase = Snaive if m == "pooled-naive" else Str
                bri[m].append(brier(b, Sbase, ZS[te], tS[te], dS[te], Gkm, data.horizon) * te.sum())
        for m in methods:
            rec.append(dict(rep=r, method=m,
                            cindex=concordance_index(tS, -preds[m], dS),
                            cvpl=cvpl[m], brier5=np.sum(bri[m]) / len(tS),
                            lam_cv_median=float(np.median([l[0] for l in lams])),
                            lam_pi_median=float(np.median([l[1] for l in lams]))))
        print(f"  outer repeat {r+1}/{n_rep}", flush=True)
    return pd.DataFrame(rec)


def gains(perf):
    """Summary of the outer repetitions by method: mean and SD of the C-index, mean Brier score, and the
    gain in CVPL over the small-cohort analysis of the same repetition (mean, SD and win rate, the
    fraction of repetitions with a positive gain)."""
    base = perf[perf.method == "small"].set_index("rep")["cvpl"]
    perf = perf.assign(gain=perf.cvpl - perf.rep.map(base))
    return perf.groupby("method").agg(C=("cindex", "mean"), C_sd=("cindex", "std"), brier=("brier5", "mean"),
                                      gain=("gain", "mean"), gain_sd=("gain", "std"),
                                      win=("gain", lambda x: float((x > 0).mean())), nrep=("rep", "nunique"))


def selection_rule(perf):
    """Selection rule of Section 6.1.1 of the paper.

    Among EnCox-CV, EnCox-PI and EnCox-AR, the rule keeps those with a positive mean gain and a
    win rate of at least 75% and chooses the one with the largest mean gain. If none is kept,
    the small-cohort analysis ("small") is chosen.
    """
    tab = gains(perf)
    cands = [m for m in ["EnCox-CV", "EnCox-PI", "EnCox-AR"] if m in tab.index]
    ok = [m for m in cands if tab.loc[m, "gain"] > 0 and tab.loc[m, "win"] >= 0.75]
    return max(ok, key=lambda m: tab.loc[m, "gain"]) if ok else "small"


def analyse(name, n_rep):
    print(f"== {name} ==", flush=True)
    data = datasets.load(name)
    coef, summary, curve, path = full_fit(data)
    summary.update(data.info)
    perf = evaluate(data, n_rep=n_rep)
    selected = selection_rule(perf)
    out = lambda s: os.path.join(RESULTS, f"app_{name}{s}")
    coef.to_csv(out("_coef.csv"), index=False); perf.to_csv(out("_perf.csv"), index=False)
    curve.to_csv(out("_curve.csv"), index=False); path.to_csv(out("_path.csv"), index=False)
    json.dump(dict(summary=summary, selected=selected), open(out(".json"), "w"), indent=1, default=float)
    print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in summary.items()}))
    print(gains(perf)[["C", "brier", "gain", "win"]].round(4).to_string())
    print("selection rule:", selected, flush=True)


if __name__ == "__main__":
    command, n_rep = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 20
    os.makedirs(RESULTS, exist_ok=True)
    for name in COMMANDS[command]:
        analyse(name, max(5, n_rep // 2) if name in SENSITIVITY else n_rep)
