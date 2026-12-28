"""
Proportional-hazards diagnostics for the four two-cohort applications (Table 13 in Appendix A.9
of the paper).

For every pair and every cohort, an unpenalised Cox model (Efron ties) is fitted with the
covariates, endpoint, standardisation and administrative censoring of the main analysis,
that is, the two stratum-specific models of EnCox at lambda = 0.  For each model we report
the Grambsch-Therneau test based on scaled Schoenfeld residuals with the Kaplan-Meier time
transform: one 1-df test per covariate (as in lifelines' proportional_hazard_test) and a
global p-df test (Grambsch and Therneau, 1994, computed here from the same quantities).

Analyses: GBSG <- Rotterdam primary analysis and its sensitivity analysis without
administrative censoring; PBC; MGUS; NWTS.

Usage: python ph_tests.py   (writes results/ph_tests.json)
"""
import json
import os
import warnings

import lifelines
import numpy as np
import pandas as pd
from scipy import stats
from lifelines import CoxPHFitter
from lifelines.statistics import proportional_hazard_test, TimeTransformers
from lifelines.exceptions import ConvergenceWarning

import datasets
from paths import RESULTS

ANALYSES = ["gbsg_primary", "gbsg_no_truncation", "pbc", "mgus", "nwts"]


def ph_test(Z, time, event, covs):
    """Fit an unpenalised Cox model and return per-covariate and global G-T tests (KM transform)."""
    df = pd.DataFrame(Z, columns=covs)
    df["time"] = np.asarray(time, dtype=float)
    df["event"] = np.asarray(event, dtype=int)
    cph = CoxPHFitter()
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)   # a convergence problem stops the script
        cph.fit(df, duration_col="time", event_col="event")
    res = proportional_hazard_test(cph, df, time_transform="km")
    lif = res.summary["test_statistic"].reindex(covs).to_numpy()

    # the same quantities, written out: scaled Schoenfeld residuals r_k = d V s_k (lifelines' definition)
    scaled = cph.compute_residuals(df, kind="scaled_schoenfeld")[covs].to_numpy()
    events = cph.event_observed.astype(bool)
    g = TimeTransformers().get("km")(cph.durations, cph.event_observed, cph.weights)[events.to_numpy()].to_numpy()
    gc = g - g.mean()
    d = int(events.sum())
    V = cph.variance_matrix_.loc[covs, covs].to_numpy()
    u = gc @ scaled                              # sum_k (g_k - gbar) r_k
    ss = float(gc @ gc)
    per_var = u ** 2 / (d * np.diag(V) * ss)
    if not np.allclose(per_var, lif, rtol=1e-8, atol=1e-10):
        raise SystemExit(f"the per-covariate statistics {per_var} differ from those of lifelines, {lif}")
    glob = float(u @ np.linalg.solve(V, u) / (d * ss))
    p = len(covs)
    return dict(
        n=int(len(df)), events=d,
        global_chi2=glob, global_df=p, global_p=float(stats.chi2.sf(glob, p)),
        per_covariate={c: dict(chi2=float(t), p=float(stats.chi2.sf(t, 1))) for c, t in zip(covs, lif)},
        max_abs_diff_lifelines=float(np.max(np.abs(per_var - lif))),
    )


if __name__ == "__main__":
    out = {}
    for name in ANALYSES:
        x = datasets.load(name)
        out[name] = dict(covariates=list(x.covariates), target=ph_test(x.ZS, x.tS, x.dS, x.covariates),
                         auxiliary=ph_test(x.ZB, x.tB, x.dB, x.covariates))
    meta = dict(method="Grambsch-Therneau test on scaled Schoenfeld residuals; Kaplan-Meier time transform; "
                       "Efron ties; per-covariate 1-df tests from lifelines.statistics.proportional_hazard_test; "
                       "global p-df test computed from the same scaled residuals and variance matrix",
                software=dict(lifelines=lifelines.__version__, pandas=pd.__version__, numpy=np.__version__))
    os.makedirs(RESULTS, exist_ok=True)
    OUT = os.path.join(RESULTS, "ph_tests.json")
    json.dump(dict(meta=meta, results=out), open(OUT, "w"), indent=1)

    for k, v in out.items():
        for c in ("target", "auxiliary"):
            r = v[c]
            worst = min(r["per_covariate"].items(), key=lambda kv: kv[1]["p"])
            print(f"{k:20s} {c:9s} n={r['n']:5d} d={r['events']:4d}  global chi2={r['global_chi2']:7.2f} "
                  f"(df {r['global_df']}) p={r['global_p']:.3g}   smallest: {worst[0]} p={worst[1]['p']:.3g}   "
                  f"largest difference from lifelines {r['max_abs_diff_lifelines']:.1e}")
    print("wrote", OUT)
