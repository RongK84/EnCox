"""
Simulation study: Experiments 1 to 4 (Section 5 and Appendix A.6 of the paper).

Methods compared (loss = (b - beta)' Sigma (b - beta), the prediction loss in the target population):
  small      : small-cohort analysis, Cox model on the target cohort only  (lam = 0)
  pooled     : stratified pooling                                           (lam = inf)
  EnCox-CV   : lambda by focused cross-validation of the partial likelihood
  EnCox-PI   : lambda by the bias-adjusted plug-in estimate of the risk
  oracle     : best lambda on the grid in hindsight (infeasible benchmark)
  TTP        : test-then-pool: stratified pooling unless the Wald test of Corollary 2 rejects
               at level 0.05, the small-cohort estimator otherwise           [Experiment 1 only]
  JS         : the feasible James-Stein shrinker of Proposition 3            [Experiment 1 only]
  shared-CV  : shared-baseline variant (combined risk sets), lambda by CV  [Experiment 3 only]
  EnCox-AR   : adaptive ridge, lambda by focused cross-validation           [Experiment 4 only]

The loss at every grid value of lambda is stored as well (columns L00, L01, ...; lam = inf is "pooled").
Experiment 3 also stores the loss of the joint estimator of Section 2.2 at every grid value (columns
N00, N01, ...) and at lam = inf (Ninf), with the number of solves that did not converge (N_fail).

Usage: python simulation.py exp1 1000   (also exp2, exp3 and exp4; 1000 replications per setting).
Results are written to results/sim_exp<k>.csv after every setting; rerunning an interrupted
command keeps the finished settings.
"""
import os
import sys
import time

import numpy as np
import pandas as pd
from scipy import stats

from encox import (Stratum, fit_cox, fit_pooled, fit_enriched, fit_enriched_shared, adaptive_weights,
                   default_grid, cv_lambda, plugin_lambda)
from baseline_construction import joint_path
from paths import RESULTS

# Experiments: seed and settings (one random-number stream per setting: seed + 1000 * index)
EXPERIMENTS = {
    # Experiment 1: size of the discrepancy and dimension (Figure 1, Table 10)
    "exp1": (11, [dict(d=d, tau=t, nS=200, nB=2000, with_ttp_js=True) for d in [2, 5, 10, 20]
                  for t in [0.0, 0.1, 0.2, 0.3, 0.4, 0.6, 0.8]]),
    # Experiment 2: ratio of the cohort sizes (Figure 2)
    "exp2": (22, [dict(d=5, tau=t, nS=200, nB=nB) for t in [0.0, 0.3]
                  for nB in [200, 500, 1000, 2000, 4000]]),
    # Experiment 3: equal or different baseline hazards, stratified vs shared baseline (Tables 2 and 3)
    "exp3": (33, [dict(d=5, tau=t, nS=200, nB=2000, same_baseline=sb, with_shared=True)
                  for sb in [True, False] for t in [0.0, 0.2, 0.4]]),
    # Experiment 4: sparse vs dense discrepancy, ridge vs adaptive ridge (Table 4)
    "exp4": (44, [dict(d=5, tau=t, nS=200, nB=2000, pattern=pt, with_ar=True)
                  for pt in ["sparse", "dense"] for t in [0.0, 0.2, 0.4, 0.6, 0.8]]),
}


def ar_cov(d, rho=0.5):
    i = np.arange(d)
    return rho ** np.abs(i[:, None] - i[None, :])


def gen_cohort(n, beta, Sigma, mu, a, k, rng, cens_rate, tmax=3.0):
    """Weibull event times with cumulative baseline hazard a t^k; exponential censoring, capped at tmax."""
    d = len(beta)
    L = np.linalg.cholesky(Sigma)
    Z = mu + rng.normal(size=(n, d)) @ L.T
    T = (-np.log(rng.uniform(size=n)) / (a * np.exp(Z @ beta))) ** (1.0 / k)
    C = np.minimum(rng.exponential(1.0 / cens_rate, n), tmax)
    return Z, np.minimum(T, C), (T <= C).astype(int)


def test_then_pool_and_js(bS, IS, eB, IB, bP):
    """Test-then-pool (Wald test of Corollary 2 at level 0.05) and the feasible James-Stein
    shrinker of Proposition 3, eta_B + (1 - c/T_S)(beta_S - eta_B) with T_S = (beta_S - eta_B)' I_S
    (beta_S - eta_B) and c = p - 2 (equal to the small-cohort estimator for p = 2)."""
    p = len(bS)
    g = eB - bS
    T = float(g @ np.linalg.solve(np.linalg.inv(IS) + np.linalg.inv(IB), g))
    b_ttp = bS if T > stats.chi2.ppf(0.95, p) else bP
    TS = float((bS - eB) @ IS @ (bS - eB))
    b_js = eB + (1.0 - (p - 2) / TS) * (bS - eB)
    return b_ttp, b_js


def one_rep(d, tau, nS, nB, rng, same_baseline=False, with_shared=False, K=5, G=18,
            pattern='dense', with_ar=False, with_ttp_js=False):
    Sigma = ar_cov(d)
    beta = np.array([(-1) ** j for j in range(d)], float) / np.sqrt(d)
    if pattern == 'sparse':          # heterogeneity in a single covariate
        u = np.zeros(d); u[rng.integers(d)] = rng.choice([-1.0, 1.0])
    else:                            # heterogeneity spread over all covariates
        u = rng.normal(size=d); u /= np.linalg.norm(u)
    gamma = tau * u
    ZS, tS, dS = gen_cohort(nS, beta, Sigma, 0.0, 1.0, 1.5, rng, 0.3)
    aB, kB = (1.0, 1.5) if same_baseline else (0.6, 1.1)
    ZB, tB, dB = gen_cohort(nB, beta + gamma, Sigma, 0.25, aB, kB, rng, 0.3)
    S, B = Stratum(tS, dS, ZS), Stratum(tB, dB, ZB)
    loss = lambda b: float((b - beta) @ Sigma @ (b - beta))
    grid = default_grid(nS, nB, G)
    out = {}

    bS, IS = fit_cox(S)
    eB, IB = fit_cox(B)
    out["small"] = loss(bS)
    bP, _ = fit_pooled([S, B], b0=bS)
    out["pooled"] = loss(bP)

    if with_ttp_js:                  # no tuning, no random numbers
        b_ttp, b_js = test_then_pool_and_js(bS, IS, eB, IB, bP)
        out["TTP"], out["JS"] = loss(b_ttp), loss(b_js)
        # mean standard error of the components of gamma-tilde (quoted in Section 5.2)
        out["se_gamma"] = float(np.mean(np.sqrt(np.diag(np.linalg.inv(IS) + np.linalg.inv(IB)))))

    # path on full data (for oracle and for refits)
    path = {}
    bw, ew = bS, eB
    for lam in grid:
        b, g, _ = fit_enriched(S, B, lam, beta0=bw, eta0=ew)
        path[lam] = b; bw, ew = b, b + g
    path[np.inf] = bP
    out["oracle"] = min(loss(b) for b in path.values())
    for j, lam in enumerate(grid):     # loss at every grid value (lam = inf is "pooled")
        out[f"L{j:02d}"] = loss(path[lam])

    lam_cv = cv_lambda(S, B, grid, K=K, rng=rng)
    out["EnCox-CV"] = loss(path[lam_cv])

    Sig_hat = np.cov(ZS.T).reshape(d, d)
    lam_pi, _ = plugin_lambda(IS, IB, eB - bS, Sig_hat, grid)
    out["EnCox-PI"] = loss(path[lam_pi])

    if with_ar:
        w = adaptive_weights(bS, IS, eB, IB)
        lam_ar = cv_lambda(S, B, grid, K=K, rng=rng, w=w)
        b_ar = bP if np.isinf(lam_ar) else fit_enriched(S, B, lam_ar, beta0=bS, eta0=eB, w=w)[0]
        out["EnCox-AR"] = loss(b_ar)

    if with_shared:
        # shared-baseline variant with CV over the same grid (S folds only)
        fold = rng.permutation(np.arange(nS) % K)
        cv = np.zeros(len(grid))
        for kf in range(K):
            Str = S.subset(fold != kf)
            th = None
            for j, lam in enumerate(grid):
                b, g, _ = fit_enriched_shared(Str, B, lam, theta0=th)
                th = np.r_[b, g]
                # evaluate with the stratum-S partial likelihood of the target cohort
                cv[j] += S.loglik(b) - Str.loglik(b)
        lam_sh = grid[int(np.argmax(cv))]
        b, _, _ = fit_enriched_shared(S, B, lam_sh)
        out["shared-CV"] = loss(b)
        # joint estimator of Section 2.2 (target-cohort Breslow estimator as compensator for both
        # cohorts) at every grid value and at lam = inf
        naive, fails = joint_path(S, B, grid, bS, eB)
        for j, b in enumerate(naive[:-1]):
            out[f"N{j:02d}"] = loss(b)
        out["Ninf"] = loss(naive[-1]); out["N_fail"] = fails
    out["lam_cv"] = float(lam_cv); out["lam_pi"] = float(lam_pi)
    out["cens_S"] = 1 - dS.mean()
    return out


def run(setting_list, R, seed, fname):
    rows, done = [], set()
    if os.path.exists(fname):                       # resume: keep finished settings
        old = pd.read_csv(fname)
        keys = [k for k in setting_list[0].keys()]
        cnt = old.groupby(keys).size()
        for key, c in cnt.items():
            if c >= R:
                done.add(key if isinstance(key, tuple) else (key,))
        rows = old.to_dict("records")
    t0 = time.time()
    for si, st in enumerate(setting_list):
        key = tuple(st[k] for k in st.keys())
        if any(all((a == b) for a, b in zip(key, dk)) for dk in done):
            continue
        rows = [r for r in rows if not all(r.get(k) == v for k, v in st.items())]
        rng = np.random.default_rng(seed + 1000 * si)
        for r in range(R):
            o = one_rep(rng=rng, **st)
            o.update({k: v for k, v in st.items()}); o["rep"] = r
            rows.append(o)
        print(f"[{os.path.basename(fname)}] setting {si+1}/{len(setting_list)} {st} done, "
              f"elapsed {time.time()-t0:.0f}s", flush=True)
        pd.DataFrame(rows).to_csv(fname, index=False)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    which, R = sys.argv[1], int(sys.argv[2])
    seed, settings = EXPERIMENTS[which]
    os.makedirs(RESULTS, exist_ok=True)
    run(settings, R, seed, os.path.join(RESULTS, f"sim_{which}.csv"))
