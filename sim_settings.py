"""
Simulation study: additional settings (Section 5.2 and Table 11 in Appendix A.7 of the paper).

The comparison of Experiment 1 is repeated for p = 2 and 5 and ||gamma|| = 0, 0.3 and 0.6 in six settings:
  reference : the design of Section 5.1 with n_S = 200
  nS=100    : smaller target cohort
  nS=400    : larger target cohort
  mixed     : the even-numbered covariates are binary (prevalence 0.3 in the target cohort)
  skewed    : log-normal covariates (standard deviation 0.5 on the log scale)
  cens50    : about 50% censoring instead of 25%
The auxiliary cohort has n_B = 2000 subjects. The mixed and skewed covariates are standardised with the
moments of the target population.

Methods (loss = (b - beta)' Sigma (b - beta), the prediction loss in the target population):
  small, pooled, EnCox-CV, EnCox-PI and oracle, as in simulation.py.

Usage: python sim_settings.py 1000   (replications per setting; all processor cores are used).
Results are written to results/sim_settings.csv after every setting; rerunning an interrupted command
keeps the finished settings. Every replication has its own random-number stream, so the results do not
depend on the number of cores.
"""
import os
import sys
import time
from multiprocessing import Pool

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")             # one thread per process

import numpy as np
import pandas as pd

from encox import Stratum, fit_cox, fit_pooled, fit_enriched, default_grid, cv_lambda, plugin_lambda
from paths import RESULTS
from simulation import ar_cov

SEED = 66
N_B = 2000
DISCREPANCIES = (0.0, 0.3, 0.6)
# name, n_S, type of the covariates, rate of the exponential censoring times
SCENARIOS = [("reference", 200, "normal", 0.3),
             ("nS=100", 100, "normal", 0.3),
             ("nS=400", 400, "normal", 0.3),
             ("mixed", 200, "mixed", 0.3),
             ("skewed", 200, "skewed", 0.3),
             ("cens50", 200, "normal", 0.903)]


def covariates(n, p, mu, kind, rng):
    """Normal covariates with mean mu and the covariance matrix of Section 5.1, transformed for the mixed
    and skewed settings. The transformed covariates have mean 0 and variance 1 when mu = 0."""
    X = mu + rng.normal(size=(n, p)) @ np.linalg.cholesky(ar_cov(p)).T
    if kind == "mixed":                        # P(N(0, 1) > 0.5244) = 0.3
        X[:, 1::2] = ((X[:, 1::2] > 0.5244) - 0.3) / np.sqrt(0.3 * 0.7)
    elif kind == "skewed":
        s2 = 0.5 ** 2
        X = (np.exp(0.5 * X) - np.exp(s2 / 2)) / np.sqrt((np.exp(s2) - 1) * np.exp(s2))
    return X


def gen_cohort(n, beta, mu, kind, a, k, cens_rate, rng, tmax=3.0):
    """Weibull event times with cumulative baseline hazard a t^k; exponential censoring, capped at tmax."""
    X = covariates(n, len(beta), mu, kind, rng)
    T = (-np.log(rng.uniform(size=n)) / (a * np.exp(X @ beta))) ** (1.0 / k)
    C = np.minimum(rng.exponential(1.0 / cens_rate, n), tmax)
    return Stratum(np.minimum(T, C), (T <= C).astype(int), X)


def loss_matrix(p, kind):
    """Covariance matrix of the covariates in the target population. It is known for normal covariates and
    computed from one million draws otherwise."""
    if kind == "normal":
        return ar_cov(p)
    return np.cov(covariates(1_000_000, p, 0.0, kind, np.random.default_rng(SEED)).T)


def one_rep(job):
    index, rep, p, tau, nS, kind, cens_rate, Sigma = job
    rng = np.random.default_rng([SEED, index, rep])
    beta = (-1.0) ** np.arange(p) / np.sqrt(p)
    u = rng.normal(size=p)
    gamma = tau * u / np.linalg.norm(u)
    S = gen_cohort(nS, beta, 0.0, kind, 1.0, 1.5, cens_rate, rng)
    B = gen_cohort(N_B, beta + gamma, 0.25, kind, 0.6, 1.1, cens_rate, rng)
    loss = lambda b: float((b - beta) @ Sigma @ (b - beta))

    bS, IS = fit_cox(S)
    eB, IB = fit_cox(B)
    grid = default_grid(nS, N_B, 18)
    path = {}
    b, e = bS, eB
    for lam in grid:
        b, g, _ = fit_enriched(S, B, lam, beta0=b, eta0=e)
        path[lam], e = b, b + g
    path[np.inf], _ = fit_pooled([S, B], b0=bS)
    lam_cv = cv_lambda(S, B, grid, K=5, rng=rng)
    lam_pi, _ = plugin_lambda(IS, IB, eB - bS, np.cov(S.X.T), grid)
    return {"rep": rep, "small": loss(bS), "pooled": loss(path[np.inf]), "EnCox-CV": loss(path[lam_cv]),
            "EnCox-PI": loss(path[lam_pi]), "oracle": min(loss(b) for b in path.values()),
            "lam_cv": float(lam_cv), "lam_pi": float(lam_pi), "cens_S": 1 - S.d.mean()}


def main(R):
    os.makedirs(RESULTS, exist_ok=True)
    fname = os.path.join(RESULTS, "sim_settings.csv")
    settings = [(p, sc, tau) for p in (5, 2) for sc in SCENARIOS for tau in DISCREPANCIES]
    done = {}
    if os.path.exists(fname):                  # resume: keep finished settings
        done = {k: d for k, d in pd.read_csv(fname).groupby(["setting", "d", "tau"]) if len(d) >= R}
    frames, sigmas, t0 = [], {}, time.time()
    with Pool() as pool:
        for index, (p, (name, nS, kind, cens_rate), tau) in enumerate(settings):
            if (name, p, tau) in done:
                frames.append(done[(name, p, tau)])
                continue
            if (p, kind) not in sigmas:
                sigmas[(p, kind)] = loss_matrix(p, kind)
            Sigma = sigmas[(p, kind)]
            out = pool.map(one_rep, [(index, r, p, tau, nS, kind, cens_rate, Sigma) for r in range(R)],
                           chunksize=5)
            frames.append(pd.DataFrame(out).assign(setting=name, d=p, tau=tau, nS=nS, nB=N_B))
            pd.concat(frames).to_csv(fname, index=False)
            print(f"[sim_settings.csv] setting {index + 1}/{len(settings)} {name}, p = {p}, tau = {tau} done, "
                  f"elapsed {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]))
