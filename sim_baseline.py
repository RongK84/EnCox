"""
The baseline hazard problem (Section 2.2, Proposition 1): simulation of the estimating equation
of the auxiliary cohort when the Breslow estimator of the target cohort is its compensator
(Table 12 in Appendix A.8 of the paper).

With p = 5, equal covariate effects (gamma = 0) and the true beta_0 treated as known, each replication
computes
  naive : the root of U~_B(eta; beta_0) = 0 (construction of Section 2.2),
  pl    : the partial-likelihood estimate of the auxiliary cohort.
Both estimate eta_0 = beta_0. Covariates, censoring and baseline hazards are those of Section 5.

Settings (one random-number stream per setting: seed 55 + 1000 * index):
  different baselines, (n_S, n_B) = (200, 2000), (2000, 20000), (20000, 200000)   [Proposition 1(a)]
  equal baselines,     n_S = 200 and n_B = 2000, 20000, 200000                     [Proposition 1(b)]
The two settings with n_B = 200000 use one fifth of the replications.

Usage: python sim_baseline.py 1000        (all settings, one after the other)
       python sim_baseline.py 1000 2      (only the setting with index 2; settings can run in parallel)
Results are written to results/sim_baseline_<index>.csv; a finished setting is not run again.
"""
import os
import sys
import time

import numpy as np
import pandas as pd

from baseline_construction import breslow_index, breslow_target, root_aux
from encox import Stratum, fit_cox
from paths import RESULTS
from simulation import ar_cov, gen_cohort

SEED = 55
P = 5
SETTINGS = [dict(same_baseline=False, nS=200, nB=2000),
            dict(same_baseline=False, nS=2000, nB=20000),
            dict(same_baseline=False, nS=20000, nB=200000),
            dict(same_baseline=True, nS=200, nB=2000),
            dict(same_baseline=True, nS=200, nB=20000),
            dict(same_baseline=True, nS=200, nB=200000)]


def replications(setting, R):
    return R // 5 if setting["nB"] >= 200000 else R


def one_rep(same_baseline, nS, nB, rng):
    Sigma = ar_cov(P)
    beta = np.array([(-1) ** j for j in range(P)], float) / np.sqrt(P)
    ZS, tS, dS = gen_cohort(nS, beta, Sigma, 0.0, 1.0, 1.5, rng, 0.3)
    aB, kB = (1.0, 1.5) if same_baseline else (0.6, 1.1)
    ZB, tB, dB = gen_cohort(nB, beta, Sigma, 0.25, aB, kB, rng, 0.3)
    S, B = Stratum(tS, dS, ZS), Stratum(tB, dB, ZB)
    naive = root_aux(B, breslow_target(S, beta, breslow_index(S, B.t)), beta)
    pl = fit_cox(B)[0]
    out = {f"naive{j + 1}": naive[j] - beta[j] for j in range(P)}       # estimation errors
    out.update({f"pl{j + 1}": pl[j] - beta[j] for j in range(P)})
    return out


def run(index, R):
    st = SETTINGS[index]
    n = replications(st, R)
    fname = os.path.join(RESULTS, f"sim_baseline_{index}.csv")
    if os.path.exists(fname) and len(pd.read_csv(fname)) >= n:
        print(f"[sim_baseline] setting {index} already done", flush=True)
        return
    rng = np.random.default_rng(SEED + 1000 * index)
    t0, rows = time.time(), []
    for r in range(n):
        o = one_rep(rng=rng, **st)
        o.update(st); o["rep"] = r
        rows.append(o)
    pd.DataFrame(rows).to_csv(fname, index=False)
    print(f"[sim_baseline] setting {index} {st} done ({n} replications), elapsed {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    R = int(sys.argv[1])
    os.makedirs(RESULTS, exist_ok=True)
    for k in ([int(sys.argv[2])] if len(sys.argv) > 2 else range(len(SETTINGS))):
        run(k, R)
