"""
Condition of Proposition 3 for the prediction loss of the simulation study (quoted in Section 5.2).

Proposition 3 holds for a loss (d - h)' Q (d - h) if rho = tr(Q A^-1) / lambda_max(Q A^-1) > 2, and
the James-Stein shrinker with constant c dominates the small-cohort estimator if 0 < c < 2 (rho - 2).
Here A is the limiting information of the target cohort per subject. For the information metric
Q = A and rho = p. This script computes rho for the prediction loss Q = Sigma_Z in the design of
Section 5: A is the information of one large simulated target cohort (one million subjects) at
beta_0, divided by its size. The simulations use c = p - 2.

Usage: python stein_rho.py        (writes results/stein_rho.json; seed 88)
"""
import json
import os

import numpy as np

from encox import Stratum
from paths import RESULTS
from simulation import ar_cov, gen_cohort

SEED, N = 88, 1_000_000
DIMS = [2, 5, 10, 20]


def main():
    rng = np.random.default_rng(SEED)
    out = {"n": N, "seed": SEED, "rho": {}, "covered": {}}
    for d in DIMS:
        Sigma = ar_cov(d)
        beta = np.array([(-1) ** j for j in range(d)], float) / np.sqrt(d)
        Z, t, ev = gen_cohort(N, beta, Sigma, 0.0, 1.0, 1.5, rng, 0.3)
        A = Stratum(t, ev, Z).stats(beta)[2] / N
        eig = np.linalg.eigvals(Sigma @ np.linalg.inv(A)).real
        rho = float(eig.sum() / eig.max())
        out["rho"][str(d)] = rho
        out["covered"][str(d)] = bool(0 < d - 2 < 2 * (rho - 2))     # c = p - 2 allowed
        print(f"p = {d:2d}: rho = {rho:.3f}, 2(rho - 2) = {2 * (rho - 2):.3f}, c = p - 2 = {d - 2}, "
              f"covered: {out['covered'][str(d)]}", flush=True)
    os.makedirs(RESULTS, exist_ok=True)
    with open(os.path.join(RESULTS, "stein_rho.json"), "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
