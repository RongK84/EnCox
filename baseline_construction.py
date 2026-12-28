"""
The construction of Section 2.2 of the paper, used only as a comparison in the simulations.

The Breslow estimator of the target cohort, Lambda_S(t; beta), serves as the compensator for both
cohorts. The estimating function of the auxiliary cohort is then

    U~_B(eta; beta) = sum_{i in B} Z_i { delta_i - exp(Z_i' eta) Lambda_S(X_i; beta) },

and the estimating function of the target cohort reduces to the partial-likelihood score U_S(beta).
The joint estimator with penalty lam solves

    U_S(beta) + U~_B(beta + gamma; beta) = 0   and   U~_B(beta + gamma; beta) - 2 lam gamma = 0.

EnCox does not use any of this: it keeps the baseline hazard of each cohort in its own risk sets.
"""
import numpy as np
from scipy import optimize


def breslow_index(S, x):
    """Positions of the times x in the sorted times of the target cohort S (for breslow_target)."""
    return np.searchsorted(S.t, x, side="right") - 1


def breslow_target(S, b, idx):
    """Breslow estimator of the target cohort at coefficient b, evaluated at the times that
    breslow_index mapped to idx (zero before the first observed time)."""
    w = np.exp(S.X @ b)
    S0 = np.cumsum(w[::-1])[::-1][S.first]
    cum = np.cumsum(np.where(S.d > 0, 1.0 / S0, 0.0))
    return np.where(idx >= 0, cum[np.maximum(idx, 0)], 0.0)


def score_aux(B, eta, Lam):
    """U~_B(eta; beta), given Lam_i = Lambda_S(X_i; beta) for the auxiliary subjects."""
    return B.X.T @ (B.d - np.exp(B.X @ eta) * Lam)


def root_aux(B, Lam, eta0, tol=1e-10, max_iter=100):
    """Root of U~_B(eta; beta) = 0 for fixed Lam. The function is the gradient of the concave
    function sum_i { delta_i Z_i' eta - exp(Z_i' eta) Lam_i }, maximised by Newton with step-halving."""
    f = lambda e: float(B.d @ (B.X @ e) - np.exp(B.X @ e) @ Lam)
    eta = eta0.copy()
    for _ in range(max_iter):
        mu = np.exp(B.X @ eta) * Lam
        g = B.X.T @ (B.d - mu)
        if np.max(np.abs(g)) / B.n < tol:
            break
        H = (B.X * mu[:, None]).T @ B.X
        step = np.linalg.solve(H, g)
        s, f0 = 1.0, f(eta)
        while f(eta + s * step) < f0 and s > 1e-8:
            s /= 2
        eta = eta + s * step
    return eta


def joint_path(S, B, grid, bS, eB):
    """Joint estimator of Section 2.2 for every lam in grid (increasing) and for lam = inf.

    Solved with scipy.optimize.root (hybr), warm-started along the grid from the solution at lam = 0,
    which is beta = bS (the small-cohort estimate) and eta = the root of U~_B(eta; bS) = 0.
    Returns the list of beta estimates (len(grid) + 1) and the number of solves that did not converge.
    """
    p, n = S.p, S.n + B.n
    idx = breslow_index(S, B.t)

    def F(x, lam):
        b, g = x[:p], x[p:]
        UB = score_aux(B, b + g, breslow_target(S, b, idx))
        return np.r_[S.stats(b, need_hess=False)[1] + UB, UB - 2 * lam * g] / n

    def F_inf(b):
        return (S.stats(b, need_hess=False)[1] + score_aux(B, b, breslow_target(S, b, idx))) / n

    x = np.r_[bS, root_aux(B, breslow_target(S, bS, idx), eB) - bS]
    betas, fails = [], 0
    for lam in grid:
        try:
            sol = optimize.root(F, x, args=(lam,), method="hybr", tol=1e-10)
            ok, x = bool(sol.success), sol.x
        except Exception:
            ok = False
        fails += int(not ok)
        betas.append(x[:p].copy())
    try:
        sol = optimize.root(F_inf, x[:p], method="hybr", tol=1e-10)
        ok, b_inf = bool(sol.success), sol.x
    except Exception:
        ok, b_inf = False, x[:p].copy()
    fails += int(not ok)
    betas.append(b_inf)
    return betas, fails
