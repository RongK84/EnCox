"""Wald test of transportability and sandwich standard errors."""
import numpy as np
from scipy.stats import chi2


def transportability_test(betaS, IS, etaB, IB):
    """Wald test of H0: gamma = 0, the transportability of the conditional log hazard
    ratios (Corollary 2 of the paper). Returns the statistic, its degrees of freedom, the
    p-value, the unpenalised discrepancy gamma_tilde = eta_B - beta_S and its standard errors."""
    g = etaB - betaS
    V = np.linalg.inv(IS) + np.linalg.inv(IB)
    stat = float(g @ np.linalg.solve(V, g))
    p = len(g)
    se = np.sqrt(np.diag(V))
    return stat, p, float(chi2.sf(stat, p)), g, se


def sandwich_se(H_pen, S, B, beta, gamma):
    """Penalised-likelihood sandwich SE: H^{-1} I H^{-1} (Gray, 1992)."""
    p = S.p
    _, _, IS = S.stats(beta)
    _, _, IB = B.stats(beta + gamma)
    I = np.block([[IS, np.zeros((p, p))], [np.zeros((p, p)), IB]])
    # map from (beta, eta) to (beta, gamma)
    T = np.block([[np.eye(p), np.zeros((p, p))], [-np.eye(p), np.eye(p)]])
    Hinv = np.linalg.inv(H_pen)
    V = T @ Hinv @ I @ Hinv @ T.T
    return np.sqrt(np.diag(V))
