"""Newton-Raphson fits of the Cox models used by EnCox, and the adaptive-ridge weights."""
import numpy as np

from .likelihood import Stratum


def _newton(fun, x0, tol=1e-9, max_iter=100):
    """Maximise concave fun(x) -> (value, grad, info) with step-halving."""
    x = x0.copy()
    val, g, H = fun(x)
    for _ in range(max_iter):
        try:
            step = np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            step = np.linalg.lstsq(H, g, rcond=None)[0]
        s = 1.0
        for _ in range(30):
            xn = x + s * step
            vn, gn, Hn = fun(xn)
            if np.isfinite(vn) and vn >= val - 1e-12:
                break
            s *= 0.5
        converged = abs(vn - val) < tol * (1 + abs(val))
        x, val, g, H = xn, vn, gn, Hn
        if converged:
            break
    return x, val, H


def fit_cox(st, b0=None):
    """Cox model for a single stratum. Returns the estimate and the observed information."""
    p = st.p
    b0 = np.zeros(p) if b0 is None else b0
    b, val, H = _newton(st.stats, b0)
    return b, H


def fit_pooled(strata, b0=None):
    """Stratified pooled Cox (gamma = 0): maximise sum_s l_s(beta)."""
    p = strata[0].p
    b0 = np.zeros(p) if b0 is None else b0

    def fun(b):
        tot, G, H = 0.0, np.zeros(p), np.zeros((p, p))
        for st in strata:
            ll, g, I = st.stats(b)
            tot += ll; G += g; H += I
        return tot, G, H

    b, val, H = _newton(fun, b0)
    return b, H


def fit_enriched(S, B, lam, beta0=None, eta0=None, w=None):
    """
    Maximise  l_S(beta) + l_B(eta) - lam * sum_j w_j (eta_j - beta_j)^2  over (beta, eta),
    eta = beta + gamma (w = 1: ridge; adaptive weights optional).
    Returns beta, gamma, and the penalised information.
    """
    p = S.p
    beta0 = np.zeros(p) if beta0 is None else beta0
    eta0 = beta0.copy() if eta0 is None else eta0
    wv = np.ones(p) if w is None else np.asarray(w, float)
    Ip = np.diag(wv)

    def fun(x):
        b, e = x[:p], x[p:]
        llS, gS, IS = S.stats(b)
        llB, gB, IB = B.stats(e)
        diff = e - b
        val = llS + llB - lam * diff @ (wv * diff)
        g = np.concatenate([gS + 2 * lam * wv * diff, gB - 2 * lam * wv * diff])
        H = np.block([[IS + 2 * lam * Ip, -2 * lam * Ip],
                      [-2 * lam * Ip, IB + 2 * lam * Ip]])
        return val, g, H

    x, val, H = _newton(fun, np.concatenate([beta0, eta0]))
    beta, eta = x[:p], x[p:]
    return beta, eta - beta, H


def fit_enriched_shared(S, B, lam, theta0=None):
    """
    Shared-baseline variant (combined risk sets, expanded covariates):
    S rows -> (Z, 0), B rows -> (Z, Z);  penalty lam * ||gamma||^2.
    """
    p = S.p
    X = np.vstack([np.hstack([S.X, np.zeros_like(S.X)]), np.hstack([B.X, B.X])])
    st = Stratum(np.concatenate([S.t, B.t]), np.concatenate([S.d, B.d]), X)
    D = np.diag(np.r_[np.zeros(p), np.ones(p)])
    theta0 = np.zeros(2 * p) if theta0 is None else theta0

    def fun(th):
        ll, g, I = st.stats(th)
        return ll - lam * th @ D @ th, g - 2 * lam * D @ th, I + 2 * lam * D

    th, val, H = _newton(fun, theta0)
    return th[:p], th[p:], H


def adaptive_weights(betaS, IS, etaB, IB):
    """
    Adaptive-ridge weights of Eq. (5) of the paper: w_j proportional to
    1 / E_hat[gamma_j^2] = 1/(gamma_hat_j^2 + se_j^2), normalised to mean one
    (so the lambda grid is comparable with the ridge penalty).
    Motivation: for a scalar normal-means ridge problem the MSE-optimal penalty is
    proportional to 1/gamma_j^2; coordinates with large estimated heterogeneity are shrunk less.
    """
    g = etaB - betaS
    se2 = np.diag(np.linalg.inv(IS) + np.linalg.inv(IB))
    w = 1.0 / (g ** 2 + se2)
    return w / w.mean()
