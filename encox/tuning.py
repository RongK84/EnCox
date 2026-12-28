"""Choice of the tuning parameter lambda: focused cross-validation and the plug-in rule."""
import numpy as np

from .fitting import fit_enriched, fit_pooled


def default_grid(nS, nB, k):
    """Log-spaced lambda grid on the total-log-likelihood scale.
    The paper uses k = 18 in the simulations and in the nested cross-validation,
    and k = 30 for the full-data fits."""
    return np.logspace(-2, np.log10(50.0 * (nS + nB)), k)


def cv_lambda(S, B, grid, K=5, rng=None, return_curve=False, w=None, repeats=1):
    """
    Focused cross-validation with the cross-validated partial likelihood of Verweij and
    van Houwelingen (1993), Eq. (9) of the paper: only target-cohort subjects are held out
    and the auxiliary cohort is always in the training set.
    CVPL(lam) = sum_k [ l_S(b_{-k}) - l_{S,-k}(b_{-k}) ], averaged over `repeats` random
    fold assignments. Returns the lambda maximising CVPL (lam = inf, i.e. stratified
    pooling, is also a candidate).
    """
    rng = np.random.default_rng() if rng is None else rng
    cands = list(grid) + [np.inf]
    cvpl = np.zeros(len(cands))
    for _rep in range(repeats):
        cvpl += _cv_once(S, B, cands, K, rng.permutation(np.arange(S.n) % K), w)
    cvpl /= repeats
    j = int(np.argmax(cvpl))
    if return_curve:
        return cands[j], np.array(cands), cvpl
    return cands[j]


def _cv_once(S, B, cands, K, fold, w):
    cvpl = np.zeros(len(cands))
    for k in range(K):
        Str = S.subset(fold != k)
        beta, eta = None, None
        for j, lam in enumerate(cands):
            if np.isinf(lam):
                b, _ = fit_pooled([Str, B], b0=beta)
            else:
                b, gam, _ = fit_enriched(Str, B, lam, beta0=beta, eta0=eta, w=w)
                beta, eta = b, b + gam
            cvpl[j] += S.loglik(b) - Str.loglik(b)
    return cvpl


def enrichment_weight(IS, IB, lam):
    """First-order weight W on the auxiliary estimator: beta_hat ~ (I - W) beta_S + W eta_B.
    The paper (Eq. (7)), following Chen, Owen & Shi (2015), works with the weight on the
    small-cohort estimator, I - W = (I_S + M)^{-1} I_S."""
    p = IS.shape[0]
    if np.isinf(lam):
        M = IB
    else:
        M = 2 * lam * np.linalg.solve(IB + 2 * lam * np.eye(p), IB)
    return np.linalg.solve(IS + M, M)


def plugin_risk(IS, IB, gamma_hat, Sigma, lam):
    """Estimated prediction risk, Eq. (10) of the paper, with the bias-adjusted plug-in (bapi)
    of Chen, Owen & Shi (2015, Eq. (2.13))."""
    p = IS.shape[0]
    IS_inv, IB_inv = np.linalg.inv(IS), np.linalg.inv(IB)
    Vg = IS_inv + IB_inv
    Bm = np.outer(gamma_hat, gamma_hat) - Vg
    ev, U = np.linalg.eigh((Bm + Bm.T) / 2)
    Bm = (U * np.clip(ev, 0, None)) @ U.T          # positive-part debiasing
    W = enrichment_weight(IS, IB, lam)
    A = np.eye(p) - W
    V = A @ IS_inv @ A.T + W @ (IB_inv + Bm) @ W.T
    return np.trace(Sigma @ V)


def plugin_lambda(IS, IB, gamma_hat, Sigma, grid):
    """Lambda minimising the plug-in risk over the grid and lam = inf. Returns it and the risks."""
    cands = list(grid) + [np.inf]
    risks = [plugin_risk(IS, IB, gamma_hat, Sigma, l) for l in cands]
    j = int(np.argmin(risks))
    return cands[j], np.array(risks)


def focused_df(IS, IB, lam):
    """Focused degrees of freedom of Chen, Owen & Shi (2015, Theorem 2.1): df = tr(I - W),
    the trace of the first-order weight on the small-cohort estimator."""
    return float(IS.shape[0] - np.trace(enrichment_weight(IS, IB, lam)))
