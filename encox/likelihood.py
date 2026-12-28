"""Breslow log partial likelihood of one stratum (cohort)."""
import numpy as np


class Stratum:
    """Pre-sorted data for one stratum (sorted by time, ascending)."""

    def __init__(self, time, event, X):
        order = np.argsort(time, kind="mergesort")
        self.t = np.asarray(time, float)[order]
        self.d = np.asarray(event, float)[order]
        self.X = np.asarray(X, float)[order]
        self.n, self.p = self.X.shape
        # first / last index of each tie group (sorted ascending)
        self.first = np.searchsorted(self.t, self.t, side="left")
        self.last = np.searchsorted(self.t, self.t, side="right") - 1
        self.ev = np.where(self.d > 0)[0]

    def stats(self, b, need_hess=True):
        """Return log-lik, gradient, observed information at coefficient b."""
        X, d = self.X, self.d
        eta = X @ b
        c = eta.max()
        w = np.exp(eta - c)
        S0r = np.cumsum(w[::-1])[::-1]
        S1r = np.cumsum((w[:, None] * X)[::-1], axis=0)[::-1]
        ev = self.ev
        f = self.first[ev]
        S0 = S0r[f]
        m = S1r[f] / S0[:, None]
        ll = np.sum(eta[ev] - c - np.log(S0))
        g = np.sum(X[ev] - m, axis=0)
        if not need_hess:
            return ll, g, None
        # sum_i d_i S2_i/S0_i = X' diag(w * cumhaz) X, cumhaz_j = sum_{i: t_i <= t_j} d_i/S0_i
        inc = np.zeros(self.n)
        inc[ev] = 1.0 / S0
        cum = np.cumsum(inc)[self.last]
        A = X.T @ ((w * cum)[:, None] * X)
        info = A - m.T @ m
        return ll, g, info

    def loglik(self, b):
        return self.stats(b, need_hess=False)[0]

    def subset(self, mask):
        """New stratum from a boolean mask over the *sorted* rows."""
        return Stratum(self.t[mask], self.d[mask], self.X[mask])

    def breslow(self, b):
        """Breslow cumulative baseline hazard: returns (event times, cumhaz)."""
        eta = self.X @ b
        w = np.exp(eta)
        S0r = np.cumsum(w[::-1])[::-1]
        ev = self.ev
        ut, idx = np.unique(self.t[ev], return_index=True)
        dN = np.array([np.sum(self.t[ev] == u) for u in ut])
        S0 = S0r[self.first[ev][idx]]
        return ut, np.cumsum(dN / S0)
