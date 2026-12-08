"""D3: fitted training generator from history paths (EXPERIMENT_D.md section 4).

The operator's model, fitted from history paths only:
- per-stop mean and coefficient of variation (CV) of d and p, method of moments (ddof=1),
  CV clipped to [0.05, 2]; a column with mean 0 is a constant-zero column;
- gamma marginals with these moments (shape 1/CV^2, scale mean * CV^2);
- a Gaussian copula whose 2m x 2m correlation is the Ledoit-Wolf covariance of the normal
  scores (rank -> Phi^-1(rank/(n+1)), average ties), converted to a correlation.

Column order everywhere: the m delivery columns first, then the m pickup columns.
Summaries rho_d, rho_p (mean off-diagonal entries of the d and p blocks) and rho_pd (mean
of the full d-by-p cross block) are over the non-constant columns only.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.stats as st
from sklearn.covariance import LedoitWolf

from ..expa.paths import Paths

CV_MIN = 0.05
CV_MAX = 2.0
U_EPS = 1e-12
JITTER0 = 1e-10
JITTER_TRIES = 12


def cholesky_with_jitter(C: np.ndarray) -> np.ndarray:
    """Lower Cholesky factor. If C is not positive definite, add jitter 1e-10, then grow it
    by a factor of 10 per try, until the factorisation succeeds."""
    C = np.asarray(C, dtype=float)
    n = C.shape[0]
    try:
        return np.linalg.cholesky(C)
    except np.linalg.LinAlgError:
        pass
    jit = JITTER0
    for _ in range(JITTER_TRIES):
        try:
            return np.linalg.cholesky(C + jit * np.eye(n))
        except np.linalg.LinAlgError:
            jit *= 10.0
    raise np.linalg.LinAlgError("correlation matrix not factorisable after jitter")


def _offdiag_mean(M: np.ndarray) -> float:
    k = M.shape[0]
    if k < 2:
        return float("nan")
    return float((M.sum() - np.trace(M)) / (k * (k - 1)))


@dataclass
class FittedGenerator:
    m: int
    means: np.ndarray    # (2m,) d columns then p columns
    cvs: np.ndarray      # (2m,), 0 for constant-zero columns
    corr: np.ndarray     # (2m, 2m) correlation of the normal scores (Ledoit-Wolf)
    active: np.ndarray   # (2m,) bool, mean > 0
    rho_d: float
    rho_p: float
    rho_pd: float
    n_hist: int

    @classmethod
    def fit(cls, hist: Paths) -> "FittedGenerator":
        d = np.asarray(hist.d, dtype=float)
        p = np.asarray(hist.p, dtype=float)
        if d.shape != p.shape or d.ndim != 2:
            raise ValueError("hist.d and hist.p must have the same (n, m) shape")
        n, m = d.shape
        if n < 3:
            raise ValueError("need at least 3 history paths")
        X = np.hstack([d, p])
        k = 2 * m

        means = X.mean(axis=0)
        active = means > 0
        sd = X.std(axis=0, ddof=1)
        cvs = np.zeros(k)
        cvs[active] = np.clip(sd[active] / means[active], CV_MIN, CV_MAX)

        corr = np.eye(k)
        act_idx = np.flatnonzero(active)
        if act_idx.size >= 2:
            ranks = _average_ranks(X[:, act_idx])
            scores = st.norm.ppf(ranks / (n + 1.0))
            cov = LedoitWolf().fit(scores).covariance_
            dsd = np.sqrt(np.diag(cov))
            good = dsd > 1e-12
            ca = np.eye(act_idx.size)
            gi = np.flatnonzero(good)
            ca[np.ix_(gi, gi)] = cov[np.ix_(gi, gi)] / np.outer(dsd[gi], dsd[gi])
            corr[np.ix_(act_idx, act_idx)] = ca

        d_act = np.flatnonzero(active[:m])
        p_act = np.flatnonzero(active[m:]) + m
        rho_d = _offdiag_mean(corr[np.ix_(d_act, d_act)])
        rho_p = _offdiag_mean(corr[np.ix_(p_act, p_act)])
        if d_act.size and p_act.size:
            rho_pd = float(corr[np.ix_(d_act, p_act)].mean())
        else:
            rho_pd = float("nan")

        return cls(m=m, means=means, cvs=cvs, corr=corr, active=active,
                   rho_d=rho_d, rho_p=rho_p, rho_pd=rho_pd, n_hist=n)

    def sample(self, N: int, seed: int) -> Paths:
        """N paths from the fitted generator, route order."""
        m, k = self.m, 2 * self.m
        L = cholesky_with_jitter(self.corr)
        rng = np.random.default_rng(seed)
        z = rng.standard_normal((N, k)) @ L.T
        u = np.clip(st.norm.cdf(z), U_EPS, 1.0 - U_EPS)
        X = np.zeros((N, k))
        for j in np.flatnonzero(self.active):
            cv = self.cvs[j]
            shape = 1.0 / (cv * cv)
            scale = self.means[j] * cv * cv
            X[:, j] = st.gamma.ppf(u[:, j], shape, scale=scale)
        return Paths(p=np.ascontiguousarray(X[:, m:]), d=np.ascontiguousarray(X[:, :m]))


def _average_ranks(A: np.ndarray) -> np.ndarray:
    """Column-wise ranks (1-based, average ties)."""
    return np.column_stack([st.rankdata(A[:, j], method="average") for j in range(A.shape[1])])
