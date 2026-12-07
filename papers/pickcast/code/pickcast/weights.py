"""Conditional-distribution arms: weighted empirical distributions of a courier-day total.

All ``*_weights`` functions return a dense (m, n) matrix, one row of non-negative weights
summing to 1 per query, over the n training targets ``y_train``.
"""
from __future__ import annotations

import numpy as np


def pinball(y, z, q: float) -> np.ndarray:
    d = np.asarray(y, float) - np.asarray(z, float)
    return np.maximum(q * d, (q - 1.0) * d)


def weighted_quantile(values, weights, q: float) -> float:
    """Smallest support value v with cumulative weight >= q (the pinball minimiser)."""
    v = np.asarray(values, float)
    w = np.asarray(weights, float)
    o = np.argsort(v, kind="stable")
    cw = np.cumsum(w[o]) / w.sum()
    i = min(int(np.searchsorted(cw, q - 1e-12, side="left")), len(v) - 1)
    return float(v[o][i])


def quantile_matrix(y_train, W: np.ndarray, q: float) -> np.ndarray:
    """Row-wise weighted quantile for a weight matrix."""
    y = np.asarray(y_train, float)
    o = np.argsort(y, kind="stable")
    cw = np.cumsum(W[:, o], axis=1)
    cw /= cw[:, -1:]
    idx = np.minimum((cw >= q - 1e-12).argmax(axis=1), len(y) - 1)
    return y[o][idx]


def uniform_quantile(y_pool, q: float) -> float:
    return weighted_quantile(y_pool, np.ones(len(y_pool)), q)


def standardise(Xtr: np.ndarray, Xq: np.ndarray):
    mu, sd = Xtr.mean(0), Xtr.std(0)
    sd = np.where(sd == 0, 1.0, sd)
    return (Xtr - mu) / sd, (Xq - mu) / sd


def knn_weights(Xtr, Xq, k: int) -> np.ndarray:
    """Uniform weight 1/k on the k nearest training rows (standardised Euclidean)."""
    A, B = standardise(np.asarray(Xtr, float), np.asarray(Xq, float))
    k = min(k, len(A))
    d2 = (B ** 2).sum(1)[:, None] - 2 * B @ A.T + (A ** 2).sum(1)[None, :]
    nn = np.argpartition(d2, k - 1, axis=1)[:, :k]
    W = np.zeros((len(B), len(A)))
    np.put_along_axis(W, nn, 1.0 / k, axis=1)
    return W


def rf_weights(forest, Xtr, Xq) -> np.ndarray:
    """Bertsimas-Kallus leaf co-occurrence weights: mean over trees of 1[i in leaf(x)] / |leaf|."""
    Ltr, Lq = forest.apply(np.asarray(Xtr, float)), forest.apply(np.asarray(Xq, float))
    W = np.zeros((len(Lq), len(Ltr)))
    for t in range(Ltr.shape[1]):
        same = Lq[:, t][:, None] == Ltr[:, t][None, :]
        W += same / same.sum(1, keepdims=True)
    return W / Ltr.shape[1]


def gb_quantiles(point_pred, residuals, q: float) -> np.ndarray:
    """Point forecast plus the empirical residual quantile, clipped at 0."""
    r = float(weighted_quantile(residuals, np.ones(len(residuals)), q))
    return np.maximum(np.asarray(point_pred, float) + r, 0.0)


def rf_weights_sparse(forest, Xtr, Xq):
    """Same weights as ``rf_weights`` as a scipy CSR matrix (m, n): no dense (m, n) arrays."""
    from scipy import sparse
    Ltr, Lq = forest.apply(np.asarray(Xtr, float)), forest.apply(np.asarray(Xq, float))
    n, m, T = Ltr.shape[0], Lq.shape[0], Ltr.shape[1]
    W = None
    ar_n, ar_m = np.arange(n), np.arange(m)
    for t in range(T):
        leaves, inv, cnt = np.unique(Ltr[:, t], return_inverse=True, return_counts=True)
        A = sparse.csr_matrix((1.0 / cnt[inv], (inv, ar_n)), shape=(len(leaves), n))
        pos = np.searchsorted(leaves, Lq[:, t])
        Qm = sparse.csr_matrix((np.ones(m), (ar_m, pos)), shape=(m, len(leaves)))
        W = Qm @ A if W is None else W + Qm @ A
    return (W / T).tocsr()


def sparse_row(W, i):
    """(indices, weights) of row i of a CSR weight matrix."""
    a, b = W.indptr[i], W.indptr[i + 1]
    return W.indices[a:b], W.data[a:b]
