"""Sensitivity helpers for the S1 map (SEQ_MODEL.md section 6, exploratory; not a gate).

spread_prior(X, lam): X' = max(0, Xbar + lam (X - Xbar)), column-wise, Xbar the column mean over the training rows.
  * lam = 1 reproduces X up to floating-point rounding of Xbar + (X - Xbar); equal X always give equal X', and for
    lam > 0 distinct X give distinct X' before clipping, so the exact-equality partition of rows (seq_dp `split`,
    `rows_of`) is unchanged by the transform except that rows clipped to 0 merge with each other.
  * Values become non-integer.  The DP's exact-equality groups use float keys; that is correct here.

spread_instance(inst, lam): a copy of the Instance whose prior is X'.  Everything else (capacity, tasks, areas, n_area,
positions, windows) is unchanged.

sums_of_prior(prior): (sum of entries, number of entries) for a prior matrix; used for the mean X' / mean X ratio.
"""

from __future__ import annotations

import dataclasses

import numpy as np


def spread_prior(prior, lam):
    X = np.asarray(prior, dtype=float)
    if X.ndim != 2:
        raise ValueError("prior must be a 2-D array (rows = training days, columns = areas)")
    if X.shape[1] == 0 or X.shape[0] == 0:
        return X.copy()
    if lam <= 0:
        raise ValueError("lam must be positive")
    mean = X.mean(axis=0, keepdims=True)
    return np.maximum(0.0, mean + lam * (X - mean))


def spread_instance(inst, lam):
    """Copy of `inst` with prior replaced by X' = max(0, Xbar + lam (X - Xbar))."""
    return dataclasses.replace(inst, prior=spread_prior(inst.prior, lam))


def sums_of_prior(prior):
    X = np.asarray(prior, dtype=float)
    return float(X.sum()), int(X.size)
