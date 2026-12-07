"""Scenario generation for trip pickups (PROJECT.md section 10).

A scenario is a vector of pickup counts over the courier's AOI universe (index 0 = station, last
index = the "other" bucket).  For one trip and one arm:

1. total T_s from the arm's weighted distribution (inverse CDF at the uniform u_s);
2. T_s' = max(T_s, B) with B the pending booked count (booked AOIs are fixed, so the scenario
   total cannot be below what is already booked: documented floor);
3. the remaining T_s' - B parcels are allocated multinomially over the courier's training AOI
   frequencies plus an "other" bucket of mass ``p_other`` (Good-Turing missing mass: share of
   training pickups at AOIs seen exactly once).  The "other" parcels sit at the centroid of the
   courier's pickup AOIs and, being off-plan, are placed by cheapest insertion at execution.

Common random numbers: ``u_total`` (stratified, one per scenario) and the allocation matrix ``U``
(S x Jmax) depend only on the trip seed, never on the arm; every arm applies its own inverse CDF /
total to the SAME draws.
"""
from __future__ import annotations

import numpy as np


def trip_seed(base: int, courier_id: int, day_idx: int, k: int) -> int:
    return int((base * 1_000_003 + courier_id * 10_007 + day_idx * 101 + k) % (2 ** 31 - 1))


def draw_common(seed: int, n_scen: int, jmax: int):
    """(u_total (S,), U (S, jmax)): shared by all arms of one trip."""
    rng = np.random.default_rng(seed)
    u = (rng.permutation(n_scen) + rng.random(n_scen)) / n_scen      # stratified
    U = rng.random((n_scen, max(jmax, 1)))
    return u, U


def inverse_cdf(values, weights, u) -> np.ndarray:
    """Quantile function of the weighted empirical distribution evaluated at ``u``."""
    v = np.asarray(values, float)
    w = np.asarray(weights, float)
    o = np.argsort(v, kind="stable")
    cw = np.cumsum(w[o])
    cw /= cw[-1]
    i = np.minimum(np.searchsorted(cw, np.asarray(u) - 1e-12, side="left"), len(v) - 1)
    return v[o][i]


def allocate(totals, booked: np.ndarray, prob: np.ndarray, U: np.ndarray) -> np.ndarray:
    """Pickup count matrix (S, N): booked (fixed) + multinomial allocation of the remainder.

    ``prob`` sums to 1 over the N universe positions (position 0 = station has mass 0)."""
    S, N = len(totals), len(prob)
    B = int(booked.sum())
    rem = np.maximum(np.asarray(totals, int) - B, 0)
    cum = np.cumsum(prob)
    cum[-1] = 1.0
    idx = np.searchsorted(cum, U, side="right")                   # (S, J), AOI of parcel j
    idx = np.minimum(idx, N - 1)
    J = U.shape[1]
    rem = np.minimum(rem, J)
    mask = np.arange(J)[None, :] < rem[:, None]
    flat = (np.arange(S)[:, None] * N + idx)[mask]
    P = np.bincount(flat, minlength=S * N).reshape(S, N).astype(np.int64)
    return P + booked[None, :].astype(np.int64)


def point_allocation(total: int, booked: np.ndarray, prob: np.ndarray) -> np.ndarray:
    """Deterministic scenario: largest-remainder rounding of (total - B) * prob, plus booked."""
    rem = max(int(total) - int(booked.sum()), 0)
    x = rem * prob
    f = np.floor(x).astype(np.int64)
    left = rem - int(f.sum())
    if left > 0:
        order = np.argsort(-(x - f), kind="stable")[:left]
        f[order] += 1
    return f + booked.astype(np.int64)
