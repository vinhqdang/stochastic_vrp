"""Volume law of the semi-synthetic study S2 (SIM_SPEC sections 2 and 3).

Day state D in {L, M, H}, uniform.  Given D, the area levels l_a in {L, M, H} are independent with

    P(l_a = D | D) = 1/3 + 2 rho / 3,    P(l_a = other | D) = (1 - rho) / 3,

so the marginal of every l_a is uniform for every rho.  Area counts are X_a = mu_a * m(l_a) with multipliers
m(L) = 1 - c, m(M) = 1, m(H) = 1 + c; hence E X_a = mu_a for every (c, rho) (mu_a: the LaDe training mean of X_a for the
instance).  Visiting a task of area a reveals l_a, and with it X_a.

Two representations, one law:
  * full_table: the 3^(m+1) rows (D, l_1..l_m) with exact probabilities (SIM_SPEC section 2).
  * merged_table: the same law on the 3^m distinct level vectors l, with P(l) = sum_D P(D, l).  D never enters a volume,
    a cost or a belief about another quantity, so every decision value is identical on the two tables; merging only
    removes rows that carry the same X vector.  Zero-probability rows (possible only at rho = 1) are dropped, so every
    row of the merged table has positive weight.  The DP solver reads the merged table.  Tests check the equality of
    expectations between the two representations.

Pooled correlation: X_a and X_b have Pearson correlation rho^2 under this law (the level correlation of +-1/0 levels is
rho^2 because E[s | D] = +-rho).  The calibration in run_seq_s2 therefore fits rho = sqrt(mean pairwise correlation).

Capacity (SIM_SPEC section 3): Q = q-quantile of the courier's total route load under the law, rounded up to a whole
parcel.  The total route load of a courier is sum_j v_j with v_j = 1 + X_a / n_a for a known area a and v_j = 1 for an
unknown area.  The q-quantile of a discrete law is the smallest support value x with P(L <= x) >= q (tolerance 1e-12).
"""

from __future__ import annotations

import itertools
import math

import numpy as np

LEVELS = ("L", "M", "H")
LEVEL_INDEX = {"L": 0, "M": 1, "H": 2}


def multipliers(c):
    if not (0.0 <= c < 1.0):
        raise ValueError("spread c must lie in [0, 1) so that every level is positive")
    return np.array([1.0 - c, 1.0, 1.0 + c])


def level_probability(level_given_day, day, rho):
    """P(l_a = level | D = day) for one area."""
    return 1.0 / 3.0 + 2.0 * rho / 3.0 if level_given_day == day else (1.0 - rho) / 3.0


def _check(mu, rho):
    mu = np.asarray(mu, dtype=float).ravel()
    if mu.size < 1:
        raise ValueError("at least one area is needed")
    if not (0.0 <= rho <= 1.0):
        raise ValueError("rho must lie in [0, 1]")
    if np.any(mu < 0):
        raise ValueError("area means must be non-negative")
    return mu


def full_table(mu, c, rho):
    """Rows (D, l_1..l_m) with exact probabilities.

    Returns (days, levels, prob, X): days (R,) int 0..2; levels (R, m) int 0..2; prob (R,) summing to 1;
    X (R, m) with X[r, a] = mu_a * m(l_a).
    """
    mu = _check(mu, rho)
    m = mu.size
    mult = multipliers(c)
    days, levels, prob = [], [], []
    for d in range(3):
        for ell in itertools.product(range(3), repeat=m):
            p = (1.0 / 3.0)
            for lev in ell:
                p *= level_probability(lev, d, rho)
            days.append(d)
            levels.append(ell)
            prob.append(p)
    levels = np.asarray(levels, dtype=int).reshape(len(prob), m)
    X = mu[None, :] * mult[levels]
    return np.asarray(days, dtype=int), levels, np.asarray(prob, dtype=float), X


def merged_table(mu, c, rho):
    """Distinct level vectors with P(l) = sum over D, positive probabilities only.

    Returns (levels, prob, X): levels (R', m) int, prob (R',) summing to 1, X (R', m).
    """
    mu = _check(mu, rho)
    m = mu.size
    mult = multipliers(c)
    all_levels = list(itertools.product(range(3), repeat=m))
    prob = {ell: 0.0 for ell in all_levels}
    days, levels, p_full, _ = full_table(mu, c, rho)
    for r in range(len(p_full)):
        prob[tuple(int(x) for x in levels[r])] += float(p_full[r])
    keep = [ell for ell in all_levels if prob[ell] > 0.0]
    lv = np.asarray(keep, dtype=int).reshape(len(keep), m)
    p = np.asarray([prob[ell] for ell in keep], dtype=float)
    X = mu[None, :] * mult[lv]
    return lv, p, X


def total_load(aois, n_area, X):
    """Per-row total route load sum_j v_j for a list of task areas (column index or None) and the instance counts.

    aois: sequence of column indices into X (known areas) or None (unknown area, volume 1); n_area: per column count.
    """
    X = np.asarray(X, dtype=float)
    load = np.zeros(X.shape[0])
    for a in aois:
        if a is None:
            load += 1.0
        else:
            load += 1.0 + X[:, a] / float(n_area[a])
    return load


def capacity_quantile(loads, prob, q):
    """Q = ceil of the smallest support value x with P(L <= x) >= q, for a discrete law (rows may repeat values)."""
    if not (0.0 < q < 1.0):
        raise ValueError("q must lie in (0, 1)")
    loads = np.asarray(loads, dtype=float)
    prob = np.asarray(prob, dtype=float)
    order = np.argsort(loads, kind="stable")
    cum = 0.0
    value = None
    i = 0
    while i < len(order):
        x = loads[order[i]]
        j = i
        while j < len(order) and loads[order[j]] == x:
            cum += prob[order[j]]
            j += 1
        if cum >= q - 1e-12:
            value = float(x)
            break
        i = j
    if value is None:
        value = float(loads.max())
    return float(math.ceil(value - 1e-12))


def s2_table_and_capacity(mu, aois, n_area, c, rho, q):
    """Convenience: merged table, its X matrix and the capacity Q for one instance.

    Returns (weights, X, Q) with X the (R', m) matrix of area counts, weights the probabilities.
    """
    levels, weights, X = merged_table(mu, c, rho)
    loads = total_load(aois, n_area, X)
    Q = capacity_quantile(loads, weights, q)
    return weights, X, Q


# ----- Spike law of study S2b (SIM_SPEC section 8) ------------------------------------------------------------------
# Day state D in {normal, spike} with P(spike) = p.  Given D, area levels l_a in {base, spike} are independent with
#     s1 = P(spike area | spike day) = p + rho (1 - p),   s0 = P(spike area | normal day) = p (1 - s1) / (1 - p) = p (1 - rho),
# so every area is a spike with probability p for every rho, and two areas' spike indicators have correlation rho^2.
# X_a = mu_a * K (spike) or mu_a * b (base), with b = (1 - p K) / (1 - p), so E X_a = mu_a.  K is fixed by the target
# coefficient of variation of X_a / mu_a:  Var = p (1 - p) (K - b)^2 = p (K - 1)^2 / (1 - p), hence
#     CV = sqrt(p / (1 - p)) (K - 1),   K = 1 + CV sqrt((1 - p) / p).
# Levels are coded 0 = base, 1 = spike.

SPIKE_P = 0.04


def spike_multipliers(p, cv):
    """(K, b) for spike probability p and target coefficient of variation cv of X_a / mu_a.  Raises if b < 0."""
    if not (0.0 < p < 1.0):
        raise ValueError("spike probability p must lie in (0, 1)")
    if not (cv > 0.0):
        raise ValueError("target CV must be positive")
    K = 1.0 + cv * math.sqrt((1.0 - p) / p)
    b = (1.0 - p * K) / (1.0 - p)
    if b < 0.0:
        raise ValueError(f"base multiplier b = {b:.6g} < 0 for CV {cv}: the spike law cannot reach this spread")
    return K, b


def spike_level_probability(level_is_spike, day_is_spike, rho, p=SPIKE_P):
    """P(area is a spike | day) under the spike law (SIM_SPEC section 8)."""
    if not (0.0 <= rho <= 1.0):
        raise ValueError("rho must lie in [0, 1]")
    s1 = p + rho * (1.0 - p)
    s0 = p * (1.0 - s1) / (1.0 - p)
    s = s1 if day_is_spike else s0
    return s if level_is_spike else 1.0 - s


def spike_full_table(mu, cv, rho, p=SPIKE_P):
    """Rows (D, l_1..l_m) with exact probabilities under the spike law.

    Returns (days, levels, prob, X): days (R,) int {0 normal, 1 spike}; levels (R, m) int {0 base, 1 spike}; prob (R,)
    summing to 1; X (R, m) with X[r, a] = mu_a * (K if spike else b).
    """
    mu = _check(mu, rho)
    m = mu.size
    K, b = spike_multipliers(p, cv)
    days, levels, prob = [], [], []
    for d in range(2):
        p_day = p if d == 1 else 1.0 - p
        for ell in itertools.product(range(2), repeat=m):
            pr = p_day
            for lev in ell:
                pr *= spike_level_probability(lev == 1, d == 1, rho, p)
            days.append(d)
            levels.append(ell)
            prob.append(pr)
    levels = np.asarray(levels, dtype=int).reshape(len(prob), m)
    mult = np.array([b, K])
    X = mu[None, :] * mult[levels]
    return np.asarray(days, dtype=int), levels, np.asarray(prob, dtype=float), X


def spike_merged_table(mu, cv, rho, p=SPIKE_P):
    """Distinct level vectors under the spike law, merged over D, with positive probabilities only.

    Returns (levels, prob, X): levels (R', m) int {0 base, 1 spike}, prob (R',) summing to 1, X (R', m).
    """
    mu = _check(mu, rho)
    m = mu.size
    K, b = spike_multipliers(p, cv)
    days, levels, p_full, _ = spike_full_table(mu, cv, rho, p)
    all_levels = list(itertools.product(range(2), repeat=m))
    prob = {ell: 0.0 for ell in all_levels}
    for r in range(len(p_full)):
        prob[tuple(int(x) for x in levels[r])] += float(p_full[r])
    keep = [ell for ell in all_levels if prob[ell] > 0.0]
    lv = np.asarray(keep, dtype=int).reshape(len(keep), m)
    pr = np.asarray([prob[ell] for ell in keep], dtype=float)
    X = mu[None, :] * np.array([b, K])[lv]
    return lv, pr, X


def spike_s2b_table_and_capacity(mu, aois, n_area, cv, rho, q, p=SPIKE_P):
    """Study S2b: merged spike-law table, its X matrix and the capacity Q (same rule as s2_table_and_capacity)."""
    levels, weights, X = spike_merged_table(mu, cv, rho, p)
    loads = total_load(aois, n_area, X)
    Q = capacity_quantile(loads, weights, q)
    return weights, X, Q
