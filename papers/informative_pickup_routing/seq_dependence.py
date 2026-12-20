"""Study S3 (SIM_SPEC section 10): cost of ignoring cross-area dependence, with a certified bound.

Notation.  P is a finite law of the area-count vector X (a table: rows = distinct value vectors, weights = probabilities).
Q = product of the marginals of P (rows: all combinations of each area's marginal values; weights: products of marginal
probabilities).  Both laws live on the same instance (geometry, capacity, driver fee, action set).

  pi^P  optimal DP policy under P (value V_DP);  pi^Q  optimal DP policy under Q (value V_Q).
  c(pi, x)  realised cost of a policy when the true vector is x (deterministic path, revealed values filter the row set).
  pi~^P     extension of pi^P to x outside supp P: follow pi^P while its row set is non-empty; from the first decision
            where it would be empty, follow pi^Q (its row set tracked along the same path from the start).
  V_IND = sum_{x in supp P} P(x) c(pi^Q, x)      (cost of ignoring cross-area dependence)
  D(x)  = c(pi^Q, x) - c(pi~^P, x);   osc = max D - min D over supp P u supp Q.
  Theorem (SIM_SPEC section 10):  0 <= V_IND - V_DP <= TV(P, Q) * osc.
  Lemma: 1 + chi2(P||Q) is the closed form in chi2_three_level / chi2_spike; TV <= sqrt(chi2) / 2.

Policy tie order.  choose_optimal takes the same action set as the DP and breaks ties in the order of
seq_policies.PolicyEngine.choose (visits by task index, then the return to the depot, then the hand-off of all remaining
tasks, then the area hand-offs by area index; a candidate replaces the incumbent only when strictly smaller).  seq_dp's
own dp() lists the driver first; the policy VALUE is the same under either rule (every tie is a tie of equal value), so
the policy here is the PolicyEngine order.  Its recursion value equals V_DP (tested).

Weights convention.  product_table(prior, weights=None): with weights None the input rows carry equal weights 1/R; the
output rows always carry the product-of-marginals weights (they are not equal in general, e.g. for an empirical law).
"""

from __future__ import annotations

import dataclasses
import itertools
import math
import time as timer

import numpy as np

import seq_dp as D

COST_KM = D.COST_KM
TOL = D.TOL
SPIKE_P = 0.04
PRODUCT_ROW_LIMIT = 4096


class ProductTooLarge(RuntimeError):
    """The product of the marginals has more rows than the limit (S3 skip reason 'product')."""


# ----- tables ----------------------------------------------------------------------------------------------------------
def merge_rows(prior, weights=None):
    """Identical rows (exact equality of every area value) summed.

    prior: (R, m) array; weights: (R,) nonnegative (None: equal weights 1/R).  Returns (rows, probs): rows (R', m) in
    lexicographic order of their values, probs (R',) strictly positive and summing to 1.
    """
    X = np.asarray(prior, dtype=float)
    if X.ndim != 2 or X.shape[0] == 0:
        raise ValueError("prior must be a non-empty 2-D array")
    R = X.shape[0]
    if weights is None:
        w = np.full(R, 1.0 / R)
    else:
        w = np.asarray(weights, dtype=float).ravel()
        if w.size != R or np.any(w < 0) or not (w.sum() > 0):
            raise ValueError("weights must be nonnegative, one per row, with positive total")
        w = w / w.sum()
    acc = {}
    for r in range(R):
        if w[r] == 0.0:
            continue
        key = tuple(float(v) for v in X[r])
        acc[key] = acc.get(key, 0.0) + float(w[r])
    keys = sorted(acc)
    rows = np.asarray(keys, dtype=float).reshape(len(keys), X.shape[1])
    probs = np.asarray([acc[k] for k in keys], dtype=float)
    probs = probs / probs.sum()
    return rows, probs


def product_table(prior, weights=None, max_rows=None):
    """Q = product of the marginals of the (merged) table P = (prior, weights).

    Rows: itertools.product of each area's sorted distinct values; weights: products of the marginal probabilities.
    max_rows: raise ProductTooLarge (before building anything) when the product has more rows than this.
    Returns (rows (R_Q, m), probs (R_Q,)).
    """
    rows, w = merge_rows(prior, weights)
    m = rows.shape[1]
    vals = [sorted({float(x) for x in rows[:, a]}) for a in range(m)]
    size = 1
    for v in vals:
        size *= len(v)
    if max_rows is not None and size > max_rows:
        raise ProductTooLarge(f"product of marginals has {size} rows (> {max_rows})")
    marg = []
    for a in range(m):
        p = {v: 0.0 for v in vals[a]}
        for r in range(rows.shape[0]):
            p[float(rows[r, a])] += float(w[r])
        marg.append([p[v] for v in vals[a]])
    out_rows, out_w = [], []
    for idx in itertools.product(*[range(len(v)) for v in vals]):
        out_rows.append([vals[a][i] for a, i in enumerate(idx)])
        pr = 1.0
        for a, i in enumerate(idx):
            pr *= marg[a][i]
        out_w.append(pr)
    q_rows = np.asarray(out_rows, dtype=float).reshape(len(out_rows), m)
    q_w = np.asarray(out_w, dtype=float)
    return q_rows, q_w / q_w.sum()


def _as_dict(table):
    """Point -> probability.  Identical rows are summed (a raw sim_law table with a degenerate area repeats its X rows)."""
    rows, w = table
    X = np.asarray(rows, dtype=float)
    p = np.asarray(w, dtype=float)
    out = {}
    for r in range(X.shape[0]):
        key = tuple(float(v) for v in X[r])
        out[key] = out.get(key, 0.0) + float(p[r])
    return out


def tv_distance(P, Q):
    """Total variation 1/2 sum |P - Q| over the union of the supports (tables are (rows, probs))."""
    dP, dQ = _as_dict(P), _as_dict(Q)
    keys = sorted(set(dP) | set(dQ))
    return 0.5 * sum(abs(dP.get(k, 0.0) - dQ.get(k, 0.0)) for k in keys)


def chi2(P, Q):
    """chi-square divergence sum (P - Q)^2 / Q over the union of the supports; inf if P charges a point Q does not."""
    dP, dQ = _as_dict(P), _as_dict(Q)
    total = 0.0
    for k in sorted(set(dP) | set(dQ)):
        p = dP.get(k, 0.0)
        q = dQ.get(k, 0.0)
        if q <= 0.0:
            if p > 0.0:
                return math.inf
            continue
        total += (p - q) ** 2 / q
    return total


def chi2_three_level(rho, m):
    """Closed form of chi2 for the three-level law of S2 (m non-degenerate areas): 1 + chi2 = (1/3)(1+2 rho^2)^m + (2/3)(1-rho^2)^m."""
    return (1.0 / 3.0) * (1.0 + 2.0 * rho ** 2) ** m + (2.0 / 3.0) * (1.0 - rho ** 2) ** m - 1.0


def chi2_spike(rho, m, p=SPIKE_P):
    """Closed form of chi2 for the spike law of S2b (m non-degenerate areas):
    1 + chi2 = p^2 (1+u1)^m + 2p(1-p)(1-rho^2)^m + (1-p)^2 (1+u0)^m, u1 = rho^2 (1-p)/p, u0 = rho^2 p/(1-p)."""
    u1 = rho ** 2 * (1.0 - p) / p
    u0 = rho ** 2 * p / (1.0 - p)
    return (p * p * (1.0 + u1) ** m + 2.0 * p * (1.0 - p) * (1.0 - rho ** 2) ** m
            + (1.0 - p) ** 2 * (1.0 + u0) ** m - 1.0)


def nondegenerate_areas(rows):
    """Number of area columns with at least two distinct values (m in the closed forms)."""
    X = np.asarray(rows, dtype=float)
    return int(sum(len({float(v) for v in X[:, a]}) >= 2 for a in range(X.shape[1])))


# ----- value function and policy --------------------------------------------------------------------------------------
def optimal_value_function(solver: D._Solver):
    """Bellman recursion of seq_dp._Solver.dp() (same action set incl. area hand-off when solver.area_handoff, same memo
    keys and rounding, same state limit and time ticks).  Returns (value, V): V(mask, loc, t, load, S) is the memoised
    value function, callable at successor states (a state not yet in the memo is computed on demand).  V.memo is the
    memo dict.  value == solver.dp()[0] exactly (same arithmetic in the same order)."""
    memo = {}
    Dn = solver.D
    n = solver.n

    def V(mask, loc, time, load, S):
        key = (mask, loc, round(time, 3), round(load, 6), S)
        hit = memo.get(key)
        if hit is not None:
            return hit
        U = [j for j in range(n) if not (mask >> j) & 1]
        back = COST_KM * solver.K[loc][Dn]
        if not U:
            val = back
        else:
            best = back + solver.driver_cost(U, time)
            if loc != Dn:
                best = min(best, back + V(mask, Dn, time + solver.M[loc][Dn], 0.0, S))
            if solver.area_handoff:
                for a, ts in solver.handoff_groups(U):
                    bits = sum(1 << j for j in ts)
                    cand = solver.driver_cost(ts, time) + V(mask | bits, loc, time, load, S)
                    if cand < best:
                        best = cand
            for j in U:
                tot = 0.0
                for Sg, x in solver.split(S, j):
                    c, comp, ln = solver.visit(loc, time, load, j, solver.volume(j, x))
                    tot += solver.frac(Sg, S) * (c + V(mask | (1 << j), j, comp, ln, Sg))
                if tot < best:
                    best = tot
            val = best
        memo[key] = val
        if len(memo) > D.STATE_LIMIT:
            raise D.StateLimitExceeded(f"DP memo exceeded {D.STATE_LIMIT} states")
        if len(memo) % 2048 == 0:
            solver._tick()
        return val

    value = V(0, solver.START, solver.t0, 0.0, solver.full)
    V.memo = memo
    return value, V


def choose_optimal(solver: D._Solver, V, mask, loc, t, load, S):
    """Optimal action at an information state by one-step look-ahead with the value function V of `solver`.

    Candidates and tie order are those of seq_policies.PolicyEngine.choose: visits of the unvisited tasks by task index,
    then the return to the depot (if loc != depot), then the hand-off of all unvisited tasks, then the area hand-offs by
    area index (only if solver.area_handoff); a candidate replaces the incumbent only when strictly smaller.  The
    successor values are those of V (the DP's own table), so the chosen candidate attains V at this state.
    Returns ("visit", j, None) | ("return", None, None) | ("driver", None, None) | ("area", a, (tasks, bits)).
    S must be non-empty (the look-ahead divides by the row weight of S)."""
    if S == 0:
        raise ValueError("choose_optimal: empty row set")
    Dn = solver.D
    U = [j for j in range(solver.n) if not (mask >> j) & 1]
    if not U:
        raise ValueError("choose_optimal: no unvisited task")
    back = COST_KM * solver.K[loc][Dn]
    cands = []
    for j in U:
        q = 0.0
        for Sg, x in solver.split(S, j):
            c, comp, ln = solver.visit(loc, t, load, j, solver.volume(j, x))
            q += solver.frac(Sg, S) * (c + V(mask | (1 << j), j, comp, ln, Sg))
        cands.append((q, "visit", j, None))
    if loc != Dn:
        cands.append((back + V(mask, Dn, t + solver.M[loc][Dn], 0.0, S), "return", None, None))
    cands.append((back + solver.driver_cost(U, t), "driver", None, None))
    if solver.area_handoff:
        for a, ts in solver.handoff_groups(U):
            bits = sum(1 << j for j in ts)
            cands.append((solver.driver_cost(ts, t) + V(mask | bits, loc, t, load, S), "area", a, (ts, bits)))
    best = cands[0]
    for cand in cands[1:]:
        if cand[0] < best[0]:
            best = cand
    return best[1], best[2], best[3]


def policy_recursion_value(solver: D._Solver, V):
    """Expected realised cost of the policy choose_optimal from the start, by recursion over the states it reaches
    (independent of the DP's min; equals V_DP when V is the DP's own value function)."""
    memo = {}
    Dn = solver.D

    def W(mask, loc, t, load, S):
        key = (mask, loc, round(t, 3), round(load, 6), S)
        hit = memo.get(key)
        if hit is not None:
            return hit
        U = [j for j in range(solver.n) if not (mask >> j) & 1]
        back = COST_KM * solver.K[loc][Dn]
        if not U:
            val = back
        else:
            what, a, payload = choose_optimal(solver, V, mask, loc, t, load, S)
            if what == "visit":
                val = 0.0
                for Sg, x in solver.split(S, a):
                    c, comp, ln = solver.visit(loc, t, load, a, solver.volume(a, x))
                    val += solver.frac(Sg, S) * (c + W(mask | (1 << a), a, comp, ln, Sg))
            elif what == "return":
                val = back + W(mask, Dn, t + solver.M[loc][Dn], 0.0, S)
            elif what == "driver":
                val = back + solver.driver_cost(U, t)
            else:
                ts, bits = payload
                val = solver.driver_cost(ts, t) + W(mask | bits, loc, t, load, S)
        memo[key] = val
        return val

    return W(0, solver.START, solver.t0, 0.0, solver.full)


def _reveal(solver: D._Solver, S, a, xa):
    """Row set after revealing area a's value xa: S & masks[a][xa]; empty when xa is not a value of the table."""
    mk = solver.masks[a].get(float(xa))
    return 0 if mk is None else S & mk


def realised_cost(solver: D._Solver, V, x, extension=None):
    """Realised cost of a policy along the true vector x (one value per area of the instance, instance area order).

    solver, V: the policy's own solver and value function (pi^Q for c(pi^Q, x); pi^P for c(pi^P, x) when extension is None).
    extension: None, or (sQ, VQ) for the extended policy pi~^P: the policy (solver, V) is followed while its row set is
      non-empty; at the first decision where that set is empty (after a reveal made it empty) the policy (sQ, VQ) takes
      over from the current physical state, its own row set having been tracked along the same path from the start.

    Walk: the courier's state (visited set, location, time, load) is advanced by the chosen action with the TRUE volumes
    (x_a on the first visit to area a's tasks).  Unknown-area tasks have volume 1 and reveal nothing.  Hand-offs reveal
    nothing (the driver's cost does not depend on volumes).
    """
    s = solver
    Dn = s.D
    n = s.n
    x = tuple(float(v) for v in x)
    if len(x) != len(s.masks):
        raise ValueError("x must hold one value per instance area")
    S_p = s.full
    if extension is not None:
        sq, vq = extension
        S_q = sq.full
    use_q = False                      # becomes True only under an extension, at the first empty row set of pi^P
    mask, loc, t, load = 0, s.START, s.t0, 0.0
    cost = 0.0
    while True:
        s._tick()
        U = [j for j in range(n) if not (mask >> j) & 1]
        back_s = COST_KM * s.K[loc][Dn]
        if not U:
            return cost + back_s
        if extension is not None and not use_q and S_p == 0:
            use_q = True                # first decision where pi^P's row set would be empty
        if use_q and extension is not None:
            ctl, cV, S_c = sq, vq, S_q
        else:
            ctl, cV, S_c = s, V, S_p
        if S_c == 0:
            raise ValueError("realised_cost: the controlling policy's row set is empty (x outside its support)")
        what, a, payload = choose_optimal(ctl, cV, mask, loc, t, load, S_c)
        if what == "visit":
            j = a
            ai = ctl.aoi[j]
            if ai >= 0:
                xa = x[ai]
                vol = ctl.volume(j, xa)
            else:
                vol = 1.0
            c, comp, ln = ctl.visit(loc, t, load, j, vol)
            cost += c
            if ai >= 0:
                S_p = _reveal(s, S_p, ai, xa)
                if extension is not None:
                    S_q = _reveal(sq, S_q, ai, xa)
            mask, loc, t, load = mask | (1 << j), j, comp, ln
        elif what == "return":
            cost += back_s
            t, loc, load = t + ctl.M[loc][Dn], Dn, 0.0
        elif what == "driver":
            return cost + back_s + ctl.driver_cost(U, t)
        else:
            ts, bits = payload
            cost += ctl.driver_cost(ts, t)
            mask = mask | bits


# ----- the study quantity ----------------------------------------------------------------------------------------------
def dependence_values(inst, driver_fee=D.DRIVER_FEE, area_handoff=True, deadline=None,
                      max_product_rows=None):
    """All S3 quantities for one instance whose scenario table is (inst.prior, inst.weights) (= P).

    Returns a dict: V_DP, V_Q, V_IND, TV, chi2, osc_D, bound (= TV * osc_D), rows_P, rows_Q, m (non-degenerate areas),
    sum_P (= sum_x P(x) c(pi^P, x), must equal V_DP), sum_Q (= sum_x Q(x) c(pi^Q, x), must equal V_Q), and states_P,
    states_Q.  Raises ProductTooLarge (before any solve) when Q has more than max_product_rows rows, and the seq_dp
    StateLimitExceeded / TimeBudgetExceeded from the two DPs.
    """
    rows_P, w_P = merge_rows(inst.prior, inst.weights)
    rows_Q, w_Q = product_table(rows_P, w_P, max_rows=max_product_rows)
    inst_P = dataclasses.replace(inst, prior=rows_P, weights=w_P)
    inst_Q = dataclasses.replace(inst, prior=rows_Q, weights=w_Q)
    sP = D._Solver(inst_P, deadline, driver_fee=driver_fee, area_handoff=area_handoff)
    sQ = D._Solver(inst_Q, deadline, driver_fee=driver_fee, area_handoff=area_handoff)
    v_dp, VP = optimal_value_function(sP)
    v_q, VQ = optimal_value_function(sQ)
    keys_P = [tuple(float(v) for v in r) for r in rows_P]
    keys_Q = [tuple(float(v) for v in r) for r in rows_Q]
    cq = {}

    def c_q(x):
        if x not in cq:
            cq[x] = realised_cost(sQ, VQ, x)
        return cq[x]

    sum_p = sum(float(w_P[i]) * realised_cost(sP, VP, keys_P[i]) for i in range(len(keys_P)))
    sum_q = sum(float(w_Q[i]) * c_q(keys_Q[i]) for i in range(len(keys_Q)))
    v_ind = sum(float(w_P[i]) * c_q(keys_P[i]) for i in range(len(keys_P)))
    union = sorted(set(keys_P) | set(keys_Q))
    gaps = []
    for x in union:
        gaps.append(c_q(x) - realised_cost(sP, VP, x, extension=(sQ, VQ)))
    osc = max(gaps) - min(gaps) if gaps else 0.0
    tv = tv_distance((rows_P, w_P), (rows_Q, w_Q))
    x2 = chi2((rows_P, w_P), (rows_Q, w_Q))
    return {
        "V_DP": v_dp, "V_Q": v_q, "V_IND": v_ind, "TV": tv, "chi2": x2, "osc_D": osc, "bound": tv * osc,
        "rows_P": int(rows_P.shape[0]), "rows_Q": int(rows_Q.shape[0]), "m": nondegenerate_areas(rows_P),
        "sum_P": sum_p, "sum_Q": sum_q, "states_P": len(VP.memo), "states_Q": len(VQ.memo),
    }
