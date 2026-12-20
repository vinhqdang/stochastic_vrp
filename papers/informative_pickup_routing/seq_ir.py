"""Study S4 (SIM_SPEC section 11): information-relaxation lower bound and certificate for the order-adaptivity gap.

For a function W of the information state (mask of visited tasks, location, time, load, S = set of training rows
consistent with the revealed area values), the relaxation gives, for every row r (scenario),

    inner_r = min over deterministic action sequences of sum_t [ g_t(r) + pen_t(r) ] + final return cost,
    pen_t(r) = E[W(successor) | S_t] - W(successor under r),

where E is over the groups of S_t by the value of the visited task's area (weights solver.frac) and the successor under
r is the group that contains r.  Deterministic successors (returns, driver and area hand-offs, revisits of a revealed
area, unknown areas) have zero penalty.  LB(W) = mean over rows (solver.mean_over) of inner_r.

Facts used (Brown, Smith and Sun 2010; SIM_SPEC section 11):
  * weak duality: LB(W) <= V_DP for every W (the penalty has zero conditional mean for any policy);
  * LB(0) = V_PI (the penalty vanishes and the inner problem is seq_dp's perfect-information recursion).
  * (SIM_SPEC 11.1) the realised bound LB_r above does not reach V_DP in general: a visit's cost depends on the volume
    it reveals, so the realised cost is seen before the decision.  One-task counterexample (capacity 1, volumes 0..5,
    driver fee 0): V_DP = 2.9583, LB_r(V*) = 2.8585.  The expected-cost bound LB_e adds the cost noise to the penalty:
    inner visit term = E[g + W(s') | S] - W(successor under r), and LB_e(V*) = V_DP (strong duality).
  * LB(W) = max(LB_r(W), LB_e(W)) <= V_DP.  Only the first visit to an area differs between the two (single-valued
    posterior: the terms coincide).

Certificate (certify): for a fixed order o with the exact fixed-order value U_o (returns and hand-offs adaptive),
V_FIX <= U_o and LB(W_o) <= V_DP, so V_FIX - V_DP <= U_o - LB(W_o) = cert.  The order o comes from local search
(first improvement over swaps and insertions) started from the EDD order and from the nearest-neighbour order.

Memo: the inner recursion of each row has its own memo, keyed by (mask, loc, time, load, S).  The shared fixed-order
memo is a pure cache (cleared above FIXED_MEMO_CAP entries; values are unchanged).  S is passed explicitly
rather than derived from mask: with area hand-offs a handed-off task's area is not revealed, so S is not a function of
mask alone.  With hand-offs off (LaDe) the key is equivalent to (mask, loc, time, load) because S is then determined by
mask and the row.  Each inner recursion is limited to seq_dp.STATE_LIMIT entries (seq_dp.StateLimitExceeded); the
wall-clock deadline is checked through solver._tick and the deadline argument.
"""

from __future__ import annotations

import time as timer

import seq_dp as D

COST_KM = D.COST_KM
STATE_LIMIT = D.STATE_LIMIT
TOL = D.TOL
TIE = 1e-12
# The shared fixed-order memo is a cache: it is cleared (values unchanged) above this size instead of failing the tour.
FIXED_MEMO_CAP = 4_000_000


def _zero_W(mask, loc, t, load, S):
    return 0.0


def fixed_order_value_function(solver, order, memo=None):
    """W_o(mask, loc, t, load, S) = solver.fixed_value(memo, unvisited tasks of `order` in that order, loc, t, load, S).

    The memo is shared by all calls of the returned function (and by the bound computed with it)."""
    order = tuple(int(j) for j in order)
    if sorted(order) != list(range(solver.n)):
        raise ValueError("order must be a permutation of the tasks")
    memo = {} if memo is None else memo

    def W(mask, loc, t, load, S):
        rem = tuple(j for j in order if not (mask >> j) & 1)
        val = solver.fixed_value(memo, rem, loc, t, load, S)
        if len(memo) > FIXED_MEMO_CAP:
            memo.clear()
        return val

    W.memo = memo
    W.order = order
    return W


def exact_value_function(solver):
    """Copy of _Solver.dp's recursion that exposes its memoised value function V(mask, loc, time, load, S).

    solver.dp()[0] equals V(0, START, t0, 0.0, full); used as W = V* in the strong-duality test only."""
    memo = {}
    s = solver
    depot = s.D
    n = s.n

    def V(mask, loc, time, load, S):
        key = (mask, loc, round(time, 3), round(load, 6), S)
        hit = memo.get(key)
        if hit is not None:
            return hit
        U = [j for j in range(n) if not (mask >> j) & 1]
        back = COST_KM * s.K[loc][depot]
        if not U:
            val = back
        else:
            best = back + s.driver_cost(U, time)
            if loc != depot:
                best = min(best, back + V(mask, depot, time + s.M[loc][depot], 0.0, S))
            if s.area_handoff:
                for a, ts in s.handoff_groups(U):
                    bits = sum(1 << j for j in ts)
                    cand = s.driver_cost(ts, time) + V(mask | bits, loc, time, load, S)
                    if cand < best:
                        best = cand
            for j in U:
                tot = 0.0
                for Sg, x in s.split(S, j):
                    c, comp, ln = s.visit(loc, time, load, j, s.volume(j, x))
                    tot += s.frac(Sg, S) * (c + V(mask | (1 << j), j, comp, ln, Sg))
                if tot < best:
                    best = tot
            val = best
        memo[key] = val
        if len(memo) > STATE_LIMIT:
            raise D.StateLimitExceeded(f"DP memo exceeded {STATE_LIMIT} states")
        if len(memo) % 2048 == 0:
            s._tick()
        return val

    V.memo = memo
    return V


def visit_term(solver, W, mask, loc, time, load, j, S, r, expected):
    """Immediate cost plus penalty of a visit to task j in row r's scenario from state (mask, loc, time, load) with
    posterior S (r in S), SIM_SPEC 11.1.

    realised (expected=False): g_r + E[W(succ) | S] - W(succ under r);
    expected (expected=True):  E[g + W(succ) | S] - W(succ under r).
    Single-valued posterior on the task's area (already revealed, or unknown): the groups are S itself, the expected and
    the realised cost coincide, and the term is the realised visit cost g_r (zero penalty)."""
    s = solver
    groups = s.split(S, j)
    if len(groups) <= 1:
        return s.visit(loc, time, load, j, s.vol_row(j, r))[0]
    a = s.aoi[j]
    base = mask | (1 << j)
    xr = float(s.prior[r, a])
    exp_cost = 0.0
    exp_w = 0.0
    c_r = None
    w_r = None
    for Sg, x in groups:
        c, comp, ln = s.visit(loc, time, load, j, s.volume(j, x))
        wg = W(base, j, comp, ln, Sg)
        p = s.frac(Sg, S)
        exp_cost += p * c
        exp_w += p * wg
        if x == xr:
            c_r, w_r = c, wg
    if w_r is None:  # cannot happen: r is in S, so its group exists
        raise RuntimeError("row r is not in its own posterior")
    if expected:
        return exp_cost + exp_w - w_r
    return c_r + exp_w - w_r


def _row_value(solver, W, r, deadline=None, expected=False):
    """Optimal value of the scenario-r inner problem of the relaxation (memo per row); expected selects LB_e."""
    s = solver
    n = s.n
    depot = s.D
    M, K = s.M, s.K
    memo = {}
    bits_r = {}
    for a in range(s.prior.shape[1]):
        bits_r[a] = s.masks[a][float(s.prior[r, a])]

    def R(mask, loc, time, load, S):
        key = (mask, loc, round(time, 3), round(load, 6), S)
        hit = memo.get(key)
        if hit is not None:
            return hit
        U = [j for j in range(n) if not (mask >> j) & 1]
        back = COST_KM * K[loc][depot]
        if not U:
            val = back
        else:
            best = back + s.driver_cost(U, time)
            if loc != depot:
                best = min(best, back + R(mask, depot, time + M[loc][depot], 0.0, S))
            if s.area_handoff:
                for a, ts in s.handoff_groups(U):
                    bits = sum(1 << j for j in ts)
                    cand = s.driver_cost(ts, time) + R(mask | bits, loc, time, load, S)
                    if cand < best:
                        best = cand
            for j in U:
                _, comp, ln = s.visit(loc, time, load, j, s.vol_row(j, r))
                term = visit_term(s, W, mask, loc, time, load, j, S, r, expected)
                a = s.aoi[j]
                S_next = S if a < 0 else S & bits_r[a]
                cand = term + R(mask | (1 << j), j, comp, ln, S_next)
                if cand < best:
                    best = cand
            val = best
        memo[key] = val
        if len(memo) > STATE_LIMIT:
            raise D.StateLimitExceeded(f"inner recursion exceeded {STATE_LIMIT} states")
        if len(memo) % 2048 == 0:
            if deadline is not None and timer.perf_counter() > deadline:
                raise D.TimeBudgetExceeded("instance exceeded its time budget")
            s._tick()
        return val

    return R(0, s.START, s.t0, 0.0, s.full)


def ir_lower_bound(solver, W, deadline=None, expected=False):
    """LB_r(W) (expected=False) or LB_e(W) (expected=True): mean over rows (equal weights; solver.w otherwise) of the
    scenario inner problem values (SIM_SPEC 11.1)."""
    s = solver
    return s.mean_over(s.full, lambda r: _row_value(s, W, r, deadline, expected=expected))


def nearest_neighbour_order(solver):
    """Greedy order from the courier start, each step to the unvisited task of least travel time (ties: index)."""
    s = solver
    loc = s.START
    left = set(range(s.n))
    order = []
    while left:
        j = min(left, key=lambda k: (s.M[loc][k], k))
        order.append(j)
        left.remove(j)
        loc = j
    return tuple(order)


def _neighbours(order):
    """Swaps of two positions, then insertions (remove at i, insert at k), in a fixed order."""
    n = len(order)
    for i in range(n):
        for j in range(i + 1, n):
            lst = list(order)
            lst[i], lst[j] = lst[j], lst[i]
            yield tuple(lst)
    for i in range(n):
        for k in range(n):
            if k == i:
                continue
            lst = list(order)
            x = lst.pop(i)
            lst.insert(k, x)
            yield tuple(lst)


def local_search_order(solver, deadline=None, max_evals=3000, max_seconds=120.0):
    """First-improvement local search on the fixed-order objective U_o, from the EDD order and from the nearest-neighbour
    order.  Objective: solver.fixed_value from the start state with the full row set; one shared memo.  The evaluation
    budget (distinct orders evaluated) and the seconds budget are shared by both starts.

    Returns (best order, U_best, U_EDD, evaluations)."""
    s = solver
    memo = {}
    cache = {}
    started = timer.perf_counter()
    evals = [0]

    def out_of_budget():
        if deadline is not None and timer.perf_counter() > deadline:
            raise D.TimeBudgetExceeded("instance exceeded its time budget")
        return evals[0] >= max_evals or (timer.perf_counter() - started) > max_seconds

    def value(order):
        hit = cache.get(order)
        if hit is not None:
            return hit
        evals[0] += 1
        v = s.fixed_value(memo, order, s.START, s.t0, 0.0, s.full)
        if len(memo) > FIXED_MEMO_CAP:
            memo.clear()
        cache[order] = v
        return v

    def descend(x0, v0):
        cur, best = x0, v0
        while True:
            improved = False
            for cand in _neighbours(cur):
                if cand not in cache and out_of_budget():
                    return cur, best
                v = value(cand)
                if v < best - TIE:
                    cur, best = cand, v
                    improved = True
                    break
            if not improved:
                return cur, best

    edd = tuple(s.edd_order(range(s.n)))
    u_edd = value(edd)
    best_o, best_v = descend(edd, u_edd)
    nn = nearest_neighbour_order(s)
    if nn != edd and not out_of_budget():
        v_nn = value(nn)
        o2, v2 = descend(nn, v_nn)
        if v2 < best_v - TIE:
            best_o, best_v = o2, v2
    return best_o, best_v, u_edd, evals[0]


def certify(inst, driver_fee=D.DRIVER_FEE, deadline=None, max_evals=3000, max_seconds=120.0):
    """Certificate of the order-adaptivity gap for one instance (area hand-off off, as for LaDe), SIM_SPEC 11.1.

    Returns a dict: n, areas, R, U_EDD, U_o (best fixed-order value found), LB_R (= LB_r(W_o)), LB_E (= LB_e(W_o)),
    LB_R0 (= LB_r(0) = V_PI), LB_E0 (= LB_e(0)), LB = max(LB_R, LB_E), cert = U_o - LB, E_gt_R (1 when LB_E > LB_R),
    evals, seconds, order (tuple of task indices), viol_lb_u (1 when LB > U_o + TOL)."""
    started = timer.perf_counter()
    s = D._Solver(inst, deadline, driver_fee=driver_fee, area_handoff=False)
    order, u_o, u_edd, evals = local_search_order(s, deadline, max_evals=max_evals, max_seconds=max_seconds)
    W = fixed_order_value_function(s, order)
    lb_r = ir_lower_bound(s, W, deadline, expected=False)
    lb_e = ir_lower_bound(s, W, deadline, expected=True)
    lb_r0 = ir_lower_bound(s, _zero_W, deadline, expected=False)
    lb_e0 = ir_lower_bound(s, _zero_W, deadline, expected=True)
    lb = max(lb_r, lb_e)
    return {
        "n": s.n, "areas": len(inst.areas), "R": s.R,
        "U_EDD": u_edd, "U_o": u_o, "LB_R": lb_r, "LB_E": lb_e, "LB_R0": lb_r0, "LB_E0": lb_e0,
        "LB": lb, "cert": u_o - lb, "E_gt_R": int(lb_e > lb_r + TOL),
        "evals": evals, "seconds": timer.perf_counter() - started,
        "order": order, "viol_lb_u": int(lb > u_o + TOL),
    }
