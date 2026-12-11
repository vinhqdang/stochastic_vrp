"""Policies for the v5 game: budget-level DP (constant costs), per-stage clipping,
greedy survival clipping, and Markov-in-(k, W) policies (nonlinear, tiny instances)."""
from __future__ import annotations

import itertools
from functools import lru_cache

import numpy as np
from scipy.optimize import minimize

from .model import (Instance, Tree, bayes, build_tree, danger, expected_cost,
                    path_costs, plan_from_conditional, reachable_loads, robustness,
                    safe_completable)


# ------------------------------------------------------------------ budget-level DP
def survival_box(inst: Instance, r: float):
    """For constant (H, E), H < E: robustness <= r  <=>  c(h) <= a at danger prefixes
    and c(h) >= b at safe-completable prefixes.  Returns (a, b)."""
    H, E = inst.const_costs
    a = min(1.0, r / (E - H))
    b = max(0.0, 1.0 - r / H)
    return a, b


def _breach_costs(inst: Instance, k: int, w: int):
    return [inst.E(k + 1, w + g) for g in inst.G[k] if w + g > inst.B]


def box_bounds(inst: Instance, r: float):
    """Constant handoff cost H, arbitrary breach cost E(f, W_f) (Theorem 1 of
    THEORY_V5.md): robustness <= r iff the survival plan satisfies, at every decision
    state (k, w) (k >= 1), L(k,w) <= c(h) <= U(k,w) with
      U = min(1, min_{breaching g, E_g > H} r / (E_g - H)),
      L = max(b * [safe-completable], max_{breaching g, E_g < H} 1 - r / (H - E_g)),
    b = 1 - r/H.  Returns dict (k, w) -> (L, U)."""
    H = inst.const_H
    assert H is not None, "needs a constant handoff cost"
    S = safe_completable(inst)
    reach = reachable_loads(inst)
    out = {}
    for k in range(1, inst.m):
        for w in reach[k]:
            U, L = 1.0, (max(0.0, 1.0 - r / H) if S[(k, w)] else 0.0)
            for Eg in _breach_costs(inst, k, w):
                if Eg > H:
                    U = min(U, r / (Eg - H))
                elif Eg < H:
                    L = max(L, 1.0 - r / (H - Eg))
            out[(k, w)] = (max(L, 0.0), min(U, 1.0))
    return out


def budget_dp(inst: Instance, r: float, tree: Tree | None = None, box=None,
              return_value=False):
    """Exact frontier for a constant handoff cost by DP over (k, W, survival level),
    levels in {0, 1} U {all box bounds}.  Returns (consistency, plan) or (inf, None)
    if r < r*."""
    if box is None:
        assert inst.const_H is not None, "budget_dp needs a constant H or a box"
        box = box_bounds(inst, r)
    m, Bc = inst.m, inst.B
    levels = sorted({0.0, 1.0} | {v for lu in box.values() for v in lu})

    @lru_cache(maxsize=None)
    def V(k, w, cin):
        """Min expected future cost from decision state (k, w) with incoming survival
        cin (before the decision at k).  Returns (value, chosen c)."""
        if k == m:
            return 0.0, cin
        if k == 0 and not inst.allow_root:
            choices = [cin]
        else:
            L, U = box[(k, w)]
            hi = min(cin, U)
            if L > hi + 1e-12:
                return float("inf"), None
            choices = [c for c in levels + [cin] if L - 1e-12 <= c <= hi + 1e-12]
        best = (float("inf"), None)
        Hk = inst.H(k, w) if k >= 1 else 0.0
        for c in choices:
            v = (cin - c) * Hk
            for g, p in zip(inst.G[k], inst.P[k]):
                w2 = w + g
                if w2 > Bc:
                    v += p * c * inst.E(k + 1, w2)
                else:
                    v += p * V(k + 1, w2, c)[0]
            if v < best[0] - 1e-13:
                best = (v, c)
        return best

    val, _ = V(0, 0, 1.0)
    if not np.isfinite(val):
        return float("inf"), None
    if return_value:
        return val - bayes(inst)[0], None
    tree = tree or build_tree(inst)
    c = np.zeros(len(tree.prefixes))
    for i, h in enumerate(tree.prefixes):
        k = len(h)
        cin = 1.0 if k == 0 else c[tree.index[h[:-1]]]
        c[i] = V(k, tree.load[h], cin)[1]
    vstar = bayes(inst)[0]
    return val - vstar, c


def rstar_formula(inst: Instance) -> float:
    """r* for a constant handoff cost (Theorem 2): the box is non-empty iff every cap
    at a state dominates every floor at that state or a reachable successor.
      cap r/(Ehat-H) vs floor 1-r/H        ->  r >= H (Ehat-H)/Ehat
      cap r/(Ehat-H) vs floor 1-r/(H-Elo) ->  r >= (H-Elo)(Ehat-H)/(Ehat-Elo)
    where Ehat = max breach cost > H at the cap state and Elo = min breach cost < H at
    the (weakly later) floor state."""
    H = inst.const_H
    S = safe_completable(inst)
    reach = reachable_loads(inst)
    m = inst.m
    # descendants' cheapest breach cost below H and safe-completability, backward
    lo_desc = {}
    for k in range(m - 1, 0, -1):
        for w in reach[k]:
            es = [e for e in _breach_costs(inst, k, w) if e < H]
            best = min(es) if es else np.inf
            for g in inst.G[k]:
                if w + g <= inst.B and k + 1 < m:
                    best = min(best, lo_desc[(k + 1, w + g)])
            lo_desc[(k, w)] = best
    r = 0.0
    for k in range(1, m):
        for w in reach[k]:
            hi = [e for e in _breach_costs(inst, k, w) if e > H]
            if not hi:
                continue
            Eh = max(hi)
            if S[(k, w)]:
                r = max(r, H * (Eh - H) / Eh)
            El = lo_desc[(k, w)]
            if np.isfinite(El):
                r = max(r, (H - El) * (Eh - H) / (Eh - El))
    return r


# ------------------------------------------------------------------ per-stage clipping
def per_stage_clip_plan(inst: Instance, r: float, tree: Tree):
    """At every decision state take the Bayes action q_B in {0,1} and clip the
    *conditional* handoff probability into the one-decision interval
    [1 - r/(E_loc - H_k), r/H_k] (lower end 0 at non-danger states), E_loc = worst breach
    cost at the next stop.  If the interval is empty, use the one-decision minimax
    point (E_loc - H)/E_loc."""
    _, _, act = bayes(inst)

    def q(h, w):
        k = len(h)
        if k == 0:
            return 0.0
        H = inst.H(k, w)
        qB = 1.0 if act[(k, w)] else 0.0
        hi = min(1.0, r / H)
        if danger(inst, k, w):
            Eloc = max(inst.E(k + 1, w + g) for g in inst.G[k] if w + g > inst.B)
            if Eloc <= H:
                return qB
            lo = max(0.0, 1.0 - r / (Eloc - H))
            if lo > hi:
                return (Eloc - H) / Eloc
        else:
            lo = 0.0
        return min(max(qB, lo), hi)

    return plan_from_conditional(tree, q)


def greedy_survival_plan(inst: Instance, r: float, tree: Tree):
    """Budget-aware myopic rule: target survival = c_parent if Bayes continues else 0,
    clipped into [L(k,W), min(c_parent, U(k,W))] of the survival box."""
    a, b = survival_box(inst, r)
    S = safe_completable(inst)
    _, _, act = bayes(inst)
    c = np.zeros(len(tree.prefixes))
    for i, h in enumerate(tree.prefixes):
        k = len(h)
        if k == 0:
            c[i] = 1.0
            continue
        w = tree.load[h]
        cp = c[tree.index[h[:-1]]]
        tgt = 0.0 if act[(k, w)] else cp
        L = b if S[(k, w)] else 0.0
        U = a if danger(inst, k, w) else 1.0
        c[i] = min(max(tgt, L), min(cp, U))
    return c


def evaluate(inst: Instance, c, tree: Tree):
    vstar = bayes(inst)[0]
    return robustness(tree, c), expected_cost(tree, c) - vstar


def repaired_clip(inst: Instance, r: float, tree: Tree, iters: int = 50):
    """Per-stage clipping run with the largest parameter r' such that its robustness
    is <= r (bisection).  Returns (consistency, r') or (inf, None)."""
    lo, hi = 0.0, r
    R, C = evaluate(inst, per_stage_clip_plan(inst, hi, tree), tree)
    if R <= r + 1e-9:
        return C, hi
    best = None
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        R, C = evaluate(inst, per_stage_clip_plan(inst, mid, tree), tree)
        if R <= r + 1e-9:
            best = (C, mid)
            lo = mid
        else:
            hi = mid
    return best if best else (float("inf"), None)


# ------------------------------------------------------------------ Markov in (k, W)
def markov_states(inst: Instance):
    reach = reachable_loads(inst)
    return [(k, w) for k in range(1, inst.m) for w in reach[k]]


def markov_plan(inst, tree, states, qv):
    qd = dict(zip(states, qv))
    return plan_from_conditional(tree, lambda h, w: 0.0 if len(h) == 0 else qd[(len(h), w)])


def markov_frontier(inst: Instance, r: float | None, tree: Tree, starts: int = 30,
                    seed: int = 0):
    """Best Markov-in-(k,W) policy by multi-start SLSQP.
    r=None: minimise robustness (r*_Markov).  Otherwise minimise consistency s.t. R<=r.
    Nonlinear (survival is a product of conditional probabilities): a local optimum,
    i.e. an upper bound on the Markov optimum."""
    states = markov_states(inst)
    n = len(states)
    vstar = bayes(inst)[0]
    rng = np.random.default_rng(seed)
    terms = tree.terminals
    pt = np.array([t[2] for t in terms])

    def pc(qv):
        c = markov_plan(inst, tree, states, qv)
        return np.array(path_costs(tree, c))

    best = (float("inf"), None)
    for s in range(starts):
        x0 = rng.random(n) if s else np.zeros(n)
        if r is None:
            z0 = np.append(x0, 10.0)
            cons = [{"type": "ineq",
                     "fun": lambda z: z[-1] - (pc(z[:-1])[:, 0] - pc(z[:-1])[:, 1])}]
            res = minimize(lambda z: z[-1], z0, method="SLSQP", constraints=cons,
                           bounds=[(0, 1)] * n + [(None, None)],
                           options={"maxiter": 500, "ftol": 1e-12})
            if res.success or res.status in (8, 9):
                q = np.clip(res.x[:-1], 0, 1)
                v = robustness(tree, markov_plan(inst, tree, states, q))
                if v < best[0]:
                    best = (v, q)
        else:
            cons = [{"type": "ineq",
                     "fun": lambda q: r - (pc(q)[:, 0] - pc(q)[:, 1])}]
            res = minimize(lambda q: float(pt @ pc(q)[:, 0]) - vstar, x0, method="SLSQP",
                           constraints=cons, bounds=[(0, 1)] * n,
                           options={"maxiter": 500, "ftol": 1e-12})
            q = np.clip(res.x, 0, 1)
            Rv, Cv = evaluate(inst, markov_plan(inst, tree, states, q), tree)
            if Rv <= r + 1e-7 and Cv < best[0]:
                best = (Cv, q)
    return best


def markov_grid(inst: Instance, r: float, tree: Tree, ngrid: int = 21):
    """Exhaustive grid over Markov policies (tiny instances only): returns the best
    consistency with R <= r (+1e-9) on the grid, or the min robustness if r is None."""
    states = markov_states(inst)
    vals = np.linspace(0, 1, ngrid)
    best = float("inf")
    for qv in itertools.product(vals, repeat=len(states)):
        c = markov_plan(inst, tree, states, qv)
        Rv, Cv = evaluate(inst, c, tree)
        if r is None:
            best = min(best, Rv)
        elif Rv <= r + 1e-9:
            best = min(best, Cv)
    return best


# ------------------------------------------------------------------ layered (single-coin) form
def constrained_bayes(inst: Instance, forced, forbidden):
    """Deterministic optimal stopping under the advice with forced-stop states and
    forbidden-stop states (sets of (k, w), k >= 1).  Returns (value, act table)."""
    m, B = inst.m, inst.B
    reach = reachable_loads(inst)
    V, act = {}, {}
    for k in range(m, -1, -1):
        for w in reach[k]:
            if k == m:
                V[(k, w)] = 0.0
                continue
            cv = sum(p * (inst.E(k + 1, w + g) if w + g > B else V[(k + 1, w + g)])
                     for g, p in zip(inst.G[k], inst.P[k]))
            s = (k, w)
            if k == 0 and not inst.allow_root:
                stop = False
            elif s in forced:
                stop = True
            elif s in forbidden:
                stop = False
            else:
                stop = inst.H(k, w) < cv - 1e-12
            act[s] = stop
            V[s] = inst.H(k, w) if stop else cv
    return V[(0, 0)], act


def stubborn_cautious(inst: Instance):
    """Constant (H, E): Delta_S = excess of the stubborn rule (never hand off at a
    safe-completable state; Bayes elsewhere) and Delta_C = excess of the cautious rule
    (always hand off at a danger state; Bayes elsewhere) over V*."""
    S = safe_completable(inst)
    reach = reachable_loads(inst)
    states = [(k, w) for k in range(1, inst.m) for w in reach[k]]
    vstar = bayes(inst)[0]
    vs, _ = constrained_bayes(inst, set(), {s for s in states if S[s]})
    vc, _ = constrained_bayes(inst, {s for s in states if danger(inst, *s)}, set())
    return vs - vstar, vc - vstar


def frontier_closed_form(inst: Instance, r: float) -> float:
    """Theorem 3: F(r) = (1 - r/H)_+ Delta_S + (1 - r/(E-H))_+ Delta_C for r >= r*."""
    H, E = inst.const_costs
    dS, dC = stubborn_cautious(inst)
    return max(0.0, 1 - r / H) * dS + max(0.0, 1 - r / (E - H)) * dC


def greedy_box_plan(inst: Instance, r: float, tree: Tree):
    """Greedy survival clipping with the general box of box_bounds (constant H, any E)."""
    box = dict(box_bounds(inst, r))
    for k in range(inst.m - 2, 0, -1):          # floors propagate to ancestors
        for (kk, w) in [s for s in box if s[0] == k]:
            L, U = box[(kk, w)]
            for g in inst.G[k]:
                if (k + 1, w + g) in box and w + g <= inst.B:
                    L = max(L, box[(k + 1, w + g)][0])
            box[(kk, w)] = (L, U)
    _, _, act = bayes(inst)
    c = np.zeros(len(tree.prefixes))
    for i, h in enumerate(tree.prefixes):
        k = len(h)
        if k == 0:
            c[i] = 1.0
            continue
        w = tree.load[h]
        cp = c[tree.index[h[:-1]]]
        L, U = box[(k, w)]
        tgt = 0.0 if act[(k, w)] else cp
        c[i] = min(max(tgt, L), min(cp, U))
    return c


def propagated_box(inst: Instance, r: float):
    """box_bounds with floors propagated to ancestors (L~) and caps to descendants (U~)."""
    box = dict(box_bounds(inst, r))
    for k in range(inst.m - 2, 0, -1):
        for s in [s for s in box if s[0] == k]:
            L, U = box[s]
            for g in inst.G[k]:
                t = (k + 1, s[1] + g)
                if t in box and s[1] + g <= inst.B:
                    L = max(L, box[t][0])
            box[s] = (L, U)
    return box


def layered_frontier(inst: Instance, r: float):
    """Single-coin form (Theorem 3'): draw theta ~ U(0,1) once; layer theta follows the
    deterministic optimal stopping rule with forced stops {U <= theta} and forbidden
    stops {L~ > theta}.  Returns (consistency, list of (theta_lo, theta_hi, excess))
    or (inf, None) if the box is empty somewhere."""
    box = propagated_box(inst, r)
    if any(L > U + 1e-12 for L, U in box.values()):
        return float("inf"), None
    vstar = bayes(inst)[0]
    cuts = sorted({0.0, 1.0} | {min(max(v, 0.0), 1.0) for lu in box.values() for v in lu})
    total, pieces = 0.0, []
    for lo, hi in zip(cuts[:-1], cuts[1:]):
        if hi - lo < 1e-15:
            continue
        th = 0.5 * (lo + hi)
        forced = {s for s, (L, U) in box.items() if U <= th}
        forbidden = {s for s, (L, U) in box.items() if L > th}
        v, _ = constrained_bayes(inst, forced, forbidden)
        pieces.append((lo, hi, v - vstar))
        total += (hi - lo) * (v - vstar)
    return total, pieces


# ------------------------------------------------------------------ variable handoff cost
def sandwich_boxes(inst: Instance, r: float):
    """Variable H(k, W) and E(f, W).  Per-state survival boxes such that
      inner box  =>  robustness <= r            (sufficient; Proposition 6)
      robustness <= r  =>  outer box            (necessary)
    using Hmax_k / Hmin_k = max / min of H over reachable decision states at stages <= k.
    Both equal box_bounds when H is constant."""
    S = safe_completable(inst)
    reach = reachable_loads(inst)
    m = inst.m
    Hmax, Hmin, hi, lo = {}, {}, -np.inf, np.inf
    for k in range(1, m):
        for w in reach[k]:
            hi, lo = max(hi, inst.H(k, w)), min(lo, inst.H(k, w))
        Hmax[k], Hmin[k] = hi, lo

    def one(c_coef, rhs, L, U):
        # constraint c * c_coef <= rhs
        if c_coef > 1e-12:
            U = min(U, rhs / c_coef)
        elif c_coef < -1e-12:
            L = max(L, rhs / c_coef)
        elif rhs < -1e-12:
            L, U = 1.0, 0.0
        return L, U

    inner, outer = {}, {}
    for k in range(1, m):
        for w in reach[k]:
            Li, Ui, Lo, Uo = 0.0, 1.0, 0.0, 1.0
            if S[(k, w)]:
                Li = max(Li, 1.0 - r / Hmax[m - 1])
                Lo = max(Lo, 1.0 - r / Hmin[k])
                if k == m - 1:
                    Lo = max(Lo, 1.0 - r / Hmin[m - 1])
            for g in inst.G[k]:
                if w + g <= inst.B:
                    continue
                Eg = inst.E(k + 1, w + g)
                Li, Ui = one(Eg - Hmax[k], r + min(Eg, Hmin[k]) - Hmax[k], Li, Ui)
                Lo, Uo = one(Eg - Hmin[k], r + min(Eg, inst.H(k, w)) - Hmin[k], Lo, Uo)
            inner[(k, w)] = (max(Li, 0.0), min(Ui, 1.0))
            outer[(k, w)] = (max(Lo, 0.0), min(Uo, 1.0))
    return inner, outer


def sandwich_frontier(inst: Instance, r: float, tree: Tree | None = None):
    """Polynomial certified bounds  lower <= F(r) <= upper  for variable costs.
    upper comes with a plan (robust by construction); lower is the box-LP relaxation."""
    inner, outer = sandwich_boxes(inst, r)
    lo, _ = budget_dp(inst, r, None, box=outer, return_value=True)
    up, plan = budget_dp(inst, r, tree, box=inner)
    return lo, up, plan


def calibrated_outer(inst: Instance, r: float, tree: Tree, iters: int = 40):
    """Heuristic upper bound for variable costs: the outer-box DP plan at parameter
    r' <= r, with r' the largest value (bisection) whose plan has true robustness <= r.
    Robustness is evaluated on the tree here (small instances); see THEORY_V5.md 6.3
    for the polynomial evaluator when H depends on the stage only."""
    def plan(rp):
        _, outer = sandwich_boxes(inst, rp)
        return budget_dp(inst, rp, tree, box=outer)
    lo, hi, best = 0.0, r, (float("inf"), None)
    C, c = plan(hi)
    if c is not None and robustness(tree, c) <= r + 1e-9:
        return evaluate(inst, c, tree)[1], hi
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        C, c = plan(mid)
        if c is not None and robustness(tree, c) <= r + 1e-9:
            best, lo = (evaluate(inst, c, tree)[1], mid), mid
        else:
            hi = mid
    return best
