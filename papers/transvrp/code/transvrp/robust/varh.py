"""Variable handoff cost H_k (stage only), breach cost E(f, W) arbitrary.

Abel summation (THEORY_V5.md section 10): with c_0 = 1 and Delta_j = H_j - H_{j+1},
  sum_{j<=k} (c_{j-1} - c_j) H_j = H_1 - c_k H_k - Phi_k,   Phi_k = sum_{j<k} Delta_j c_j,
so every robustness constraint is a constraint at ONE prefix on the pair
(c(h), Phi(h)), and Phi is a resource (larger is never worse):
  breach via g from h at depth k:  Phi >= H_1 - min(E_g, Hlow_k) - r + c (E_g - H_k),
  safe child from h at depth m-1:  Phi >= H_1 - r - c H_{m-1},
with Hlow_k = min_{j<=k} H_j.  Phi(child) = Phi(h) + Delta_k c(h).

Feasibility of robustness r is decided by 1-D requirement functions
  req_k(W, c) = least Phi(h) for which a robust continuation exists, c = c(h),
computed backward over (k, W) (exact piecewise-linear).  All local terms are
affine in r with slope -1, so req(.; r) = req(.; 0) - r and r* is one backward pass.
"""
from __future__ import annotations

from typing import Callable, Dict, List

import numpy as np

from .model import Instance, reachable_loads
from .pl import PL, pmax, running_min


def stage_H(inst: Instance) -> List[float]:
    """H_1..H_{m-1}; asserts H depends on the stage only (checked on reachable loads)."""
    reach = reachable_loads(inst)
    Hs = [0.0]
    for k in range(1, inst.m):
        vals = {inst.H(k, w) for w in reach[k]} or {inst.H(k, 0)}
        assert max(vals) - min(vals) < 1e-12, "H must depend on the stage only"
        Hs.append(vals.pop())
    return Hs


def requirement_functions(inst: Instance, r: float = 0.0):
    """req[(k, w)] as PL functions of c in [0, 1] (k = 1..m-1)."""
    m, B = inst.m, inst.B
    Hs = stage_H(inst)
    Hlow = [np.inf] + list(np.minimum.accumulate(Hs[1:])) if m > 1 else [np.inf]
    reach = reachable_loads(inst)
    req: Dict[tuple, PL] = {}
    for k in range(m - 1, 0, -1):
        Hk = Hs[k]
        for w in reach[k]:
            terms = []
            for g in inst.G[k]:
                w2 = w + g
                if w2 > B:
                    Eg = inst.E(k + 1, w2)
                    terms.append(PL.line(Hs[1] - min(Eg, Hlow[k]) - r, Eg - Hk))
                elif k == m - 1:
                    terms.append(PL.line(Hs[1] - r, -Hk))
                else:
                    child = running_min(req[(k + 1, w2)])
                    terms.append(child.add_line(0.0, -(Hs[k] - Hs[k + 1])))
            req[(k, w)] = pmax(terms) if terms else PL.line(-np.inf, 0.0)
    return req


def rstar_varh(inst: Instance) -> float:
    """Exact minimax regret for stage-only H (Theorem 8)."""
    req = requirement_functions(inst, 0.0)
    reach = reachable_loads(inst)
    if inst.m < 2:
        return 0.0
    return max([0.0] + [float(req[(1, w)].y.min()) for w in reach[1]])


def robust_feasible(inst: Instance, r: float) -> bool:
    return rstar_varh(inst) <= r + 1e-12


def breakpoint_stats(inst: Instance):
    req = requirement_functions(inst, 0.0)
    ns = [f.n for f in req.values()] or [0]
    return max(ns), float(np.mean(ns))


def feasible_interval(f: PL, level: float, cap: float):
    """{c in [0, cap] : f(c) <= level} for convex PL f (an interval or None)."""
    xs = np.linspace(0, 1, 1)  # placeholder to keep numpy import used
    pts = sorted(set(list(f.x)))
    vals = f(np.array(pts))
    ok = vals <= level + 1e-12
    if not ok.any():
        # the minimum of a convex PL function is at a breakpoint
        return None
    # convex: sublevel set is an interval [lo, hi]; find exact ends by interpolation
    i_ok = np.where(ok)[0]
    lo_i, hi_i = i_ok[0], i_ok[-1]
    lo = pts[lo_i]
    if lo_i > 0:
        x0, x1, y0, y1 = pts[lo_i - 1], pts[lo_i], vals[lo_i - 1], vals[lo_i]
        lo = x0 + (level - y0) * (x1 - x0) / (y1 - y0)
    hi = pts[hi_i]
    if hi_i < len(pts) - 1:
        x0, x1, y0, y1 = pts[hi_i], pts[hi_i + 1], vals[hi_i], vals[hi_i + 1]
        hi = x0 + (level - y0) * (x1 - x0) / (y1 - y0)
    hi = min(hi, cap)
    if lo > hi + 1e-12:
        return None
    return max(lo, 0.0), hi


def greedy_budget_plan(inst: Instance, r: float, tree, target=None):
    """Budget-state greedy for stage-only H: state (k, W, c_parent, Phi).  Target
    survival = c_parent if Bayes continues else 0 (or a supplied target(k, w, cp)),
    clipped into the exact robust interval {c <= c_parent : req_k(W, c) - r <= Phi}.
    Robust by construction for r >= r*."""
    from .model import bayes
    req = requirement_functions(inst, 0.0)
    Hs = stage_H(inst)
    _, _, act = bayes(inst)
    c = np.zeros(len(tree.prefixes))
    phi = np.zeros(len(tree.prefixes))
    for i, h in enumerate(tree.prefixes):
        k = len(h)
        if k == 0:
            c[i] = 1.0
            continue
        w = tree.load[h]
        ip = tree.index[h[:-1]]
        cp = c[ip]
        phi[i] = 0.0 if k == 1 else phi[ip] + (Hs[k - 1] - Hs[k]) * cp
        iv = feasible_interval(req[(k, w)], phi[i] + r, cp)
        if iv is None:
            raise ValueError("infeasible: r < r*")
        tgt = (0.0 if act[(k, w)] else cp) if target is None else target(k, w, cp)
        c[i] = min(max(tgt, iv[0]), iv[1])
    return c


def box_lower_bound(inst: Instance, r: float):
    """Relaxation: Phi(h) <= H_1 - H_k at depth k (if H is non-increasing), so
    c(h) must lie in {c : req_k(W, c) - r <= H_1 - H_k}.  Exact LP over that box by the
    budget-level DP: a valid lower bound on F(r)."""
    from .policies import budget_dp
    req = requirement_functions(inst, 0.0)
    Hs = stage_H(inst)
    box = {}
    for (k, w), f in req.items():
        phimax = sum(max(Hs[j] - Hs[j + 1], 0.0) for j in range(1, k))
        iv = feasible_interval(f, phimax + r, 1.0)
        box[(k, w)] = iv if iv is not None else (1.0, 0.0)
    return budget_dp(inst, r, None, box=box, return_value=True)[0]


# ------------------------------------------------------------------ fully general H(k, W)
def requirement_general(inst: Instance):
    """General H(k, W), E(f, W).  Resource Psi(h) = -H(1, W_1) + sum_{j<k} c_j (H_j - H_{j+1})
    (path values), state (k, W, hmin) with hmin = min of H along the path up to stage k.
    Constraints at a prefix:  breach via g:  Psi >= -min(E_g, hmin) - r + c (E_g - H(k,W)),
                              safe child at depth m-1:  Psi >= -r - c H(m-1, W).
    Returns req[(k, w, hmin)] at r = 0 (PL in c) for the reachable augmented states."""
    m, B = inst.m, inst.B
    # forward: reachable (k, w, hmin)
    states = [set() for _ in range(m)]
    for w in reachable_loads(inst)[1]:
        states[1].add((w, inst.H(1, w)))
    for k in range(1, m - 1):
        for (w, hm) in states[k]:
            for g in inst.G[k]:
                if w + g <= B:
                    states[k + 1].add((w + g, min(hm, inst.H(k + 1, w + g))))
    req = {}
    for k in range(m - 1, 0, -1):
        for (w, hm) in states[k]:
            Hk = inst.H(k, w)
            terms = []
            for g in inst.G[k]:
                w2 = w + g
                if w2 > B:
                    Eg = inst.E(k + 1, w2)
                    terms.append(PL.line(-min(Eg, hm), Eg - Hk))
                elif k == m - 1:
                    terms.append(PL.line(0.0, -Hk))
                else:
                    H2 = inst.H(k + 1, w2)
                    child = running_min(req[(k + 1, w2, min(hm, H2))])
                    terms.append(child.add_line(0.0, -(Hk - H2)))
            req[(k, w, hm)] = pmax(terms)
    return req, states


def rstar_general(inst: Instance) -> float:
    """Exact minimax regret for arbitrary H(k, W) and E(f, W) (Theorem 8')."""
    if inst.m < 2:
        return 0.0
    req, states = requirement_general(inst)
    vals = [float(req[(1, w, hm)].y.min()) + hm for (w, hm) in states[1]]
    return max([0.0] + vals)


def box_relaxation(inst: Instance, r: float):
    """Per-state necessary boxes {c : req_k(W,c) - r <= Phimax_k} (stage-only H)."""
    req = requirement_functions(inst, 0.0)
    Hs = stage_H(inst)
    box = {}
    for (k, w), f in req.items():
        phimax = sum(max(Hs[j] - Hs[j + 1], 0.0) for j in range(1, k))
        iv = feasible_interval(f, phimax + r, 1.0)
        box[(k, w)] = iv if iv is not None else (1.0, 0.0)
    return box


def relax_repair_plan(inst: Instance, r: float, tree):
    """Target = choice of the exact DP over the box relaxation (Theorem 3 machinery),
    then clip into the exact robust interval given the true budget Phi."""
    from functools import lru_cache
    box = box_relaxation(inst, r)
    levels = sorted({0.0, 1.0} | {min(max(v, 0.0), 1.0) for lu in box.values() for v in lu})
    m, B = inst.m, inst.B

    @lru_cache(maxsize=None)
    def V(k, w, cin):
        if k == m:
            return 0.0, cin
        L, U = box[(k, w)] if k >= 1 else (cin, cin)
        hi = min(cin, U)
        if L > hi + 1e-12:
            return float("inf"), None
        ch = [c for c in levels + [cin] if L - 1e-12 <= c <= hi + 1e-12] if k >= 1 else [cin]
        best = (float("inf"), None)
        Hk = inst.H(k, w) if k >= 1 else 0.0
        for c in ch:
            v = (cin - c) * Hk + sum(p * (c * inst.E(k + 1, w + g) if w + g > B
                                         else V(k + 1, w + g, c)[0])
                                    for g, p in zip(inst.G[k], inst.P[k]))
            if v < best[0] - 1e-13:
                best = (v, c)
        return best

    def target(k, w, cp):
        c = V(k, w, round(cp, 12))[1]
        return cp if c is None else c

    return greedy_budget_plan(inst, r, tree, target=target)
