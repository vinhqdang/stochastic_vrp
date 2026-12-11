"""Exact-in-the-limit frontier for stage-only H by budget-state dual dynamic programming.

State at a decision prefix: (k, W) (Markov, product advice) and the continuous pair
(c_in, Phi) = (incoming survival, Abel resource).  The value V_k(W, c_in, Phi) is convex
and piecewise linear (parametric LP), so it is approximated from below by cuts
(SDDP-style, Pereira & Pinto 1991; finite convergence for PL convex values: Philpott &
Guan 2008).  Feasibility is exact: the requirement functions of varh.py give the robust
interval at every node, and the node LP keeps every child robust-feasible.

  node LP at (k, w; c_in, Phi):
    min  (c_in - c) H_k + c * beta_k(w) + sum_{safe g} p_g theta_g
    s.t. 0 <= c <= c_in;  req_k(w, c) - r <= Phi                    (own robustness)
         runmin req_{k+1}(w+g, c) - r <= Phi + Delta_k c   (child feasibility, k < m-1)
         theta_g >= a + u c + v (Phi + Delta_k c)   for cuts (a, u, v) of V_{k+1}(w+g)
  beta_k(w) = sum_{breach g} p_g E(k+1, w+g).
Lower bound: the root value with the current cuts.  Upper bound: the exact expected cost
of the current cut policy, computed on the tree for small instances (`exact_ub`) or by
Monte Carlo otherwise.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import linprog

from .model import Instance, bayes, build_tree, expected_cost, robustness
from .pl import running_min
from .varh import requirement_functions, stage_H


def _pieces(f):
    """Convex PL f on [0,1] -> list of (intercept, slope) whose max equals f."""
    out = []
    for i in range(len(f.x) - 1):
        s = (f.y[i + 1] - f.y[i]) / (f.x[i + 1] - f.x[i])
        out.append((f.y[i] - s * f.x[i], s))
    return out


class BudgetDDP:
    def __init__(self, inst: Instance, r: float):
        self.inst, self.r = inst, r
        self.m = inst.m
        self.Hs = stage_H(inst)
        req = requirement_functions(inst, 0.0)
        self.req = {s: _pieces(f) for s, f in req.items()}
        self.rreq = {s: _pieces(running_min(f)) for s, f in req.items()}
        self.cuts = {s: [(0.0, 0.0, 0.0)] for s in req}

    def _lp(self, k, w, cin, phi):
        inst, r, m = self.inst, self.r, self.m
        Hk = self.Hs[k]
        dk = (self.Hs[k] - self.Hs[k + 1]) if k < m - 1 else 0.0
        beta = 0.0
        kids = []
        for g, p in zip(inst.G[k], inst.P[k]):
            w2 = w + g
            if w2 > inst.B:
                beta += p * inst.E(k + 1, w2)
            elif k < m - 1:
                kids.append((w2, p))
        n = 1 + len(kids)
        obj = np.zeros(n)
        obj[0] = beta - Hk
        A, b, tag = [], [], []                     # tag: (kind, grad_cin, grad_phi)
        row = np.zeros(n); row[0] = 1.0
        A.append(row); b.append(cin); tag.append((1.0, 0.0))
        for (a0, s) in self.req[(k, w)]:
            row = np.zeros(n); row[0] = s
            A.append(row); b.append(phi + r - a0); tag.append((0.0, 1.0))
        for j, (w2, p) in enumerate(kids):
            obj[1 + j] = p
            for (a0, s) in self.rreq[(k + 1, w2)]:
                row = np.zeros(n); row[0] = s - dk
                A.append(row); b.append(phi + r - a0); tag.append((0.0, 1.0))
            for (a, u, v) in self.cuts[(k + 1, w2)]:
                row = np.zeros(n); row[0] = u + v * dk; row[1 + j] = -1.0
                A.append(row); b.append(-a - v * phi); tag.append((0.0, -v))
        bounds = [(0.0, None)] + [(None, None)] * len(kids)
        res = linprog(obj, A_ub=np.array(A), b_ub=np.array(b), bounds=bounds, method="highs")
        if res.status != 0:
            return None
        val = res.fun + cin * Hk
        mu = res.ineqlin.marginals
        T = np.array(tag)
        gc = Hk + float(mu @ T[:, 0])
        gp = float(mu @ T[:, 1])
        return val, float(res.x[0]), (val - gc * cin - gp * phi, gc, gp)

    def choose(self, k, w, cin, phi):
        out = self._lp(k, w, cin, phi)
        return out[1]

    def root_lb(self):
        inst = self.inst
        tot = 0.0
        for g, p in zip(inst.G[0], inst.P[0]):
            if g > inst.B:
                tot += p * inst.E(1, g)
            else:
                out = self._lp(1, g, 1.0, 0.0)
                tot += p * out[0]
        return tot - bayes(inst)[0]

    def iterate(self, tree, sweeps=1):
        """One forward pass over ALL prefixes of the tree (small instances), then a backward
        pass adding one cut per visited (k, w, c_in, Phi)."""
        pts = self.plan(tree)[1]
        for _ in range(sweeps):
            for (k, w, cin, phi) in sorted(pts, key=lambda t: -t[0]):
                out = self._lp(k, w, cin, phi)
                if out is not None:
                    self.cuts[(k, w)].append(out[2])

    def plan(self, tree):
        c = np.zeros(len(tree.prefixes))
        phi = np.zeros(len(tree.prefixes))
        pts = set()
        for i, h in enumerate(tree.prefixes):
            k = len(h)
            if k == 0:
                c[i] = 1.0
                continue
            ip = tree.index[h[:-1]]
            phi[i] = 0.0 if k == 1 else phi[ip] + (self.Hs[k - 1] - self.Hs[k]) * c[ip]
            w = tree.load[h]
            pts.add((k, w, round(float(c[ip]), 12), round(float(phi[i]), 12)))
            c[i] = min(max(self.choose(k, w, c[ip], phi[i]), 0.0), c[ip])
        return c, pts

    def exact_ub(self, tree):
        c, _ = self.plan(tree)
        return expected_cost(tree, c) - bayes(self.inst)[0], robustness(tree, c)


def solve_ddp(inst, r, iters=30, tol=1e-7, tree=None):
    tree = tree or build_tree(inst)
    d = BudgetDDP(inst, r)
    hist = []
    for it in range(iters):
        d.iterate(tree)
        lb = d.root_lb()
        ub, R = d.exact_ub(tree)
        hist.append((lb, ub, R))
        if ub - lb < tol:
            break
    return hist
