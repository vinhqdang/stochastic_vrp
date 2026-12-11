"""Sampled budget-state dual dynamic programming on a StageGrid (realistic sizes).

Same node LP as sddp.py.  Forward passes sample increment paths from the advice law and
follow the current cut policy; backward passes add one cut per trial point (and at every
stage-1 load, so the root bound uses exact first-stage cuts).  The lower bound (root value
of the cut model) is deterministic and valid at every iteration; the upper bound is the
Monte Carlo cost of the (robust-by-construction) cut policy.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import linprog

from .fast2 import MaxAffine, StageGrid


class GridDDP:
    def __init__(self, sg: StageGrid, r: float):
        self.sg, self.r = sg, r
        req = sg.requirements()
        self.req = req
        self.rreq = [None] + [req[k].running_min() for k in range(1, sg.m)]
        self.cuts = [dict() for _ in range(sg.m + 1)]       # cuts[k][wi] = list of (a,u,v)
        self.vstar, _ = sg.bayes()

    def _rows(self, ma: MaxAffine, wi):
        b = ma.b[wi]
        ok = np.isfinite(b)
        return b[ok], ma.S[ok]

    def node_lp(self, k, wi, cin, phi):
        sg, r = self.sg, self.r
        m = sg.m
        Hk = sg.H[k]
        dk = sg.H[k] - sg.H[k + 1] if k < m - 1 else 0.0
        br = sg.breach[wi]
        P = sg.P[k]
        beta = float((P * br).sum() * sg.E[k + 1])
        kids = [] if k == m - 1 else [(sg.idx[wi, j], P[j]) for j in np.where(~br & (P > 0))[0]]
        n = 1 + len(kids)
        obj = np.zeros(n)
        obj[0] = beta - Hk
        A, bb, gc, gp = [], [], [], []

        def add(row, rhs, dcin, dphi):
            A.append(row); bb.append(rhs); gc.append(dcin); gp.append(dphi)

        e0 = np.zeros(n); e0[0] = 1.0
        add(e0, cin, 1.0, 0.0)
        a0, s = self._rows(self.req[k], wi)
        for ai, si in zip(a0, s):
            row = np.zeros(n); row[0] = si
            add(row, phi + r - ai, 0.0, 1.0)
        if k < m - 1:
            # child feasibility for every safe child in the SUPPORT (adversary), not only P>0
            for j in np.where(~br)[0]:
                a1, s1 = self._rows(self.rreq[k + 1], sg.idx[wi, j])
                for ai, si in zip(a1, s1):
                    row = np.zeros(n); row[0] = si - dk
                    add(row, phi + r - ai, 0.0, 1.0)
        for j, (w2, p) in enumerate(kids):
            obj[1 + j] = p
            for (a, u, v) in self.cuts[k + 1].get(int(w2), [(0.0, 0.0, 0.0)]):
                row = np.zeros(n); row[0] = u + v * dk; row[1 + j] = -1.0
                add(row, -a - v * phi, 0.0, -v)
        A = np.array(A)
        # drop duplicate rows (identical child feasibility pieces)
        res = linprog(obj, A_ub=A, b_ub=np.array(bb), bounds=[(0.0, None)] + [(None, None)] * len(kids),
                      method="highs")
        if res.status != 0:
            raise RuntimeError(f"node LP status {res.status} at k={k}")
        val = res.fun + cin * Hk
        mu = res.ineqlin.marginals
        g_c = Hk + float(mu @ np.array(gc))
        g_p = float(mu @ np.array(gp))
        return val, float(np.clip(res.x[0], 0.0, cin)), (val - g_c * cin - g_p * phi, g_c, g_p)

    def fast_choose(self, k, wi, cin, phi, iters=80):
        """argmin of the node objective by golden-section search on the convex PL
        objective over the exact robust interval (no LP; used for evaluation)."""
        sg, r, m = self.sg, self.r, self.sg.m
        Hk = sg.H[k]
        dk = sg.H[k] - sg.H[k + 1] if k < m - 1 else 0.0
        br = sg.breach[wi]
        P = sg.P[k]
        beta = float((P * br).sum() * sg.E[k + 1])
        a0, s0 = self._rows(self.req[k], wi)
        lo, hi = 0.0, cin
        for ai, si in zip(a0, s0):
            if si > 0: hi = min(hi, (phi + r - ai) / si)
            elif si < 0: lo = max(lo, (phi + r - ai) / si)
        if k < m - 1:
            for j in np.where(~br)[0]:
                a1, s1 = self._rows(self.rreq[k + 1], sg.idx[wi, j])
                for ai, si in zip(a1, s1 - dk):
                    if si > 0: hi = min(hi, (phi + r - ai) / si)
                    elif si < 0: lo = max(lo, (phi + r - ai) / si)
        hi = max(hi, lo)
        blocks = []
        if k < m - 1:
            for j in np.where(~br & (P > 0))[0]:
                cs = np.array(self.cuts[k + 1].get(int(sg.idx[wi, j]), [(0.0, 0.0, 0.0)]))
                blocks.append((P[j], cs[:, 0] + cs[:, 2] * phi, cs[:, 1] + cs[:, 2] * dk))

        def f(c):
            v = (beta - Hk) * c
            for p, A0, A1 in blocks:
                v += p * np.max(A0 + A1 * c)
            return v
        a, b = lo, hi
        gr = (np.sqrt(5) - 1) / 2
        x1, x2 = b - gr * (b - a), a + gr * (b - a)
        f1, f2 = f(x1), f(x2)
        for _ in range(iters):
            if b - a < 1e-10:
                break
            if f1 <= f2:
                b, x2, f2 = x2, x1, f1
                x1 = b - gr * (b - a); f1 = f(x1)
            else:
                a, x1, f1 = x1, x2, f2
                x2 = a + gr * (b - a); f2 = f(x2)
        cands = [lo, hi, 0.5 * (a + b)]
        return min(cands, key=f)

    def bayes_cost(self, g_paths):
        sg = self.sg
        _, act = sg.bayes()
        n, m = len(g_paths), sg.m
        cost = np.zeros(n)
        w = np.zeros(n, int)
        on = np.ones(n, bool)
        for k in range(1, m + 1):
            w = w + g_paths[:, k - 1]
            br = on & (w > sg.B)
            cost[br] += sg.E[k]
            on &= ~br
            if k == m:
                break
            wi = np.clip(w - sg.wlo, 0, sg.nW - 1)
            st = on & act[k][wi]
            cost[st] += sg.H[k]
            on &= ~st
        return cost

    def forward(self, g_paths, record=True, fast=False):
        sg = self.sg
        n, m = len(g_paths), sg.m
        pts = []
        cost = np.zeros(n)
        for i in range(n):
            w, c, phi, cprev = 0, 1.0, 0.0, 1.0
            for k in range(1, m + 1):
                w += int(g_paths[i, k - 1])
                if w > sg.B:
                    cost[i] += c * sg.E[k]
                    break
                if k == m:
                    break
                wi = int(np.clip(w - sg.wlo, 0, sg.nW - 1))
                if k > 1:
                    phi += (sg.H[k - 1] - sg.H[k]) * c
                if record:
                    pts.append((k, wi, c, phi))
                cn = self.fast_choose(k, wi, c, phi) if fast else self.node_lp(k, wi, c, phi)[1]
                cost[i] += (c - cn) * sg.H[k]
                c = cn
        return cost, pts

    def backward(self, pts):
        for (k, wi, c, phi) in sorted(pts, key=lambda t: -t[0]):
            _, _, cut = self.node_lp(k, wi, c, phi)
            self.cuts[k].setdefault(wi, [(0.0, 0.0, 0.0)]).append(cut)

    def stage1(self):
        sg = self.sg
        w0 = sg.w0
        return [(1, int(sg.idx[w0, j]), 1.0, 0.0) for j in np.where(~sg.breach[w0])[0]]

    def lower_bound(self):
        sg = self.sg
        tot = 0.0
        for j, p in enumerate(sg.P[0]):
            if sg.breach[sg.w0, j]:
                tot += p * sg.E[1]
            elif p > 0:
                cs = self.cuts[1].get(int(sg.idx[sg.w0, j]), [(0.0, 0.0, 0.0)])
                tot += p * max(a + u for (a, u, v) in cs)
        return tot - self.vstar


def run(sg: StageGrid, r: float, iters=8, n_fwd=30, n_eval=2000, seed=0, log=None):
    rng = np.random.default_rng(seed)
    d = GridDDP(sg, r)
    hist = []
    ev = np.stack([rng.choice(sg.g, size=n_eval, p=sg.P[k]) for k in range(sg.m)], 1)
    for it in range(iters):
        gp = np.stack([rng.choice(sg.g, size=n_fwd, p=sg.P[k]) for k in range(sg.m)], 1)
        _, pts = d.forward(gp)
        d.backward(pts + d.stage1())
        lb = d.lower_bound()
        hist.append(lb)
        if log:
            log(f"  iter {it}: LB {lb:.4f}")
    cost, _ = d.forward(ev, record=False, fast=True)
    diff = cost - d.bayes_cost(ev)                 # common random numbers
    ub = float(diff.mean())
    se = float(diff.std() / np.sqrt(len(diff)))
    return hist, ub, se, ev
