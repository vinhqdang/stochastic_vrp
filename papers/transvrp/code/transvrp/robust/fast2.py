"""Vectorised exact r* and the budget-state greedy for stage-only H_k and E_f
(the benchmark structure), on a dense load grid.

Requirement functions req_k(W, .) are convex and piecewise linear with slopes in a
finite stage-wise set S_k (THEORY_V5.md section 10, Lemma 9), so they are stored
exactly as max-affine functions  req(c) = max_{s in S_k} (b[W, s] + s c)  with
b = -inf for absent slopes.  All operations (max over children, running minimum,
adding the line -Delta_k c) are exact on this representation.

Grid conventions: loads W in {wlo..B} (integers), increments g in gvals with law P[k]
(row k-1 for stop k), H[k] for k = 1..m-1, E[f] for f = 1..m (index 0 unused).
Loads that would fall below wlo are clipped to wlo (choose wlo low enough).
"""
from __future__ import annotations

import numpy as np

NEG = -np.inf


class MaxAffine:
    def __init__(self, S, b):
        self.S = np.asarray(S, float)          # (nS,)
        self.b = np.asarray(b, float)          # (nW, nS)

    def __call__(self, c):
        """c: scalar or array of shape (nW,) or (nW, K): row-wise evaluation."""
        c = np.asarray(c, float)
        if c.ndim == 0:
            return np.max(self.b + self.S[None, :] * c, axis=-1)
        if c.ndim == 1:
            return np.max(self.b + self.S[None, :] * c[:, None], axis=-1)
        return np.max(self.b[:, None, :] + self.S[None, None, :] * c[:, :, None], axis=-1)

    def minimum(self):
        """min over c in [0,1] for every row: attained at 0, 1 or a pairwise crossing."""
        S, b = self.S, self.b
        cand = [np.zeros(1), np.ones(1)]
        dS = S[:, None] - S[None, :]
        with np.errstate(divide="ignore", invalid="ignore"):
            # crossing c of lines i, j: (b_j - b_i) / (S_i - S_j), per row
            X = (b[:, None, :] - b[:, :, None]) / dS[None, :, :]
        X = np.where(np.isfinite(X) & (X > 0) & (X < 1), X, 0.0).reshape(len(b), -1)
        vals = np.concatenate([self(0.0)[:, None], self(1.0)[:, None], self(X)], 1)
        return vals.min(1)

    def running_min(self):
        """g(c) = min_{c' <= c} f(c') = max(min f, max_{s<0} (b_s + s c))."""
        neg = self.S < 0
        S = np.concatenate([self.S[neg], [0.0]])
        b = np.concatenate([self.b[:, neg], self.minimum()[:, None]], 1)
        return MaxAffine(S, b)

    def interval(self, level, cap):
        """{c in [0, cap] : f(c) <= level} per row (convex => interval); returns lo, hi
        with lo > hi meaning empty."""
        S, b = self.S[None, :], self.b
        lv = np.asarray(level, float)[:, None]
        with np.errstate(divide="ignore", invalid="ignore"):
            r = (lv - b) / S
        hi = np.where(S > 0, r, np.inf).min(1)
        lo = np.where(S < 0, r, -np.inf).max(1)
        bad = np.where(S == 0, b > lv[:, :1] + 1e-12, False).any(1)
        lo = np.maximum(lo, 0.0)
        hi = np.minimum(hi, cap)
        lo = np.where(bad, 2.0, lo)
        return lo, hi


def _merge(parts, nW):
    """parts: list of (S, b) blocks; returns a MaxAffine on the union of slopes."""
    S_all = np.unique(np.round(np.concatenate([p[0] for p in parts]), 12))
    b = np.full((nW, len(S_all)), NEG)
    for S, bb in parts:
        idx = np.searchsorted(S_all, np.round(S, 12))
        for j, i in enumerate(idx):
            b[:, i] = np.maximum(b[:, i], bb[:, j])
    keep = np.isfinite(b).any(0)
    return MaxAffine(S_all[keep], b[:, keep])


class StageGrid:
    def __init__(self, m, gvals, P, B, H, E, wlo):
        self.m, self.B, self.wlo = m, int(B), int(wlo)
        self.g = np.asarray(gvals, int)
        self.P = [np.asarray(p, float) for p in P]
        self.H = np.asarray(H, float)          # H[k], k = 1..m-1 (H[0] unused)
        self.E = np.asarray(E, float)          # E[f], f = 1..m
        self.W = np.arange(self.wlo, self.B + 1)
        self.nW = len(self.W)
        nxt = self.W[:, None] + self.g[None, :]
        self.breach = nxt > self.B
        self.idx = np.clip(nxt - self.wlo, 0, self.nW - 1)
        self.w0 = -self.wlo                     # index of W = 0
        self.Hlow = np.minimum.accumulate(np.concatenate([[np.inf], self.H[1:m]]))
        self._req = None

    # ---------------------------------------------------------------- requirement
    def requirements(self):
        """req[k] (k = 1..m-1) as MaxAffine over the load grid, at r = 0."""
        if self._req is not None:
            return self._req
        m, H, E = self.m, self.H, self.E
        req = [None] * m
        for k in range(m - 1, 0, -1):
            anyb = self.breach.any(1)
            parts = []
            Eb = E[k + 1]
            b = np.where(anyb, H[1] - min(Eb, self.Hlow[k]), NEG)
            parts.append((np.array([Eb - H[k]]), b[:, None]))
            if k == m - 1:
                anys = (~self.breach).any(1)
                parts.append((np.array([-H[k]]), np.where(anys, H[1], NEG)[:, None]))
            else:
                rm = req[k + 1].running_min()
                # max over safe children of rm(child), then add -Delta_k c
                bb = np.where(~self.breach[:, :, None], rm.b[self.idx], NEG).max(1)
                parts.append((rm.S - (H[k] - H[k + 1]), bb))
            req[k] = _merge(parts, self.nW)
        self._req = req
        return req

    def rstar(self, reach1=None):
        req = self.requirements()
        # stage-1 loads reachable from W_0 = 0 without breach
        cols = self.idx[self.w0][~self.breach[self.w0]]
        if len(cols) == 0 or self.m < 2:
            return 0.0
        return max(0.0, float(req[1].minimum()[cols].max()))

    # ---------------------------------------------------------------- Bayes and greedy
    def bayes(self):
        m, H, E = self.m, self.H, self.E
        V = np.zeros(self.nW)
        act = [None] * m
        for k in range(m - 1, -1, -1):
            cont = (self.P[k][None, :] * np.where(self.breach, E[k + 1], V[self.idx])).sum(1)
            if k == 0:
                return float(cont[self.w0]), act
            act[k] = H[k] < cont
            V = np.where(act[k], H[k], cont)

    def simulate_greedy(self, r, n=20000, seed=0, g_paths=None):
        """Monte Carlo cost of the budget-state greedy under the advice law (or on given
        increment paths).  Returns mean cost, its std error, and the Bayes value."""
        req = self.requirements()
        vstar, act = self.bayes()
        rng = np.random.default_rng(seed)
        m = self.m
        if g_paths is None:
            g_paths = np.stack([rng.choice(self.g, size=n, p=self.P[k]) for k in range(m)], 1)
        n = len(g_paths)
        w = np.zeros(n, int)
        c = np.ones(n)
        phi = np.zeros(n)
        cost = np.zeros(n)
        alive = np.ones(n, bool)                 # not breached and not finished
        for k in range(1, m + 1):
            w = w + g_paths[:, k - 1]
            br = alive & (w > self.B)
            cost[br] += c[br] * self.E[k]
            alive &= ~br
            if k == m:
                break
            wi = np.clip(w - self.wlo, 0, self.nW - 1)
            if k > 1:
                phi = phi + (self.H[k - 1] - self.H[k]) * cprev
            f = MaxAffine(req[k].S, req[k].b[wi])
            lo, hi = f.interval(phi + r, c)
            tgt = np.where(act[k][wi], 0.0, c)
            cn = np.where(alive, np.minimum(np.maximum(tgt, lo), hi), c)
            assert (lo[alive] <= hi[alive] + 1e-9).all(), "r below r*"
            cost[alive] += (c - cn)[alive] * self.H[k]
            cprev = c = cn
        return float(cost.mean()), float(cost.std() / np.sqrt(n)), vstar

    # ---------------------------------------------------------------- certified lower bound
    def stop_dp(self, forced, forbidden):
        """Deterministic optimal stopping under the advice with forced / forbidden stop
        masks (arrays (m, nW)); returns the expected cost from W_0 = 0."""
        m, H, E = self.m, self.H, self.E
        V = np.zeros(self.nW)
        for k in range(m - 1, -1, -1):
            cont = (self.P[k][None, :] * np.where(self.breach, E[k + 1], V[self.idx])).sum(1)
            if k == 0:
                return float(cont[self.w0])
            stop = np.where(forced[k], True, np.where(forbidden[k], False, H[k] < cont))
            V = np.where(stop, H[k], cont)

    def boxes(self, r):
        """Necessary per-state survival boxes.  Phi(h) <= Phimax_k(W_k), computed by a
        forward max-DP that uses the caps already derived at earlier stages:
          Phimax_{k+1}(w') = max_{w -> w'} Phimax_k(w) + (Delta_k)_+ U_k(w) + (Delta_k)_- L_k(w),
        and c(h) in {c : req_k(W, c) - r <= Phimax_k(W)}; floors propagated to ancestors."""
        req = self.requirements()
        m = self.m
        L = np.zeros((m, self.nW))
        U = np.ones((m, self.nW))
        phimax = np.full(self.nW, -np.inf)
        phimax[self.idx[self.w0][~self.breach[self.w0]]] = 0.0     # stage 1
        for k in range(1, m):
            ok = np.isfinite(phimax)
            lo, hi = req[k].interval(np.where(ok, phimax, 0.0) + r, np.ones(self.nW))
            L[k], U[k] = np.where(ok, lo, 0.0), np.where(ok, hi, 1.0)
            if k < m - 1:
                d = self.H[k] - self.H[k + 1]
                gain = np.where(ok, phimax + max(d, 0) * np.clip(U[k], 0, 1)
                                + min(d, 0) * np.clip(L[k], 0, 1), -np.inf)
                nxt = np.full(self.nW, -np.inf)
                src = np.where(ok)[0]
                for j in range(len(self.g)):
                    s_ok = src[~self.breach[src, j]]
                    np.maximum.at(nxt, self.idx[s_ok, j], gain[s_ok])
                phimax = nxt
        for k in range(m - 2, 0, -1):
            child = np.where(self.breach, -np.inf, L[k + 1][self.idx]).max(1)
            L[k] = np.maximum(L[k], child)
        return L, U

    def lower_bound(self, r, bins=40):
        """Certified lower bound on F(r): the box relaxation, integrated over theta with
        `bins` bins; inside a bin only the constraints valid for the whole bin are kept
        (forced if U <= lo, forbidden if L > hi), which relaxes each layer further."""
        vstar, _ = self.bayes()
        L, U = self.boxes(r)
        reach = self._reach()
        L = np.where(reach, L, 0.0)
        U = np.where(reach, U, 1.0)
        edges = np.linspace(0, 1, bins + 1)
        tot = 0.0
        for lo, hi in zip(edges[:-1], edges[1:]):
            tot += (hi - lo) * (self.stop_dp(U <= lo, L > hi) - vstar)
        return tot

    def _reach(self):
        R = np.zeros((self.m, self.nW), bool)
        cur = np.zeros(self.nW, bool)
        cur[self.w0] = True
        for k in range(1, self.m):
            src = np.where(cur)[0]
            nxt = np.zeros(self.nW, bool)
            nxt[self.idx[src][~self.breach[src]]] = True
            R[k] = cur = nxt
        return R
