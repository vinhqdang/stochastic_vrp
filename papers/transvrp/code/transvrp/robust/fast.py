"""Vectorised single-coin frontier for a constant handoff cost on a dense load grid
(for timing at realistic sizes; agrees with policies.layered_frontier on small cases).

Stage-homogeneous support for brevity: g_k in {gmin..gmax} with law P[k] (array), loads
on the grid {wlo..B}; breach cost E[f](W) for W > B given as a callable on arrays."""
from __future__ import annotations

import numpy as np


class Grid:
    def __init__(self, m, gvals, P, B, H, Efun, wlo):
        self.m, self.g, self.P, self.B, self.H, self.E, self.wlo = m, np.asarray(gvals), P, B, H, Efun, wlo
        self.W = np.arange(wlo, B + 1)                       # grid of safe loads
        self.nW = len(self.W)
        # next-load indices and breach masks, shape (nW, |G|)
        nxt = self.W[:, None] + self.g[None, :]
        self.breach = nxt > B
        self.below = nxt < wlo                                 # clipped to grid floor
        self.idx = np.clip(nxt - wlo, 0, self.nW - 1)
        self.nxt = nxt
        self.reach = self._reach()
        self.safe = self._safe()
        self.danger = self.breach.any(axis=1)

    def _reach(self):
        R = np.zeros((self.m + 1, self.nW), bool)
        R[0, -self.wlo] = True
        for k in range(1, self.m + 1):
            src = np.where(R[k - 1])[0]
            tgt = self.idx[src][~self.breach[src]]
            R[k, tgt] = True
        return R

    def _safe(self):
        S = np.zeros((self.m + 1, self.nW), bool)
        S[self.m] = True
        for k in range(self.m - 1, -1, -1):
            S[k] = (~self.breach & S[k + 1][self.idx]).any(axis=1)
        return S

    def ebreach(self, f):
        return np.where(self.breach, self.E(f, self.nxt), 0.0)

    def stop_dp(self, forced, forbidden):
        """forced/forbidden: bool arrays (m, nW) over decision stages (row 0 unused)."""
        V = np.zeros(self.nW)
        for k in range(self.m - 1, -1, -1):
            Pk = self.P[k][None, :]
            cont = (Pk * np.where(self.breach, self.ebreach(k + 1), V[self.idx])).sum(1)
            if k == 0:
                V = cont
                break
            stop = np.where(forced[k], True, np.where(forbidden[k], False, self.H < cont))
            V = np.where(stop, self.H, cont)
        return V[-self.wlo]

    def boxes(self, r):
        m, H = self.m, self.H
        U = np.ones((m, self.nW))
        L = np.zeros((m, self.nW))
        for k in range(1, m):
            Eb = np.where(self.breach, self.ebreach(k + 1), -np.inf)
            Emax = Eb.max(1)
            cap = np.where(Emax > H, r / np.maximum(Emax - H, 1e-300), 1.0)
            Ec = np.where(self.breach, self.ebreach(k + 1), np.inf).min(1)
            flo = np.where(Ec < H, 1 - r / np.maximum(H - Ec, 1e-300), 0.0)
            U[k] = np.minimum(1.0, cap)
            L[k] = np.maximum(np.where(self.safe[k], 1 - r / H, 0.0), flo)
            L[k] = np.maximum(L[k], 0.0)
        for k in range(m - 2, 0, -1):                          # propagate floors
            child = np.where(self.breach, -np.inf, L[k + 1][self.idx]).max(1)
            L[k] = np.maximum(L[k], child)
        L[:, :] = np.where(self.reach[:m], L, 0.0)
        U[:, :] = np.where(self.reach[:m], U, 1.0)
        return L, U

    def frontier(self, r, max_layers=None):
        vstar = self.stop_dp(np.zeros((self.m, self.nW), bool), np.zeros((self.m, self.nW), bool))
        L, U = self.boxes(r)
        if (L[1:] > U[1:] + 1e-12).any():
            return np.inf, 0
        cuts = np.unique(np.clip(np.concatenate([[0.0, 1.0], L[1:].ravel(), U[1:].ravel()]), 0, 1))
        tot = 0.0
        for lo, hi in zip(cuts[:-1], cuts[1:]):
            th = 0.5 * (lo + hi)
            tot += (hi - lo) * (self.stop_dp(U <= th, L > th) - vstar)
        return tot, len(cuts) - 1
