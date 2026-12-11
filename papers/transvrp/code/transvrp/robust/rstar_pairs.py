"""Two-path lower bound on r* for general costs H(k, W), E(f, W) (Proposition 4 of
THEORY_V5.md).  Valid always; tight for constant H (Theorem 2), not tight in general."""
from __future__ import annotations

import numpy as np

from .model import Instance, build_tree, reachable_loads


def after_divergence_opt(inst: Instance):
    """Omax/Omin[(k,w)]: max/min over continuations from the non-breached state (k, w)
    of the clairvoyant cost restricted to decisions at stages >= k
    (min of H's at stages k..f-1 and E_f; 0 for a safe completion)."""
    m = inst.m
    reach = reachable_loads(inst)
    Omax, Omin = {}, {}
    for k in range(m, 0, -1):
        for w in reach[k]:
            if k == m:
                Omax[(k, w)] = Omin[(k, w)] = 0.0
                continue
            mx, mn = -np.inf, np.inf
            for g in inst.G[k]:
                w2 = w + g
                if w2 > inst.B:
                    v1 = v2 = inst.E(k + 1, w2)
                else:
                    v1, v2 = Omax[(k + 1, w2)], Omin[(k + 1, w2)]
                mx, mn = max(mx, v1), min(mn, v2)
            Hk = inst.H(k, w)
            Omax[(k, w)], Omin[(k, w)] = min(Hk, mx), min(Hk, mn)
    return Omax, Omin


def pair_lower_bound(inst: Instance) -> float:
    """max over non-breached prefixes h (len k >= 1) and distinct next increments a != b
    of the two-path value (h_ - O_b)(O_a - h_)/(O_a - O_b) for O_b < h_ < O_a, where
    h_ = min handoff cost along h, O_a = Omax of child a, O_b = Omin of child b."""
    Omax, Omin = after_divergence_opt(inst)
    tree = build_tree(inst)
    r = 0.0
    for h in tree.prefixes:
        k = len(h)
        if k == 0:
            continue
        w = tree.load[h]
        hl = min(inst.H(j, tree.load[h[:j]]) for j in range(1, k + 1))
        ch = []
        for g in inst.G[k]:
            w2 = w + g
            if w2 > inst.B:
                e = inst.E(k + 1, w2)
                ch.append((e, e))
            else:
                ch.append((Omax[(k + 1, w2)], Omin[(k + 1, w2)]))
        for i, (oa, _) in enumerate(ch):
            for j, (_, ob) in enumerate(ch):
                if i != j and ob < hl < oa:
                    r = max(r, (hl - ob) * (oa - hl) / (oa - ob))
    return r
