"""Sequence-form LPs: minimax regret r* and the consistency-robustness frontier F(r).

Variables: survival plan c(h) for every non-breached prefix h of length 0..m-1.
  c(root) = 1 (or free in [0,1] with handoff cost H(0,0) if allow_root);
  c(h) <= c(parent(h))                       (handoff mass is non-negative);
  0 <= c <= 1.
Robustness: for every terminal history t (breach prefix or full safe sequence; every full
sequence g of the box maps to exactly one t):
  cost_t(c) - OPT(t) <= r.
Consistency: sum_t P^(t) cost_t(c) - V*.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import lil_matrix

from .model import Tree, bayes, build_tree, terminal_row


def _rows(tree: Tree):
    inst = tree.inst
    n = len(tree.prefixes)
    T = len(tree.terminals)
    A = lil_matrix((T, n))
    const = np.zeros(T)
    opt = np.zeros(T)
    for r, t in enumerate(tree.terminals):
        coef, o = terminal_row(tree, t)
        for i, a in coef.items():
            A[r, i] += a
        if inst.allow_root:
            H0 = inst.H(0, 0)
            A[r, 0] -= H0
            const[r] = H0
            o = min(o, H0)
        opt[r] = o
    return A.tocsr(), const, opt


def _mono(tree: Tree):
    n = len(tree.prefixes)
    M = lil_matrix((n - 1, n))
    for r, h in enumerate(tree.prefixes[1:]):
        M[r, tree.index[h]] = 1.0
        M[r, tree.index[h[:-1]]] = -1.0
    return M.tocsr()


def _bounds(tree: Tree):
    b = [(0.0, 1.0)] * len(tree.prefixes)
    if not tree.inst.allow_root:
        b[0] = (1.0, 1.0)
    return b


def solve_rstar(inst, tree: Tree | None = None):
    """r* = min_pi max_g regret.  Returns (r*, plan)."""
    from scipy.sparse import hstack, vstack, csr_matrix
    tree = tree or build_tree(inst)
    A, const, opt = _rows(tree)
    M = _mono(tree)
    n = A.shape[1]
    T = A.shape[0]
    # variables [c, r]
    A1 = hstack([A, -np.ones((T, 1))])
    A2 = hstack([M, csr_matrix((M.shape[0], 1))])
    Aub = vstack([A1, A2]).tocsr()
    bub = np.concatenate([opt - const, np.zeros(M.shape[0])])
    cobj = np.zeros(n + 1)
    cobj[-1] = 1.0
    res = linprog(cobj, A_ub=Aub, b_ub=bub, bounds=_bounds(tree) + [(None, None)],
                  method="highs")
    assert res.status == 0, res.message
    return float(res.x[-1]), res.x[:-1]


def solve_frontier(inst, r: float, tree: Tree | None = None, vstar: float | None = None):
    """F(r) = min consistency s.t. robustness <= r.  Returns (F, plan) or (inf, None)."""
    from scipy.sparse import vstack
    tree = tree or build_tree(inst)
    A, const, opt = _rows(tree)
    M = _mono(tree)
    p = np.array([t[2] for t in tree.terminals])
    cobj = A.T @ p
    c0 = float(p @ const)
    Aub = vstack([A, M]).tocsr()
    bub = np.concatenate([r + opt - const, np.zeros(M.shape[0])])
    res = linprog(cobj, A_ub=Aub, b_ub=bub, bounds=_bounds(tree), method="highs")
    if res.status == 2:
        return float("inf"), None
    assert res.status == 0, res.message
    if vstar is None:
        vstar = bayes(inst)[0]
    return float(res.fun + c0 - vstar), res.x


def frontier_curve(inst, rs, tree=None):
    tree = tree or build_tree(inst)
    vstar = bayes(inst)[0]
    return [solve_frontier(inst, r, tree, vstar)[0] for r in rs]
