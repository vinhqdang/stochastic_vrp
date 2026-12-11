"""Exact small-instance model for TRANSVRP v5 (robust recourse with advice).

One route, stops k = 1..m, increments g_k in finite sets G_k, load W_k = sum_{j<=k} g_j,
W_0 = 0 <= B.  Breach at the first f with W_f > B costs E(f, W_f) and ends the route.
After observing stop k (1 <= k <= m-1, no breach yet) the dispatcher may hand off at
cost H(k, W_k).  No handoff before stop 1 (unless ``allow_root``), none after the last
stop, none after a breach.

A (behavioural, possibly randomised) policy is represented in sequence form by its
*survival plan* c(h): the probability that the dispatcher is still on the route after
the decision taken at the non-breached prefix h (len(h) = 0..m-1).  c(root) = 1 unless
``allow_root``; handoff mass at h is c(parent(h)) - c(h) >= 0.

Everything is enumerated exactly; meant for m <= 6 and |G_k| <= 5.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Sequence, Tuple

import numpy as np

Prefix = Tuple[int, ...]


def _const(v: float) -> Callable[[int, int], float]:
    return lambda k, w: float(v)


@dataclass
class Instance:
    G: List[List[int]]                 # G[k-1] = support of g_k
    P: List[List[float]]               # advice: product law, P[k-1][i] = P^(g_k = G[k-1][i])
    B: int
    H: Callable[[int, int], float]     # handoff cost after stop k at load W
    E: Callable[[int, int], float]     # breach cost at stop f with load W_f
    allow_root: bool = False
    name: str = ""
    const_costs: Tuple[float, float] | None = None  # (H, E) when both are constant
    const_H: float | None = None                    # H when the handoff cost is constant

    @property
    def m(self) -> int:
        return len(self.G)


def make_instance(G, B, H, E, P=None, allow_root=False, name="") -> Instance:
    """H, E: numbers (constant costs) or callables (k, W) -> cost."""
    G = [list(map(int, g)) for g in G]
    if P is None:
        P = [[1.0 / len(g)] * len(g) for g in G]
    P = [list(map(float, p)) for p in P]
    for g, p in zip(G, P):
        assert len(g) == len(p) and abs(sum(p) - 1) < 1e-9 and min(p) >= 0
    cc = None
    if not callable(H) and not callable(E):
        cc = (float(H), float(E))
    Hf = H if callable(H) else _const(H)
    Ef = E if callable(E) else _const(E)
    cH = None if callable(H) else float(H)
    return Instance(G, P, int(B), Hf, Ef, allow_root, name, cc, cH)


def with_advice(inst: Instance, P) -> Instance:
    return Instance(inst.G, [list(map(float, p)) for p in P], inst.B, inst.H, inst.E,
                    inst.allow_root, inst.name, inst.const_costs, inst.const_H)


# ----------------------------------------------------------------------------- tree
@dataclass
class Tree:
    inst: Instance
    prefixes: List[Prefix]                    # non-breached prefixes of length 0..m-1
    index: Dict[Prefix, int]
    load: Dict[Prefix, int]
    prob: Dict[Prefix, float]                 # advice probability of the prefix
    # terminal histories: (prefix incl. last stop, breach stop f or None, prob)
    terminals: List[Tuple[Prefix, int | None, float]] = field(default_factory=list)


def build_tree(inst: Instance) -> Tree:
    m, B = inst.m, inst.B
    prefixes: List[Prefix] = [()]
    load = {(): 0}
    prob = {(): 1.0}
    terminals = []
    frontier = [()]
    for k in range(1, m + 1):
        nxt = []
        for h in frontier:
            for g, p in zip(inst.G[k - 1], inst.P[k - 1]):
                hh = h + (g,)
                w = load[h] + g
                ph = prob[h] * p
                if w > B:
                    terminals.append((hh, k, ph))
                    load[hh] = w
                    prob[hh] = ph
                elif k == m:
                    terminals.append((hh, None, ph))
                    load[hh] = w
                    prob[hh] = ph
                else:
                    load[hh] = w
                    prob[hh] = ph
                    nxt.append(hh)
                    prefixes.append(hh)
        frontier = nxt
    index = {h: i for i, h in enumerate(prefixes)}
    return Tree(inst, prefixes, index, load, prob, terminals)


def terminal_row(tree: Tree, term) -> Tuple[Dict[int, float], float]:
    """Cost of a terminal history as an affine function of the survival plan:
    returns (coeffs over prefix indices, OPT of the sequence)."""
    inst = tree.inst
    hh, f, _ = term
    last = (f - 1) if f is not None else inst.m - 1   # last decision prefix length
    coef: Dict[int, float] = {}
    hs = []
    for k in range(1, last + 1):
        h, par = hh[:k], hh[:k - 1]
        Hk = inst.H(k, tree.load[h])
        hs.append(Hk)
        coef[tree.index[par]] = coef.get(tree.index[par], 0.0) + Hk
        coef[tree.index[h]] = coef.get(tree.index[h], 0.0) - Hk
    if inst.allow_root:
        H0 = inst.H(0, 0)
        hs.append(H0)
        # mass handed off at root = 1 - c(root)
    if f is not None:
        Ef = inst.E(f, tree.load[hh])
        coef[tree.index[hh[:f - 1]]] = coef.get(tree.index[hh[:f - 1]], 0.0) + Ef
        opt = min([Ef] + hs)
    else:
        opt = min([0.0] + hs)
    return coef, opt


def root_const(tree: Tree, term) -> float:
    """Constant term of the cost (root handoff 1 - c(root) at H_0)."""
    if not tree.inst.allow_root:
        return 0.0
    return tree.inst.H(0, 0)


def path_costs(tree: Tree, c: np.ndarray):
    """Expected cost of every terminal history under plan c, and its OPT."""
    out = []
    for t in tree.terminals:
        coef, opt = terminal_row(tree, t)
        v = sum(a * c[i] for i, a in coef.items())
        if tree.inst.allow_root:
            v += tree.inst.H(0, 0) * (1 - c[0])
        out.append((v, opt))
    return out


def robustness(tree: Tree, c: np.ndarray) -> float:
    return max(v - o for v, o in path_costs(tree, c))


def expected_cost(tree: Tree, c: np.ndarray) -> float:
    pc = path_costs(tree, c)
    return sum(t[2] * v for t, (v, _) in zip(tree.terminals, pc))


# ----------------------------------------------------------------------------- Bayes
def bayes(inst: Instance):
    """Bayes (advice-optimal) value V* and decision table over (k, W).
    Returns V0, cont[(k,W)] (per-unit continuation value), act[(k,W)] (True=handoff)."""
    m, B = inst.m, inst.B
    reach = reachable_loads(inst)
    V = {}
    cont = {}
    act = {}
    for k in range(m, -1, -1):
        for w in reach[k]:
            if k == m:
                V[(k, w)] = 0.0
                continue
            cv = 0.0
            for g, p in zip(inst.G[k], inst.P[k]):
                w2 = w + g
                cv += p * (inst.E(k + 1, w2) if w2 > B else V[(k + 1, w2)])
            cont[(k, w)] = cv
            can = (k >= 1) or inst.allow_root
            if can and inst.H(k, w) < cv - 1e-12:
                V[(k, w)] = inst.H(k, w)
                act[(k, w)] = True
            else:
                V[(k, w)] = cv
                act[(k, w)] = False
    return V[(0, 0)], cont, act


def reachable_loads(inst: Instance) -> List[List[int]]:
    reach = [[0]]
    for k in range(1, inst.m + 1):
        s = set()
        for w in reach[-1]:
            for g in inst.G[k - 1]:
                if w + g <= inst.B:
                    s.add(w + g)
        reach.append(sorted(s))
    return reach


def danger(inst: Instance, k: int, w: int) -> bool:
    """Some g_{k+1} breaches from (k, w)."""
    return k < inst.m and any(w + g > inst.B for g in inst.G[k])


def safe_completable(inst: Instance):
    """S[(k,w)] = exists a continuation that never breaches."""
    reach = reachable_loads(inst)
    S = {}
    for k in range(inst.m, -1, -1):
        for w in reach[k]:
            if k == inst.m:
                S[(k, w)] = True
            else:
                S[(k, w)] = any(w + g <= inst.B and S.get((k + 1, w + g), False)
                                for g in inst.G[k])
    return S


def plan_from_conditional(tree: Tree, q: Callable[[Prefix, int], float]) -> np.ndarray:
    """Survival plan from a behavioural policy q(prefix, W) = conditional handoff prob."""
    c = np.zeros(len(tree.prefixes))
    for i, h in enumerate(tree.prefixes):
        k = len(h)
        if k == 0:
            c[i] = 1.0 - (q(h, 0) if tree.inst.allow_root else 0.0)
        else:
            c[i] = c[tree.index[h[:-1]]] * (1.0 - q(h, tree.load[h]))
    return c
