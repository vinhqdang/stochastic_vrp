"""PYXIS launch / sortie policies (see SPEC.md, section Policies).

Every policy exposes plan(looks, k, n) -> Sortie or None, where n counts the slots
left including the current one and k the drones left. A Sortie carries the route and
the in-flight policy table used by engine.fly.
"""

from __future__ import annotations

import math

import numpy as np
from numba import njit

from engine import (CAP, CAND_TOP, NR, READINGS, Instance, Sortie, best_sortie, fly,
                    found_mass, marginal_gain, eval_policy, rule_table, _build_route, _plen, _local, _insert_once)

LEVELS = np.array([0.0, 0.01, 0.02, 0.04, 0.08, 0.16, 0.32])


def _seed(*parts) -> int:
    h = 1469598103
    for p in parts:
        h = ((h * 1000003) ^ int(p)) & 0x7FFFFFFF
    return h


def _nonempty(s: Sortie):
    return s if s.route.size else None


# --------------------------------------------------------------------------- #
# 1. Fleet price (mean-field DP)
# --------------------------------------------------------------------------- #
class FleetPrice:
    def __init__(self, inst: Instance, nsim: int = 200, ngrid: int = 60,
                 every: int = 99, seed: int = 0, factor: float = 1.0, cost: float = 0.0, before: bool = False, oneway: bool = True, skip: bool = False):
        self.inst = inst
        self.skip = skip                             # True: leave the slot unused when the table values that more than the sortie found
        self.oneway = oneway                         # False: every planned route ends at the base
        self.cost = float(cost)                      # value of a lost drone, in units of P(find)
        self.before = before                         # True: first design, price read before the gain of the sortie
        self.nsim = nsim
        self.ngrid = ngrid
        self.every = every                           # 99: value table computed once, before the first launch
        self.factor = factor
        self.seed = seed
        self._V = None
        self._M = None
        self._n_rec = None
        self._kmax = 0

    def _path(self, looks, w, T, seed):
        inst = self.inst
        lk = np.asarray(looks, dtype=np.float64).copy()
        ms, gs, ls = [], [], []
        for t in range(T):
            m = found_mass(inst, lk)
            sr = best_sortie(inst, lk, w, _seed(seed, t), oneway=self.oneway)
            ms.append(m)
            if sr.route.size:
                gs.append(sr.gain)
                ls.append(sr.loss)
                counts = np.zeros(inst.C)
                rng = np.random.default_rng(_seed(seed, t, 17))
                for _ in range(self.nsim):
                    comp, _lost = fly(inst, sr.route, sr.cont, rng)
                    counts[comp] += 1.0
                lk = lk + counts / self.nsim
            else:
                gs.append(0.0)
                ls.append(0.0)
        return np.array(ms), np.array(gs), np.array(ls)

    @staticmethod
    def _eval(ms, gs, ls, Fmax, mvec):
        if ms.size == 0:
            return np.zeros_like(mvec), np.zeros_like(mvec)
        og = np.interp(mvec, ms, gs)
        ol = np.interp(mvec, ms, ls)
        beyond = mvec > ms[-1]
        den = Fmax - ms[-1]
        if den > 1e-12:
            scale = np.clip((Fmax - mvec) / den, 0.0, 1.0)
        else:
            scale = np.zeros_like(mvec)
        og = np.where(beyond, gs[-1] * scale, og)
        ol = np.where(beyond, ls[-1] * scale, ol)
        return og, ol

    def _recompute(self, looks, kmax, T):
        inst = self.inst
        key = (T, kmax, self.seed, self.cost, self.oneway)
        fresh = not np.any(looks)
        cache = inst.__dict__.setdefault('_vcache', {})
        if fresh and key in cache:
            self._V, self._M, self._n_rec, self._kmax, self._G, self._L = cache[key]
            return
        Qtot = inst.mass
        M = np.linspace(0.0, Qtot, self.ngrid)
        nl = LEVELS.size
        G = np.zeros((nl, self.ngrid))
        Lg = np.zeros((nl, self.ngrid))
        pk = ('paths', T, self.seed, self.oneway)
        paths = cache.get(pk) if fresh else None     # the paths do not depend on the fleet size or the cost
        if paths is None:
            paths = [self._path(looks, float(w), T, _seed(self.seed, j, T)) for j, w in enumerate(LEVELS)]
            if fresh:
                cache[pk] = paths
        for j, (ms, gs, ls) in enumerate(paths):
            G[j], Lg[j] = self._eval(ms, gs, ls, Qtot, M)
        V = np.zeros((kmax + 1, T + 1, self.ngrid))
        C = self.cost * (1.0 - M)                    # a loss is paid only if the person is not yet found
        for n in range(1, T + 1):
            for k in range(1, kmax + 1):
                prev = V[k, n - 1]
                prevk = V[k - 1, n - 1]
                best = prev.copy()
                for j in range(nl):
                    m2 = np.minimum(M + G[j], Qtot)
                    vk = np.interp(m2, M, prev)
                    vk1 = np.interp(m2, M, prevk)
                    cand = G[j] + (1.0 - Lg[j]) * vk + Lg[j] * (vk1 - C)
                    best = np.maximum(best, cand)
                V[k, n] = best
        self._V = V
        self._M = M
        self._G, self._L = G, Lg
        self._n_rec = T
        self._kmax = kmax
        if fresh:
            cache[key] = (V, M, T, kmax, G, Lg)

    def plan(self, looks, k, n):
        if k <= 0 or n <= 0:
            return None
        if self._V is None or self._n_rec - n >= self.every or k > self._kmax:
            self._recompute(looks, k, n)
        m = found_mass(self.inst, looks)
        if self.before:
            return _nonempty(best_sortie(self.inst, looks, self.factor * self._price(k, n, m, 0.0), _seed(self.seed, n, k)))
        # the drone is worth what it can still find after this sortie: price at m + gain
        M, V = self._M, self._V
        g = np.array([np.interp(m, M, x) for x in self._G])
        l = np.array([np.interp(m, M, x) for x in self._L])
        w = self._price(k, n, m, g)
        a = np.interp(m + g, M, V[k, n - 1])
        j = int(np.argmax(g - l * w + a))
        best = None
        for gain in (float(g[j]), None):
            gain = best[1].gain if gain is None else gain
            w = self.factor * float(self._price(k, n, m, gain))
            sr = best_sortie(self.inst, looks, w, _seed(self.seed, n, k), oneway=self.oneway)
            v = self._total(k, n, m, sr)
            if best is None or v > best[0]:
                best = (v, sr)
        if self.skip and float(np.interp(m, M, V[k, n - 1])) > best[0]:
            return None
        return _nonempty(best[1])

    def _price(self, k, n, m, gain):
        """fall in the value of the mission when one drone is lost in a sortie with this gain"""
        M, V = self._M, self._V
        return np.maximum(0.0, np.interp(m + gain, M, V[k, n - 1]) - np.interp(m + gain, M, V[k - 1, n - 1])) + self.cost * (1.0 - m)

    def _total(self, k, n, m, sr):
        g, l = (sr.gain, sr.loss) if sr.route.size else (0.0, 0.0)
        return g - l * float(self._price(k, n, m, g)) + float(np.interp(m + g, self._M, self._V[k, n - 1]))


# --------------------------------------------------------------------------- #
# 2. Constant price
# --------------------------------------------------------------------------- #
class ConstantPrice:
    def __init__(self, inst: Instance, w: float, seed: int = 0):
        self.inst = inst
        self.w = float(w)
        self.seed = seed

    def plan(self, looks, k, n):
        if k <= 0 or n <= 0:
            return None
        return _nonempty(best_sortie(self.inst, looks, self.w, _seed(self.seed, n, k)))


# --------------------------------------------------------------------------- #
# 3-4. Loss-target bisection (per-slot budget, constant risk level)
# --------------------------------------------------------------------------- #
def _loss_bisect(inst, looks, target, seed):
    s0 = best_sortie(inst, looks, 0.0, seed)
    if s0.loss <= target or s0.route.size == 0:
        return s0
    lo, hi = 0.0, 0.01
    for _ in range(40):
        if best_sortie(inst, looks, hi, seed).loss <= target:
            break
        lo, hi = hi, hi * 2.0
    for _ in range(5):
        mid = 0.5 * (lo + hi)
        if best_sortie(inst, looks, mid, seed).loss <= target:
            hi = mid
        else:
            lo = mid
    return best_sortie(inst, looks, hi, seed)


class Budget:
    def __init__(self, inst: Instance, seed: int = 0):
        self.inst = inst
        self.seed = seed

    def plan(self, looks, k, n):
        if k <= 0 or n <= 0:
            return None
        return _nonempty(_loss_bisect(self.inst, looks, k / n, _seed(self.seed, n, k)))


class RiskLevel:
    def __init__(self, inst: Instance, delta: float, seed: int = 0):
        self.inst = inst
        self.delta = float(delta)
        self.seed = seed

    def plan(self, looks, k, n):
        if k <= 0 or n <= 0:
            return None
        return _nonempty(_loss_bisect(self.inst, looks, self.delta, _seed(self.seed, n, k)))


# --------------------------------------------------------------------------- #
# 5. Survival-constrained orienteering
# --------------------------------------------------------------------------- #
def _hazard_H(inst, route):
    """Accumulated hazard H = sum -log(1-h_v) + h_km * km (incl. return); survival = exp(-H)."""
    if route.size == 0:
        return 0.0
    return float(inst.hcost[route].sum() + inst.params.h_km * _plen(route, route.size,
                                                                 inst.grid.d0, inst.grid.D))


def survival_route(inst: Instance, looks, ps: float, reserve: float = 10.0):
    g = marginal_gain(inst, looks)
    p = inst.params
    beta = p.battery - reserve
    e1 = 2.0 * p.e_km * inst.grid.d0 + p.e_sweep
    cand = np.where((g > 0) & (e1 <= beta))[0]
    if cand.size == 0:
        return np.zeros(0, dtype=np.int64)
    cand = cand[np.argsort(-g[cand] / e1[cand], kind="stable")][:CAND_TOP].astype(np.int64)
    d0, D = inst.grid.d0, inst.grid.D
    best, bg = np.zeros(0, dtype=np.int64), 0.0
    for mu in (0.0, 30.0, 100.0, 300.0, 1000.0):     # weight of hazard in the insertion score; the bound itself always holds
        route = np.zeros(CAP, dtype=np.int64)
        L = _build_route(route, 0, cand, cand.size, g, 0.0, beta, mu, inst.hcost, d0, D,
                         p.e_km, p.e_sweep, p.h_km, 1.0, -math.log(ps))
        if g[route[:L]].sum() > bg:
            best, bg = route[:L].copy(), g[route[:L]].sum()
    return best


class Survival:
    def __init__(self, inst: Instance, ps: float, reserve: float = 10.0):
        self.inst = inst
        self.ps = float(ps)
        self.reserve = float(reserve)

    def plan(self, looks, k, n):
        if k <= 0 or n <= 0:
            return None
        route = survival_route(self.inst, looks, self.ps, self.reserve)
        if route.size == 0:
            return None
        g = marginal_gain(self.inst, looks)
        return Sortie(route, rule_table(self.inst, route, self.reserve), float("nan"),
                      float(g[route].sum()), float("nan"))


# --------------------------------------------------------------------------- #
# 6. Random-key optimiser (BRKGA + simulated annealing on the keys)
# --------------------------------------------------------------------------- #
@njit(cache=True)
def _rk_decode(keys, cand, gain_c, d0, D, budget, e_km, e_sweep, out, rw=1.0):
    order = np.argsort(keys)
    L = 0
    plen = 0.0
    obj = 0.0
    for t in range(order.shape[0]):
        c = order[t]
        v = cand[c]
        if L == 0:
            newlen = (1.0 + rw) * d0[v]
        else:
            last = out[L - 1]
            newlen = plen - rw * d0[last] + D[last, v] + rw * d0[v]
        E = e_km * newlen + e_sweep * (L + 1)
        if E <= budget:
            out[L] = v
            L += 1
            plen = newlen
            obj += gain_c[c]
    return L, obj


@njit(cache=True)
def _rk_opt(cand, gain_c, d0, D, budget, e_km, e_sweep, seed, n_ga, n_sa, out, rw=1.0):
    np.random.seed(seed)
    m = cand.shape[0]
    P = 60
    nel = 10
    nmut = 12
    rho = 0.7
    tmp = np.empty(CAP, dtype=np.int64)
    pop = np.random.random((P, m))
    fit = np.empty(P)
    for i in range(P):
        res = _rk_decode(pop[i], cand, gain_c, d0, D, budget, e_km, e_sweep, tmp, rw)
        fit[i] = res[1]
    calls = P
    while calls < n_ga:
        order = np.argsort(-fit)
        newpop = np.empty((P, m))
        newfit = np.empty(P)
        for i in range(nel):
            newpop[i, :] = pop[order[i], :]
            newfit[i] = fit[order[i]]
        for i in range(nel, P - nmut):
            e = order[np.random.randint(0, nel)]
            o = order[nel + np.random.randint(0, P - nel)]
            for g in range(m):
                if np.random.random() < rho:
                    newpop[i, g] = pop[e, g]
                else:
                    newpop[i, g] = pop[o, g]
            res = _rk_decode(newpop[i], cand, gain_c, d0, D, budget, e_km, e_sweep, tmp, rw)
            newfit[i] = res[1]
            calls += 1
        for i in range(P - nmut, P):
            for g in range(m):
                newpop[i, g] = np.random.random()
            res = _rk_decode(newpop[i], cand, gain_c, d0, D, budget, e_km, e_sweep, tmp, rw)
            newfit[i] = res[1]
            calls += 1
        pop = newpop
        fit = newfit
    bi = np.argmax(fit)
    bk = pop[bi].copy()
    fb = fit[bi]
    cur = bk.copy()
    fcur = fb
    T0 = 0.1 * max(fb, 1e-6)
    for it in range(n_sa):
        temp = T0 * (1.0 - it / n_sa) + 1e-12
        nk = cur.copy()
        j = np.random.randint(0, m)
        nk[j] = min(1.0, max(0.0, nk[j] + 0.2 * np.random.standard_normal()))
        res = _rk_decode(nk, cand, gain_c, d0, D, budget, e_km, e_sweep, tmp, rw)
        f = res[1]
        if f >= fcur or np.random.random() < math.exp((f - fcur) / temp):
            cur = nk
            fcur = f
            if f > fb:
                fb = f
                bk = nk.copy()
    L, obj = _rk_decode(bk, cand, gain_c, d0, D, budget, e_km, e_sweep, out, rw)
    return L, obj


class RandomKey:
    def __init__(self, inst: Instance, reserve: float = 10.0, n_ga: int = 3000,
                 n_sa: int = 1000, seed: int = 0, back: float = 1.0):
        self.inst = inst
        self.reserve = float(reserve)
        self.n_ga = n_ga
        self.back = back                             # 0: open routes, as in the 2026 paper
        self.n_sa = n_sa
        self.seed = seed

    def plan(self, looks, k, n):
        if k <= 0 or n <= 0:
            return None
        inst = self.inst
        p = inst.params
        g = marginal_gain(inst, looks)
        budget = p.battery - self.reserve
        e1 = (1.0 + self.back) * p.e_km * inst.grid.d0 + p.e_sweep
        cand = np.where((g > 0) & (e1 <= budget))[0]
        if cand.size == 0:
            return None
        cand = cand[np.argsort(-g[cand] / e1[cand], kind="stable")][:60].astype(np.int64)
        out = np.zeros(CAP, dtype=np.int64)
        L, obj = _rk_opt(cand, g[cand].copy(), inst.grid.d0, inst.grid.D, budget,
                         p.e_km, p.e_sweep, _seed(self.seed, n, k), self.n_ga, self.n_sa, out, self.back)
        if L == 0:
            return None
        route = out[:L].copy()
        return Sortie(route, rule_table(inst, route, self.reserve, self.back), float("nan"),
                      float(obj), float("nan"))


# --------------------------------------------------------------------------- #
# 7. Greedy with in-flight reserve rule
# --------------------------------------------------------------------------- #
class Greedy:
    def __init__(self, inst: Instance, reserve: float = 10.0, seed: int = 0):
        self.inst = inst
        self.reserve = float(reserve)
        self.seed = seed

    def plan(self, looks, k, n):
        if k <= 0 or n <= 0:
            return None
        inst, r = self.inst, self.reserve
        p, g, d0 = inst.params, marginal_gain(inst, looks), inst.grid.d0
        e1 = 2.0 * p.e_km * d0 + p.e_sweep
        best = None
        for beta in (80 - r, 90 - r, 100 - r, 105 - r, 110 - r, 120 - r):   # nominal energy; judged with the reserve rule in force
            cand = np.where((g > 0) & (e1 <= min(beta, p.battery)))[0]
            if cand.size == 0:
                continue
            cand = cand[np.argsort(-g[cand] / e1[cand], kind="stable")][:CAND_TOP].astype(np.int64)
            route = np.zeros(CAP, dtype=np.int64)
            L = _build_route(route, 0, cand, cand.size, g, 0.0, float(min(beta, p.battery)), 0.0, inst.hcost, d0, inst.grid.D,
                             p.e_km, p.e_sweep, p.h_km)
            for x in (route[:L].copy(), route[:L][::-1].copy()):
                tab = rule_table(inst, x, r)
                v, G, Lo = eval_policy(inst, x, g[x], 0.0, tab)
                if best is None or v > best.value:
                    best = Sortie(x, tab, v, G, Lo)
        return best


class OpenRandomKey(RandomKey):
    """Routes that end in the field (Dantas et al. 2026); the drone still tries to come back with what is left."""
    def __init__(self, inst, reserve=0.0, seed=0):
        super().__init__(inst, reserve, seed=seed, back=0.0)


class Mixed(RandomKey):
    """Simple rule: open routes while drones left > slots left - 1, closed routes with a reserve otherwise."""
    def plan(self, looks, k, n):
        self.back = 0.0 if k >= n else 1.0
        r, self.reserve = self.reserve, (self.reserve if k < n else 0.0)
        try:
            return super().plan(looks, k, n)
        finally:
            self.reserve = r


class MixedGreedy:
    """Same simple rule with our route search and exact stopping at price 0 when a drone is spare."""
    def __init__(self, inst, reserve=10.0, seed=0):
        self.a, self.inst, self.seed = Greedy(inst, reserve, seed), inst, seed

    def plan(self, looks, k, n):
        return self.a.plan(looks, k, n) if k < n else _nonempty(best_sortie(self.inst, looks, 0.0, _seed(self.seed, n, k)))


class ReplanPrice(FleetPrice):
    def __init__(self, inst, every=4):
        super().__init__(inst, every=int(every))


class ScaledPrice(FleetPrice):
    def __init__(self, inst, factor):
        super().__init__(inst, factor=factor)


class CostPrice(FleetPrice):
    """fleet pricing when a lost drone also costs c, in units of the probability of a find"""
    def __init__(self, inst, c):
        super().__init__(inst, cost=c)


class SkipPrice(FleetPrice):
    """fleet pricing that also compares the sortie with an unused slot"""
    def __init__(self, inst, c=0.0):
        super().__init__(inst, cost=c, skip=True)


class OldPrice(FleetPrice):
    """first design: price read at the found mass before the sortie"""
    def __init__(self, inst):
        super().__init__(inst, before=True)


class Survival5(Survival):
    def __init__(self, inst, ps):
        super().__init__(inst, ps, 5.0)


class Survival2(Survival):
    def __init__(self, inst, ps):
        super().__init__(inst, ps, 2.5)


class Survival0(Survival):
    def __init__(self, inst, ps):
        super().__init__(inst, ps, 0.0)


class Survival15(Survival):
    def __init__(self, inst, ps):
        super().__init__(inst, ps, 15.0)


class ClosedPrice(FleetPrice):
    """ablation: fleet pricing without one-way routes"""
    def __init__(self, inst, c=0.0):
        super().__init__(inst, cost=c, oneway=False)


class SearchedReserve:
    """fixed battery reserve with the same route search as fleet pricing (closed routes)"""
    def __init__(self, inst, reserve=10.0, seed=0):
        self.inst, self.reserve, self.seed = inst, float(reserve), seed

    def plan(self, looks, k, n):
        inst = self.inst

        def ev(r, x):
            tab = rule_table(inst, r, self.reserve)
            return (*eval_policy(inst, r, x, 0.0, tab), tab)
        return _nonempty(best_sortie(inst, looks, 0.0, _seed(self.seed, n, k), oneway=False, ev=ev)) if k > 0 and n > 0 else None


class EvenBudget:
    """the policy of the guarantee: expected loss at most K/T in every slot, two sorties mixed (route search is heuristic)"""
    def __init__(self, inst, seed=0):
        self.inst, self.seed, self.b = inst, seed, None

    def plan(self, looks, k, n):
        if k <= 0 or n <= 0:
            return None
        if self.b is None:                           # first launch: k = K, n = T
            self.b, self.rng = min(1.0, k / n), np.random.default_rng(int(1e9 * float(self.inst.h.sum())) + self.seed)
        s, u = _seed(self.seed, n, k), self.rng.random()
        hi = best_sortie(self.inst, looks, 0.0, s)
        if hi.route.size == 0 or hi.loss <= self.b:
            return _nonempty(hi)
        a, b, lo = 0.0, 0.01, None
        for _ in range(40):
            lo = best_sortie(self.inst, looks, b, s)
            if lo.loss <= self.b:
                break
            a, b, hi = b, 2 * b, lo
        for _ in range(5):
            c = 0.5 * (a + b)
            x = best_sortie(self.inst, looks, c, s)
            if x.loss <= self.b:
                b, lo = c, x
            else:
                a, hi = c, x
        return _nonempty(hi if u < (self.b - lo.loss) / (hi.loss - lo.loss) else lo)


# --------------------------------------------------------------------------- #
# Added after the second review: stronger random keys, state price with a guarantee
# --------------------------------------------------------------------------- #
@njit(cache=True)
def _rk_decode_ins(keys, cand, gain_c, d0, D, budget, e_km, e_sweep, out, rw):
    """cells in key order, each at its cheapest position if the energy budget allows it; one local search at the end, then the cells left out are tried again"""
    order = np.argsort(keys)
    m = order.shape[0]
    used = np.zeros(m, dtype=np.bool_)
    L = 0
    plen = 0.0
    obj = 0.0
    for sweep in range(2):
        for t in range(m):
            c = order[t]
            if used[c] or L >= CAP - 1:
                continue
            v = cand[c]
            if L == 0:
                bd = (1.0 + rw) * d0[v]
                bp = 0
            else:
                bd = d0[v] + D[v, out[0]] - d0[out[0]]
                bp = 0
                for p in range(1, L):
                    x = D[out[p - 1], v] + D[v, out[p]] - D[out[p - 1], out[p]]
                    if x < bd:
                        bd = x
                        bp = p
                x = D[out[L - 1], v] + rw * (d0[v] - d0[out[L - 1]])
                if x < bd:
                    bd = x
                    bp = L
            if e_km * (plen + bd) + e_sweep * (L + 1) <= budget:
                for i in range(L, bp, -1):
                    out[i] = out[i - 1]
                out[bp] = v
                L += 1
                plen += bd
                obj += gain_c[c]
                used[c] = True
        if sweep == 0:
            _local(out, L, d0, D, rw)
            plen = _plen(out, L, d0, D, rw)
    return L, obj


@njit(cache=True)
def _rk_opt_ins(cand, gain_c, d0, D, budget, e_km, e_sweep, seed, n_ga, n_sa, out, rw):
    """as _rk_opt with the insertion decoder; one key vector starts at the order of gain per energy, one at the order of gain"""
    np.random.seed(seed)
    m = cand.shape[0]
    P, nel, nmut, rho = 40, 8, 8, 0.7
    tmp = np.empty(CAP, dtype=np.int64)
    pop = np.random.random((P, m))
    r2 = np.argsort(np.argsort(-gain_c))
    for g in range(m):
        pop[0, g] = (g + 0.5) / m
        pop[1, g] = (r2[g] + 0.5) / m
    fit = np.empty(P)
    for i in range(P):
        fit[i] = _rk_decode_ins(pop[i], cand, gain_c, d0, D, budget, e_km, e_sweep, tmp, rw)[1]
    calls = P
    while calls < n_ga:
        order = np.argsort(-fit)
        newpop = np.random.random((P, m))
        newfit = np.empty(P)
        for i in range(nel):
            newpop[i] = pop[order[i]]
            newfit[i] = fit[order[i]]
        for i in range(nel, P):
            if i < P - nmut:
                e = order[np.random.randint(0, nel)]
                o = order[nel + np.random.randint(0, P - nel)]
                for g in range(m):
                    newpop[i, g] = pop[e, g] if np.random.random() < rho else pop[o, g]
            newfit[i] = _rk_decode_ins(newpop[i], cand, gain_c, d0, D, budget, e_km, e_sweep, tmp, rw)[1]
            calls += 1
        pop = newpop
        fit = newfit
    bi = np.argmax(fit)
    bk = pop[bi].copy()
    fb = fit[bi]
    cur = bk.copy()
    fcur = fb
    T0 = 0.05 * max(fb, 1e-6)
    for it in range(n_sa):
        temp = T0 * (1.0 - it / n_sa) + 1e-12
        nk = cur.copy()
        j = np.random.randint(0, m)
        nk[j] = np.random.random()
        f = _rk_decode_ins(nk, cand, gain_c, d0, D, budget, e_km, e_sweep, tmp, rw)[1]
        if f >= fcur or np.random.random() < math.exp((f - fcur) / temp):
            cur = nk
            fcur = f
            if f > fb:
                fb = f
                bk = nk.copy()
    return _rk_decode_ins(bk, cand, gain_c, d0, D, budget, e_km, e_sweep, out, rw)


class RandomKeyPlus:
    """random keys with an insertion decoder and local search; up to four nominal energies, both directions of closed routes,
    and the best expected gain under the reserve rule in force"""
    back = 1.0

    def __init__(self, inst, reserve=10.0, seed=0, n_ga=400, n_sa=300):
        self.inst, self.reserve, self.seed, self.n_ga, self.n_sa = inst, float(reserve), seed, n_ga, n_sa

    def plan(self, looks, k, n):
        if k <= 0 or n <= 0:
            return None
        inst, r, bk = self.inst, self.reserve, self.back
        p, g, d0 = inst.params, marginal_gain(inst, looks), inst.grid.d0
        e1 = (1.0 + bk) * p.e_km * d0 + p.e_sweep
        best = None
        for beta in sorted({90.0 - r, 100.0 - r, min(100.0, 105.0 - r), 100.0}):
            cand = np.where((g > 0) & (e1 <= beta))[0]
            if cand.size == 0:
                continue
            cand = cand[np.argsort(-g[cand] / e1[cand], kind="stable")][:60].astype(np.int64)
            out = np.zeros(CAP, dtype=np.int64)
            L, _ = _rk_opt_ins(cand, g[cand].copy(), d0, inst.grid.D, beta, p.e_km, p.e_sweep, _seed(self.seed, n, k, int(beta)), self.n_ga, self.n_sa, out, bk)
            for x in ((out[:L].copy(), out[:L][::-1].copy()) if bk > 0 else (out[:L].copy(),)):
                tab = rule_table(inst, x, r, bk)
                v, G, Lo = eval_policy(inst, x, g[x], 0.0, tab)
                if best is None or v > best.value:
                    best = Sortie(x, tab, v, G, Lo)
        return best


class OpenRandomKeyPlus(RandomKeyPlus):
    back = 0.0


class MixedSearched(MixedGreedy):
    """spare-drone rule with the route search of fleet pricing in both branches"""
    def __init__(self, inst, reserve=10.0, seed=0):
        super().__init__(inst, reserve, seed)
        self.a = SearchedReserve(inst, reserve, seed)


class StatePrice:
    """price from the certified potential of the guarantee: w = (Z (a[k,n-1] - a[k-1,n-1]) + c (1-m)) / (1-1/T)^(n-1);
    Z is the value of the mission in the mean-field table"""
    def __init__(self, inst, cost=0.0, seed=0):
        self.inst, self.cost, self.seed, self.a = inst, float(cost), seed, None

    def plan(self, looks, k, n):
        if k <= 0 or n <= 0:
            return None
        if self.a is None:                           # first launch: k = K, n = T
            K, T = min(k, n), n
            f = FleetPrice(self.inst)
            f._recompute(looks, k, n)
            self.Z, self.T, a = float(f._V[k, n, 0]), T, np.zeros((k + 1, T + 1))
            for t in range(1, T + 1):
                for j in range(1, k + 1):
                    a[j, t] = (1 - K / T) * a[j, t - 1] + K / T * a[j - 1, t - 1] + (1 - 1 / T) ** (t - 1) / T
            self.a = a
        w = (self.Z * (self.a[k, n - 1] - self.a[k - 1, n - 1]) + self.cost * (1 - found_mass(self.inst, looks))) / (1 - 1 / self.T) ** (n - 1)
        return _nonempty(best_sortie(self.inst, looks, w, _seed(self.seed, n, k)))
