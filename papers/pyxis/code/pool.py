"""PYXIS Revision 1, section A: one candidate pool shared by all launch policies.

Pool(inst).at(looks, n) returns the sorties that the policies may choose from. The list depends
only on the instance, the looks and n, never on the policy. Each candidate carries the sortie,
its expected gain g and loss l (from engine.best_sortie) and the conditional gains g1 (given
lost) and g0 (given not lost), estimated with engine.mc_route.

Value tables Table(pool_or_inst, T, Kmax, cost, kind) with kind in {mean, cond, samp}:
  mean  FleetPrice (policies.py) unchanged;
  cond  mean-field paths that also store g0, g1, and the recursion with them;
  samp  four sampled missions per price instead of the mean-field path.

Policies (plan(looks, k, n) -> Sortie or None) choose among Pool.at(looks, n) only.
"""

from __future__ import annotations

from functools import cached_property, partial

import numpy as np

from engine import (Instance, Sortie, best_sortie, eval_policy, fly, found_mass, marginal_gain,
                    mc_route)
from policies import LEVELS, FleetPrice, SearchedReserve, Survival, _seed

PRICES = (0.0, 0.01, 0.02, 0.04, 0.08, 0.16, 0.32, 0.8)
NMC = 2000          # flights per candidate for the conditional gains
NMIN_LOST = 10      # fewer lost flights than this: g1 = g
NGRID = 60          # value grid, as in FleetPrice
NSIM_MEAN = 200     # mean-field flights per path point, as in FleetPrice
NMISSION_SAMP = 4   # sampled missions per price level


# --------------------------------------------------------------------------- #
# Conditional gains
# --------------------------------------------------------------------------- #
def cond_stats(inst: Instance, looks, sr: Sortie, seed: int):
    """(g0, g1): gain given not lost, gain given lost. (1-l) g0 + l g1 = g exactly when l < 1-1e-9."""
    g, l = float(sr.gain), float(sr.loss)
    gains = marginal_gain(inst, looks)[sr.route]
    gs, ls = mc_route(inst, sr.route, gains, sr.cont, NMC, seed)
    lost = ls > 0.5
    if int(lost.sum()) < NMIN_LOST:
        g1 = g
    else:
        g1 = float(gs[lost].mean())
    if l > 0.0:
        g1 = min(max(g1, 0.0), g / l)
    else:
        g1 = max(g1, 0.0)
    if l > 1.0 - 1e-9:
        g0 = g
    else:
        g0 = (g - l * g1) / (1.0 - l)
    return float(g0), float(g1)


# --------------------------------------------------------------------------- #
# Pool
# --------------------------------------------------------------------------- #
class Cand:
    """sortie, the price w that produced it (for reference only), gain g, loss l; the conditional gains g0, g1
    are computed at first use (fixed seed, so the time of use does not matter)"""

    def __init__(self, sortie: Sortie, w: float, g: float, l: float, stats):
        self.sortie, self.w, self.g, self.l, self._stats = sortie, w, g, l, stats

    @cached_property
    def _cond(self):
        return self._stats()

    @property
    def g0(self):
        return self._cond[0]

    @property
    def g1(self):
        return self._cond[1]


class Pool:
    def __init__(self, inst: Instance):
        self.inst = inst
        self._cache = {}
        self._tables = {}

    def at(self, looks, n: int):
        lk = np.array(looks, dtype=np.float64)        # a copy: mission() changes looks in place
        key = (lk.tobytes(), int(n))
        hit = self._cache.get(key)
        if hit is not None:
            return hit
        out, kept = [], []
        found = [(w, best_sortie(self.inst, lk, float(w), _seed(0, n))) for w in PRICES]
        for j, (w, sr) in enumerate(found + [(float("nan"), s) for s in self._extra(lk, n)]):
            if sr.route.size == 0:
                continue
            if any(np.array_equal(sr.route, o.route) and np.array_equal(sr.cont, o.cont) for o in kept):
                continue
            kept.append(sr)
            stats = partial(cond_stats, self.inst, lk, sr, _seed(0, n, j, 5))
            out.append(Cand(sr, float(w), float(sr.gain), float(sr.loss), stats))
        self._cache[key] = out
        return out

    def _extra(self, lk, n):
        return []

    def table(self, T: int, Kmax: int, cost: float, kind: str):
        key = (int(T), int(Kmax), float(cost), kind)
        if key not in self._tables:
            self._tables[key] = Table(self, T, Kmax, cost, kind)
        return self._tables[key]


class WidePool(Pool):
    """also sorties that no price has produced (SPEC_R1.md, section F): routes under a lower bound on the survival
    probability with a reserve of 10%, and gain-only routes with a fixed battery reserve"""
    BOUNDS, RESERVES = (0.98, 0.95, 0.9, 0.8, 0.6), (5.0, 10.0, 20.0)

    def _extra(self, lk, n):
        out = []
        for ps in self.BOUNDS:
            sr = Survival(self.inst, ps).plan(lk, 1, n)
            if sr is not None:
                g = marginal_gain(self.inst, lk)[sr.route]
                out.append(Sortie(sr.route, sr.cont, *eval_policy(self.inst, sr.route, g, 0.0, sr.cont)))
        for r in self.RESERVES:
            sr = SearchedReserve(self.inst, r).plan(lk, 1, n)
            if sr is not None:
                out.append(sr)
        return out


# --------------------------------------------------------------------------- #
# Value tables
# --------------------------------------------------------------------------- #
def _path_cond(inst: Instance, w: float, T: int, seed: int):
    """FleetPrice._path with the same seeds, plus g0 and g1 at every path point."""
    lk = np.zeros(inst.C)
    ms = np.zeros(T)
    gs, ls, g0s, g1s = np.zeros(T), np.zeros(T), np.zeros(T), np.zeros(T)
    for t in range(T):
        ms[t] = found_mass(inst, lk)
        sr = best_sortie(inst, lk, w, _seed(seed, t))
        if sr.route.size:
            gs[t], ls[t] = sr.gain, sr.loss
            g0s[t], g1s[t] = cond_stats(inst, lk, sr, _seed(seed, t, 31))
            counts = np.zeros(inst.C)
            rng = np.random.default_rng(_seed(seed, t, 17))
            for _ in range(NSIM_MEAN):
                comp, _lost = fly(inst, sr.route, sr.cont, rng)
                counts[comp] += 1.0
            lk = lk + counts / NSIM_MEAN
    return ms, gs, ls, g0s, g1s


def _path_samp(inst: Instance, w: float, T: int, seed: int):
    """Average of NMISSION_SAMP sampled missions at price w, no fleet limit, slot by slot."""
    acc = np.zeros((5, NMISSION_SAMP, T))
    for r in range(NMISSION_SAMP):
        lk = np.zeros(inst.C)
        for t in range(T):
            acc[0, r, t] = found_mass(inst, lk)
            sr = best_sortie(inst, lk, w, _seed(seed, r, t))
            if sr.route.size == 0:
                continue
            acc[1, r, t], acc[2, r, t] = sr.gain, sr.loss
            acc[3, r, t], acc[4, r, t] = cond_stats(inst, lk, sr, _seed(seed, r, t, 31))
            rng = np.random.default_rng(_seed(seed, r, t, 17))
            comp, _lost = fly(inst, sr.route, sr.cont, rng)
            lk[comp] += 1.0
    mean = acc.mean(axis=1)
    return mean[0], mean[1], mean[2], mean[3], mean[4]


def _paths(inst: Instance, T: int, kind: str):
    """Paths per price level; independent of K and cost, cached on the instance."""
    cache = inst.__dict__.setdefault("_pool_paths", {})
    key = (kind, int(T))
    if key not in cache:
        if kind == "cond":
            cache[key] = [_path_cond(inst, float(w), T, _seed(0, j, T)) for j, w in enumerate(LEVELS)]
        else:
            cache[key] = [_path_samp(inst, float(w), T, _seed(1, j, T)) for j, w in enumerate(LEVELS)]
    return cache[key]


def _dp(M, Qtot, G, Lg, G0, G1, T, Kmax, cost):
    """V(k,n,m) = max{V(k,n-1,m), max_j [G_j - c(1-m) L_j + (1-L_j) V(k,n-1,m+G0_j) + L_j V(k-1,n-1,m+G1_j)]}."""
    V = np.zeros((Kmax + 1, T + 1, M.size))
    C = cost * (1.0 - M)
    for n in range(1, T + 1):
        for k in range(1, Kmax + 1):
            prev = V[k, n - 1]
            prevk = V[k - 1, n - 1]
            best = prev.copy()
            for j in range(G.shape[0]):
                m0 = np.minimum(M + G0[j], Qtot)
                m1 = np.minimum(M + G1[j], Qtot)
                vk = np.interp(m0, M, prev)
                vk1 = np.interp(m1, M, prevk)
                cand = G[j] - C * Lg[j] + (1.0 - Lg[j]) * vk + Lg[j] * vk1
                best = np.maximum(best, cand)
            V[k, n] = best
    return V


class Table:
    def __init__(self, pool_or_inst, T: int, Kmax: int, cost: float, kind: str):
        inst = pool_or_inst.inst if isinstance(pool_or_inst, Pool) else pool_or_inst
        self.inst = inst
        self.T, self.Kmax, self.cost, self.kind = int(T), int(Kmax), float(cost), kind
        if kind == "mean":
            f = FleetPrice(inst, cost=self.cost)
            f._recompute(np.zeros(inst.C), self.Kmax, self.T)
            self.M, self.V = f._M, f._V
        elif kind in ("cond", "samp"):
            Qtot = inst.mass
            M = np.linspace(0.0, Qtot, NGRID)
            paths = _paths(inst, self.T, kind)
            nl = len(paths)
            G, Lg, G0, G1 = (np.zeros((nl, NGRID)) for _ in range(4))
            zero = np.zeros(self.T)
            for j, (ms, gs, ls, g0s, g1s) in enumerate(paths):
                G[j], Lg[j] = FleetPrice._eval(ms, gs, ls, Qtot, M)
                G0[j] = FleetPrice._eval(ms, g0s, zero, Qtot, M)[0]
                G1[j] = FleetPrice._eval(ms, g1s, zero, Qtot, M)[0]
            self.M = M
            self.V = _dp(M, Qtot, G, Lg, G0, G1, self.T, self.Kmax, self.cost)
        else:
            raise ValueError(kind)

    def val(self, k: int, n: int, m: float) -> float:
        x = min(max(float(m), 0.0), float(self.M[-1]))
        return float(np.interp(x, self.M, self.V[k, n]))


# --------------------------------------------------------------------------- #
# Policies (choose among the pool)
# --------------------------------------------------------------------------- #
def _pick(cands, score, ok):
    best, bs = None, -np.inf
    for c in cands:
        s = score(c)
        if ok(c, s) and s > bs:
            best, bs = c, s
    return None if best is None else best.sortie


class _PoolPolicy:
    def __init__(self, pool: Pool):
        self.pool = pool
        self.inst = pool.inst

    def plan(self, looks, k, n):
        if k <= 0 or n <= 0:
            return None
        return self.choose(looks, k, n, self.pool.at(looks, n))


class GainPolicy(_PoolPolicy):
    def choose(self, looks, k, n, cands):
        return _pick(cands, lambda c: c.g, lambda c, s: s > 0.0)


class CapPolicy(_PoolPolicy):
    def __init__(self, pool, d):
        super().__init__(pool)
        self.d = float(d)

    def choose(self, looks, k, n, cands):
        return _pick(cands, lambda c: c.g, lambda c, s: c.l <= self.d and s > 0.0)


class KnPolicy(CapPolicy):
    def __init__(self, pool):
        super().__init__(pool, 1.0)

    def plan(self, looks, k, n):
        if k <= 0 or n <= 0:
            return None
        self.d = min(1.0, k / n)
        return self.choose(looks, k, n, self.pool.at(looks, n))


class ConstPolicy(_PoolPolicy):
    def __init__(self, pool, w):
        super().__init__(pool)
        self.w = float(w)

    def choose(self, looks, k, n, cands):
        return _pick(cands, lambda c: c.g - self.w * c.l, lambda c, s: s > 0.0)


class StatePolicy(_PoolPolicy):
    """g - w_{k,n} l with w from StatePrice (policies.py); Z = V_mean(K,T,0) with cost c."""
    def __init__(self, pool, cost):
        super().__init__(pool)
        self.cost = float(cost)
        self.a = None

    def _setup(self, k, n):
        K, T = min(k, n), n
        self.Z = self.pool.table(T, k, self.cost, "mean").V[k, n, 0]
        self.T = T
        a = np.zeros((k + 1, T + 1))
        for t in range(1, T + 1):
            for j in range(1, k + 1):
                a[j, t] = (1 - K / T) * a[j, t - 1] + K / T * a[j - 1, t - 1] + (1 - 1 / T) ** (t - 1) / T
        self.a = a

    def choose(self, looks, k, n, cands):
        if self.a is None:                           # first launch: k = K, n = T
            self._setup(k, n)
        m = found_mass(self.inst, looks)
        w = (self.Z * (self.a[k, n - 1] - self.a[k - 1, n - 1]) + self.cost * (1 - m)) / (1 - 1 / self.T) ** (n - 1)
        return _pick(cands, lambda c: c.g - w * c.l, lambda c, s: s > 0.0)


class TablePolicy(_PoolPolicy):
    """largest one-step value Q against skipping: tmean (g0 = g1 = g), tcond, tsamp."""
    def __init__(self, pool, kind, cost):
        super().__init__(pool)
        self.kind = kind
        self.cost = float(cost)
        self.tab = None

    def plan(self, looks, k, n):
        if k <= 0 or n <= 0:
            return None
        if self.tab is None:                         # first launch: k = K, n = T
            self.tab = self.pool.table(n, k, self.cost, self.kind)
        return self.choose(looks, k, n, self.pool.at(looks, n))

    def choose(self, looks, k, n, cands):
        tab, inst = self.tab, self.inst
        m = found_mass(inst, looks)
        Qtot = inst.mass
        skip = tab.val(k, n - 1, m)
        best, bq = None, skip
        for c in cands:
            g0, g1 = (c.g, c.g) if self.kind == "mean" else (c.g0, c.g1)
            q = (c.g - self.cost * (1 - m) * c.l
                 + (1 - c.l) * tab.val(k, n - 1, min(m + g0, Qtot))
                 + c.l * tab.val(k - 1, n - 1, min(m + g1, Qtot)))
            if q > bq:
                best, bq = c, q
        return None if best is None else best.sortie


class MissionConst(_PoolPolicy):
    """one constant price for the whole mission, computed for the map at hand (added later, SPEC_R1.md section E):
    constz: kappa Z / K, constzc: kappa Z / K + 0.02, Z = value of the mission in the mean table without a cost;
    launch0, launch2: kappa times the price of a drone in the conditional table (cost 0 or 0.02) at the first launch."""
    def __init__(self, pool, name, kappa):
        super().__init__(pool)
        self.name, self.kappa, self.w = name, float(kappa), None

    def choose(self, looks, k, n, cands):
        if self.w is None:                           # first launch: k = K, n = T
            m = found_mass(self.inst, looks)
            if self.name[:6] == "constz":
                self.w = self.kappa * self.pool.table(n, k, 0.0, "mean").val(k, n, m) / k + (0.02 if self.name == "constzc" else 0.0)
            else:
                c = 0.02 if self.name == "launch2" else 0.0
                t = self.pool.table(n, k, c, "cond")
                self.w = self.kappa * (max(0.0, t.val(k, n - 1, m) - t.val(k - 1, n - 1, m)) + c * (1 - m))
        return _pick(cands, lambda c: c.g - self.w * c.l, lambda c, s: s > 0.0)


POLICY_NAMES = ("gain", "cap", "kn", "const", "state", "tmean", "tcond", "tsamp", "constz", "constzc", "launch0", "launch2")


def make_policy(pool: Pool, name: str, arg=None):
    a = None if arg is None else float(arg)
    if name == "gain":
        return GainPolicy(pool)
    if name == "cap":
        return CapPolicy(pool, a)
    if name == "kn":
        return KnPolicy(pool)
    if name == "const":
        return ConstPolicy(pool, a)
    if name == "state":
        return StatePolicy(pool, a)
    if name == "tmean":
        return TablePolicy(pool, "mean", a)
    if name == "tcond":
        return TablePolicy(pool, "cond", a)
    if name == "tsamp":
        return TablePolicy(pool, "samp", a)
    if name in ("constz", "constzc", "launch0", "launch2"):
        return MissionConst(pool, name, 1.0 if a is None else a)
    raise ValueError(name)
