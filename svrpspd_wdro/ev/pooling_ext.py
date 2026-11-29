"""Extended TEMPO pooling simulator (spec: scratchpad spec_ext.md).

Builds on ``ev.pooling`` and reuses its grid machinery, day generation and
the base policies. Adds:

* history pickups with common random numbers, and method-of-moments and
  marginal-likelihood estimators computed from them (``history_pickups``,
  ``mom_from_pickups``, ``ml_from_pickups``), a CV estimator, the historical
  mean log factor, and a kappa-aware log-likelihood;
* joint posterior sampling for the two-level model (``hier_sample``);
* extended estimator/decision policies (``EXT_POL``): fixed_cal, EB and ML
  variances, Bayesian (posterior-averaged) and Thompson decisions;
* asynchronous information timing (``Timing``, ``route_times``): an
  event-driven engine in which a decision sees its own route's pickups and
  other routes' pickups up to ``time - latency``. With ``timing=None`` the
  engine runs in lockstep and reproduces ``pooling.simulate_policy`` exactly
  for the policies that exist there;
* extended test-day scenarios (``ExtScenario``, ``EXT_SCENARIOS``,
  ``draw_day_ext``): history/test mismatch, a mean shift of the test-day
  log factors, customer-level Gaussian-process factors and pickup-delivery
  correlation.

Conventions and decisions where the spec was open are listed in the
docstrings of the functions concerned; the most important are:

* ``ml_from_pickups`` holds the common mean m at the sample mean of y
  (not re-profiled per grid point), as the spec says.
* ``estimate_cv`` uses within-zone residuals: log(p/pbar) minus the log of
  the day's zone ratio sum(p)/sum(pbar), pooled over days and zones.
* Timing visibility is defined by clock time. Within one route, stop times
  must be strictly increasing; ties across routes are allowed and visible
  when latency = 0.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from functools import lru_cache
from typing import NamedTuple, Optional

import numpy as np

from ev.fleet import CV, FleetPlan, PolicyLibrary, quantize_a  # noqa: F401
from ev.pooling import (BG, DB, DEL_SD, SCENARIOS, SHAPE_D, ZERO_SD, Day,
                        Scenario, draw_day, draw_log_factors, gauss,
                        hier_means, loglik, post_mean, weighted_factor)

G_BG = len(BG)
ML_GRID = np.linspace(0.0, 0.60, 61)          # sd grid for ml_from_pickups
BAYES_S = 32                                   # posterior samples per decision

EXT_POL = ["fixed", "fixed_cal", "route", "full", "zone", "route_eb",
           "full_eb", "zone_eb", "hier", "hier_eb", "hier_ml",
           "hier_eb_bayes", "hier_eb_ts", "mle", "known"]
_RANDOM = ("hier_eb_bayes", "hier_eb_ts")

# plug-in policy -> (family, variance source); source: true / eb / ml
_PLUG = {
    "route": ("route", "true"), "route_eb": ("route", "eb"),
    "full": ("full", "true"), "full_eb": ("full", "eb"),
    "zone": ("zone", "true"), "zone_eb": ("zone", "eb"),
    "hier": ("hier", "true"), "hier_eb": ("hier", "eb"),
    "hier_ml": ("hier", "ml"),
}


# ============================================================
# 1. History pickups, moment and likelihood estimators
# ============================================================


def history_pickups(zc, sk, pb, Z, scn: Scenario, H, rng, zct=None, Zt=None):
    """H x n matrix of past-day pickups, drawn exactly as
    ``pooling.history_estimate`` draws them (same rng order): per day
    ``draw_log_factors`` then ``rng.gamma(shape, 1, n)``.

    Note: ``history_estimate`` returns early (without drawing) when fewer
    than two zones have pbar mass; this function always draws."""
    zc = np.asarray(zc, dtype=int)
    zct = zc if zct is None else np.asarray(zct, dtype=int)
    Zt = Z if Zt is None else Zt
    sk = np.asarray(sk, dtype=int)
    pb = np.asarray(pb, dtype=float)
    m_max = int(sk.max())
    shape = 1.0 / scn.cv_true ** 2
    out = np.empty((H, len(pb)))
    for d in range(H):
        L = draw_log_factors(scn, Zt, m_max, rng)
        a = np.exp(L[sk - 1, zct])
        out[d] = a * pb * rng.gamma(shape, 1.0, len(pb)) / shape
    return out


def _day_logs(zc, pb, Z, P):
    """Per day and kept zone (zsum > 0): B[d, z] = log(sum p / sum pbar)."""
    zc = np.asarray(zc, dtype=int)
    pb = np.asarray(pb, dtype=float)
    P = np.asarray(P, dtype=float)
    zsum = np.bincount(zc, weights=pb, minlength=Z)
    zsq = np.bincount(zc, weights=pb ** 2, minlength=Z)
    keep = zsum > 0
    B = np.empty((P.shape[0], int(keep.sum())))
    for d in range(P.shape[0]):
        sp = np.bincount(zc, weights=P[d], minlength=Z)
        B[d] = np.log(sp[keep] / zsum[keep])
    return B, keep, zsum, zsq


def mom_from_pickups(zc, pb, Z, P, cv=CV):
    """Method-of-moments (s_c, s_z) from given pickups P (H x n), the same
    statistics as ``pooling.history_estimate`` with sampling variance
    v_z = cv^2 sum(pbar^2) / (sum pbar)^2. Returns (0, 0) when fewer than
    two zones have pbar mass."""
    B, keep, zsum, zsq = _day_logs(zc, pb, Z, P)
    Zk = B.shape[1]
    if Zk < 2:
        return 0.0, 0.0
    v = cv ** 2 * zsq[keep] / zsum[keep] ** 2
    within = B.var(axis=1, ddof=1).mean()
    vbar = float(v.mean())
    sz2 = max(0.0, within - vbar)
    sc2 = max(0.0, B.mean(axis=1).var(ddof=1) - (sz2 + vbar) / Zk)
    return math.sqrt(sc2), math.sqrt(sz2)


def ml_from_pickups(zc, pb, Z, P, cv):
    """Marginal (type-II) likelihood estimate of (s_c, s_z).

    Per day the vector y_d of zone log ratios is N(m 1, s_c^2 11' + s_z^2 I
    + diag(v)), v_z = cv^2 sum(pbar^2)/(sum pbar)^2 over the zone. The common
    mean m is the mean of all y (not re-profiled per grid point). Maximises
    the summed Gaussian log-likelihood over the 61 x 61 grid ML_GRID; the
    inverse and determinant come from the rank-one (Sherman-Morrison) form.
    Returns (0, 0) when fewer than two zones have pbar mass."""
    B, keep, zsum, zsq = _day_logs(zc, pb, Z, P)
    H, Zk = B.shape
    if Zk < 2:
        return 0.0, 0.0
    v = cv ** 2 * zsq[keep] / zsum[keep] ** 2
    R = B - B.mean()
    R2 = R ** 2
    sz2 = ML_GRID ** 2
    LL = np.empty((len(ML_GRID), len(ML_GRID)))
    for i, sc in enumerate(ML_GRID):
        d = sz2[:, None] + v[None, :]                  # (G_sz, Zk)
        invd = 1.0 / d
        S1 = invd.sum(axis=1)
        q = 1.0 + sc ** 2 * S1
        logdet = np.log(d).sum(axis=1) + np.log(q)
        quad = R2 @ invd.T - sc ** 2 * (R @ invd.T) ** 2 / q[None, :]
        LL[i] = -0.5 * (H * logdet + quad.sum(axis=0))
    i, j = np.unravel_index(int(np.argmax(LL)), LL.shape)
    return float(ML_GRID[i]), float(ML_GRID[j])


def estimate_cv(zc, pb, P) -> float:
    """Estimate the pickup CV from past pickups P (H x n).

    Residual r = log(p / pbar) - log(Sp_z / Sb_z), where Sp_z and Sb_z are
    the day's zone sums of pickups and planned means for the customer's zone,
    over customers with pbar > 0 and p > 0. Pooled over days and zones.
    Lognormal-moment approximation: a gamma with mean 1 and cv c has
    Var(log G) ~ log(1 + c^2), so c = sqrt(exp(var) - 1). Result clipped to
    [0.1, 1.0]. Returns CV when there are fewer than two residuals."""
    zc = np.asarray(zc, dtype=int)
    pb = np.asarray(pb, dtype=float)
    P = np.asarray(P, dtype=float)
    Z = int(zc.max()) + 1
    zsum = np.bincount(zc, weights=pb, minlength=Z)
    res = []
    for d in range(P.shape[0]):
        sp = np.bincount(zc, weights=P[d], minlength=Z)
        m = (pb > 0) & (P[d] > 0) & (zsum[zc] > 0) & (sp[zc] > 0)
        if not m.any():
            continue
        zz = zc[m]
        res.append(np.log(P[d][m] / pb[m]) - np.log(sp[zz] / zsum[zz]))
    if not res:
        return CV
    r = np.concatenate(res)
    if r.size < 2:
        return CV
    var = float(np.var(r, ddof=1))
    return float(np.clip(math.sqrt(max(math.exp(var) - 1.0, 0.0)), 0.1, 1.0))


def hist_log_mean(pb, P) -> float:
    """Mean over days of log(sum p / sum pbar) over all customers."""
    tot = float(np.sum(pb))
    if tot <= 0.0:
        return 0.0
    return float(np.mean(np.log(np.asarray(P, dtype=float).sum(axis=1) / tot)))


def loglik_k(p, pbar, kappa):
    """Gamma log-likelihood on the log-factor grid with shape kappa (cv of
    the pickup is 1/sqrt(kappa)); kappa = SHAPE reproduces
    ``pooling.loglik`` up to rounding."""
    return -kappa * BG - kappa * p / (np.exp(BG) * pbar)


# ============================================================
# 2. Joint posterior sampling for the two-level model
# ============================================================


@lru_cache(maxsize=64)
def _kernel_matrix(s: float) -> np.ndarray:
    """(G, G) matrix M[i, j] = N(BG_i - BG_j; s), truncated and normalised
    exactly as ``pooling.conv_gauss`` (so M @ f equals conv_gauss(f, s))."""
    n = int(np.ceil(5 * s / DB))
    k = gauss(np.arange(-n, n + 1) * DB, s)
    k = k / k.sum()
    d = np.arange(G_BG)[:, None] - np.arange(G_BG)[None, :]
    M = np.where(np.abs(d) <= n, k[np.clip(d + n, 0, 2 * n)], 0.0)
    M.flags.writeable = False
    return M


def _sample_rows(P, u):
    """Inverse-CDF draws: row s of P (unnormalised weights over the grid)
    with uniform u[s]. Returns grid indices."""
    c = np.cumsum(P, axis=1)
    c = c / c[:, -1:]
    idx = (c < u[:, None]).sum(axis=1)
    return np.minimum(idx, P.shape[1] - 1)


def hier_sample(Lz, s_c, s_z, S, rng) -> np.ndarray:
    """S joint posterior draws of the Z log zone factors (S x Z), from the
    grid posterior of ``pooling.hier_means`` (same likelihood Lz (Z x G),
    prior mu ~ N(0, s_c^2), eta_z ~ N(0, s_z^2)). Three branches:

    * s_c ~ 0: independent zones, b_z ~ posterior with prior N(0, s_z^2).
    * s_z ~ 0: one shared b, posterior N(b; 0, s_c) exp(sum_z Lz).
    * else: mu from prop. to N(mu; 0, s_c) prod_z M_z(mu) (log space),
      then each b_z from prop. to N(b - mu; s_z) exp(Lz[z](b)).

    rng order: branch-specific; each branch draws S uniforms per sampled
    variable (mu first, then zones in order)."""
    Lz = np.asarray(Lz, dtype=float)
    Z = Lz.shape[0]
    if s_c < ZERO_SD:
        lp0 = np.log(gauss(BG, s_z) + 1e-300)
        out = np.empty((S, Z))
        for z in range(Z):
            lp = lp0 + Lz[z]
            w = np.exp(lp - lp.max())
            out[:, z] = BG[_sample_rows(np.broadcast_to(w, (S, G_BG)),
                                        rng.random(S))]
        return out
    if s_z < ZERO_SD:
        lp = np.log(gauss(BG, s_c) + 1e-300) + Lz.sum(0)
        w = np.exp(lp - lp.max())
        b = BG[_sample_rows(np.broadcast_to(w, (S, G_BG)), rng.random(S))]
        return np.repeat(b[:, None], Z, axis=1)
    M = _kernel_matrix(float(s_z))
    mx = Lz.max(axis=1)
    e = np.exp(Lz - mx[:, None])                      # (Z, G)
    Mz = np.log(e @ M.T + 1e-300) + mx[:, None]       # (Z, G) over mu grid
    lp_mu = np.log(gauss(BG, s_c) + 1e-300) + Mz.sum(0)
    w_mu = np.exp(lp_mu - lp_mu.max())
    mu_idx = _sample_rows(np.broadcast_to(w_mu, (S, G_BG)), rng.random(S))
    out = np.empty((S, Z))
    for z in range(Z):
        Pz = M[mu_idx] * e[z][None, :]
        out[:, z] = BG[_sample_rows(Pz, rng.random(S))]
    return out


# ============================================================
# 3. Timing, visibility and the event engine
# ============================================================


@dataclass
class Timing:
    """times[r]: clock times of route r's stops (strictly increasing within
    a route); latency: delay before another route's pickup can be used."""
    times: list
    latency: float = 0.0


@dataclass
class ExtContext:
    """Estimates and options for one simulated day.

    rng_policy: seed entropy for the randomised policies; each one draws from
    ``default_rng([*rng_policy, EXT_POL.index(pol)])``, so other policies'
    streams are untouched."""
    s_c: float
    s_z: float
    sc_hat: float = 0.0
    sz_hat: float = 0.0
    sc_ml: float = 0.0
    sz_ml: float = 0.0
    cv_ml: float = CV
    m_hist: float = 0.0
    rng_policy: tuple = (0,)
    report_after_handoff: bool = False


class _View(NamedTuple):
    own: np.ndarray       # own route's log-likelihood sum (all its obs)
    A: np.ndarray         # all routes, visible
    Z: np.ndarray         # (Z, G) per zone, visible
    SpZ: np.ndarray
    SbZ: np.ndarray
    SpA: float
    SbA: float


class _Store:
    """Observations in clock-time order with prefix sums of their
    log-likelihood and pickup/mean totals (per zone and overall).

    Observation i occupies index i; cumulative arrays have row i+1 = sum of
    observations 0..i. ``visible`` takes the prefix with time <= cut, then adds
    the route's own observations past the cut."""

    def __init__(self, K, Z, N, kappa=None):
        G = G_BG
        self.Z, self.kappa, self.n = Z, kappa, 0
        self.time = np.full(N, np.inf)
        self.zone = np.zeros(N, dtype=int)
        self.p = np.zeros(N)
        self.b = np.zeros(N)
        self.ll = np.zeros((N, G))
        self.cA = np.zeros((N + 1, G))
        self.cZ = np.zeros((N + 1, Z, G))
        self.cSpZ = np.zeros((N + 1, Z))
        self.cSbZ = np.zeros((N + 1, Z))
        self.cSpA = np.zeros(N + 1)
        self.cSbA = np.zeros(N + 1)
        self.own = [[] for _ in range(K)]
        self.own_ll = np.zeros((K, G))

    def add(self, t, r, z, p, b):
        i = self.n
        self.time[i], self.zone[i], self.p[i], self.b[i] = t, z, p, b
        for c in (self.cA, self.cZ, self.cSpZ, self.cSbZ, self.cSpA, self.cSbA):
            c[i + 1] = c[i]
        if b > 0:
            ll = loglik(p, b) if self.kappa is None else loglik_k(p, b, self.kappa)
            self.ll[i] = ll
            self.cA[i + 1] += ll
            self.cZ[i + 1, z] += ll
            self.cSpZ[i + 1, z] += p
            self.cSbZ[i + 1, z] += b
            self.cSpA[i + 1] += p
            self.cSbA[i + 1] += b
            self.own_ll[r] += ll
        self.own[r].append(i)
        self.n += 1

    def visible(self, t_cut, r) -> _View:
        idx = int(np.searchsorted(self.time, t_cut, side="right"))
        A = self.cA[idx].copy()
        Zl = self.cZ[idx].copy()
        SpZ, SbZ = self.cSpZ[idx].copy(), self.cSbZ[idx].copy()
        SpA, SbA = float(self.cSpA[idx]), float(self.cSbA[idx])
        for i in self.own[r]:
            if i < idx or self.b[i] <= 0:
                continue
            z, p, b = self.zone[i], self.p[i], self.b[i]
            A += self.ll[i]
            Zl[z] += self.ll[i]
            SpZ[z] += p
            SbZ[z] += b
            SpA += p
            SbA += b
        return _View(self.own_ll[r].copy(), A, Zl, SpZ, SbZ, SpA, SbA)


def route_times(fl: FleetPlan, D, svc_frac=0.25):
    """Clock times of every route's stops. Route r leaves the depot (node 0)
    at time 0; stop j is reached after the legs depot->c1->...->cj, plus
    j * svc with svc = svc_frac * mean leg length over all routes' legs.
    The legs of a route are depot->c1 and c_i->c_{i+1} (no return leg)."""
    Dm = np.asarray(D, dtype=float)
    legs = []
    for rt in fl.routes:
        prev, cur = 0, []
        for c in rt.customers:
            cur.append(Dm[prev, c])
            prev = c
        legs.append(np.array(cur))
    svc = svc_frac * float(np.mean(np.concatenate(legs)))
    return [np.cumsum(leg) + svc * np.arange(1, len(leg) + 1) for leg in legs]


def _check_times(fl, times, latency):
    if len(times) != len(fl.routes):
        raise ValueError("timing.times must have one array per route")
    out = []
    for rt, t in zip(fl.routes, times):
        t = np.asarray(t, dtype=float)
        if t.shape != (rt.m,):
            raise ValueError("timing.times[r] must have one time per stop")
        if rt.m > 1 and not np.all(np.diff(t) > 0):
            raise ValueError("stop times within a route must be strictly increasing")
        out.append(t)
    if latency < 0:
        raise ValueError("latency must be non-negative")
    return out


def _hyper(src, ctx: ExtContext):
    if src == "true":
        return ctx.s_c, ctx.s_z
    if src == "eb":
        return ctx.sc_hat, ctx.sz_hat
    return ctx.sc_ml, ctx.sz_ml


def _plugin_row(pol, v: _View, mlZ, ctx: ExtContext, Z: int) -> np.ndarray:
    """(Z,) estimated zone factors for a plug-in policy from visible evidence."""
    if pol == "fixed":
        return np.ones(Z)
    if pol == "fixed_cal":
        return np.full(Z, math.exp(ctx.m_hist))
    if pol == "mle":
        fleet = v.SpA / v.SbA if v.SbA > 0 else 1.0
        return np.array([v.SpZ[z] / v.SbZ[z] if v.SbZ[z] > 0 else fleet
                         for z in range(Z)])
    fam, src = _PLUG[pol]
    s_c, s_z = _hyper(src, ctx)
    lprior = np.log(gauss(BG, math.hypot(s_c, s_z)) + 1e-300)
    if fam == "route":
        return np.full(Z, post_mean(lprior + v.own))
    if fam == "full":
        return np.full(Z, post_mean(lprior + v.A))
    if fam == "zone":
        return np.array([post_mean(lprior + v.Z[z]) for z in range(Z)])
    Lz = mlZ if src == "ml" else v.Z
    return np.array(hier_means(Lz, s_c, s_z))


def _run_engine(pol, fl, lib, st, day, ctx, times, latency, trace):
    """Event-driven simulation. Events (time, route, stop) are grouped by
    time. For each group: phase 1 records the pickups of routes still
    observing (alive, or any route when report_after_handoff); phase 2 takes
    the breach, final-stop and decision steps for alive routes. A decision at
    time t sees own observations so far and others' with time <= t - latency.
    With times[r][k-1] = k and latency 0 this is the lockstep simulation."""
    K, Z = len(fl.routes), st.Z
    N = sum(rt.m for rt in fl.routes)
    base = _Store(K, Z, N)
    ml = _Store(K, Z, N, kappa=1.0 / ctx.cv_ml ** 2) if pol == "hier_ml" else None
    rng = (np.random.default_rng([*ctx.rng_policy, EXT_POL.index(pol)])
           if pol in _RANDOM else None)
    events = sorted((float(times[r][k - 1]), r, k)
                    for r, rt in enumerate(fl.routes) for k in range(1, rt.m + 1))
    W = np.zeros(K)
    alive = [True] * K
    cost = se = 0.0
    nd = 0
    i, n_ev = 0, len(events)
    while i < n_ev:
        t = events[i][0]
        j = i
        while j < n_ev and events[j][0] == t:
            j += 1
        group = events[i:j]
        i = j
        for _, r, k in group:                                   # phase 1
            if not (alive[r] or ctx.report_after_handoff):
                continue
            rt = fl.routes[r]
            p = float(day.p[r][k - 1])
            d = float(day.d[r][k - 1])
            b = float(rt.pbar[k - 1])
            z = int(st.zone[r][k - 1])
            base.add(t, r, z, p, b)
            if ml is not None:
                ml.add(t, r, z, p, b)
            if alive[r]:
                W[r] += p - d
        for _, r, k in group:                                   # phase 2
            if not alive[r]:
                continue
            rt = fl.routes[r]
            if W[r] > rt.B:
                cost += float(rt.E[k - 1])
                alive[r] = False
                continue
            if k == rt.m:
                alive[r] = False
                continue
            dk = float(day.dec_known[r][k - 1])
            nd += 1
            zr = st.zone[r][k:]
            pbar_rem = rt.pbar[k:]
            if pol == "known":
                a, qs = dk, [quantize_a(dk)]
            else:
                v = base.visible(t - latency, r)
                if pol in _RANDOM:
                    S = BAYES_S if pol == "hier_eb_bayes" else 1
                    bs = hier_sample(v.Z, ctx.sc_hat, ctx.sz_hat, S, rng)
                    a_s = [weighted_factor(pbar_rem, np.exp(row)[zr]) for row in bs]
                    a = sum(a_s) / len(a_s)
                    qs = [quantize_a(x) for x in a_s]
                else:
                    mlZ = ml.visible(t - latency, r).Z if ml is not None else None
                    E = _plugin_row(pol, v, mlZ, ctx, Z)
                    a = weighted_factor(pbar_rem, E[zr])
                    qs = [quantize_a(a)]
                se += (a - dk) ** 2
                if trace is not None:
                    tr = trace.setdefault(k, [0.0, 0])
                    tr[0] += (a - dk) ** 2
                    tr[1] += 1
            rvs = [lib.get(r, q).rv for q in qs]
            cont = sum(rv.U(k + 1, W[r]) for rv in rvs) / len(rvs)
            rest = float(rt.R[k - 1]) + sum(rv.U(k + 1, 0.0) for rv in rvs) / len(rvs)
            ho = float(rt.H[k - 1])
            if ho < cont and ho <= rest:
                cost += ho
                alive[r] = False
            elif rest < cont:
                cost += float(rt.R[k - 1])
                W[r] = 0.0
    return {"cost": cost, "se": se, "nd": nd}


def simulate_policy_ext(pol, fl: FleetPlan, lib: PolicyLibrary, st, day,
                        ctx: ExtContext, timing: Optional[Timing] = None,
                        trace=None):
    """Run one policy over one day. Returns {cost, se, nd} as
    ``pooling.simulate_policy``. ``timing=None`` is lockstep (stop k of every
    route observed before any stop-k decision). ``trace`` accumulates
    trace[k] = [sum of squared errors, count] for non-known policies."""
    if pol not in EXT_POL:
        raise ValueError(f"unknown policy {pol}")
    if timing is None:
        times = [np.arange(1, rt.m + 1, dtype=float) for rt in fl.routes]
        latency = 0.0
    else:
        latency = float(timing.latency)
        times = _check_times(fl, timing.times, latency)
    return _run_engine(pol, fl, lib, st, day, ctx, times, latency, trace)


def simulate_day_ext(fl, lib, st, day, ctx: ExtContext, pols=None,
                     timing: Optional[Timing] = None):
    """Run the policies in ``pols`` (default EXT_POL) on one day."""
    out = {}
    for pol in (EXT_POL if pols is None else pols):
        out[pol] = simulate_policy_ext(pol, fl, lib, st, day, ctx, timing=timing)
    return out


# ============================================================
# 4. Test-day scenarios
# ============================================================


@dataclass(frozen=True)
class ExtScenario:
    """Test-day scenario. base: the pooling.Scenario used for test days.
    hist: scenario of the history days (None: same as base). mean_shift: added
    to every zone log factor on test days. gp: customer log factors
    mu + g(x_i) instead of zone factors (base.s_z is then unused; drift and
    heavy tails are ignored). pd_corr: deliveries are multiplied by
    exp(pd_corr * log factor) of the customer's true zone at that stop."""
    base: Scenario
    hist: Optional[Scenario] = None
    mean_shift: float = 0.0
    gp: bool = False
    gp_sd: float = 0.2
    gp_len: float = 0.3
    pd_corr: float = 0.0


def hist_scenario(xs: ExtScenario) -> Scenario:
    return xs.hist if xs.hist is not None else xs.base


EXT_SCENARIOS = {
    "histvar": ExtScenario(replace(SCENARIOS["mixed"], name="histvar",
                                   s_c=0.3, s_z=0.3),
                           hist=Scenario("h", 0.1, 0.1)),
    "histmean": ExtScenario(SCENARIOS["mixed"], mean_shift=0.2),
    "gp": ExtScenario(Scenario("gp", 0.2, 0.0), gp=True),
    "pdcorr": ExtScenario(SCENARIOS["mixed"], pd_corr=0.5),
}


def mds_coords(D, customers) -> np.ndarray:
    """2-D classical MDS coordinates of ``customers`` (node indices into D),
    in the order given. Same math as ``pooling.customer_zones``: symmetrised
    distances restricted to the customers, double centring, top two
    eigenvectors scaled by sqrt(eigenvalue)."""
    uniq = sorted({int(c) for c in customers})
    Dc = np.asarray(D, dtype=float)[np.ix_(uniq, uniq)]
    Dc = 0.5 * (Dc + Dc.T)
    n = len(uniq)
    J = np.eye(n) - np.ones((n, n)) / n
    Bm = -0.5 * J @ (Dc ** 2) @ J
    w, V = np.linalg.eigh(Bm)
    top = np.argsort(w)[::-1][:2]
    coords = V[:, top] * np.sqrt(np.clip(w[top], 0.0, None))
    if coords.shape[1] < 2:
        coords = np.hstack([coords, np.zeros((n, 2 - coords.shape[1]))])
    pos = {c: i for i, c in enumerate(uniq)}
    return coords[[pos[int(c)] for c in customers]]


def gp_cholesky(D, fl: FleetPlan, xs: ExtScenario) -> np.ndarray:
    """Cholesky factor (lower) of the customer GP covariance in the flat
    customer order of ``fl`` (routes in order). Kernel
    gp_sd^2 exp(-d^2 / (2 L^2)) on the MDS coordinates, L = gp_len times the
    RMS distance of the coordinates from their centroid, plus 1e-8 jitter.
    Cache it: it depends only on the plan, D and the scenario."""
    customers = [c for rt in fl.routes for c in rt.customers]
    X = mds_coords(D, customers)
    d2 = ((X[:, None, :] - X[None, :, :]) ** 2).sum(-1)
    rms = math.sqrt(float(((X - X.mean(0)) ** 2).sum(1).mean()))
    L = max(xs.gp_len * rms, 1e-12)
    C = xs.gp_sd ** 2 * np.exp(-d2 / (2.0 * L * L))
    C += 1e-8 * np.eye(len(customers))
    return np.linalg.cholesky(C)


def draw_day_ext(fl: FleetPlan, st, xs: ExtScenario, rng,
                 gp_chol=None) -> Day:
    """Draw one test day. With no gp, mean_shift = 0 and pd_corr = 0 this is
    ``pooling.draw_day(fl, st, xs.base, rng)`` (same rng consumption).

    Otherwise the rng order is: mu (or zone factors), GP noise (gp only),
    delivery factor (base.delfactor), then per route pickup and delivery
    gamma draws as in draw_day. gp requires gp_chol from ``gp_cholesky``
    (the plan's distance matrix is needed for the coordinates). Day.B holds
    the common log factor mu (plus shift) broadcast over zones for gp."""
    scn = xs.base
    if not xs.gp and xs.mean_shift == 0.0 and xs.pd_corr == 0.0:
        return draw_day(fl, st, scn, rng)
    if xs.gp:
        if gp_chol is None:
            raise ValueError("gp scenarios need gp_chol = gp_cholesky(D, fl, xs)")
        mu = float(rng.normal(0.0, scn.s_c))
        g = gp_chol @ rng.standard_normal(gp_chol.shape[0])
        logf = mu + g + xs.mean_shift
        B = np.full((fl.m_max, st.Zt), mu + xs.mean_shift)
    else:
        B = draw_log_factors(scn, st.Zt, fl.m_max, rng) + xs.mean_shift
        logf = None
    fd = math.exp(float(rng.normal(0.0, DEL_SD))) if scn.delfactor else 1.0
    shape_p = 1.0 / scn.cv_true ** 2
    P, Dl, DK, AF = [], [], [], []
    off = 0
    for r, rt in enumerate(fl.routes):
        m = rt.m
        bp = rng.gamma(shape_p, 1.0, m) / shape_p
        bd = rng.gamma(SHAPE_D, 1.0, m) / SHAPE_D
        if logf is None:
            lf = B[np.arange(m), st.ztrue[r]]
        else:
            lf = logf[off:off + m]
        off += m
        af = np.exp(lf)
        P.append(af * rt.pbar * bp)
        Dl.append(fd * rt.dbar * bd * np.exp(xs.pd_corr * lf))
        AF.append(af)
        dk = np.ones(m)
        for k in range(1, m):
            dk[k - 1] = weighted_factor(rt.pbar[k:], af[k:])
        DK.append(dk)
    return Day(P, Dl, DK, AF, B)
