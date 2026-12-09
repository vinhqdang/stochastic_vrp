"""G-A2 prototype: reusable standby vehicles with random return (ALGORITHM_V3_STANDBY.md, section 13).

Same fleet, demand and training data as G-A1 (ga1.py). New relative to G-A1:
- Routes start in waves: start offset s_r ~ U[0, 2 Dbar] (default_rng(3)); event time
  t[r][k] = s_r + planned clock to stop k.
- A handoff at (r, k) keeps one vehicle busy on [t, t + T), where
  T = base * F * exp(sigma * zeta - sigma^2 / 2), zeta ~ N(0, 1) per (day, route, stage),
  F = exp(sigma_F * Zf - sigma_F^2 / 2) with Zf ~ N(0, 1) per day, and base[r][k] = distance
  depot -> stop k plus the remaining planned distance from stop k back to the depot.
  Variants: "oneshot" (T = inf), "det" (sigma = sigma_F = 0), "rand" (0.3, 0.2).
- Policies: none, fcfs (C^0 > H), per-use price lam (C^lam > H + lam), duration rent rho
  (C^c > H + c with c[r][k] = rho * base[r][k] / mean base), all with a free vehicle required.
- Bounds: per-day interval-packing LP (clairvoyant about T and demand), with M = 0 and with the
  fleet-information martingale of dual_bound.py recomputed on the offset event order.

Everything not specified in the brief is a judgment call and is listed in ga2_summary.md.
"""
from __future__ import annotations

import csv
import dataclasses
import math
import time
from dataclasses import dataclass
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

from ..data import DATA_DIR, parse_dethloff
from ..expa.paths import route_specs
from . import dual_bound as db
from .ga1 import (N_LAMBDA, RHO, RESULTS_DIR, FleetRoute, RouteFit, _fit_stage_model,
                  _mean_se, _predict, draw_train, event_order, fit_route, load_fleet,
                  stop_demand)

A_USED = db.A_USED
N_TEST = 2_000
N_TUNE = 2_000
TEST_SEED = 7
TUNE_SEED = 11
OFFSET_SEED = 3
OFFSET_MULT = 2.0
NOISE_SUB_SEED = 99          # second entry of the seed of the return-time noise streams
K_VALUES = (1, 2, 4, 20)
VARIANTS = (("oneshot", None), ("det", (0.0, 0.0)), ("rand", (0.3, 0.2)))
MU_BOUND_IDX = tuple(range(9))  # martingale penalty prices: grid indices 0..8
PASS_K = 2
PASS_MIN_GAP_PCT = 3.0
PASS_MIN_RATIO = 1.25
N_PROCS = 4
MAX_TUNE_IDX = N_LAMBDA

_G: dict = {}   # job inputs, set before the fork-based pool is created


# ---------------------------------------------------------------- geometry and clock

def geometry_from_matrix(D: np.ndarray, scale: float, route, m: int) -> dict:
    """Planned clock and busy base of one route from the distance matrix (depot = 0).

    legs[i] = distance between consecutive points of 0, route..., 0 (scaled). clock[k-1] is
    the planned time of stop k; base[k-1] = dist(0, stop k) + sum of legs from stop k to the
    return to the depot; dur is the full planned duration including the return leg.
    """
    route = np.asarray(route, dtype=int)
    if route.size != m:
        raise ValueError("route length differs from m")
    p = np.concatenate([[0], route, [0]])
    legs = np.array([float(D[p[i], p[i + 1]]) for i in range(p.size - 1)]) / float(scale)
    clock = np.cumsum(legs)[:m]
    base = np.array([float(D[0, p[k]]) / float(scale) + legs[k:].sum() for k in range(1, m + 1)])
    return {"m": m, "clock": clock, "base": base, "dur": float(legs.sum())}


def load_geometry(chosen) -> list[dict]:
    cache: dict = {}
    geo = []
    for inst, rid in chosen:
        if inst not in cache:
            D, _, _, scale = parse_dethloff(DATA_DIR / f"{inst}.vrpspd")
            cache[inst] = (D, scale, {s.route_id: s for s in route_specs(inst)})
        D, scale, specs = cache[inst]
        sp = specs[rid]
        geo.append(geometry_from_matrix(D, scale, sp.route, sp.m))
    return geo


def start_offsets(geo: list[dict]) -> tuple[np.ndarray, float]:
    Dbar = float(np.mean([g["dur"] for g in geo]))
    rng = np.random.default_rng(OFFSET_SEED)
    return rng.uniform(0.0, OFFSET_MULT * Dbar, size=len(geo)), Dbar


def shifted_fleet(fleet: list[FleetRoute], offsets: np.ndarray) -> list[FleetRoute]:
    return [dataclasses.replace(rd, t=rd.t + float(s)) for rd, s in zip(fleet, offsets)]


def cbase_from(geo: list[dict]) -> list[np.ndarray]:
    """base / mean base over all decision stages (k = 1..m-1) of the fleet."""
    dec = np.concatenate([g["base"][:g["m"] - 1] for g in geo])
    mb = float(dec.mean())
    return [g["base"] / mb for g in geo]


# ---------------------------------------------------------------- demand and noise

def draw_joint(fleet: list[FleetRoute], a: float, seed: int, n: int) -> list[np.ndarray]:
    """Joint days with the demand stream of ga1.draw_test, for an arbitrary seed."""
    rng = np.random.default_rng(seed)
    Zp = rng.standard_normal(n)
    Zd = rng.standard_normal(n)
    out = []
    for rd in fleet:
        ep = rng.standard_normal((n, rd.m))
        ed = rng.standard_normal((n, rd.m))
        p, d = stop_demand(rd, a, Zp, Zd, ep, ed)
        out.append(p - d)
    return out


def draw_return_noise(n: int, R: int, mmax: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """(zeta (n, R, mmax), Zf (n,)) standard normals for the busy durations."""
    rng = np.random.default_rng([seed, NOISE_SUB_SEED])
    zeta = rng.standard_normal((n, R, mmax))
    Zf = rng.standard_normal(n)
    return zeta, Zf


def busy_durations(base_list: list[np.ndarray], zeta: np.ndarray, Zf: np.ndarray,
                   spec) -> list[np.ndarray]:
    """Per route (n, m) busy durations T. spec None: one-shot (T = inf)."""
    n = Zf.shape[0]
    if spec is None:
        return [np.full((n, b.size), np.inf) for b in base_list]
    sig, sigF = spec
    F = np.exp(sigF * Zf - sigF * sigF / 2.0)
    out = []
    for r, b in enumerate(base_list):
        m = b.size
        ez = np.exp(sig * zeta[:, r, :m] - sig * sig / 2.0)
        out.append(b[None, :] * F[:, None] * ez)
    return out


# ---------------------------------------------------------------- per-route fit with a surcharge vector

def fit_route_vec(rd: FleetRoute, g: np.ndarray, c: np.ndarray) -> RouteFit:
    """ga1.fit_route with a per-stage surcharge c[k-1]: handoff threshold H[k-1] + c[k-1] and
    Lagrangian cost H[k-1] + c[k-1]. With a constant vector it equals ga1.fit_route(lam)."""
    c = np.asarray(c, dtype=float).reshape(-1)
    if c.size != rd.m:
        raise ValueError("surcharge vector has the wrong length")
    W = np.cumsum(np.asarray(g, dtype=float), axis=1)
    N, m = W.shape
    if m != rd.m:
        raise ValueError("g has the wrong number of stops for this route")
    H, E = rd.H, rd.E
    breach = W > rd.B
    any_b = breach.any(axis=1)
    first = breach.argmax(axis=1)
    fut_cost = np.where(any_b, E[first], 0.0)
    fut_lagr = fut_cost.copy()
    ho = np.zeros(N)
    alive = ~np.logical_or.accumulate(breach, axis=1)
    models: dict = {}
    for k in range(m - 1, 0, -1):
        k0 = k - 1
        idx = np.flatnonzero(alive[:, k0])
        x = W[idx, k0]
        c_model = _fit_stage_model(x, fut_lagr[idx])
        pi_model = _fit_stage_model(x, ho[idx])
        models[k] = (c_model, pi_model)
        if idx.size:
            hand = idx[_predict(c_model, x) > H[k0] + c[k0]]
            fut_cost[hand] = H[k0]
            fut_lagr[hand] = H[k0] + c[k0]
            ho[hand] = 1.0
    return RouteFit(models=models, V_lagr=float(fut_lagr.mean()),
                    V_cost=float(fut_cost.mean()), p_handoff=float(ho.mean()))


def tables_for_route(rd: FleetRoute, g_train: np.ndarray, Wsets: list[np.ndarray],
                     grid: np.ndarray, cb: np.ndarray) -> dict:
    """{'price': [per set (G, m+1, N)], 'rent': [...]} of stage continuation values C^{lam}
    (surcharge lam) and C^{rho} (surcharge rho * cb). Index 0 of 'price' is the FCFS table."""
    m = rd.m
    out = {key: [np.zeros((len(grid), m + 1, W.shape[0])) for W in Wsets] for key in ("price", "rent")}
    for gi, lam in enumerate(grid):
        for key, cvec in (("price", np.full(m, float(lam))), ("rent", float(lam) * cb)):
            fit = fit_route_vec(rd, g_train, cvec)
            for s, W in enumerate(Wsets):
                for k, (cm, _) in fit.models.items():
                    out[key][s][gi, k] = _predict(cm, W[:, k - 1])
    return out


# ---------------------------------------------------------------- day simulation

@dataclass
class DayContext:
    fleet: list          # FleetRoute list (uses m, B, H, E)
    starts: list         # per route (m,) absolute event times
    events: list         # (r, k) in event order
    W: list              # per route (N, m) cumulative net demand
    T: list              # per route (N, m) busy durations (inf: one-shot)
    tabs: list           # per route {"price": (G, m+1, N), "rent": (G, m+1, N)}
    cbase: list          # per route (m,) normalised base
    lambdas: np.ndarray  # grid of prices (also the rent grid)


def simulate(ctx: DayContext, policy: str, K: int, g: int | None = None,
             record: list | None = None) -> dict:
    """Vectorised over days. A handoff needs a vehicle free at the event time. Vehicles are
    busy on [t, t + T). Returns cost, handoffs, reuses (served by a vehicle used earlier that
    day) and refused (wanted handoffs with no free vehicle), all per day."""
    if policy not in ("none", "fcfs", "price", "rent"):
        raise ValueError(f"unknown policy {policy!r}")
    R = len(ctx.fleet)
    N = ctx.W[0].shape[0]
    running = np.ones((R, N), dtype=bool)
    cost = np.zeros(N)
    nho = np.zeros(N)
    nre = np.zeros(N)
    refused = np.zeros(N)
    free_at = np.full((N, max(K, 1)), -np.inf)
    used = np.zeros((N, max(K, 1)), dtype=bool)
    rows_all = np.arange(N)
    use = policy != "none" and K > 0
    for r, k in ctx.events:
        rd = ctx.fleet[r]
        br = running[r] & (ctx.W[r][:, k - 1] > rd.B)
        cost += np.where(br, rd.E[k - 1], 0.0)
        running[r] &= ~br
        if not use or k >= rd.m or not running[r].any():
            continue
        tev = float(ctx.starts[r][k - 1])
        h = float(rd.H[k - 1])
        if policy == "fcfs":
            C = ctx.tabs[r]["price"][0][k]
            add = 0.0
        elif policy == "price":
            C = ctx.tabs[r]["price"][g][k]
            add = float(ctx.lambdas[g])
        else:
            C = ctx.tabs[r]["rent"][g][k]
            add = float(ctx.lambdas[g]) * float(ctx.cbase[r][k - 1])
        want = running[r] & (C > h + add)
        free = free_at <= tev
        has = free.any(axis=1)
        v = free.argmax(axis=1)
        got = want & has
        refused += want & ~has
        cost += np.where(got, h, 0.0)
        nho += got
        nre += got & used[rows_all, v]
        if got.any():
            rows = np.flatnonzero(got)
            free_at[rows, v[rows]] = tev + ctx.T[r][rows, k - 1]
            used[rows, v[rows]] = True
            if record is not None:
                record.append((tev, ctx.T[r][:, k - 1].copy(), got.copy()))
        running[r] &= ~got
    return {"cost": cost, "handoffs": nho, "reuses": nre, "refused": refused}


def tune(ctx: DayContext, policy: str, K: int, G: int) -> tuple[int, np.ndarray]:
    means = np.array([simulate(ctx, policy, K, g=gi)["cost"].mean() for gi in range(G)])
    return int(np.argmin(means)), means


# ---------------------------------------------------------------- bounds

def route_terms(rd: FleetRoute, M: np.ndarray, W: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(A (N, m), b (N,)): A[:, k-1] = H[k-1] - M_k for admissible voluntary stages (inf
    otherwise), b = Z_term - M_term. Gain of stage k is b - A[:, k-1]."""
    N, m = W.shape
    breach = W > rd.B
    anyb = breach.any(axis=1)
    f1 = breach.argmax(axis=1) + 1
    Lvol = np.where(anyb, np.minimum(f1 - 1, m - 1), m - 1)
    rows = np.arange(N)
    b = np.where(anyb, rd.E[f1 - 1] - M[rows, f1], -M[:, m])
    A = np.full((N, m), np.inf)
    for k in range(1, m):
        A[:, k - 1] = np.where(Lvol >= k, rd.H[k - 1] - M[:, k], np.inf)
    return A, b


def _day_lp(gain: np.ndarray, starts: np.ndarray, dur: np.ndarray, K: int) -> float:
    """Optimum of max sum g x, x in [0, 1]: at most one handoff per route, and for every
    active variable's start tau, the active variables with start <= tau < start + dur sum to
    at most K. Variables with gain <= 0 are dropped (they can be set to zero)."""
    rr, kk = np.nonzero(gain > 0)
    na = rr.size
    if na == 0:
        return 0.0
    g = gain[rr, kk]
    st = starts[rr, kk]
    en = st + dur[rr, kk]
    routes, ridx = np.unique(rr, return_inverse=True)
    if K >= routes.size:
        # busy count is at most the number of routes with an active variable: constraints slack
        best = np.zeros(routes.size)
        np.maximum.at(best, ridx, g)
        return float(best.sum())
    Rm = np.zeros((routes.size, na))
    Rm[ridx, np.arange(na)] = 1.0
    O = (st[None, :] <= st[:, None]) & (st[:, None] < en[None, :])
    sel = O.sum(axis=1) > K
    A_ub = np.vstack([Rm, O[sel].astype(float)])
    b_ub = np.concatenate([np.ones(routes.size), np.full(int(sel.sum()), float(K))])
    res = linprog(-g, A_ub=A_ub, b_ub=b_ub, bounds=(0.0, 1.0), method="highs")
    if res.status != 0:
        raise RuntimeError(f"LP failed: {res.message}")
    return float(-res.fun)


def bound_days(A: np.ndarray, b: np.ndarray, starts: np.ndarray, T: np.ndarray, K: int) -> np.ndarray:
    """Per-day information-relaxation bound: sum_r b_r - LP optimum. A (R, N, mm), b (R, N),
    starts (R, mm), T (R, N, mm); padded stages have A = inf."""
    N = b.shape[1]
    btot = b.sum(axis=0)
    out = np.empty(N)
    for n in range(N):
        gain = b[:, n, None] - A[:, n, :]
        out[n] = btot[n] - _day_lp(gain, starts, T[:, n, :], K)
    return out


# ---------------------------------------------------------------- pool jobs (inputs via fork)

def _table_job(pos: int):
    G = _G
    tab = tables_for_route(G["fleet"][pos], G["g_train"][pos],
                           [G["W_test"][pos], G["W_tune"][pos]], G["grid"], G["cbase"][pos])
    return pos, tab


def _mart_job(args):
    pos, mu_idx = args
    G = _G
    rd = G["fleet"][pos]
    mu = float(G["grid"][mu_idx])
    fit = fit_route(rd, G["g_train"][pos], mu)
    Cm = {k: v[0] for k, v in fit.models.items()}
    M = db.martingale(rd, pos, G["P"][pos], G["D"][pos], Cm, mu, G["obs"][pos], A_USED)["fleet"]
    return pos, mu_idx, M


def _lp_job(args):
    v, K, key = args
    A, b = _G["terms"][key]
    return args, bound_days(A, b, _G["starts_pad"], _G["T_test"][v], K)


def _pad(arrs: list[np.ndarray], mm: int, fill: float) -> np.ndarray:
    out = np.full((len(arrs),) + arrs[0].shape[:-1] + (mm,), fill, dtype=float)
    for i, x in enumerate(arrs):
        out[i][..., :x.shape[-1]] = x
    return out


def _padded_T(T_list: list[np.ndarray], mm: int) -> np.ndarray:
    return _pad(T_list, mm, 0.0)


# ---------------------------------------------------------------- driver

def honest_choice(means_by_idx: dict, arrs: dict, N: int):
    """Parity split: mu chosen on the even days is applied to the odd days and vice versa."""
    even = (np.arange(N) % 2) == 0
    idxs = list(MU_BOUND_IDX)
    mu_e = max(idxs, key=lambda i: (float(arrs[i][even].mean()), -i))
    mu_o = max(idxs, key=lambda i: (float(arrs[i][~even].mean()), -i))
    day = np.where(even, arrs[mu_o], arrs[mu_e])
    return mu_e, mu_o, day


def main() -> None:
    t0 = time.time()
    fleet, chosen = load_fleet()
    R = len(fleet)
    geo = load_geometry(chosen)
    for g_, rd in zip(geo, fleet):
        assert g_["m"] == rd.m and np.allclose(g_["clock"], rd.t), "clock mismatch with ga1"
    offsets, Dbar = start_offsets(geo)
    fleet_s = shifted_fleet(fleet, offsets)
    events = event_order(fleet_s)
    starts = [np.array(rd.t, dtype=float) for rd in fleet_s]
    mmax = max(rd.m for rd in fleet)
    lam_max = max(float(rd.E.max()) for rd in fleet)
    grid = np.linspace(0.0, lam_max, N_LAMBDA)
    cb = cbase_from(geo)
    base_list = [g_["base"] for g_ in geo]
    print(f"fleet {R} routes; Dbar {Dbar:.4f}; offsets in [{offsets.min():.3f}, {offsets.max():.3f}]",
          flush=True)

    P, D = db.draw_test_pd(fleet, A_USED)
    g_test = [p - d for p, d in zip(P, D)]
    g_chk = draw_joint(fleet, A_USED, TEST_SEED, N_TEST)
    assert all(np.allclose(x, y) for x, y in zip(g_test, g_chk)), "test stream differs"
    rates = [float(((np.cumsum(g, axis=1) > rd.B).any(axis=1)).mean()) for rd, g in zip(fleet, g_test)]
    print(f"no-recourse breach rate, fleet mean {np.mean(rates):.4f}", flush=True)
    g_train = [draw_train(rd, pos, A_USED) for pos, rd in enumerate(fleet)]
    g_tune = draw_joint(fleet, A_USED, TUNE_SEED, N_TUNE)
    W_test = [np.cumsum(g, axis=1) for g in g_test]
    W_tune = [np.cumsum(g, axis=1) for g in g_tune]
    N = W_test[0].shape[0]
    obs = db.prepare_obs(fleet_s, P, D, events, A_USED)

    _G.update(fleet=fleet, g_train=g_train, W_test=W_test, W_tune=W_tune, grid=grid, cbase=cb,
              P=P, D=D, obs=obs, events=events)
    ctx_mp = get_context("fork")
    with ctx_mp.Pool(N_PROCS) as pool:
        tab_res = dict(pool.map(_table_job, range(R)))
        print(f"tables done {time.time() - t0:.1f}s", flush=True)
        jobs = [(pos, i) for i in MU_BOUND_IDX for pos in range(R)]
        mres = pool.map(_mart_job, jobs)
        print(f"martingales done {time.time() - t0:.1f}s", flush=True)
    Mart = {}
    for pos, mu_idx, M in mres:
        Mart[(mu_idx, pos)] = M
    tabs_test = [{k: tab_res[pos][k][0] for k in ("price", "rent")} for pos in range(R)]
    tabs_tune = [{k: tab_res[pos][k][1] for k in ("price", "rent")} for pos in range(R)]

    zt, Zft = draw_return_noise(N, R, mmax, TEST_SEED)
    zu, Zfu = draw_return_noise(N_TUNE, R, mmax, TUNE_SEED)
    T_test, T_tune = {}, {}
    ctx_test, ctx_tune = {}, {}
    for name, spec in VARIANTS:
        T_test[name] = busy_durations(base_list, zt, Zft, spec)
        T_tune[name] = busy_durations(base_list, zu, Zfu, spec)
        ctx_test[name] = DayContext(fleet, starts, events, W_test, T_test[name], tabs_test, cb, grid)
        ctx_tune[name] = DayContext(fleet, starts, events, W_tune, T_tune[name], tabs_tune, cb, grid)

    G = len(grid)
    tuned, curves, runs = {}, {}, {}
    for name, _ in VARIANTS:
        for K in K_VALUES:
            gp, cp = tune(ctx_tune[name], "price", K, G)
            gr, cr = tune(ctx_tune[name], "rent", K, G)
            tuned[(name, K)] = {"price": gp, "rent": gr}
            curves[(name, K)] = {"price": cp, "rent": cr}
            runs[(name, K, "none")] = simulate(ctx_test[name], "none", K)
            runs[(name, K, "fcfs")] = simulate(ctx_test[name], "fcfs", K)
            runs[(name, K, "price")] = simulate(ctx_test[name], "price", K, g=gp)
            runs[(name, K, "rent")] = simulate(ctx_test[name], "rent", K, g=gr)
    for K in K_VALUES:
        runs[("rand", K, "price_det_on_rand")] = simulate(
            ctx_test["rand"], "price", K, g=tuned[("det", K)]["price"])
        runs[("rand", K, "rent_det_on_rand")] = simulate(
            ctx_test["rand"], "rent", K, g=tuned[("det", K)]["rent"])
    print(f"simulations done {time.time() - t0:.1f}s", flush=True)

    # ---- bounds: terms per key (M0 and the martingale grid)
    terms = {}
    terms["M0"] = _stack_terms(fleet, [np.zeros((N, rd.m + 1)) for rd in fleet], W_test, mmax)
    for i in MU_BOUND_IDX:
        terms[i] = _stack_terms(fleet, [Mart[(i, pos)] for pos in range(R)], W_test, mmax)
    padded_starts = np.zeros((R, mmax))
    for pos, s_ in enumerate(starts):
        padded_starts[pos, :s_.size] = s_
    _G.update(terms=terms, starts_pad=padded_starts,
              T_test={name: _padded_T(T_test[name], mmax) for name, _ in VARIANTS})
    jobs = [(name, K, key) for name, _ in VARIANTS for K in K_VALUES
            for key in ["M0"] + list(MU_BOUND_IDX)]
    with ctx_mp.Pool(N_PROCS) as pool:
        lp_out = dict(pool.map(_lp_job, jobs, chunksize=1))
    print(f"LP bounds done {time.time() - t0:.1f}s", flush=True)

    bnd = {}
    for name, _ in VARIANTS:
        for K in K_VALUES:
            arrs = {i: lp_out[(name, K, i)] for i in MU_BOUND_IDX}
            means = {i: float(arrs[i].mean()) for i in MU_BOUND_IDX}
            mu_in = max(MU_BOUND_IDX, key=lambda i: (means[i], -i))
            mu_e, mu_o, honest = honest_choice(means, arrs, N)
            bnd[(name, K)] = {"M0": lp_out[(name, K, "M0")], "grid": arrs, "mu_in": mu_in,
                              "honest": honest, "mu_e": mu_e, "mu_o": mu_o}

    # ---- sanity: M0 one-shot LP equals the top-K clairvoyant of ga1
    clair_chk = {}
    c0s, ss = zip(*(_clair(rd, W) for rd, W in zip(fleet, W_test)))
    c0 = np.array(c0s)
    s_sav = np.array(ss)
    for K in K_VALUES:
        top = -np.sort(-s_sav, axis=0)[:K].sum(axis=0)
        ref_top = c0.sum(axis=0) - top
        clair_chk[K] = float(np.max(np.abs(bnd[("oneshot", K)]["M0"] - ref_top)))
    # martingale endpoint check (E[M_m] = 0 under the fleet filtration)
    z_max = 0.0
    for mu_idx in MU_BOUND_IDX:
        for pos in range(R):
            mm_ = Mart[(mu_idx, pos)][:, fleet[pos].m]
            m_, se_ = _mean_se(mm_)
            if se_ > 0:
                z_max = max(z_max, abs(m_) / se_)

    _write(fleet, geo, offsets, Dbar, grid, lam_max, tuned, curves, runs, bnd, lp_out, rates,
           clair_chk, z_max, time.time() - t0, N)


def _clair(rd: FleetRoute, W: np.ndarray):
    from .ga1 import clairvoyant_terms
    return clairvoyant_terms(rd, W)


def _stack_terms(fleet, Ms, W_test, mmax):
    As, bs = [], []
    for rd, M, W in zip(fleet, Ms, W_test):
        A, b = route_terms(rd, M, W)
        As.append(A)
        bs.append(b)
    A = _pad(As, mmax, np.inf)
    return A, np.array(bs)


# ---------------------------------------------------------------- outputs

_VNAME = {"oneshot": "one-shot", "det": "deterministic return", "rand": "random return"}


def _write(fleet, geo, offsets, Dbar, grid, lam_max, tuned, curves, runs, bnd, lp_out, rates,
           clair_chk, z_max, runtime, N):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, _ in VARIANTS:
        for K in K_VALUES:
            for pol in ("none", "fcfs"):
                r_ = runs[(name, K, pol)]
                rows.append((name, K, pol, "", r_["cost"], r_["handoffs"], r_["reuses"]))
            for pol in ("price", "rent"):
                g = tuned[(name, K)][pol]
                r_ = runs[(name, K, pol)]
                rows.append((name, K, pol, float(grid[g]), r_["cost"], r_["handoffs"], r_["reuses"]))
            if name == "rand":
                for pol, src in (("price_det_on_rand", "price"), ("rent_det_on_rand", "rent")):
                    g = tuned[("det", K)][src]
                    r_ = runs[(name, K, pol)]
                    rows.append((name, K, pol, float(grid[g]), r_["cost"], r_["handoffs"], r_["reuses"]))
    with open(RESULTS_DIR / "ga2_table.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["variant", "K", "policy_or_bound", "tuned_param", "mean_cost", "se",
                    "mean_handoffs_per_day", "mean_reuses_per_day"])
        for name, K, pol, par, cost, ho, re_ in rows:
            m_, se_ = _mean_se(cost)
            w.writerow([name, K, pol, "" if par == "" else f"{par:.6f}", f"{m_:.6f}", f"{se_:.6f}",
                        f"{ho.mean():.6f}", f"{re_.mean():.6f}"])
        for name, _ in VARIANTS:
            for K in K_VALUES:
                b = bnd[(name, K)]
                for label, arr, par in (("bound_M0", b["M0"], ""),
                                        ("bound_M_insample", b["grid"][b["mu_in"]], float(grid[b["mu_in"]])),
                                        ("bound_M_honest", b["honest"], "parity split")):
                    m_, se_ = _mean_se(arr)
                    w.writerow([name, K, label, "" if par == "" else (f"{par:.6f}" if not isinstance(par, str) else par),
                                f"{m_:.6f}", f"{se_:.6f}", "", ""])
                for i in MU_BOUND_IDX:
                    m_, se_ = _mean_se(b["grid"][i])
                    w.writerow([name, K, "bound_M_grid", f"{grid[i]:.6f}", f"{m_:.6f}", f"{se_:.6f}", "", ""])

    L = _summary_lines(fleet, geo, offsets, Dbar, grid, lam_max, tuned, curves, runs, bnd, rates,
                       clair_chk, z_max, runtime, N)
    (RESULTS_DIR / "ga2_summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L), flush=True)


def _summary_lines(fleet, geo, offsets, Dbar, grid, lam_max, tuned, curves, runs, bnd, rates,
                   clair_chk, z_max, runtime, N):
    def best_bound(name, K):
        b = bnd[(name, K)]
        in_mean = _mean_se(b["grid"][b["mu_in"]])[0]
        m0 = _mean_se(b["M0"])[0]
        if m0 >= in_mean:
            return m0, "M0", b["M0"]
        return in_mean, f"M(mu idx {b['mu_in']})", b["grid"][b["mu_in"]]

    base_all = np.concatenate([g["base"] for g in geo])
    dec_all = np.concatenate([g["base"][:g["m"] - 1] for g in geo])
    horizon = max(float(s + g["dur"]) for s, g in zip(offsets, geo))
    L = ["# G-A2 summary: reusable standby vehicles with random return (prototype)", "",
         "Design: `papers/transvrp/ALGORITHM_V3_STANDBY.md` sections 7, 12, 13. Code: "
         "`papers/transvrp/code/transvrp/fleet/ga2.py`. Built on `ga1.py` (fleet, demand, "
         "training data, clock) and `dual_bound.py` (fleet-information martingale).", "",
         "## Parameters", "",
         f"- Fleet: R = {len(fleet)} routes, as G-A1 (default_rng(1)); demand a = {A_USED}, rho = {RHO}; "
         f"no-recourse breach rate (fleet mean) {np.mean(rates):.4f}.",
         f"- Training: as G-A1 (N = 20000 per route). Test days: N = {N}, seed {TEST_SEED} (demand) and "
         f"seed ({TEST_SEED}, 99) for return noise. Tuning days: N = {N_TUNE}, seed {TUNE_SEED} "
         f"(demand) and ({TUNE_SEED}, 99) for return noise.",
         f"- Price grid (lam, and rho for rent): 21 points on [0, {lam_max:.4f}].",
         f"- Start offsets: s_r ~ U[0, 2 Dbar], default_rng({OFFSET_SEED}).",
         f"- Variants: one-shot (T = inf); deterministic return (sigma = sigma_F = 0); random return "
         f"(sigma = 0.3, sigma_F = 0.2). K in {list(K_VALUES)}.",
         "- Pass rule (random return, K = 2): PASS iff FCFS is at least 3% above the best bound AND "
         "max(V(price), V(rent)) >= 1.25 V(fcfs), with V(x) = none - x.", "",
         "## Start offsets and base durations", "",
         f"- Mean planned route duration Dbar = {Dbar:.4f} (scaled distance units; the depot-to-depot "
         f"duration of a route including the return leg).",
         f"- Offsets s_r: min {offsets.min():.4f}, median {np.median(offsets):.4f}, max {offsets.max():.4f} "
         f"(= {offsets.min() / Dbar:.3f} to {offsets.max() / Dbar:.3f} Dbar).",
         f"- Latest planned finish (max over routes of s_r + duration): {horizon:.4f} = {horizon / Dbar:.3f} Dbar.",
         f"- Base duration of a handoff at decision stages (k <= m-1), relative to Dbar: mean "
         f"{dec_all.mean() / Dbar:.3f}, min {dec_all.min() / Dbar:.3f}, 10th pct "
         f"{np.quantile(dec_all, 0.1) / Dbar:.3f}, median {np.median(dec_all) / Dbar:.3f}, 90th pct "
         f"{np.quantile(dec_all, 0.9) / Dbar:.3f}, max {dec_all.max() / Dbar:.3f}.",
         f"- Base relative to the latest finish: mean {dec_all.mean() / horizon:.3f}.", ""]

    L += ["## Sanity checks", "",
          "- One-shot LP with M = 0 against the top-K clairvoyant of ga1 (`clairvoyant_terms`), "
          "maximum absolute day-level difference over all test days:",
          ""]
    for K in K_VALUES:
        L.append(f"  - K = {K}: {clair_chk[K]:.2e}")
    L += ["",
          f"- Martingale endpoint check, largest |mean(M_m)| / se over routes and the martingale grid: "
          f"{z_max:.3f} (threshold 4).", ""]

    L += ["## Results by variant and K", "",
          "Mean cost per day (se over test days), handoffs and reuses per day. Tuned parameter = "
          "the grid value (lam for price, rho for rent) with the lowest mean cost on the tuning days.", ""]
    for name, _ in VARIANTS:
        L += [f"### {_VNAME[name]} ({name})", ""]
        for K in K_VALUES:
            L += [f"K = {K}", "",
                  "| policy | tuned param | mean (se) | handoffs/day | reuses/day | V = none - policy |",
                  "|---|---|---|---|---|---|"]
            none_m = _mean_se(runs[(name, K, "none")]["cost"])[0]
            for pol in ("none", "fcfs", "price", "rent") + (
                    ("price_det_on_rand", "rent_det_on_rand") if name == "rand" else ()):
                r_ = runs[(name, K, pol)]
                m_, se_ = _mean_se(r_["cost"])
                if pol in ("price", "rent"):
                    par = f"{grid[tuned[(name, K)][pol]]:.4f} (idx {tuned[(name, K)][pol]})"
                elif pol.endswith("det_on_rand"):
                    src = "price" if pol.startswith("price") else "rent"
                    par = f"{grid[tuned[('det', K)][src]]:.4f} (idx {tuned[('det', K)][src]}, tuned on det)"
                else:
                    par = "-"
                L.append(f"| {pol} | {par} | {m_:.3f} ({se_:.3f}) | {r_['handoffs'].mean():.3f} | "
                         f"{r_['reuses'].mean():.3f} | {none_m - m_:.3f} |")
            b0 = bnd[(name, K)]
            for label, arr in (("bound M = 0", b0["M0"]),
                               ("bound M (in-sample mu)", b0["grid"][b0["mu_in"]]),
                               ("bound M (parity-split mu)", b0["honest"])):
                m_, se_ = _mean_se(arr)
                extra = f"mu = {grid[b0['mu_in']]:.4f} (idx {b0['mu_in']})" if "in-sample" in label else ""
                L.append(f"| {label} | {extra} | {m_:.3f} ({se_:.3f}) | | | |")
            L.append("")

    L += ["## Recourse value, ratios and paired differences", "",
          "V(x) = mean(none) - mean(x). Ratios V(price)/V(fcfs) and V(rent)/V(fcfs); the standard error "
          "of the ratio is by the delta method on the paired daily values. The se of the paired gain "
          "(fcfs - policy) is also reported.", "",
          "| variant | K | V(fcfs) | V(price)/V(fcfs) | V(rent)/V(fcfs) | paired se of (fcfs - price) | paired se of (fcfs - rent) | ratio se (price) | ratio se (rent) |",
          "|---|---|---|---|---|---|---|---|---|"]
    rec = {}
    for name, _ in VARIANTS:
        for K in K_VALUES:
            none_c = runs[(name, K, "none")]["cost"]
            fc = none_c - runs[(name, K, "fcfs")]["cost"]
            cells = [f"{fc.mean():.3f}"]
            rat = {}
            for pol in ("price", "rent"):
                dp = none_c - runs[(name, K, pol)]["cost"]
                R_ = dp.mean() / fc.mean() if fc.mean() != 0 else float("nan")
                lin = dp - R_ * fc
                se_ratio = math.sqrt(lin.var(ddof=1) / N) / abs(fc.mean())
                se_gain = (fc - (none_c - runs[(name, K, pol)]["cost"])).std(ddof=1) / math.sqrt(N)
                rat[pol] = (R_, se_ratio, se_gain)
            cells += [f"{rat['price'][0]:.3f}", f"{rat['rent'][0]:.3f}"]
            paired = [runs[(name, K, "fcfs")]["cost"] - runs[(name, K, pol)]["cost"] for pol in ("price", "rent")]
            cells += [f"{paired[0].std(ddof=1) / math.sqrt(N):.3f}", f"{paired[1].std(ddof=1) / math.sqrt(N):.3f}",
                      f"{rat['price'][1]:.3f}", f"{rat['rent'][1]:.3f}"]
            L.append(f"| {name} | {K} | " + " | ".join(cells) + " |")
            rec[(name, K)] = rat
    L.append("")

    L += ["## Gap to the best bound", "",
          "Best bound = larger of the M = 0 bound and the in-sample best martingale bound (mean over "
          "test days). Gap = (policy - best bound) / best bound, %. The parity-split bound is in the "
          "last column for FCFS and the best price policy.", "",
          "| variant | K | best bound | bound source | none | fcfs | price | rent | price_det_on_rand | rent_det_on_rand | fcfs gap, honest bound % |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    gaps = {}
    for name, _ in VARIANTS:
        for K in K_VALUES:
            bb, src, _arr = best_bound(name, K)
            hon = _mean_se(bnd[(name, K)]["honest"])[0]
            cells = []
            for pol in ("none", "fcfs", "price", "rent", "price_det_on_rand", "rent_det_on_rand"):
                if pol.endswith("det_on_rand") and name != "rand":
                    cells.append("-")
                    continue
                m_ = _mean_se(runs[(name, K, pol)]["cost"])[0]
                g_ = 100.0 * (m_ - bb) / bb
                gaps[(name, K, pol)] = g_
                cells.append(f"{g_:.2f}")
            fg_h = 100.0 * (_mean_se(runs[(name, K, "fcfs")]["cost"])[0] - hon) / hon
            L.append(f"| {name} | {K} | {bb:.3f} | {src} | " + " | ".join(cells) + f" | {fg_h:.2f} |")
    L.append("")

    L += ["## Refusals and reuse", "",
          "Share of days on which at least one handoff wanted by FCFS was refused for lack of a free "
          "vehicle; reuse share = reuses / handoffs.", "",
          "| variant | K | FCFS days with a refusal | FCFS refusals/day | FCFS reuse share | price reuse share | rent reuse share |",
          "|---|---|---|---|---|---|---|"]
    for name, _ in VARIANTS:
        for K in K_VALUES:
            f_ = runs[(name, K, "fcfs")]
            def share(r_):
                h = r_["handoffs"].mean()
                return r_["reuses"].mean() / h if h > 0 else float("nan")
            L.append(f"| {name} | {K} | {(f_['refused'] > 0).mean():.3f} | {f_['refused'].mean():.3f} | "
                     f"{share(f_):.3f} | {share(runs[(name, K, 'price')]):.3f} | "
                     f"{share(runs[(name, K, 'rent')]):.3f} |")
    L.append("")

    L += ["## Cost of ignoring return-time randomness (random return variant)", "",
          "Paired difference = policy tuned on deterministic return, run on random return, minus the "
          "policy tuned on random return (same days), with its se.", "",
          "| K | price: det-tuned minus tuned, mean (se) | lam det / lam rand | rent: det-tuned minus tuned, mean (se) | rho det / rho rand |",
          "|---|---|---|---|---|"]
    for K in K_VALUES:
        cells = []
        for pol, src in (("price", "price_det_on_rand"), ("rent", "rent_det_on_rand")):
            d = runs[("rand", K, src)]["cost"] - runs[("rand", K, pol)]["cost"]
            cells.append(f"{d.mean():+.3f} ({d.std(ddof=1) / math.sqrt(N):.3f})")
            cells.append(f"{grid[tuned[('det', K)][pol]]:.3f} / {grid[tuned[('rand', K)][pol]]:.3f}")
        L.append(f"| {K} | " + " | ".join(cells) + " |")
    L.append("")

    # pass rule
    bb, src, _arr = best_bound("rand", PASS_K)
    fcfs_m = _mean_se(runs[("rand", PASS_K, "fcfs")]["cost"])[0]
    gap_f = 100.0 * (fcfs_m - bb) / bb
    v_f = _mean_se(runs[("rand", PASS_K, "none")]["cost"])[0] - fcfs_m
    vp = _mean_se(runs[("rand", PASS_K, "none")]["cost"])[0] - _mean_se(runs[("rand", PASS_K, "price")]["cost"])[0]
    vr = _mean_se(runs[("rand", PASS_K, "none")]["cost"])[0] - _mean_se(runs[("rand", PASS_K, "rent")]["cost"])[0]
    ratio_best = max(vp, vr) / v_f
    ok_gap = gap_f >= PASS_MIN_GAP_PCT
    ok_val = max(vp, vr) >= PASS_MIN_RATIO * v_f
    verdict = "PASS" if (ok_gap and ok_val) else "FAIL"
    L += ["## Pass rule (random return, K = 2)", "",
          f"- FCFS gap to the best bound ({src}): {gap_f:.2f}% (required >= {PASS_MIN_GAP_PCT}%): "
          f"{'met' if ok_gap else 'not met'}.",
          f"- V(fcfs) = {v_f:.3f}; V(price) = {vp:.3f}; V(rent) = {vr:.3f}; "
          f"max(V(price), V(rent)) / V(fcfs) = {ratio_best:.3f} (required >= {PASS_MIN_RATIO}): "
          f"{'met' if ok_val else 'not met'}.",
          f"- **Result: {verdict}.**", ""]

    # validity
    L += ["## Validity check", "",
          "A bug is flagged if mean(policy - bound) < -3 se, bound = parity-split martingale bound "
          "(and M = 0 bound).", "",
          "| variant | K | policy | mean(policy - honest) | se | flag | mean(policy - M0) | flag |",
          "|---|---|---|---|---|---|---|---|"]
    for name, _ in VARIANTS:
        for K in K_VALUES:
            b = bnd[(name, K)]
            for pol in ("none", "fcfs", "price", "rent"):
                c_ = runs[(name, K, pol)]["cost"]
                dh = c_ - b["honest"]
                m_, se_ = _mean_se(dh)
                d0 = c_ - b["M0"]
                m0_, se0_ = _mean_se(d0)
                L.append(f"| {name} | {K} | {pol} | {m_:+.3f} | {se_:.3f} | "
                         f"{'BUG' if m_ < -3 * se_ else 'ok'} | {m0_:+.3f} | {'BUG' if m0_ < -3 * se0_ else 'ok'} |")
    L.append("")

    L += ["## Judgment calls and deviations", "",
          "- Event order and martingale: the fleet record is recomputed on the offset event order "
          "(`dual_bound.prepare_obs` with the shifted clock); the martingale itself is "
          "`dual_bound.martingale`, unchanged. Busy durations are independent of demand, so the "
          "fleet-information martingale stays a martingale when vehicle returns are also observed.",
          "- Rent surcharge normalisation: mean of base over all decision stages (k <= m-1) of all "
          "routes of the fleet. The surcharge is not billed: cost is H on handoffs, as in G-A1.",
          "- 'Day length' for the base summary is Dbar (mean planned route duration); the latest "
          "finish is also reported.",
          "- Return-time noise: one draw per (day, route, stage) for zeta and one per day for Zf, "
          "shared by the det and rand variants (pairing); the one-shot variant ignores them.",
          "- Refusal: a handoff wanted by the rule with no free vehicle does not end the route; the "
          "route continues and may be offered later.",
          "- The bound uses the in-sample martingale price as the brief asks; the parity-split "
          "choice is reported next to it because the in-sample maximum is optimistic.",
          "- Price grid for rent = the same 21 values as for price (rho in [0, lam_max]); rent "
          "tuning reuses the same grid.",
          "- Bound LP: variables with gain <= 0 are dropped; busy constraints are only written where "
          "they can bind (more active variables than K) and the constraint set is taken at the "
          "starts of active variables, which is exact because the busy count only increases at a "
          "start. When K is at least the number of routes with an active variable, the LP is "
          "exact and solved in closed form (constraints slack).",
          "", f"Runtime: {runtime:.1f} s."]
    return L


if __name__ == "__main__":
    main()
