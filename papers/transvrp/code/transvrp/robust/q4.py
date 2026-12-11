"""Q4 (ALGORITHM_V5_ROBUST.md sections 3 and 5): does the robust budget policy with advice
remove the loss of the advice-following Bayes policy under misspecification and on
recorded days?

Policies, per route, all on one discretised load grid and one advice law P-hat:
  none        never hand off;
  bayes       exact Bayes-optimal policy under P-hat (DP, StageGrid.bayes);
  robust_dX   greedy budget policy with advice = bayes at r = r* + X * Hbar;
  clairvoyant OPT(g) = min(c0, min_{k<f} H_k) on the realised path.

Realised cost: E_f at the first breach f (W_f > B), H_k at a handoff after stop k, 0 otherwise.
Randomised policies (the greedy) are evaluated exactly given the path: the expected cost
of a survival plan c_k on a path is sum_k (c_{k-1} - c_k) H_k over the non-breached stops
plus c_{f-1} E_f at the first breach f.  No coins are sampled in the experiment.

Part A: simulated misspecification of the advice on the 62 eligible routes.
Part B: recorded days (dev split) for the four unit sources, advice fitted on history.

Only the dev and history splits are read.  The test split is never touched.

Run from papers/transvrp/code:
    OMP_NUM_THREADS=1 PYTHONPATH=. python -m transvrp.robust.q4 [scratch_dir]
"""
from __future__ import annotations

import csv
import json
import os
import sys
import time
from dataclasses import dataclass
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.stats import norm

from ..expa.paths import route_specs
from ..expd.mapping import eligible_routes, mapping, route_paths, stable_hash
from ..expd.sources import load_source
from ..reseq.gr0 import load_routes
from .fast2 import MaxAffine, StageGrid
from .realistic import route_grid

CODE_DIR = Path(__file__).resolve().parents[2]
RESULTS_DIR = CODE_DIR / "results" / "robust"

CV = 0.3                       # advice coefficient of variation (as realistic.py)
GRID = 400                     # load-grid points (as realistic.py)
N_MC = 20000                   # paths per true law (Part A)
DELTAS = (0.0, 0.05, 0.10, 0.25, 0.50)   # r = r* + delta * Hbar
BINS = 40                      # bins of the certified lower bound (as realistic.py)
LAWS = ("A0", "A1", "A2", "A3", "A4")
SOURCES = ("hz", "cq", "sh", "divvy")
N_MAPPINGS = 5                 # q = 0..4 (Part B)
TOL = 1e-9
PASS_FRAC = 0.02               # pass rule constants (stated in advance)
PASS_SHARE = 0.25
PASS_TOL_A0 = 0.02


def rob_name(d: float) -> str:
    return f"robust_d{d:.2f}"


ROBUST = tuple(rob_name(d) for d in DELTAS)
POLICIES = ("none", "bayes") + ROBUST + ("clairvoyant",)


# ======================================================================================
# Discretisation and advice model
# ======================================================================================

def pmf_on_grid(gv, mu: float, sd: float, u: float, a: int, b: int) -> np.ndarray:
    """Discretised normal of an increment on the integer grid gv: bin n is
    ((n - 1/2) u, (n + 1/2) u]; the end bins a and b absorb the tails; zero outside [a, b]."""
    sd = max(float(sd), 1e-9 * u)
    n = np.asarray(gv, dtype=float)
    lo_edge = np.where(gv == a, -np.inf, (n - 0.5) * u)
    hi_edge = np.where(gv == b, np.inf, (n + 0.5) * u)
    p = norm.cdf(hi_edge, mu, sd) - norm.cdf(lo_edge, mu, sd)
    p = np.where((gv >= a) & (gv <= b), p, 0.0)
    return p / p.sum()


def discretise_paths(g, u: float, lo, hi):
    """Round continuous increments to grid units and clip to each stop's advice support.
    Returns (n, n_clipped, n_total)."""
    g = np.asarray(g, dtype=float)
    n = np.rint(g / u).astype(np.int64)
    clipped = (n < lo[None, :]) | (n > hi[None, :])
    n = np.clip(n, lo[None, :], hi[None, :])
    return n, int(clipped.sum()), int(clipped.size)


@dataclass
class Model:
    """Advice law P-hat on a load grid, with its exact Bayes solution and requirements."""
    sg: StageGrid
    u: float
    lo: np.ndarray       # (m,) smallest grid increment of each stop in the advice support
    hi: np.ndarray       # (m,) largest
    rstar: float
    Hbar: float          # mean of H_1..H_{m-1}
    vstar: float         # exact expected Bayes cost under P-hat
    req: list
    act: list
    Hpref: np.ndarray    # (m+1,) min_{1<=k<=f-1} H_k, inf for f <= 1


def build_model(gv, P, u, lo, hi, B_grid: int, H, E, m: int) -> Model:
    """StageGrid on the advice law.  The lowest load any path can reach is m * min(gv), so
    the grid starts at min(0, m * min(gv)) - 1 (every reachable state is on the grid)."""
    gmin = int(np.min(gv))
    wlo = min(0, m * gmin) - 1
    sg = StageGrid(m, gv, P, B_grid, H, E, wlo)
    rs = sg.rstar()
    Hbar = float(sg.H[1:m].mean())
    vstar, act = sg.bayes()
    req = sg.requirements()
    Hpref = np.full(m + 1, np.inf)
    for f in range(2, m + 1):
        Hpref[f] = min(Hpref[f - 1], sg.H[f - 1])
    return Model(sg=sg, u=float(u), lo=np.asarray(lo, dtype=np.int64),
                 hi=np.asarray(hi, dtype=np.int64), rstar=float(rs), Hbar=Hbar,
                 vstar=float(vstar), req=req, act=act, Hpref=Hpref)


def route_advice_model(route, spec, cv: float = CV, grid: int = GRID) -> Model:
    """Part A advice: the product of normal increments g_k = p_k - d_k with
    sd = cv sqrt(pbar^2 + dbar^2) (the law of p - d when p, d are independent normals with
    coefficient of variation cv), on the grid of realistic.route_grid."""
    m = int(spec.m)
    pbar = np.asarray(route.pbar, dtype=float)
    dbar = np.asarray(route.dbar, dtype=float)
    mu = pbar - dbar
    sd = cv * np.sqrt(pbar ** 2 + dbar ** 2)
    B = float(spec.B)
    lo_tot = float(np.sum(np.minimum(mu - 3 * sd, 0.0)))
    u = (B - lo_tot) / grid
    gmin = int(np.floor((mu - 3 * sd).min() / u))
    gmax = int(np.ceil((mu + 3 * sd).max() / u))
    gv = np.arange(gmin, gmax + 1)
    P = [pmf_on_grid(gv, mu[k], sd[k], u, gmin, gmax) for k in range(m)]
    lo = np.full(m, gmin)
    hi = np.full(m, gmax)
    H = np.concatenate([[0.0], np.asarray(spec.H, dtype=float)[: m - 1]])
    E = np.concatenate([[0.0], np.asarray(spec.E, dtype=float)[:m]])
    return build_model(gv, P, u, lo, hi, int(np.floor(B / u)), H, E, m)


def fitted_model(g_hist: np.ndarray, spec, grid: int = GRID) -> Model | None:
    """Part B advice: per-stop discretised normal fitted on the history increments, support
    mean +- 3 sd widened to the history min and max, on a grid of about `grid` points."""
    m = g_hist.shape[1]
    if g_hist.shape[0] < 2:
        return None
    mu = g_hist.mean(axis=0)
    sd = g_hist.std(axis=0, ddof=1)
    lo_c = np.minimum(mu - 3 * sd, g_hist.min(axis=0))
    hi_c = np.maximum(mu + 3 * sd, g_hist.max(axis=0))
    B = float(spec.B)
    lo_tot = float(np.sum(np.minimum(lo_c, 0.0)))
    u = (B - lo_tot) / grid
    if not np.isfinite(u) or u <= 0:
        return None
    a = np.floor(lo_c / u).astype(int)
    b = np.ceil(hi_c / u).astype(int)
    gv = np.arange(int(a.min()), int(b.max()) + 1)
    P = [pmf_on_grid(gv, mu[k], sd[k], u, int(a[k]), int(b[k])) for k in range(m)]
    H = np.concatenate([[0.0], np.asarray(spec.H, dtype=float)[: m - 1]])
    E = np.concatenate([[0.0], np.asarray(spec.E, dtype=float)[:m]])
    return build_model(gv, P, u, a, b, int(np.floor(B / u)), H, E, m)


# ======================================================================================
# Path evaluation (exact given each path)
# ======================================================================================

def breach_stop(sg: StageGrid, n: np.ndarray) -> np.ndarray:
    """First breach stop f (1..m) per path, 0 when the route is never breached."""
    N, m = n.shape
    W = np.zeros(N, dtype=np.int64)
    f = np.zeros(N, dtype=np.int64)
    for k in range(1, m + 1):
        W += n[:, k - 1]
        f[(f == 0) & (W > sg.B)] = k
    return f


def bayes_cost(model: Model, n: np.ndarray) -> np.ndarray:
    sg, act = model.sg, model.act
    N, m = n.shape
    W = np.zeros(N, dtype=np.int64)
    alive = np.ones(N, dtype=bool)
    cost = np.zeros(N)
    for k in range(1, m + 1):
        W += n[:, k - 1]
        br = alive & (W > sg.B)
        cost[br] += sg.E[k]
        alive &= ~br
        if k == m:
            break
        wi = np.clip(W - sg.wlo, 0, sg.nW - 1)
        h = alive & act[k][wi]
        cost[h] += sg.H[k]
        alive &= ~h
    return cost


def greedy_survival(model: Model, n: np.ndarray, r: float):
    """Greedy budget policy with advice = bayes, at robustness level r.  Returns the expected
    cost given each path (N,) and the survival plan (N, m+1), surv[:, k] = survival after the
    decision at stop k (surv[:, 0] = 1).  Raises if r < r* on a reached state."""
    sg, req, act = model.sg, model.req, model.act
    N, m = n.shape
    W = np.zeros(N, dtype=np.int64)
    alive = np.ones(N, dtype=bool)
    c = np.ones(N)
    phi = np.zeros(N)
    cost = np.zeros(N)
    surv = np.ones((N, m + 1))
    for k in range(1, m + 1):
        W += n[:, k - 1]
        br = alive & (W > sg.B)
        cost[br] += c[br] * sg.E[k]
        alive &= ~br
        if k == m:
            break
        wi = np.clip(W - sg.wlo, 0, sg.nW - 1)
        if k > 1:
            phi = phi + (sg.H[k - 1] - sg.H[k]) * c          # c = survival after stop k-1
        f = MaxAffine(req[k].S, req[k].b[wi])
        lo, hi = f.interval(phi + r, c)
        if np.any(alive & (lo > hi + TOL)):
            raise ValueError(f"infeasible at stop {k}: r = {r} < r*")
        tgt = np.where(act[k][wi], 0.0, c)
        cn = np.minimum(np.maximum(tgt, lo), hi)
        cn = np.where(alive, cn, c)
        cost[alive] += (c - cn)[alive] * sg.H[k]
        c = cn
        surv[:, k] = c
    return cost, surv


def evaluate_paths(model: Model, n: np.ndarray, deltas=DELTAS) -> dict:
    """Realised cost per path (N,) of every policy, plus the robust regrets."""
    sg = model.sg
    f = breach_stop(sg, n)
    out = {}
    out["none"] = sg.E[f]                              # E[0] = 0
    out["clairvoyant"] = np.minimum(sg.E[f], model.Hpref[f])
    out["bayes"] = bayes_cost(model, n)
    for d in deltas:
        out[rob_name(d)], _ = greedy_survival(model, n, model.rstar + d * model.Hbar)
    return out


def summarise_costs(model: Model, costs: dict, deltas=DELTAS) -> dict:
    """Per policy: mean and standard error over paths; robust regret checks."""
    N = len(costs["none"])
    res = {}
    for name, x in costs.items():
        se = float(x.std(ddof=1) / np.sqrt(N)) if N > 1 else 0.0
        res[name] = {"mean": float(x.mean()), "se": se}
    opt = costs["clairvoyant"]
    for d in deltas:
        reg = costs[rob_name(d)] - opt
        r = model.rstar + d * model.Hbar
        res[rob_name(d)]["max_regret"] = float(reg.max())
        res[rob_name(d)]["r"] = float(r)
        res[rob_name(d)]["n_violate"] = int((reg > r + TOL).sum())
    return res


# ======================================================================================
# Part A: simulated misspecification
# ======================================================================================

def sample_advice(model: Model, rng, N: int) -> np.ndarray:
    sg = model.sg
    return np.stack([rng.choice(sg.g, size=N, p=sg.P[k]) for k in range(sg.m)], axis=1)


def true_increments(route, law: str, rng, N: int, cv: float = CV) -> np.ndarray:
    """Continuous increments g = p - d under the true law of Part A (A1 to A4)."""
    pbar = np.asarray(route.pbar, dtype=float)
    dbar = np.asarray(route.dbar, dtype=float)
    m = len(pbar)
    if law in ("A1", "A2", "A3"):
        sp = {"A1": 1.2, "A2": 1.4, "A3": 1.0}[law]
        sdl = 0.8 if law == "A3" else 1.0
        p = rng.normal(sp * pbar, cv * sp * pbar, size=(N, m))
        d = rng.normal(sdl * dbar, cv * sdl * dbar, size=(N, m))
    elif law == "A4":
        Zp = rng.standard_normal((N, 1))
        ep = rng.standard_normal((N, m))
        Zd = rng.standard_normal((N, 1))
        ed = rng.standard_normal((N, m))
        p = pbar * (1 + cv * (np.sqrt(0.5) * Zp + np.sqrt(0.5) * ep))
        d = dbar * (1 + cv * (np.sqrt(0.5) * Zd + np.sqrt(0.5) * ed))
    else:
        raise ValueError(law)
    p = np.maximum(p, 0.0)
    d = np.maximum(d, 0.0)
    return p - d


def part_a_route(task) -> dict:
    route, spec = task
    t0 = time.perf_counter()
    model = route_advice_model(route, spec)
    sg = model.sg
    m = sg.m
    lb = {rob_name(d): float(sg.lower_bound(model.rstar + d * model.Hbar, bins=BINS))
          for d in DELTAS}
    sg0 = route_grid(route, spec)           # realistic.py grid, for the QC comparison
    qc = {"rstar_rg": float(sg0.rstar()), "vstar_rg": float(sg0.bayes()[0]),
          "wlo_rg": int(sg0.wlo), "wlo_q4": int(sg.wlo)}
    out = {"part": "A", "inst": spec.inst, "route_id": int(spec.route_id), "m": m,
           "nW": int(sg.nW), "nG": int(len(sg.g)), "rstar": model.rstar, "Hbar": model.Hbar,
           "vstar": model.vstar, "lb": lb, "laws": {}, "qc": qc}
    for law in LAWS:
        seed = stable_hash("Q4A", spec.inst, spec.route_id, law)
        rng = np.random.default_rng(seed)
        if law == "A0":
            n = sample_advice(model, rng, N_MC)
            nc, ntot = 0, n.size
            W = np.cumsum(n, axis=1)
            qc["reach_below_rg_share"] = float((W < sg0.wlo).any(axis=1).mean())
        else:
            g = true_increments(route, law, rng, N_MC)
            n, nc, ntot = discretise_paths(g, model.u, model.lo, model.hi)
        costs = evaluate_paths(model, n)
        summ = summarise_costs(model, costs)
        summ["clip_frac"] = nc / ntot
        out["laws"][law] = summ
    out["time"] = time.perf_counter() - t0
    return out


# ======================================================================================
# Part B: recorded days
# ======================================================================================

_SRC: dict = {}


def _source(name: str):
    if name not in _SRC:
        _SRC[name] = load_source(name)
    return _SRC[name]


def part_b_route(task) -> dict:
    source_name, spec = task
    src = _source(source_name)
    t0 = time.perf_counter()
    out = {"part": "B", "source": source_name, "inst": spec.inst,
           "route_id": int(spec.route_id), "m": int(spec.m), "maps": []}
    for q in range(N_MAPPINGS):
        mp = mapping(src, spec, q)
        g_hist = route_paths(src, spec, mp, "history").g
        g_dev = route_paths(src, spec, mp, "dev").g
        model = fitted_model(g_hist, spec)
        if model is None:
            out["maps"].append({"q": q, "skipped": "grid"})
            continue
        n, nc, ntot = discretise_paths(g_dev, model.u, model.lo, model.hi)
        costs = evaluate_paths(model, n)
        summ = summarise_costs(model, costs)
        summ.update({"q": q, "n_hist": int(g_hist.shape[0]), "n_dev": int(g_dev.shape[0]),
                     "clip_frac": nc / ntot, "rstar": model.rstar, "Hbar": model.Hbar,
                     "vstar": model.vstar, "nW": int(model.sg.nW)})
        out["maps"].append(summ)
    out["time"] = time.perf_counter() - t0
    return out


# ======================================================================================
# Aggregation, pass rule, outputs
# ======================================================================================

def _pool_part_a(rows: list) -> dict:
    """setting -> policy -> pooled mean (sum over routes), se, plus extras."""
    pooled = {}
    for law in LAWS:
        P = {}
        for pol in POLICIES:
            mean = sum(r["laws"][law][pol]["mean"] for r in rows)
            se = float(np.sqrt(sum(r["laws"][law][pol]["se"] ** 2 for r in rows)))
            P[pol] = {"mean": mean, "se": se}
        for d in DELTAS:
            pol = rob_name(d)
            P[pol]["max_regret_routes"] = [
                (r["inst"], r["route_id"], r["laws"][law][pol]["max_regret"],
                 r["laws"][law][pol]["r"], r["laws"][law][pol]["n_violate"]) for r in rows]
            P[pol]["violations"] = int(sum(r["laws"][law][pol]["n_violate"] for r in rows))
        P["clip_frac"] = float(np.mean([r["laws"][law]["clip_frac"] for r in rows]))
        pooled[law] = P
    return pooled


def _pool_part_b(rows: list, source: str) -> dict:
    """Pooled over routes: each route contributes its mean over mappings and dev days."""
    maps = [m for r in rows for m in r["maps"] if "skipped" not in m]
    P = {}
    for pol in POLICIES:
        vals, ses = [], []
        for r in rows:
            ms = [m for m in r["maps"] if "skipped" not in m]
            if not ms:
                continue
            vals.append(np.mean([m[pol]["mean"] for m in ms]))
            ses.append(np.sqrt(np.sum([m[pol]["se"] ** 2 for m in ms])) / len(ms))
        P[pol] = {"mean": float(np.sum(vals)), "se": float(np.sqrt(np.sum(np.square(ses))))}
    for d in DELTAS:
        pol = rob_name(d)
        P[pol]["violations"] = int(sum(m[pol]["n_violate"] for m in maps))
    P["n_route_mappings"] = len(maps)
    P["bayes_gt_none_share"] = float(np.mean([m["bayes"]["mean"] > m["none"]["mean"] + 1e-12
                                              for m in maps])) if maps else float("nan")
    P["clip_frac"] = float(np.mean([m["clip_frac"] for m in maps])) if maps else float("nan")
    P["n_dev_mean"] = float(np.mean([m["n_dev"] for m in maps])) if maps else float("nan")
    P["n_hist_mean"] = float(np.mean([m["n_hist"] for m in maps])) if maps else float("nan")
    P["bayes_gt_none_pooled"] = P["bayes"]["mean"] > P["none"]["mean"]
    return P


def pass_rule(settings: dict, a0_key: str = "A0") -> list:
    """settings: name -> {pol: {'mean'}} for the misspecified settings; returns per-r verdicts.
    Condition (i): A0 robust pooled cost <= (1 + 2%) bayes pooled cost.
    Condition (ii), same r: on >= 2 misspecified settings (A1 to A4, and Part B sources with
    bayes pooled > none pooled), reduction of bayes cost >= 0.25 max(L, 0.02 bayes), with
    L = bayes - min(bayes, none) on that setting."""
    out = []
    b0 = settings[a0_key]["bayes"]["mean"]
    for d in DELTAS:
        pol = rob_name(d)
        cond_i = settings[a0_key][pol]["mean"] <= (1 + PASS_TOL_A0) * b0
        hits = []
        for name, S in settings.items():
            if name == a0_key:
                continue
            b = S["bayes"]["mean"]
            none = S["none"]["mean"]
            L = b - min(b, none)
            red = b - S[pol]["mean"]
            if red >= PASS_SHARE * max(L, PASS_FRAC * b):
                hits.append(name)
        out.append({"delta": d, "cond_i": bool(cond_i), "A0_excess_pct":
                    100 * (settings[a0_key][pol]["mean"] / b0 - 1), "hits": hits,
                    "material": bool(cond_i and len(hits) >= 2)})
    return out


def run(scratch: Path, workers: int = 4):
    t_all = time.perf_counter()
    routes = load_routes()
    specs = {}
    tasks_a = []
    for rt in routes:
        if rt.inst not in specs:
            specs[rt.inst] = {s.route_id: s for s in route_specs(rt.inst)}
        tasks_a.append((rt, specs[rt.inst][rt.route_id]))
    elig = eligible_routes()
    assert len(tasks_a) == len(elig) == 62
    with Pool(workers) as pool:
        rows_a = list(pool.imap(part_a_route, tasks_a, chunksize=1))
    print(f"part A done: {len(rows_a)} routes, {time.perf_counter() - t_all:.1f}s", flush=True)

    pooled_a = _pool_part_a(rows_a)
    spec_list = [specs[inst][rid] for inst, rid in elig]
    tasks_b = [(s, spec) for s in SOURCES for spec in spec_list]
    t1 = time.perf_counter()
    with Pool(workers) as pool:
        rows_b_flat = list(pool.imap(part_b_route, tasks_b, chunksize=2))
    print(f"part B done: {len(rows_b_flat)} source-routes, {time.perf_counter() - t1:.1f}s",
          flush=True)
    rows_b = {s: [r for r in rows_b_flat if r["source"] == s] for s in SOURCES}
    pooled_b = {s: _pool_part_b(rows_b[s], s) for s in SOURCES}

    scratch.mkdir(parents=True, exist_ok=True)
    with open(scratch / "q4_routes_partA.json", "w") as fh:
        json.dump(rows_a, fh, default=float, indent=1)
    with open(scratch / "q4_routes_partB.json", "w") as fh:
        json.dump(rows_b_flat, fh, default=float, indent=1)

    # settings for the pass rule
    settings = {law: pooled_a[law] for law in LAWS}
    b_neg = []
    for s in SOURCES:
        if pooled_b[s]["bayes_gt_none_pooled"]:
            b_neg.append(s)
            settings[f"B_{s}"] = pooled_b[s]
    verdict = pass_rule({"A0": settings["A0"], **{k: v for k, v in settings.items()
                                                 if k != "A0"}})
    total = time.perf_counter() - t_all
    return {"rows_a": rows_a, "pooled_a": pooled_a, "pooled_b": pooled_b,
            "b_misspec_sources": b_neg, "verdict": verdict, "runtime": total,
            "n_routes": len(rows_a), "n_b_routes": len(rows_b_flat)}


def write_table(res: dict, path: Path):
    rows = []
    cols = ["part", "setting", "policy", "delta", "pooled_cost", "se", "ratio_to_bayes",
            "ratio_to_none", "excess_over_clairvoyant", "violations", "consistency_LB_sum",
            "consistency_greedy_sum", "clip_frac"]
    lb_sum = {rob_name(d): sum(r["lb"][rob_name(d)] for r in res["rows_a"]) for d in DELTAS}
    vs = sum(r["vstar"] for r in res["rows_a"])
    for law in LAWS:
        P = res["pooled_a"][law]
        for pol in POLICIES:
            d = next((x for x in DELTAS if rob_name(x) == pol), "")
            rows.append(_row("A", law, pol, d, P, P["bayes"]["mean"], P["none"]["mean"],
                             P["clairvoyant"]["mean"],
                             lb_sum.get(pol, "") if law == "A0" else "",
                             (P[pol]["mean"] - vs) if (law == "A0" and d != "") else "",
                             P.get("clip_frac")))
    for s in SOURCES:
        P = res["pooled_b"][s]
        for pol in POLICIES:
            d = next((x for x in DELTAS if rob_name(x) == pol), "")
            rows.append(_row("B", s, pol, d, P, P["bayes"]["mean"], P["none"]["mean"],
                             P["clairvoyant"]["mean"], "", "", P.get("clip_frac")))
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(cols)
        w.writerows(rows)


def _row(part, setting, pol, d, P, bayes, none, clair, lbsum, greedy_cons, clip):
    viol = P[pol].get("violations", "") if pol in ROBUST else ""
    return [part, setting, pol, d, f"{P[pol]['mean']:.4f}", f"{P[pol]['se']:.4f}",
            f"{P[pol]['mean'] / bayes:.5f}", f"{P[pol]['mean'] / none:.5f}" if none > 0 else "",
            f"{P[pol]['mean'] - clair:.4f}", viol,
            f"{lbsum:.4f}" if lbsum != "" else "",
            f"{greedy_cons:.4f}" if greedy_cons != "" else "",
            f"{clip:.5f}" if clip is not None else ""]


def pa_route_cons(r: dict, pol: str) -> float:
    """Route-level greedy consistency under P-hat: Monte Carlo mean on A0 minus exact V*."""
    return r["laws"]["A0"][pol]["mean"] - r["vstar"]


def write_summary(res: dict, path: Path, scratch: Path):
    pa = res["pooled_a"]
    pb = res["pooled_b"]
    L = []
    L.append("# Q4: robust budget policy with advice, misspecified and recorded days\n")
    L.append("Generated by `transvrp/robust/q4.py` (`python -m transvrp.robust.q4`). Numbers are "
             "pooled over routes: the sum over routes of each route's mean cost. Standard errors "
             "combine route-level Monte Carlo errors in quadrature. Costs are in the benchmark's "
             "cost units.\n")
    L.append(f"Runtime of the full run: {res['runtime']:.1f} s on 4 worker processes "
             f"(Part A {res['n_routes']} routes, Part B {res['n_b_routes']} source-routes).\n")
    L.append("## Part A: simulated misspecification (62 routes, 20,000 paths per law)\n")
    L.append("| law | policy | pooled cost | ratio to bayes | ratio to none | excess over clairvoyant | violations |")
    L.append("|---|---|---:|---:|---:|---:|---:|")
    for law in LAWS:
        P = pa[law]
        for pol in ("none", "bayes") + ROBUST + ("clairvoyant",):
            v = P[pol].get("violations", "")
            L.append(f"| {law} | {pol} | {P[pol]['mean']:.2f} (se {P[pol]['se']:.2f}) | "
                     f"{P[pol]['mean'] / P['bayes']['mean']:.4f} | "
                     f"{P[pol]['mean'] / P['none']['mean']:.4f} | "
                     f"{P[pol]['mean'] - P['clairvoyant']['mean']:.2f} | {v} |")
    L.append("")
    L.append("Clipped increments (share of all route-stop-path draws outside the advice support): "
             + ", ".join(f"{law} {pa[law]['clip_frac']:.5f}" for law in LAWS) + ".\n")
    L.append("## Part B: recorded days (dev split, advice fitted on history, 5 mappings)\n")
    L.append("| source | policy | pooled cost | ratio to bayes | ratio to none | excess over clairvoyant | violations |")
    L.append("|---|---|---:|---:|---:|---:|---:|")
    for s in SOURCES:
        P = pb[s]
        for pol in ("none", "bayes") + ROBUST + ("clairvoyant",):
            L.append(f"| {s} | {pol} | {P[pol]['mean']:.2f} (se {P[pol]['se']:.2f}) | "
                     f"{P[pol]['mean'] / P['bayes']['mean']:.4f} | "
                     f"{P[pol]['mean'] / P['none']['mean']:.4f} | "
                     f"{P[pol]['mean'] - P['clairvoyant']['mean']:.2f} | "
                     f"{P[pol].get('violations', '')} |")
    L.append("")
    L.append("| source | route-mappings | bayes costs more than none (share) | bayes > none pooled | mean dev days | mean history days | clipped share |")
    L.append("|---|---:|---:|---|---:|---:|---:|")
    for s in SOURCES:
        P = pb[s]
        L.append(f"| {s} | {P['n_route_mappings']} | {P['bayes_gt_none_share']:.3f} | "
                 f"{'yes' if P['bayes_gt_none_pooled'] else 'no'} | {P['n_dev_mean']:.1f} | "
                 f"{P['n_hist_mean']:.1f} | {P['clip_frac']:.5f} |")
    L.append("")
    qc = [r["qc"] for r in res["rows_a"]]
    dr = max(abs(q["rstar_rg"] - r["rstar"]) for q, r in zip(qc, res["rows_a"]))
    dv = max(abs(q["vstar_rg"] - r["vstar"]) for q, r in zip(qc, res["rows_a"]))
    n_diff = sum(1 for q, r in zip(qc, res["rows_a"]) if abs(q["vstar_rg"] - r["vstar"]) > 1e-9)
    L.append("## QC: lower load bound of the grid (Part A)\n")
    L.append(f"route_grid (realistic.py) starts the grid at wlo_rg; Q4 starts it at wlo_q4. "
             f"Routes where wlo_rg is above the coverage bound: {sum(q['wlo_rg'] > q['wlo_q4'] for q in qc)}"
             f" of {len(qc)}. Max |r*_Q4 - r*_rg| = {dr:.3g}; max |V*_Q4 - V*_rg| = {dv:.3g}; "
             f"routes with a different V*: {n_diff}.\n")
    qc_below = [q["reach_below_rg_share"] for q in qc]
    L.append(f"Share of P-hat paths that visit a load below the route_grid lower end (any stop): "
             f"max over routes {max(qc_below):.5f}, routes with any such path "
             f"{sum(x > 0 for x in qc_below)} of {len(qc)}.\n")
    L.append("## Certified frontier at each r (Part A, advice = P-hat)\n")
    L.append("Consistency is the excess expected cost over the Bayes value. The lower bound is "
             "the certified box bound of `StageGrid.lower_bound` (sum over routes); the greedy "
             "value is its Monte Carlo consistency under P-hat (A0).\n")
    L.append("| policy | r = r* + d Hbar (sum of r*) | certified LB on consistency | greedy consistency (A0) |")
    L.append("|---|---|---:|---:|")
    vs = sum(r["vstar"] for r in res["rows_a"])
    rs_sum = sum(r["rstar"] for r in res["rows_a"])
    for d in DELTAS:
        pol = rob_name(d)
        lb = sum(r["lb"][pol] for r in res["rows_a"])
        gc = pa["A0"][pol]["mean"] - vs
        L.append(f"| {pol} | d = {d:.2f} | {lb:.3f} | {gc:.3f} |")
    pol10 = rob_name(0.10)
    gaps = [(pa_route_cons(r, pol10) - r["lb"][pol10]) / r["Hbar"] for r in res["rows_a"]]
    L.append(f"\nAt d = 0.10: greedy consistency minus certified LB, in Hbar units, median "
             f"{float(np.median(gaps)):.4f}, max {float(np.max(gaps)):.4f} (over {len(gaps)} routes).\n")
    L.append(f"\nSum of r* over routes: {rs_sum:.3f}; sum of exact Bayes values under P-hat (A0): {vs:.3f}; "
             f"Bayes Monte Carlo (A0): {pa['A0']['bayes']['mean']:.3f} (se {pa['A0']['bayes']['se']:.3f}).\n")
    L.append("## Pass rule (stated in advance)\n")
    L.append("Material effect requires, at the same r: (i) on A0 the robust pooled cost is within 2% of "
             "bayes; (ii) on at least two misspecified settings (A1 to A4, and Part B sources where bayes "
             "pooled cost exceeds none) the reduction of bayes cost is at least 0.25 max(L, 0.02 bayes), "
             "L = bayes - min(bayes, none) on that setting.\n")
    L.append("| r | (i) A0 excess over bayes | (i) holds | settings meeting (ii) | material |")
    L.append("|---|---:|---|---|---|")
    for v in res["verdict"]:
        L.append(f"| d = {v['delta']:.2f} | {v['A0_excess_pct']:+.3f}% | {'yes' if v['cond_i'] else 'no'} | "
                 f"{', '.join(v['hits']) if v['hits'] else 'none'} | "
                 f"{'YES' if v['material'] else 'no'} |")
    mat = [v["delta"] for v in res["verdict"] if v["material"]]
    L.append("\nMaterial at: " + (", ".join(f"d = {x:.2f}" for x in mat) if mat else "no r") + ".\n")
    L.append("## Judgment calls and deviations\n")
    L.extend(JUDGMENT_CALLS)
    path.write_text("\n".join(L) + "\n")


JUDGMENT_CALLS = [
    "- Load grid lower end. `realistic.route_grid` starts the grid at floor(sum min(mu-3sd,0)/u)-1, "
    "which lies above the coverage bound m * min gv - 1 on every route. Q4 builds the same advice law "
    "(identical u, pmf and B) but starts the grid at min(0, m min gv) - 1. The QC section reports that "
    "this changes neither r* nor V* on any route, and how much P-hat mass visits the excluded loads.",
    "- Pass rule, as written: L = bayes - min(bayes, none) is zero wherever bayes already beats none, so "
    "the threshold is then 0.5% of bayes. Implemented literally. The rule was evaluated on the stated r grid "
    "only; no larger r was added.",
    "- H-bar = mean of H_1..H_{m-1} (the handoff costs that can be used), as in `realistic.py`.",
    "- Part A advice: the sampled law A0 is drawn directly from the grid pmf P-hat. A1 to A4 are continuous "
    "p and d (clipped at 0), g = p - d, rounded to grid units per increment. Breach and load are on the "
    "rounded increments, the same convention as the grid. Clipping counts are reported per law.",
    "- A1 to A3 scale both mean and sd of p (or d), as specified. A4 uses independent Z_p, Z_d per path "
    "and independent e_k per stop.",
    "- Part B: the advice support of each stop is [mean -3 sd, mean +3 sd] widened to the history min and "
    "max, and the grid unit is (B - sum min(lo_k, 0)) / 400. Dev increments are clipped to each stop's "
    "own support (counted).",
    "- Part B pooling: each route contributes the mean over its 5 mappings and dev days; these are summed over "
    "the 62 routes. Bayes-vs-none share is over route-mappings.",
    "- Randomised policy: the greedy is evaluated as the exact expected cost given each path using its "
    "survival plan. Coin-based checks are in tests/test_robust_q4.py only.",
    "- The certified lower bound is computed for Part A (advice = P-hat) only, not for the recorded days.",
    "- Test split: the code reads only history and dev splits (route_paths and the weekday weights use "
    "history only). The test columns of the cached counts are never indexed.",
]


def main(argv):
    scratch = Path(argv[1]) if len(argv) > 1 else Path(
        "/tmp/claude-0/s/407824500475/scratchpad")
    res = run(scratch)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    write_table(res, RESULTS_DIR / "q4_table.csv")
    write_summary(res, RESULTS_DIR / "q4_summary.md", scratch)
    print(f"total {res['runtime']:.1f}s; wrote {RESULTS_DIR}")
    print("material:", [v["delta"] for v in res["verdict"] if v["material"]])


if __name__ == "__main__":
    main(sys.argv)
