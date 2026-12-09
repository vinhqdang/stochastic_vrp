"""G-A1 prototype: one-shot standby vehicles (ALGORITHM_V3_STANDBY.md, sections 1-3, 8).

A fleet of R planned routes shares K standby vehicles for one day. A handoff uses one
vehicle for the rest of the day. Each route is solved as the single-route stopping problem
of the BATON paper with handoff price lam (Lagrangian relaxation of the vehicle limit).

Demand: one-factor lognormal days. Per day two common standard normal factors Zp, Zd;
stop j of route r has p = pbar * exp(a*(sqrt(rho)*Zp + sqrt(1-rho)*eps_p) - a^2/2) and
d likewise with dbar. Costs follow transvrp.expa.simulate.simulate_policy: at stop k,
W_k = cumulative (p - d); W_k > B pays E[k-1] and ends the route; otherwise, for k < m, a
handoff pays H[k-1] and ends the route.

Estimated quantities (see the summary for the status of each): the Lagrangian bound is
estimated from regression policies, so it is not a guaranteed bound.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from sklearn.isotonic import IsotonicRegression

from ..data import DATA_DIR, load_plans, parse_dethloff
from ..expa.paths import route_specs
from ..expd.mapping import eligible_routes

CODE_DIR = Path(__file__).resolve().parents[2]
RESULTS_DIR = CODE_DIR / "results" / "fleet"

R_FLEET = 20
SAMPLE_SEED = 1
A_CANDIDATES = (0.3, 0.2, 0.4, 0.5, 0.15)
RHO = 0.5
N_TRAIN = 20_000
N_TEST = 2_000
TEST_SEED = 7
TRAIN_SEED_BASE = 100
N_LAMBDA = 21
K_VALUES = (0, 1, 2, 4, 20)
BREACH_BAND = (0.05, 0.40)
PASS_K = 2
PASS_MIN_GAP_PCT = 3.0
PASS_MIN_CLOSE = 0.5
N_PROCS = 4
POLICIES = ("none", "fcfs", "static", "clearing")
POLICIES_B = POLICIES + ("clearing_all", "resolve")


@dataclass(frozen=True)
class FleetRoute:
    """One planned route as the fleet simulator sees it."""
    m: int
    B: float
    H: np.ndarray      # (m,) handoff price after stop k is H[k-1]
    E: np.ndarray      # (m,) emergency price for a breach at stop k is E[k-1]
    t: np.ndarray      # (m,) planned clock: cumulative distance from the depot to stop k
    pbar: np.ndarray   # (m,) planned pickup means along the route
    dbar: np.ndarray   # (m,) planned delivery means along the route
    inst: str = ""
    route_id: int = -1


# ---------------------------------------------------------------- demand

def stop_demand(rd: FleetRoute, a: float, Zp: np.ndarray, Zd: np.ndarray,
                ep: np.ndarray, ed: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(p, d), each (N, m), for one route. Zp, Zd: (N,) common factors; ep, ed: (N, m)."""
    s, c = math.sqrt(RHO), math.sqrt(1.0 - RHO)
    p = rd.pbar * np.exp(a * (s * Zp[:, None] + c * ep) - 0.5 * a * a)
    d = rd.dbar * np.exp(a * (s * Zd[:, None] + c * ed) - 0.5 * a * a)
    return p, d


def draw_train(rd: FleetRoute, pos: int, a: float) -> np.ndarray:
    """Training net demand g = p - d, (N_TRAIN, m), for the route at fleet position pos."""
    rng = np.random.default_rng(TRAIN_SEED_BASE + pos)
    Zp = rng.standard_normal(N_TRAIN)
    Zd = rng.standard_normal(N_TRAIN)
    ep = rng.standard_normal((N_TRAIN, rd.m))
    ed = rng.standard_normal((N_TRAIN, rd.m))
    p, d = stop_demand(rd, a, Zp, Zd, ep, ed)
    return p - d


def draw_test(fleet: list[FleetRoute], a: float, n: int = N_TEST) -> list[np.ndarray]:
    """Joint test days: the common factors Zp, Zd are shared by all routes of the fleet."""
    rng = np.random.default_rng(TEST_SEED)
    Zp = rng.standard_normal(n)
    Zd = rng.standard_normal(n)
    out = []
    for rd in fleet:
        ep = rng.standard_normal((n, rd.m))
        ed = rng.standard_normal((n, rd.m))
        p, d = stop_demand(rd, a, Zp, Zd, ep, ed)
        out.append(p - d)
    return out


# ---------------------------------------------------------------- per-route fit

class _ConstModel:
    def __init__(self, value: float):
        self.value = float(value)

    def predict(self, x):
        return np.full(np.shape(x), self.value)


def _fit_stage_model(x: np.ndarray, y: np.ndarray):
    if x.size >= 2:
        return IsotonicRegression(increasing=True, out_of_bounds="clip").fit(x, y)
    return _ConstModel(float(y.mean()) if y.size else 0.0)


def _predict(model, x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    if x.size == 0:
        return np.zeros(0)
    return np.asarray(model.predict(x), dtype=float).reshape(-1)


@dataclass
class RouteFit:
    models: dict          # k (1-based, k = 1..m-1) -> (continuation model, handoff-prob model)
    V_lagr: float         # training mean of the Lagrangian cost (cost + lam * handoff)
    V_cost: float         # training mean of the billed cost
    p_handoff: float      # training probability of a handoff at any stage


def fit_route(rd: FleetRoute, g: np.ndarray, lam: float) -> RouteFit:
    """Backward induction for one route with handoff price H + lam.

    ``g`` is the per-stop net demand p - d, (N, m). Stage k (1-based) decisions use the
    rows alive at k (no breach at stops 1..k). Continuation values are isotonic in W_k.
    """
    W = np.cumsum(np.asarray(g, dtype=float), axis=1)
    N, m = W.shape
    if m != rd.m:
        raise ValueError("g has the wrong number of stops for this route")
    H, E = rd.H, rd.E
    breach = W > rd.B
    any_b = breach.any(axis=1)
    first = breach.argmax(axis=1)
    fut_cost = np.where(any_b, E[first], 0.0)     # terminal rule: pay at the first breach
    fut_lagr = fut_cost.copy()
    ho = np.zeros(N)                              # handoff at some stage > current
    alive = ~np.logical_or.accumulate(breach, axis=1)
    models: dict = {}
    for k in range(m - 1, 0, -1):
        k0 = k - 1
        idx = np.flatnonzero(alive[:, k0])
        x = W[idx, k0]
        c_model = _fit_stage_model(x, fut_lagr[idx])
        pi_model = _fit_stage_model(x, ho[idx])   # fitted BEFORE stage k's own decision
        models[k] = (c_model, pi_model)
        if idx.size:
            hand = idx[_predict(c_model, x) > H[k0] + lam]
            fut_cost[hand] = H[k0]
            fut_lagr[hand] = H[k0] + lam
            ho[hand] = 1.0
    return RouteFit(models=models, V_lagr=float(fut_lagr.mean()),
                    V_cost=float(fut_cost.mean()), p_handoff=float(ho.mean()))


def route_tables(rd: FleetRoute, g_train: np.ndarray, g_test: np.ndarray,
                 lambdas: np.ndarray) -> dict:
    """Fits every lambda on the training days and stores, on the test-day paths, the
    stage predictions C[g, k, n] (continuation, lagrangian) and PI[g, k, n] (future-handoff
    probability), plus V_lagr[g], V_cost[g], PH[g] (training values). Stages are 1-based;
    index 0 and m are unused."""
    Wt = np.cumsum(np.asarray(g_test, dtype=float), axis=1)
    Nt, m = Wt.shape
    G = len(lambdas)
    C = np.zeros((G, m + 1, Nt))
    PI = np.zeros((G, m + 1, Nt))
    V_lagr = np.zeros(G)
    V_cost = np.zeros(G)
    PH = np.zeros(G)
    for gi, lam in enumerate(lambdas):
        fit = fit_route(rd, g_train, float(lam))
        for k, (cm, pm) in fit.models.items():
            C[gi, k] = _predict(cm, Wt[:, k - 1])
            PI[gi, k] = np.clip(_predict(pm, Wt[:, k - 1]), 0.0, 1.0)
        V_lagr[gi] = fit.V_lagr
        V_cost[gi] = fit.V_cost
        PH[gi] = fit.p_handoff
    return {"C": C, "PI": PI, "V_lagr": V_lagr, "V_cost": V_cost, "PH": PH}


def _route_job(job):
    pos, rd, g_train, g_test, lambdas = job
    return pos, route_tables(rd, g_train, g_test, lambdas)


# ---------------------------------------------------------------- fleet simulation

def event_order(fleet: list[FleetRoute]) -> list[tuple[int, int]]:
    """All (route, stop) events of a day sorted by planned clock (ties by route, then stop)."""
    ev = sorted((rd.t[k - 1], r, k) for r, rd in enumerate(fleet) for k in range(1, rd.m + 1))
    return [(r, k) for _, r, k in ev]


def _others_demand(r, running, done, fleet, tabs, G, N):
    """(G, N) expected handoff demand of the other running routes at each price, each at its
    last completed stop (day-start handoff probability when none is completed)."""
    dem = np.zeros((G, N))
    for rp, rdp in enumerate(fleet):
        if rp == r:
            continue
        kd = int(done[rp])
        if kd == 0:
            if rdp.m < 2:
                continue
            contrib = tabs[rp]["PH"][:, None]
        else:
            if kd > rdp.m - 2:          # no decision stage left
                continue
            contrib = tabs[rp]["PI"][:, kd, :]
        dem += contrib * running[rp][None, :]
    return dem


def _clearing_index(r: int, j: np.ndarray, running: np.ndarray, done: np.ndarray,
                    fleet: list[FleetRoute], tabs: list[dict], lambdas: np.ndarray) -> np.ndarray:
    """G-A1 "clearing": per day, index of the smallest grid price whose expected demand from
    the OTHER running routes is at most j - 1 (the largest grid price if none is)."""
    G = len(lambdas)
    dem = _others_demand(r, running, done, fleet, tabs, G, j.size)
    ok = dem <= (j - 1)[None, :]
    return np.where(ok.any(axis=0), ok.argmax(axis=0), G - 1)


def _clearing_all_index(r, j, running, done, fleet, tabs, lambdas, Ck, h) -> np.ndarray:
    """G-A1b "clearing_all": the demand includes the deciding route's own indicator
    1{C^lam > H + lam}; smallest grid price with demand <= j (largest if none)."""
    G = len(lambdas)
    dem = _others_demand(r, running, done, fleet, tabs, G, j.size)
    dem = dem + (Ck > (h + lambdas)[:, None]).astype(float)
    ok = dem <= j[None, :]
    return np.where(ok.any(axis=0), ok.argmax(axis=0), G - 1)


def _resolve_index(r, j, running, done, fleet, tabs, lambdas, Ck, h) -> np.ndarray:
    """G-A1b "resolve": per day, argmax over the grid of
    min(C_r^lam, H + lam) + sum over other running routes of their value at lam - lam * j.
    A route with a completed stop k' (with a decision stage left) contributes C^lam[k'];
    a route with no completed stop contributes its training V_lagr; a route with no decision
    stage left contributes 0. Ties go to the smallest price."""
    G = len(lambdas)
    own = np.minimum(Ck, (h + lambdas)[:, None])
    oth = np.zeros((G, j.size))
    for rp, rdp in enumerate(fleet):
        if rp == r:
            continue
        kd = int(done[rp])
        if kd == 0:
            if rdp.m < 2:
                continue
            v = tabs[rp]["V_lagr"][:, None]
        else:
            if kd > rdp.m - 2:
                continue
            v = tabs[rp]["C"][:, kd, :]
        oth += v * running[rp][None, :]
    D = own + oth - lambdas[:, None] * j[None, :]
    return np.argmax(D, axis=0)


def simulate_fleet(policy: str, K: int, fleet: list[FleetRoute], W: list[np.ndarray],
                   tabs: list[dict], lambdas: np.ndarray, events: list[tuple[int, int]],
                   lam_star: int = 0, trace: list | None = None) -> dict:
    """Vectorised over days. Returns per-day total cost and number of handoffs. When
    ``trace`` is a list, the price used at every decision event with a free vehicle is
    appended to it (for the price distribution of the dynamic policies)."""
    if policy not in POLICIES_B:
        raise ValueError(f"unknown policy {policy!r}")
    R = len(fleet)
    N = W[0].shape[0]
    j = np.full(N, int(K), dtype=int)
    running = np.ones((R, N), dtype=bool)
    done = np.zeros(R, dtype=int)
    cost = np.zeros(N)
    nho = np.zeros(N)
    use = policy != "none" and K > 0
    for r, k in events:
        rd = fleet[r]
        br = running[r] & (W[r][:, k - 1] > rd.B)
        cost += np.where(br, rd.E[k - 1], 0.0)
        running[r] &= ~br
        done[r] = k
        if use and k < rd.m:
            cand = running[r] & (j >= 1)
            if cand.any():
                Ck = tabs[r]["C"][:, k, :]
                h = rd.H[k - 1]
                if policy == "fcfs":
                    want = Ck[0] > h
                elif policy == "static":
                    want = Ck[lam_star] > h + lambdas[lam_star]
                else:
                    if policy == "clearing":
                        gd = _clearing_index(r, j, running, done, fleet, tabs, lambdas)
                    elif policy == "clearing_all":
                        gd = _clearing_all_index(r, j, running, done, fleet, tabs, lambdas, Ck, h)
                    else:
                        gd = _resolve_index(r, j, running, done, fleet, tabs, lambdas, Ck, h)
                    want = Ck[gd, np.arange(N)] > h + lambdas[gd]
                    if trace is not None:
                        trace.append(lambdas[gd][cand])
                hand = cand & want
                cost += np.where(hand, h, 0.0)
                nho += hand
                j = j - hand.astype(int)
                running[r] &= ~hand
    return {"cost": cost, "handoffs": nho}


def route_lagr(rd: FleetRoute, W: np.ndarray, tab: dict, lambdas: np.ndarray):
    """Decoupled per-route policy at every price: (cost (G,N), handoffs (G,N)) on the given
    paths, with the route's own unlimited-vehicle policy (threshold C > H + lam)."""
    G = len(lambdas)
    N, m = W.shape
    alive = np.ones((G, N), dtype=bool)
    cost = np.zeros((G, N))
    ho = np.zeros((G, N))
    for k in range(1, m + 1):
        br = alive & (W[:, k - 1] > rd.B)[None, :]
        cost += np.where(br, rd.E[k - 1], 0.0)
        alive &= ~br
        if k < m:
            thr = rd.H[k - 1] + lambdas
            hand = alive & (tab["C"][:, k, :] > thr[:, None])
            cost += np.where(hand, rd.H[k - 1], 0.0)
            ho += hand
            alive &= ~hand
    return cost, ho


def clairvoyant_terms(rd: FleetRoute, W: np.ndarray):
    """Per day: c0 (no-handoff cost) and s (best saving of one handoff, floored at 0)."""
    breach = W > rd.B
    any_b = breach.any(axis=1)
    f0 = breach.argmax(axis=1)                      # 0-based index of the first breach
    c0 = np.where(any_b, rd.E[f0], 0.0)
    m = rd.m
    prefix = np.full(m, np.inf)                     # prefix[L] = min H[0..L-1]
    for L in range(1, m):
        prefix[L] = min(prefix[L - 1], rd.H[L - 1])
    L = np.minimum(f0, m - 1)                       # handoff stops are 1..L
    s = np.zeros(W.shape[0])
    ok = any_b & (L >= 1)
    s[ok] = np.maximum(c0[ok] - prefix[L[ok]], 0.0)
    return c0, s


def _mean_se(x: np.ndarray) -> tuple[float, float]:
    x = np.asarray(x, dtype=float)
    se = float(x.std(ddof=1) / math.sqrt(x.size)) if x.size > 1 else float("nan")
    return float(x.mean()), se


# ---------------------------------------------------------------- driver

def planned_clock(D: np.ndarray, scale: float, route: np.ndarray) -> np.ndarray:
    t = np.empty(len(route))
    cum, prev = 0.0, 0
    for k, c in enumerate(route):
        cum += float(D[prev, c]) / scale
        t[k] = cum
        prev = int(c)
    return t


def load_fleet(R: int = R_FLEET) -> tuple[list[FleetRoute], list[tuple[str, int]]]:
    elig = eligible_routes()
    rng = np.random.default_rng(SAMPLE_SEED)
    pick = rng.choice(len(elig), size=R, replace=False)
    chosen = [elig[int(i)] for i in pick]
    cache: dict = {}
    fleet: list[FleetRoute] = []
    for inst, rid in chosen:
        if inst not in cache:
            D, _, _, scale = parse_dethloff(DATA_DIR / f"{inst}.vrpspd")
            sol = load_plans(inst)
            specs = {s.route_id: s for s in route_specs(inst)}
            cache[inst] = (D, scale, sol, specs)
        D, scale, sol, specs = cache[inst]
        sp = specs[rid]
        route = np.array(sp.route, dtype=int)
        fleet.append(FleetRoute(
            m=sp.m, B=float(sp.B), H=np.asarray(sp.H, float), E=np.asarray(sp.E, float),
            t=planned_clock(D, scale, route),
            pbar=np.asarray(sol["pbar"], float)[route],
            dbar=np.asarray(sol["dbar"], float)[route],
            inst=inst, route_id=rid))
    return fleet, chosen


def _rates(fleet, g_test):
    return [float(((np.cumsum(g, axis=1) > rd.B).any(axis=1)).mean())
            for rd, g in zip(fleet, g_test)]


def run(fleet: list[FleetRoute], chosen, log, variant: str = "a") -> dict:
    t0 = time.time()
    policies = POLICIES if variant == "a" else POLICIES_B
    lam_max = max(float(rd.E.max()) for rd in fleet)
    lambdas = np.linspace(0.0, lam_max, N_LAMBDA)
    a_used, rate_log, g_test = None, {}, None
    for a in A_CANDIDATES:
        g_test = draw_test(fleet, a)
        rates = _rates(fleet, g_test)
        rate_log[a] = rates
        mean_rate = float(np.mean(rates))
        log(f"a={a}: fleet mean no-recourse breach rate {mean_rate:.4f}")
        if BREACH_BAND[0] <= mean_rate <= BREACH_BAND[1]:
            a_used = a
            break
    if a_used is None:
        raise RuntimeError("no candidate a gives a fleet breach rate inside the band")
    log(f"a used = {a_used}")

    g_train = [draw_train(rd, pos, a_used) for pos, rd in enumerate(fleet)]
    jobs = [(pos, rd, g_train[pos], g_test[pos], lambdas) for pos, rd in enumerate(fleet)]
    with Pool(N_PROCS) as pool:
        res = pool.map(_route_job, jobs)
    tabs = [None] * len(fleet)
    for pos, tab in res:
        tabs[pos] = tab
    log(f"fits done in {time.time() - t0:.1f}s")

    W = [np.cumsum(g, axis=1) for g in g_test]
    events = event_order(fleet)
    Nt = W[0].shape[0]
    R = len(fleet)
    G = len(lambdas)

    c0s, ss = zip(*(clairvoyant_terms(rd, Wr) for rd, Wr in zip(fleet, W)))
    c0 = np.array(c0s)
    s_sav = np.array(ss)
    lag_cost = np.zeros((R, G, Nt))
    lag_ho = np.zeros((R, G, Nt))
    for r, rd in enumerate(fleet):
        cst, hoo = route_lagr(rd, W[r], tabs[r], lambdas)
        lag_cost[r] = cst + lambdas[:, None] * hoo
        lag_ho[r] = hoo
    S_day = lag_cost.sum(axis=0)
    HO_day = lag_ho.sum(axis=0)
    V_train = np.array([t["V_lagr"] for t in tabs])
    L_train_g = V_train.sum(axis=0)

    rows = []
    summary = {"variant": variant, "a": a_used, "rate_log": rate_log, "lambdas": lambdas, "k": {}}
    fcfs20_ho = None
    max_dev_check = None
    checks: dict = {}
    for K in K_VALUES:
        lam_term = lambdas * K
        L_train = L_train_g - lam_term
        gs_train = int(np.argmax(L_train))
        gs_lag_day = S_day - lam_term[:, None]
        L_test_g = gs_lag_day.mean(axis=1)
        gl = int(np.argmax(L_test_g))
        lag_mean, lag_se = _mean_se(gs_lag_day[gl])
        lag_ho_mean = float(HO_day[gl].mean())

        c0_tot = c0.sum(axis=0)
        top = -np.sort(-s_sav, axis=0)[:K].sum(axis=0) if K > 0 else np.zeros(Nt)
        clair_day = c0_tot - top

        res_k, traces = {}, {}
        for pol in policies:
            tr: list = []
            res_k[pol] = simulate_fleet(pol, K, fleet, W, tabs, lambdas, events,
                                        lam_star=gs_train, trace=tr)
            traces[pol] = np.concatenate(tr) if tr else np.zeros(0)
        oracle_grid, oracle_lam = None, None
        if variant == "b":
            oracle_grid = np.array([
                _mean_se(simulate_fleet("static", K, fleet, W, tabs, lambdas, events,
                                        lam_star=g)["cost"])[0] for g in range(G)])
            go = int(np.argmin(oracle_grid))
            res_k["static_oracle_lam"] = simulate_fleet("static", K, fleet, W, tabs, lambdas,
                                                        events, lam_star=go)
            oracle_lam = float(lambdas[go])

        rows.append((K, "none", *_mean_se(res_k["none"]["cost"]), 0.0))
        for pol in policies[1:]:
            rows.append((K, pol, *_mean_se(res_k[pol]["cost"]),
                         float(res_k[pol]["handoffs"].mean())))
        if variant == "b":
            o = res_k["static_oracle_lam"]
            rows.append((K, "static_oracle_lam", *_mean_se(o["cost"]),
                         float(o["handoffs"].mean())))
        rows.append((K, "clairvoyant_topK_bound", *_mean_se(clair_day), float("nan")))
        rows.append((K, "lagrangian_est_test", lag_mean, lag_se, lag_ho_mean))
        rows.append((K, "lagrangian_est_train", float(L_train.max()), float("nan"), float("nan")))
        summary["k"][K] = {
            "res": res_k, "clair": clair_day, "lag_test": lag_mean, "lag_test_se": lag_se,
            "lag_day": gs_lag_day[gl], "traces": traces, "oracle_grid": oracle_grid,
            "oracle_lam": oracle_lam,
            "lag_train": float(L_train.max()), "lag_lam_test": float(lambdas[gl]),
            "lag_lam_train": float(lambdas[int(np.argmax(L_train))]),
            "static_lam": float(lambdas[gs_train]), "lag_ho": lag_ho_mean,
        }
        if K == 20:
            fcfs20_ho = res_k["fcfs"]["handoffs"]
            per_route0 = sum(lag_cost[r][0] for r in range(R))
            max_dev_check = float(np.max(np.abs(per_route0 - res_k["fcfs"]["cost"])))
            if variant == "b":
                fc = res_k["fcfs"]
                checks = {
                    "clearing_all_max_abs_cost_dev_vs_fcfs":
                        float(np.max(np.abs(res_k["clearing_all"]["cost"] - fc["cost"]))),
                    "clearing_all_max_abs_handoff_dev_vs_fcfs":
                        float(np.max(np.abs(res_k["clearing_all"]["handoffs"] - fc["handoffs"]))),
                    "clearing_all_share_lam_gt0":
                        float((traces["clearing_all"] > 0).mean()) if traces["clearing_all"].size else 0.0,
                    "resolve_max_abs_cost_dev_vs_fcfs":
                        float(np.max(np.abs(res_k["resolve"]["cost"] - fc["cost"]))),
                    "resolve_max_abs_handoff_dev_vs_fcfs":
                        float(np.max(np.abs(res_k["resolve"]["handoffs"] - fc["handoffs"]))),
                    "resolve_share_lam_gt0":
                        float((traces["resolve"] > 0).mean()) if traces["resolve"].size else 0.0,
                    "decision_events": int(traces["resolve"].size),
                }
    summary["fcfs20_ho"] = fcfs20_ho
    summary["check_fcfs_R_vs_lam0"] = max_dev_check
    summary["checks"] = checks
    summary["rows"] = rows
    summary["N"] = Nt
    summary["runtime_s"] = time.time() - t0
    return summary


def _fmt(x, nd=4):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "n/a"
    return f"{x:.{nd}f}"


def write_outputs(fleet, chosen, summ: dict) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    import csv
    with open(RESULTS_DIR / "ga1_table.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["K", "policy_or_bound", "mean_cost", "stderr", "mean_handoffs_per_day"])
        for K, name, mean, se, ho in summ["rows"]:
            w.writerow([K, name, f"{mean:.6f}", "" if math.isnan(se) else f"{se:.6f}",
                        "" if math.isnan(ho) else f"{ho:.6f}"])

    L = []
    L.append("# G-A1 summary: one-shot standby vehicles (prototype)")
    L.append("")
    L.append("Design: `papers/transvrp/ALGORITHM_V3_STANDBY.md` sections 1-3 and 8. Code: "
             "`papers/transvrp/code/transvrp/fleet/ga1.py`.")
    L.append("")
    L.append("## Parameters")
    L.append("")
    L.append(f"- Fleet: R = {len(fleet)} routes, seeded sample (default_rng({SAMPLE_SEED})) without "
             f"replacement from the {len(eligible_routes())} eligible routes.")
    L.append(f"- Demand: one-factor lognormal, a = {summ['a']} (rho = {RHO}); candidates tried in order "
             f"{list(A_CANDIDATES)}, accepted when the fleet mean no-recourse breach rate is in "
             f"[{BREACH_BAND[0]:.2f}, {BREACH_BAND[1]:.2f}].")
    L.append(f"- Training: N = {N_TRAIN} days per route (seed {TRAIN_SEED_BASE} + fleet position); "
             f"test: N = {summ['N']} joint days (seed {TEST_SEED}).")
    L.append(f"- Price grid: {N_LAMBDA} points on [0, {summ['lambdas'][-1]:.4g}] "
             f"(max emergency price over the fleet).")
    L.append(f"- Clock: cumulative planned distance D/scale to each stop (no service times).")
    L.append("")
    L.append("## Breach rates (no recourse, test days)")
    L.append("")
    for a, rates in summ["rate_log"].items():
        arr = np.array(rates)
        L.append(f"- a = {a}: fleet mean {arr.mean():.4f}, min {arr.min():.4f}, "
                 f"median {np.median(arr):.4f}, max {arr.max():.4f}")
    L.append("")
    q = np.quantile(summ["fcfs20_ho"], [0.5, 0.9, 0.99])
    L.append("## Handoffs wanted by the unlimited policy (fcfs, K = R)")
    L.append("")
    L.append(f"- Mean handoffs per day: {summ['fcfs20_ho'].mean():.3f}; "
             f"quantiles 50/90/99: {q[0]:.1f} / {q[1]:.1f} / {q[2]:.1f}.")
    L.append(f"- Self-check: K = R fcfs equals the sum of decoupled lam = 0 route costs; "
             f"max absolute deviation per day = {summ['check_fcfs_R_vs_lam0']:.3e}.")
    L.append("")
    L.append("## Table")
    L.append("")
    L.append("| K | policy_or_bound | mean_cost | stderr | mean_handoffs_per_day |")
    L.append("|---|---|---|---|---|")
    for K, name, mean, se, ho in summ["rows"]:
        L.append(f"| {K} | {name} | {mean:.4f} | {_fmt(se)} | {_fmt(ho, 3)} |")
    L.append("")
    L.append("`lagrangian_est_test`: max over the grid of [mean over test days of the summed "
             "decoupled lagrangian cost - lam K]; estimated, not a guaranteed bound. "
             "`lagrangian_est_train`: the same with the training values V_lagr. "
             "`clairvoyant_topK_bound` is a valid per-day lower bound.")
    L.append("")
    L.append("## Gap analysis per K")
    L.append("")
    L.append("gap = (fcfs - lagrangian_est_test) / lagrangian_est_test; closed share = "
             "(fcfs - policy) / (fcfs - lagrangian_est_test); paired difference is fcfs - clearing "
             "per day with its standard error.")
    L.append("")
    L.append("| K | gap_fcfs % | closed by static | closed by clearing | fcfs - clearing (mean, se) |")
    L.append("|---|---|---|---|---|")
    gap_rec = {}
    for K in K_VALUES:
        d = summ["k"][K]
        res = d["res"]
        fc = res["fcfs"]["cost"]
        cl = res["clearing"]["cost"]
        st = res["static"]["cost"]
        lb = d["lag_test"]
        fmean = float(fc.mean())
        denom = fmean - lb
        gap = 100.0 * (fmean - lb) / lb if lb != 0 else float("nan")
        cs = (fmean - float(st.mean())) / denom if denom > 0 else float("nan")
        cc = (fmean - float(cl.mean())) / denom if denom > 0 else float("nan")
        pdiff = fc - cl
        pm, pse = _mean_se(pdiff)
        gap_rec[K] = (gap, cc)
        L.append(f"| {K} | {_fmt(gap, 2)} | {_fmt(cs, 3)} | {_fmt(cc, 3)} | {pm:.4f} ({pse:.4f}) |")
    L.append("")
    gap2, cc2 = gap_rec[PASS_K]
    ok = (not math.isnan(gap2)) and gap2 >= PASS_MIN_GAP_PCT and (not math.isnan(cc2)) \
        and cc2 >= PASS_MIN_CLOSE
    L.append(f"## Pass rule at K = {PASS_K}")
    L.append("")
    L.append(f"PASS requires fcfs at least {PASS_MIN_GAP_PCT}% above the estimated Lagrangian bound "
             f"and clearing closing at least {PASS_MIN_CLOSE:.0%} of that gap. Observed: gap "
             f"{_fmt(gap2, 2)}%, clearing closes {_fmt(cc2, 3)}. Result: **{'PASS' if ok else 'FAIL'}**.")
    L.append("")
    L.append(f"Runtime: {summ['runtime_s']:.1f} s.")
    L.append("")
    (RESULTS_DIR / "ga1_summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


def _pm(x: np.ndarray) -> str:
    m, se = _mean_se(x)
    return f"{m:.4f} ({se:.4f})"


def write_b_outputs(fleet, chosen, summ: dict, prefix: str = "ga1b") -> None:
    import csv
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_DIR / f"{prefix}_table.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["K", "policy_or_bound", "mean_cost", "stderr", "mean_handoffs_per_day"])
        for K, name, mean, se, ho in summ["rows"]:
            w.writerow([K, name, f"{mean:.6f}", "" if math.isnan(se) else f"{se:.6f}",
                        "" if math.isnan(ho) else f"{ho:.6f}"])
    lambdas = summ["lambdas"]
    L = ["# G-A1b summary: clearing_all, resolve and static in hindsight (prototype)", "",
         "Follow-up to `ga1_summary.md` (G-A1), design section 9. Same fleet, same test days "
         "(2,000 joint days, seed 7), same training (N = 20,000 per route), same parameters "
         "and grid. Code: `papers/transvrp/code/transvrp/fleet/ga1.py` (`--variant b`).", "",
         "## Policies", "",
         "- `clearing` (G-A1, unchanged): smallest grid price with other routes' expected demand <= j - 1.",
         "- `clearing_all`: smallest grid price with demand <= j, the demand summed over the OTHER "
         "running routes (as in clearing) plus the deciding route's indicator 1{C^lam > H + lam}.",
         "- `resolve`: argmax over the grid of min(C_r^lam, H + lam) + sum over other running routes "
         "of their value at lam - lam j (value = C^lam at the last completed stop, V_lagr if none "
         "completed); ties to the smallest price.",
         "- `static_oracle_lam`: the best fixed static price in hindsight, chosen per K from the "
         "grid on the TEST days (optimistic reference, tuned on test days).", "",
         f"Breach rate candidates: {summ['rate_log']}; a used = {summ['a']}.", "",
         "## Self-checks at K = R (= 20)", ""]
    ck = summ["checks"]
    for key, val in ck.items():
        L.append(f"- {key}: {val:.6g}" if isinstance(val, float) else f"- {key}: {val}")
    L.append("")
    L.append("## Table (all K)")
    L.append("")
    L.append("| K | policy_or_bound | mean_cost | stderr | mean_handoffs_per_day |")
    L.append("|---|---|---|---|---|")
    for K, name, mean, se, ho in summ["rows"]:
        L.append(f"| {K} | {name} | {mean:.4f} | {_fmt(se)} | {_fmt(ho, 3)} |")
    L.append("")
    L.append("## Per-K comparison (K in 1, 2, 4)")
    L.append("")
    L.append("Paired differences are over the 2,000 test days: `vs fcfs` = fcfs - policy and "
             "`vs static` = static - policy (positive = the policy is cheaper), each with its "
             "standard error. Gap-closed shares = (fcfs - policy) / (fcfs - reference), for the "
             "clairvoyant bound and the test Lagrangian estimate.")
    L.append("")
    pols = ["none", "fcfs", "static", "clearing", "clearing_all", "resolve", "static_oracle_lam"]
    for K in (1, 2, 4):
        d = summ["k"][K]
        res = d["res"]
        fc = res["fcfs"]["cost"]
        st = res["static"]["cost"]
        ref_c = float(d["clair"].mean())
        ref_l = float(d["lag_test"])
        gap_c = float(fc.mean()) - ref_c
        gap_l = float(fc.mean()) - ref_l
        L.append(f"### K = {K}")
        L.append("")
        L.append(f"fcfs gap: {100 * gap_c / ref_c:.2f}% above the clairvoyant bound ({ref_c:.4f}); "
                 f"{100 * gap_l / ref_l:.2f}% above the test Lagrangian estimate ({ref_l:.4f}).")
        L.append("")
        L.append("| policy | mean_cost (se) | handoffs/day | fcfs - policy (se) | static - policy (se) | closed vs clairvoyant | closed vs Lagrangian test |")
        L.append("|---|---|---|---|---|---|---|")
        for pol in pols:
            c = res[pol]["cost"]
            mean_c = float(c.mean())
            ho = float(res[pol]["handoffs"].mean())
            if pol == "fcfs":
                cc = cl = "n/a"
            else:
                cc = f"{(float(fc.mean()) - mean_c) / gap_c:.3f}"
                cl = f"{(float(fc.mean()) - mean_c) / gap_l:.3f}"
            lab = pol if pol != "static_oracle_lam" else f"static_oracle_lam (lam = {d['oracle_lam']:.4g})"
            L.append(f"| {lab} | {mean_c:.4f} ({_mean_se(c)[1]:.4f}) | {ho:.3f} | "
                     f"{_pm(fc - c)} | {_pm(st - c)} | {cc} | {cl} |")
        L.append("")
    # pass rule at K = 2
    d2 = summ["k"][PASS_K]
    fc2 = d2["res"]["fcfs"]["cost"]
    refs = [("clairvoyant bound", float(d2["clair"].mean())),
            ("test Lagrangian estimate", float(d2["lag_test"]))]
    L.append(f"## Pass rule at K = {PASS_K}, per new policy and per reference")
    L.append("")
    L.append(f"PASS requires fcfs at least {PASS_MIN_GAP_PCT}% above the reference AND the policy "
             f"closing at least {PASS_MIN_CLOSE:.0%} of that gap. Judged separately for each reference.")
    L.append("")
    L.append("| policy | reference | fcfs gap % | policy closes | result |")
    L.append("|---|---|---|---|---|")
    for pol in ("clearing_all", "resolve"):
        mc = float(d2["res"][pol]["cost"].mean())
        for name, ref in refs:
            gap = float(fc2.mean()) - ref
            gp = 100.0 * gap / ref
            close = (float(fc2.mean()) - mc) / gap if gap > 0 else float("nan")
            ok = gp >= PASS_MIN_GAP_PCT and close >= PASS_MIN_CLOSE
            L.append(f"| {pol} | {name} | {gp:.2f} | {close:.3f} | {'PASS' if ok else 'FAIL'} |")
    L.append("")
    # lam distribution at K = 2
    L.append(f"## Price used by the dynamic policies at K = {PASS_K} (decision events with a free vehicle)")
    L.append("")
    L.append("| policy | events | q10 | q50 | q90 | q99 | max | share at lam = 0 | share at top grid price |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    for pol in ("clearing_all", "resolve"):
        t = d2["traces"][pol]
        if t.size == 0:
            L.append(f"| {pol} | 0 | n/a | n/a | n/a | n/a | n/a | n/a | n/a |")
            continue
        q = np.quantile(t, [0.1, 0.5, 0.9, 0.99])
        L.append(f"| {pol} | {t.size} | {q[0]:.3f} | {q[1]:.3f} | {q[2]:.3f} | {q[3]:.3f} | "
                 f"{t.max():.3f} | {(t == 0).mean():.3f} | {(t == lambdas[-1]).mean():.3f} |")
    L.append("")
    L.append(f"Runtime: {summ['runtime_s']:.1f} s.")
    L.append("")
    (RESULTS_DIR / f"{prefix}_summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


def main(argv=None) -> None:
    import argparse
    ap = argparse.ArgumentParser(description="G-A1 prototype (variant a) and G-A1b (variant b).")
    ap.add_argument("--variant", choices=("a", "b"), default="a")
    args = ap.parse_args(argv)

    def log(msg):
        print(msg, flush=True)
    fleet, chosen = load_fleet()
    log(f"fleet: {len(fleet)} routes: {chosen}")
    summ = run(fleet, chosen, log, variant=args.variant)
    if args.variant == "a":
        write_outputs(fleet, chosen, summ)
    else:
        write_b_outputs(fleet, chosen, summ, prefix="ga1b")


if __name__ == "__main__":
    main()
