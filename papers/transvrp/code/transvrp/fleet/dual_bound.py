"""G-A1c: guaranteed Lagrangian lower bound with a fleet-information dual martingale
(ALGORITHM_V3_STANDBY.md, section 10).

For a price lam >= 0 and route r, each day's admissible stopping stages are the voluntary
handoffs k = 1..min(f-1, m-1) (cost H[k-1] + lam) and one forced terminal stage: stage f with
cost E[f-1] if the route breaches (first W_f > B), otherwise stage m with cost 0. For any
martingale M (M_0 = 0) adapted to the fleet record,
    LB_r(lam) = E[ min over admissible stages k of (Z_k - M_k) ]
is a lower bound on route r's Lagrangian stopping value, so sum_r LB_r(lam) - lam K is a
lower bound on the K-vehicle fleet cost (up to simulation error).

M_k = sum over i <= k, with the route alive before stop i, of (vhat_i - Ehat_i):
vhat_i is the approximate stage value after observing stop i (E[i-1] on breach; 0 at i = m
without breach; min(H[i-1] + lam, C_hat^lam[i](W_i)) otherwise), and Ehat_i its conditional
expectation given the record before the event (r, i), by inner simulation (N_INNER draws).

Information. The record is every stop of every route in event order (ties by route), as
in ``simulate_fleet``. It contains everything a fleet policy can see, so the bound holds for
all such policies; stops after a route has ended are included (a relaxation). Under the
lognormal factor model, x_j = (log(p_j / pbar_j) + a^2/2) / a = sqrt(rho) Zp + sqrt(1-rho) eps_j
is observed exactly for every stop with pbar_j > 0, so Zp | record is Gaussian with
precision 1 + n rho / (1 - rho) and mean sqrt(rho) S / (1 - rho) / precision (S = sum of x).
Deliveries are the same with Zd.

The "own" version uses only the route's own earlier stops. It is a martingale in its own
filtration, not in the fleet filtration, and is NOT a guaranteed bound for fleet policies.
"""
from __future__ import annotations

import math
import time
from multiprocessing import Pool

import numpy as np

from .ga1 import (N_LAMBDA, N_PROCS, RHO, FleetRoute, _mean_se, _predict, draw_train,
                  draw_test, event_order, fit_route, load_fleet, route_tables, simulate_fleet,
                  clairvoyant_terms, stop_demand, N_TEST, TEST_SEED)

A_USED = 0.3
N_INNER = 256
INNER_SEED = 2024
LOCAL_SIZE = 9
MAX_LAM_INDEX = 60          # cap for the upward extension of the price grid


# ---------------------------------------------------------------- test days (p and d kept apart)

def draw_test_pd(fleet: list[FleetRoute], a: float, n: int = N_TEST):
    """Same random stream as ``ga1.draw_test`` (asserted in main), returning (p, d) per route."""
    rng = np.random.default_rng(TEST_SEED)
    Zp = rng.standard_normal(n)
    Zd = rng.standard_normal(n)
    P, D = [], []
    for rd in fleet:
        ep = rng.standard_normal((n, rd.m))
        ed = rng.standard_normal((n, rd.m))
        p, d = stop_demand(rd, a, Zp, Zd, ep, ed)
        P.append(p)
        D.append(d)
    return P, D


# ---------------------------------------------------------------- posterior

def posterior(n: int, S: np.ndarray, rho: float = RHO) -> tuple[np.ndarray, float]:
    """Posterior of the common factor given n observations x_j with sum S (per day).

    Prior Z ~ N(0, 1); x_j | Z ~ N(sqrt(rho) Z, 1 - rho). Returns (mean (N,), sd scalar)."""
    prec = 1.0 + n * rho / (1.0 - rho)
    mean = (math.sqrt(rho) / (1.0 - rho)) * np.asarray(S, dtype=float) / prec
    return mean, 1.0 / math.sqrt(prec)


def _obs_values(P: np.ndarray, pbar: np.ndarray, a: float) -> np.ndarray:
    """Observed factor value x_j for every stop with pbar_j > 0 (0 elsewhere)."""
    x = np.zeros_like(P)
    ok = np.broadcast_to(pbar > 0, P.shape)
    with np.errstate(divide="ignore", invalid="ignore"):
        x[ok] = ((np.log(P) - np.log(np.broadcast_to(pbar, P.shape)))[ok] + a * a / 2) / a
    return x


def prepare_obs(fleet: list[FleetRoute], P: list[np.ndarray], D: list[np.ndarray],
                events: list[tuple[int, int]], a: float) -> list[dict]:
    """Per route: sums and counts of the observations before each of its stops, for the
    fleet record (all routes, event order) and for its own record."""
    N = P[0].shape[0]
    E = len(events)
    pos_of = {ev: e for e, ev in enumerate(events)}
    XP = np.zeros((N, E))
    XD = np.zeros((N, E))
    MP = np.zeros(E)
    MD = np.zeros(E)
    for e, (r, k) in enumerate(events):
        rd = fleet[r]
        if rd.pbar[k - 1] > 0:
            XP[:, e] = _obs_values(P[r][:, k - 1:k], rd.pbar[k - 1:k], a)[:, 0]
            MP[e] = 1.0
        if rd.dbar[k - 1] > 0:
            XD[:, e] = _obs_values(D[r][:, k - 1:k], rd.dbar[k - 1:k], a)[:, 0]
            MD[e] = 1.0
    SXP = np.cumsum(XP, axis=1) - XP
    SXD = np.cumsum(XD, axis=1) - XD
    CMP = np.cumsum(MP) - MP
    CMD = np.cumsum(MD) - MD
    out = []
    for r, rd in enumerate(fleet):
        m = rd.m
        f_Sp = np.zeros((N, m))
        f_Sd = np.zeros((N, m))
        f_Cp = np.zeros(m, dtype=int)
        f_Cd = np.zeros(m, dtype=int)
        for k in range(1, m + 1):
            e = pos_of[(r, k)]
            f_Sp[:, k - 1] = SXP[:, e]
            f_Sd[:, k - 1] = SXD[:, e]
            f_Cp[k - 1] = int(CMP[e])
            f_Cd[k - 1] = int(CMD[e])
        xp = _obs_values(P[r], rd.pbar, a)
        xd = _obs_values(D[r], rd.dbar, a)
        mp = (rd.pbar > 0).astype(float)
        md = (rd.dbar > 0).astype(float)
        o_Sp = np.cumsum(xp, axis=1) - xp
        o_Sd = np.cumsum(xd, axis=1) - xd
        o_Cp = (np.cumsum(mp) - mp).astype(int)
        o_Cd = (np.cumsum(md) - md).astype(int)
        out.append({"fleet": (f_Sp, f_Cp, f_Sd, f_Cd), "own": (o_Sp, o_Cp, o_Sd, o_Cd)})
    return out


# ---------------------------------------------------------------- martingale and bound

def _inner_normals(pos: int, i: int, N: int):
    rng = np.random.default_rng([INNER_SEED, pos, i])
    return tuple(rng.standard_normal((N, N_INNER)) for _ in range(4))


def _vhat(W: np.ndarray, i: int, rd: FleetRoute, lam: float, C_model, m: int) -> np.ndarray:
    breach = W > rd.B
    if i == m:
        cont = np.zeros_like(W)
    else:
        flat = _predict(C_model, np.ravel(W)).reshape(W.shape)
        cont = np.minimum(rd.H[i - 1] + lam, flat)
    return np.where(breach, rd.E[i - 1], cont)


def _inner_mean(W_prev, pb, db, mu_p, sd_p, mu_d, sd_d, z, i, rd, lam, C_model, m, a):
    zp, zd, ep, ed = z
    rho = RHO
    Zp = mu_p[:, None] + sd_p * zp
    Zd = mu_d[:, None] + sd_d * zd
    xp = math.sqrt(rho) * Zp + math.sqrt(1 - rho) * ep
    xd = math.sqrt(rho) * Zd + math.sqrt(1 - rho) * ed
    p = pb * np.exp(a * xp - a * a / 2)
    d = db * np.exp(a * xd - a * a / 2)
    Wi = W_prev[:, None] + p - d
    return _vhat(Wi, i, rd, lam, C_model, m).mean(axis=1)


def martingale(rd: FleetRoute, pos: int, P: np.ndarray, D: np.ndarray, C_models: dict,
               lam: float, obs: dict, a: float) -> dict:
    """M_k paths (N, m+1) for the fleet record and for the own record."""
    N, m = P.shape
    M = {v: np.zeros((N, m + 1)) for v in ("fleet", "own")}
    alive = np.ones(N, dtype=bool)
    W_prev = np.zeros(N)
    for i in range(1, m + 1):
        z = _inner_normals(pos, i, N)
        C_model = C_models.get(i)
        W_real = W_prev + P[:, i - 1] - D[:, i - 1]
        v_real = _vhat(W_real, i, rd, lam, C_model, m)
        for v in ("fleet", "own"):
            Sp, Cp, Sd, Cd = obs[v]
            mu_p, sd_p = posterior(Cp[i - 1], Sp[:, i - 1])
            mu_d, sd_d = posterior(Cd[i - 1], Sd[:, i - 1])
            Eh = _inner_mean(W_prev, rd.pbar[i - 1], rd.dbar[i - 1], mu_p, sd_p, mu_d, sd_d,
                             z, i, rd, lam, C_model, m, a)
            M[v][:, i] = M[v][:, i - 1] + alive * (v_real - Eh)
        alive = alive & (W_real <= rd.B)
        W_prev = W_real
    return M


def lb_path(M: np.ndarray, W: np.ndarray, rd: FleetRoute, lam: float) -> np.ndarray:
    """Per day, min over admissible stages of (Z_k - M_k); M is (N, m+1) with M[:, 0] = 0."""
    N, m = W.shape
    breach = W > rd.B
    anyb = breach.any(axis=1)
    f1 = breach.argmax(axis=1) + 1                 # 1-based first breach (valid if anyb)
    Lmax = np.where(anyb, np.minimum(f1 - 1, m - 1), m - 1)
    rows = np.arange(N)
    term = np.where(anyb, rd.E[f1 - 1] - M[rows, f1], -M[:, m])
    out = term
    for k in range(1, m):
        v = rd.H[k - 1] + lam - M[:, k]
        out = np.where(Lmax >= k, np.minimum(out, v), out)
    return out


def route_bounds(rd: FleetRoute, pos: int, P: np.ndarray, D: np.ndarray, C_models: dict,
                 lam: float, obs: dict, a: float) -> dict:
    W = np.cumsum(P - D, axis=1)
    M = martingale(rd, pos, P, D, C_models, lam, obs, a)
    zero = np.zeros_like(M["fleet"])
    return {"M": lb_path(M["fleet"], W, rd, lam),
            "own": lb_path(M["own"], W, rd, lam),
            "M0": lb_path(zero, W, rd, lam),
            "Mm": M["fleet"][:, rd.m],
            "Mm_own": M["own"][:, rd.m]}


def _bound_job(job):
    pos, rd, g_train, P, D, obs, lam_items, a = job
    out = {}
    for idx, lam in lam_items:
        fit = fit_route(rd, g_train, lam)
        C_models = {k: v[0] for k, v in fit.models.items()}
        out[idx] = route_bounds(rd, pos, P, D, C_models, lam, obs, a)
    return pos, out


def _tab_job(job):
    pos, rd, g_train, g_test, lambdas = job
    return pos, route_tables(rd, g_train, g_test, lambdas)


# ---------------------------------------------------------------- driver

def lam_of(idx: int, step: float) -> float:
    return idx * step


def run_bounds(fleet, g_train, P, D, obs, idxs, step, a, pool) -> dict:
    """Route-level bound results for the price indices ``idxs``: out[idx][pos] = dict."""
    lam_items = [(i, lam_of(i, step)) for i in idxs]
    jobs = [(pos, rd, g_train[pos], P[pos], D[pos], obs[pos], lam_items, a)
            for pos, rd in enumerate(fleet)]
    res: dict = {i: [None] * len(fleet) for i in idxs}
    for pos, out in pool.map(_bound_job, jobs):
        for idx, val in out.items():
            res[idx][pos] = val
    return res


def _fmt(x, nd=4):
    return "n/a" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{nd}f}"


def main() -> None:
    t0 = time.time()

    def log(msg):
        print(msg, flush=True)

    fleet, chosen = load_fleet()
    lam_max = max(float(rd.E.max()) for rd in fleet)
    grid21 = np.linspace(0.0, lam_max, N_LAMBDA)
    step = float(grid21[1] - grid21[0])
    P, D = draw_test_pd(fleet, A_USED)
    g_test = [p - d for p, d in zip(P, D)]
    chk = draw_test(fleet, A_USED)
    assert all(np.allclose(x, y) for x, y in zip(g_test, chk)), "test streams differ from ga1"
    g_train = [draw_train(rd, pos, A_USED) for pos, rd in enumerate(fleet)]
    events = event_order(fleet)
    obs = prepare_obs(fleet, P, D, events, A_USED)
    N = P[0].shape[0]
    R = len(fleet)
    W = [np.cumsum(g, axis=1) for g in g_test]
    log(f"fleet {R} routes, step {step:.4f}, lam_max {lam_max:.4f}")

    with Pool(N_PROCS) as pool:
        tab_res = pool.map(_tab_job, [(pos, rd, g_train[pos], g_test[pos], grid21)
                                      for pos, rd in enumerate(fleet)])
        tabs = [None] * R
        for pos, tab in tab_res:
            tabs[pos] = tab
        log(f"policy tables done {time.time() - t0:.1f}s")
        # ---- policy costs (same as ga1b)
        events_pol = events
        L_train_g = sum(t["V_lagr"] for t in tabs)
        pol = {}
        for K in (0, 1, 2, 4, 20):
            gs = int(np.argmax(L_train_g - grid21 * K))
            d = {}
            for name in ("none", "fcfs", "static", "clearing", "clearing_all", "resolve"):
                d[name] = simulate_fleet(name, K, fleet, W, tabs, grid21, events_pol, lam_star=gs)
            c0, s = zip(*(clairvoyant_terms(rd, Wr) for rd, Wr in zip(fleet, W)))
            c0 = np.array(c0)
            s = np.array(s)
            top = -np.sort(-s, axis=0)[:K].sum(axis=0) if K > 0 else np.zeros(N)
            d["clair"] = c0.sum(axis=0) - top
            d["lam_static"] = float(grid21[gs])
            pol[K] = d
        log(f"policies done {time.time() - t0:.1f}s")

        # ---- dual bound on the local grid, extended upward while needed
        dual: dict = {}
        computed = list(range(LOCAL_SIZE))
        dual.update(run_bounds(fleet, g_train, P, D, obs, computed, step, A_USED, pool))
        log(f"local grid done {time.time() - t0:.1f}s")

        def S_of(idx, key):
            return sum(dual[idx][pos][key] for pos in range(R))

        def best(K, key):
            vals = []
            for idx in computed:
                x = S_of(idx, key) - lam_of(idx, step) * K
                vals.append(_mean_se(x))
            means = np.array([v[0] for v in vals])
            g = int(np.argmax(means))
            return computed[g], vals[g]

        while True:
            need = [K for K in (0, 1, 2, 4, 20) if best(K, "M")[0] == computed[-1]]
            if not need or computed[-1] >= MAX_LAM_INDEX:
                break
            new = computed[-1] + 1
            computed.append(new)
            dual.update(run_bounds(fleet, g_train, P, D, obs, [new], step, A_USED, pool))
            log(f"extended grid to index {new} (lam {lam_of(new, step):.2f}), "
                f"still at edge for K in {need}")

    # ---- results
    res = {}
    for K in (0, 1, 2, 4, 20):
        res[K] = {}
        for key in ("M", "M0", "own"):
            gb, (mean, se) = best(K, key)
            x = S_of(gb, key) - lam_of(gb, step) * K
            res[K][key] = {"lam_idx": gb, "lam": lam_of(gb, step), "mean": mean, "se": se,
                           "day": x, "edge": gb == computed[-1]}
    grid_rows = []
    for K in (0, 1, 2, 4, 20):
        for idx in computed:
            x = S_of(idx, "M") - lam_of(idx, step) * K
            m_, se_ = _mean_se(x)
            grid_rows.append((K, idx, lam_of(idx, step), m_, se_))
    # sanity (a): martingale endpoints
    z_max = 0.0
    z_arg = None
    for idx in computed:
        for pos in range(R):
            x = dual[idx][pos]["Mm"]
            m_, se_ = _mean_se(x)
            z = abs(m_) / se_ if se_ > 0 else 0.0
            if z > z_max:
                z_max, z_arg = z, (idx, pos)
    # validity against feasible policies, at the M-bound maximiser of each K
    checks = []
    for K in (1, 2, 4, 20):
        bday = res[K]["M"]["day"]
        for name in ("none", "fcfs", "static", "clearing", "clearing_all", "resolve"):
            diff = pol[K][name]["cost"] - bday
            m_, se_ = _mean_se(diff)
            checks.append((K, name, m_, se_, bool(m_ < -3 * se_)))

    _write(fleet, chosen, res, grid_rows, computed, step, pol, z_max, z_arg, checks, log,
           time.time() - t0, grid21)


def _write(fleet, chosen, res, grid_rows, computed, step, pol, z_max, z_arg, checks, log,
           runtime, grid21):
    import csv
    from .ga1 import RESULTS_DIR
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    tab = {}
    ga1b = RESULTS_DIR / "ga1b_table.csv"
    with open(ga1b) as fh:
        for row in csv.DictReader(fh):
            tab[(int(row["K"]), row["policy_or_bound"])] = float(row["mean_cost"])
    lines = []
    with open(RESULTS_DIR / "ga1c_table.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["K", "row", "lam", "mean_cost", "stderr", "gap_pct_policy_vs_dual"])
        for K in (1, 2, 4, 20):
            dm = res[K]["M"]["mean"]
            for name in ("none", "fcfs", "static", "resolve", "clairvoyant_topK_bound"):
                mc = tab[(K, name)]
                gap = "" if name in ("none", "clairvoyant_topK_bound") else f"{100 * (mc - dm) / dm:.4f}"
                w.writerow([K, name, "", f"{mc:.6f}", "", gap])
            r = res[K]["M"]
            w.writerow([K, "dual_bound_M", f"{r['lam']:.6f}", f"{r['mean']:.6f}", f"{r['se']:.6f}", ""])
            r0 = res[K]["M0"]
            w.writerow([K, "dual_bound_M0_zero_martingale", f"{r0['lam']:.6f}",
                        f"{r0['mean']:.6f}", f"{r0['se']:.6f}", ""])
            ro = res[K]["own"]
            w.writerow([K, "dual_bound_own_NOT_guaranteed", f"{ro['lam']:.6f}",
                        f"{ro['mean']:.6f}", f"{ro['se']:.6f}", ""])
        for K, idx, lam, m_, se_ in grid_rows:
            w.writerow([K, "grid_dual_M", f"{lam:.6f}", f"{m_:.6f}", f"{se_:.6f}", ""])

    L = ["# G-A1c summary: guaranteed dual (Lagrangian + martingale) bound", "",
         "Design: `papers/transvrp/ALGORITHM_V3_STANDBY.md` section 10. Code: "
         "`papers/transvrp/code/transvrp/fleet/dual_bound.py`. Same fleet, a = 0.3, rho = 0.5, "
         "same 2,000 joint test days (seed 7) as outer paths; N_INNER = %d." % N_INNER, "",
         "## Information and validity", "",
         "The record is every stop of every route in event order, which contains what any fleet "
         "policy sees, so the bound is valid for all such policies (up to simulation error in the "
         "inner expectations). The `own` version uses only the route's own stops and is NOT "
         "guaranteed for fleet policies.", "",
         f"Price grid: local grid = 21-point grid indices 0..{LOCAL_SIZE - 1} (step {step:.4f}); "
         f"extended upward to index {computed[-1]} (lam {lam_of(computed[-1], step):.2f}) "
         f"where needed.", ""]
    L += ["## Dual bound by K (maximising price on the grid, mean and se over test days)", "",
          "| K | M (fleet) lam, mean (se) | M = 0 lam, mean (se) | own (NOT guaranteed) lam, mean (se) |",
          "|---|---|---|---|"]
    for K in (0, 1, 2, 4, 20):
        a_, b_, c_ = res[K]["M"], res[K]["M0"], res[K]["own"]
        ed = lambda r: " (edge)" if r["edge"] else ""
        L.append(f"| {K} | {a_['lam']:.2f}{ed(a_)}, {a_['mean']:.4f} ({a_['se']:.4f}) | "
                 f"{b_['lam']:.2f}{ed(b_)}, {b_['mean']:.4f} ({b_['se']:.4f}) | "
                 f"{c_['lam']:.2f}{ed(c_)}, {c_['mean']:.4f} ({c_['se']:.4f}) |")
    L.append("")
    L.append("The M=0 version is the per-route clairvoyant Lagrangian bound (sum over routes of "
             "E[min(terminal cost, min over admissible H + lam)]) - lam K; it is checked against "
             "a direct computation in the tests.")
    L.append("")
    L += ["## Sanity checks", ""]
    L.append(f"(a) Martingale mean: largest |mean(M_m)| / se over routes and grid prices = "
             f"{z_max:.3f} (at grid index {z_arg[0]}, route {z_arg[1]}). Threshold 4.")
    d0 = res[20]["M"]
    g0 = pol[20]["fcfs"]["cost"]
    gap20 = 100.0 * (float(g0.mean()) - d0["mean"]) / d0["mean"]
    L.append(f"(b) K = 20: dual bound {d0['mean']:.4f} (se {d0['se']:.4f}) at lam {d0['lam']:.2f}; "
             f"fcfs (recomputed) {float(g0.mean()):.4f}; gap (fcfs - bound)/bound = {gap20:.2f}%.")
    d0k = res[0]["M"]
    L.append(f"(c) K = 0: dual bound at lam {d0k['lam']:.2f} = {d0k['mean']:.4f} (se {d0k['se']:.4f}); "
             f"none = {float(pol[0]['none']['cost'].mean()):.4f}; "
             f"bound below none by {float(pol[0]['none']['cost'].mean()) - d0k['mean']:.4f}"
             f"{' (edge of the extended grid)' if d0k['edge'] else ''}.")
    L.append("")
    L += ["## Validity against feasible policies", "",
          "diff = policy cost - dual bound on the same test days, at the bound's maximising price "
          "for each K. A bug is flagged if mean(diff) < -3 se.", "",
          "| K | policy | mean(policy - bound) | se | flag |", "|---|---|---|---|---|"]
    for K, name, m_, se_, bad in checks:
        L.append(f"| {K} | {name} | {m_:.4f} | {se_:.4f} | {'BUG' if bad else 'ok'} |")
    L.append("")
    L += ["## Final table (K in 1, 2, 4, 20)", "",
          "Policies: means from `ga1b_table.csv`. Gap = (policy - dual) / dual, %. "
          "Clairvoyant is the valid top-K bound from ga1b.", "",
          "| K | none | fcfs | static | resolve | clairvoyant | dual M (se) | gap fcfs % | gap static % | gap resolve % |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for K in (1, 2, 4, 20):
        dm, dse = res[K]["M"]["mean"], res[K]["M"]["se"]
        n_, f_, s_, r_, c_ = (tab[(K, "none")], tab[(K, "fcfs")], tab[(K, "static")],
                              tab[(K, "resolve")], tab[(K, "clairvoyant_topK_bound")])
        L.append(f"| {K} | {n_:.4f} | {f_:.4f} | {s_:.4f} | {r_:.4f} | {c_:.4f} | {dm:.4f} ({dse:.4f}) | "
                 f"{100 * (f_ - dm) / dm:.2f} | {100 * (s_ - dm) / dm:.2f} | {100 * (r_ - dm) / dm:.2f} |")
    L.append("")
    L.append(f"Runtime: {runtime:.1f} s.")
    (RESULTS_DIR / "ga1c_summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    log("\n".join(L))


if __name__ == "__main__":
    main()
