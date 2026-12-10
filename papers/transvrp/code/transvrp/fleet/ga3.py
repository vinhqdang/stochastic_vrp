"""G-A3 prototype: headroom test by direct policy search over state-dependent prices.

Question (coordinator, 2026-12-10): is there a policy in a richer but still simple family that
beats the static price / rent of G-A2 by a material amount, or is FCFS-with-a-price already
about as good as this family gets? Same world as G-A2 (fleet, demand, offsets, return-time
draws, tuning days seed 11, test days seed 7), variants oneshot and rand, K in {1, 2, 4}.

Table price (a)-(d): at event (r, k) at time t with j >= 1 free vehicles, the price is
lam = grid[table[cell]], cell = (busy, min(j, 3) - 1, time bucket of t) with B = 4 equal-width
time buckets on [0, L] (L = latest planned finish). Hand off iff C^{lam}[k](W) > H[k-1] + lam.
Reserve (e), (f): FCFS, except that when j == 1 a handoff is allowed only if
C^0[k](W) - H[k-1] > theta, theta from the grid (per time bucket for (f)).

Everything not specified in the brief is a judgment call; see ga3_summary.md.
"""
from __future__ import annotations

import csv
import math
import time
from dataclasses import dataclass
from multiprocessing import get_context

import numpy as np

from . import dual_bound as db
from . import ga1, ga2
from .ga1 import N_LAMBDA, RESULTS_DIR, _mean_se

N_BUCKETS = 4
J_CAP = 3
SWEEP_MAX = 6
N_PROCS = 4
K_G3 = (1, 2, 4)
VARIANTS_G3 = ("oneshot", "rand")
FAMILY_NAMES = ("a_by_free", "b_by_time", "c_by_free_time", "d_by_free_time_busy",
                "e_reserve", "f_reserve_time")
BUSY_FRACTION = 0.5
PASS_SE = 3.0

_G: dict = {}


@dataclass
class Ctx3:
    """Day context with the attribute names used by ga2.simulate (duck-typed) plus G-A3 extras."""
    fleet: list
    starts: list
    events: list
    W: list
    T: list
    tabs: list
    cbase: list
    lambdas: np.ndarray
    base: list
    L: float


# ---------------------------------------------------------------- families

def family_def(name: str) -> dict:
    cells = np.arange(3 * N_BUCKETS)
    jc = (cells // N_BUCKETS) % J_CAP
    bk = cells % N_BUCKETS
    if name == "a_by_free":
        return dict(kind="table", busy=False, gcell=jc)
    if name == "b_by_time":
        return dict(kind="table", busy=False, gcell=bk)
    if name == "c_by_free_time":
        return dict(kind="table", busy=False, gcell=cells)
    if name == "d_by_free_time_busy":
        return dict(kind="table", busy=True, gcell=np.arange(2 * 3 * N_BUCKETS))
    if name == "e_reserve":
        return dict(kind="reserve", gbucket=np.zeros(N_BUCKETS, dtype=int))
    if name == "f_reserve_time":
        return dict(kind="reserve", gbucket=np.arange(N_BUCKETS))
    raise ValueError(name)


# ---------------------------------------------------------------- simulator

def simulate3(ctx: Ctx3, K: int, table=None, theta=None, use_busy: bool = False,
              record: list | None = None) -> dict:
    """Vectorised over days. Exactly one of table (cell -> grid index) or theta (bucket -> grid
    index of the reserve level) is given. Vehicles are busy on [t, t + T); a free vehicle is
    needed (j >= 1). Returns per-day cost, handoffs, reuses."""
    if (table is None) == (theta is None):
        raise ValueError("give exactly one of table or theta")
    R = len(ctx.fleet)
    N = ctx.W[0].shape[0]
    running = np.ones((R, N), dtype=bool)
    cost = np.zeros(N)
    nho = np.zeros(N)
    nre = np.zeros(N)
    KK = max(K, 1)
    free_at = np.full((N, KK), -np.inf)
    vstart = np.full((N, KK), -np.inf)
    vbase = np.zeros((N, KK))
    used = np.zeros((N, KK), dtype=bool)
    rows_all = np.arange(N)
    bw = ctx.L / N_BUCKETS
    if K <= 0:
        return {"cost": cost, "handoffs": nho, "reuses": nre}
    for r, k in ctx.events:
        rd = ctx.fleet[r]
        br = running[r] & (ctx.W[r][:, k - 1] > rd.B)
        cost += np.where(br, rd.E[k - 1], 0.0)
        running[r] &= ~br
        if k >= rd.m or not running[r].any():
            continue
        tev = float(ctx.starts[r][k - 1])
        h = float(rd.H[k - 1])
        bkt = min(int(tev // bw), N_BUCKETS - 1)
        free = free_at <= tev
        j = free.sum(axis=1)
        has = j >= 1
        v = free.argmax(axis=1)
        if table is not None:
            jc = np.clip(np.minimum(j, J_CAP) - 1, 0, J_CAP - 1)
            if use_busy:
                out_long = (free_at > tev) & ((tev - vstart) > BUSY_FRACTION * vbase)
                busy = out_long.any(axis=1).astype(np.int64)
                cell = (busy * J_CAP + jc) * N_BUCKETS + bkt
            else:
                cell = jc * N_BUCKETS + bkt
            lam_idx = table[cell]
            C = ctx.tabs[r]["price"][lam_idx, k, rows_all]
            want = running[r] & has & (C > h + ctx.lambdas[lam_idx])
        else:
            th = float(ctx.lambdas[theta[bkt]])
            C0 = ctx.tabs[r]["price"][0][k]
            want = running[r] & has & (C0 > h)
            want &= ~((j == 1) & ~((C0 - h) > th))
        cost += np.where(want, h, 0.0)
        nho += want
        nre += want & used[rows_all, v]
        if want.any():
            rows = np.flatnonzero(want)
            vv = v[rows]
            free_at[rows, vv] = tev + ctx.T[r][rows, k - 1]
            vstart[rows, vv] = tev
            vbase[rows, vv] = ctx.base[r][k - 1]
            used[rows, vv] = True
            if record is not None:
                record.append((tev, ctx.T[r][:, k - 1].copy(), want.copy()))
        running[r] &= ~want
    return {"cost": cost, "handoffs": nho, "reuses": nre}


def coordinate_descent(evalf, init, n_values: int = N_LAMBDA, max_sweeps: int = SWEEP_MAX):
    """Coordinate descent over integer parameters in [0, n_values). Each coordinate tries all
    values and moves only on a strict improvement (ties keep the current value). Returns
    (params, history of tuning costs at the start and after each sweep, sweeps used)."""
    cur = np.array(init, dtype=int).copy()
    cache: dict = {}

    def f(p):
        key = tuple(int(x) for x in p)
        if key not in cache:
            cache[key] = float(evalf(np.array(key, dtype=int)))
        return cache[key]

    hist = [f(cur)]
    sweeps = 0
    for s in range(max_sweeps):
        changed = False
        for gi in range(cur.size):
            costs = np.empty(n_values)
            for val in range(n_values):
                p = cur.copy()
                p[gi] = val
                costs[val] = f(p)
            vbest = int(np.argmin(costs))
            if costs[vbest] < costs[cur[gi]]:
                cur[gi] = vbest
                changed = True
        sweeps = s + 1
        hist.append(f(cur))
        if not changed:
            break
    return cur, hist, sweeps


# ---------------------------------------------------------------- world

def _table_job(pos: int):
    G = _G
    return pos, ga2.tables_for_route(G["fleet"][pos], G["g_train"][pos],
                                     [G["W_test"][pos], G["W_tune"][pos]], G["grid"], G["cbase"][pos])


def build_world() -> dict:
    fleet, chosen = ga1.load_fleet()
    R = len(fleet)
    geo = ga2.load_geometry(chosen)
    offsets, Dbar = ga2.start_offsets(geo)
    fleet_s = ga2.shifted_fleet(fleet, offsets)
    events = ga1.event_order(fleet_s)
    starts = [np.array(rd.t, dtype=float) for rd in fleet_s]
    L = max(float(s) + g["dur"] for s, g in zip(offsets, geo))
    mmax = max(rd.m for rd in fleet)
    lam_max = max(float(rd.E.max()) for rd in fleet)
    grid = np.linspace(0.0, lam_max, N_LAMBDA)
    cb = ga2.cbase_from(geo)
    base_list = [g["base"] for g in geo]
    P, D = db.draw_test_pd(fleet, ga2.A_USED)
    g_test = [p - d for p, d in zip(P, D)]
    g_train = [ga1.draw_train(rd, pos, ga2.A_USED) for pos, rd in enumerate(fleet)]
    g_tune = ga2.draw_joint(fleet, ga2.A_USED, ga2.TUNE_SEED, ga2.N_TUNE)
    W_test = [np.cumsum(g, axis=1) for g in g_test]
    W_tune = [np.cumsum(g, axis=1) for g in g_tune]
    N = W_test[0].shape[0]
    _G.update(fleet=fleet, g_train=g_train, W_test=W_test, W_tune=W_tune, grid=grid, cbase=cb)
    with get_context("fork").Pool(N_PROCS) as pool:
        tab = dict(pool.map(_table_job, range(R)))
    _G.clear()
    tabs_test = [{k: tab[pos][k][0] for k in ("price", "rent")} for pos in range(R)]
    tabs_tune = [{k: tab[pos][k][1] for k in ("price", "rent")} for pos in range(R)]
    zt, Zft = ga2.draw_return_noise(N, R, mmax, ga2.TEST_SEED)
    zu, Zfu = ga2.draw_return_noise(ga2.N_TUNE, R, mmax, ga2.TUNE_SEED)
    specs = dict(ga2.VARIANTS)
    ctx_test, ctx_tune = {}, {}
    for name in VARIANTS_G3:
        Tt = ga2.busy_durations(base_list, zt, Zft, specs[name])
        Tu = ga2.busy_durations(base_list, zu, Zfu, specs[name])
        ctx_test[name] = Ctx3(fleet, starts, events, W_test, Tt, tabs_test, cb, grid, base_list, L)
        ctx_tune[name] = Ctx3(fleet, starts, events, W_tune, Tu, tabs_tune, cb, grid, base_list, L)
    return dict(fleet=fleet, geo=geo, offsets=offsets, Dbar=Dbar, L=L, grid=grid, lam_max=lam_max,
                ctx_test=ctx_test, ctx_tune=ctx_tune, N=N, R=R, chosen=chosen)


# ---------------------------------------------------------------- family jobs

def _fam_job(args):
    variant, K, fam, g_static = args
    G = _G
    ctx_t, ctx_s = G["ctx_tune"][variant], G["ctx_test"][variant]
    spec = family_def(fam)
    if spec["kind"] == "table":
        gcell = spec["gcell"]
        ngroups = int(gcell.max()) + 1
        init = np.full(ngroups, g_static, dtype=int)
        use_busy = spec["busy"]

        def evalf(p):
            return simulate3(ctx_t, K, table=p[gcell], use_busy=use_busy)["cost"].mean()

        def run_test(p):
            return simulate3(ctx_s, K, table=p[gcell], use_busy=use_busy)
    else:
        gb = spec["gbucket"]
        ngroups = int(gb.max()) + 1
        init = np.zeros(ngroups, dtype=int)

        def evalf(p):
            return simulate3(ctx_t, K, theta=p[gb])["cost"].mean()

        def run_test(p):
            return simulate3(ctx_s, K, theta=p[gb])
    params, hist, sweeps = coordinate_descent(evalf, init)
    out = run_test(params)
    return dict(variant=variant, K=K, fam=fam, params=params.tolist(), hist=hist, sweeps=sweeps,
                converged=sweeps < SWEEP_MAX,
                tune_mean=hist[-1], test_cost=out["cost"], test_handoffs=out["handoffs"],
                test_reuses=out["reuses"], kind=spec["kind"])


# ---------------------------------------------------------------- reporting helpers

def _read_ga2():
    rows = {}
    with open(RESULTS_DIR / "ga2_table.csv", newline="") as fh:
        for row in csv.DictReader(fh):
            if row["policy_or_bound"] == "bound_M_grid":
                continue
            rows[(row["variant"], int(row["K"]), row["policy_or_bound"])] = (
                float(row["mean_cost"]), float(row["se"]), row["tuned_param"])
    return rows


def _ratio(none_c, pol_c, fc_c):
    fc = none_c - fc_c
    dp = none_c - pol_c
    Rr = dp.mean() / fc.mean()
    lin = dp - Rr * fc
    se = math.sqrt(lin.var(ddof=1) / fc.size) / abs(fc.mean())
    return float(Rr), float(se)


def _fmt_table(fam, params, grid):
    lam = [float(grid[p]) for p in params]
    if fam == "a_by_free":
        return "lam by j: j=1 " + f"{lam[0]:.3f}" + ", j=2 " + f"{lam[1]:.3f}" + ", j>=3 " + f"{lam[2]:.3f}"
    if fam == "b_by_time":
        return "lam by bucket 1..4: " + ", ".join(f"{x:.3f}" for x in lam)
    if fam == "c_by_free_time":
        M = np.array(lam).reshape(3, 4)
        return "rows j=1,2,3+; cols buckets 1..4: " + " | ".join(
            "[" + ", ".join(f"{x:.3f}" for x in row) + "]" for row in M)
    if fam == "d_by_free_time_busy":
        M = np.array(lam).reshape(2, 3, 4)
        return ("no-long-busy: " + " | ".join("[" + ", ".join(f"{x:.3f}" for x in row) + "]" for row in M[0])
                + "; long-busy: " + " | ".join("[" + ", ".join(f"{x:.3f}" for x in row) + "]" for row in M[1]))
    if fam == "e_reserve":
        return f"theta (single) {lam[0]:.3f}"
    return "theta by bucket 1..4: " + ", ".join(f"{x:.3f}" for x in lam)


def _best_bound(rows, variant, K):
    m0 = rows[(variant, K, "bound_M0")][0]
    ins = rows[(variant, K, "bound_M_insample")][0]
    return (m0, "M = 0") if m0 >= ins else (ins, "M (in-sample mu)")


FAMILY_LABEL = {
    "a_by_free": "(a) by_free", "b_by_time": "(b) by_time", "c_by_free_time": "(c) by_free_time",
    "d_by_free_time_busy": "(d) by_free_time_busy", "e_reserve": "(e) reserve",
    "f_reserve_time": "(f) reserve_time",
}


def main() -> None:
    t0 = time.time()
    W = build_world()
    grid, N = W["grid"], W["N"]
    rows2 = _read_ga2()
    print(f"world built {time.time() - t0:.1f}s", flush=True)

    base_res: dict = {}
    static_g: dict = {}
    check = []
    for v in VARIANTS_G3:
        for K in K_G3:
            ct = W["ctx_tune"][v]
            cs = W["ctx_test"][v]
            gS, mS = ga2.tune(ct, "price", K, N_LAMBDA)
            gR, mR = ga2.tune(ct, "rent", K, N_LAMBDA)
            static_g[(v, K)] = gS
            base_res[(v, K)] = {
                "none": ga2.simulate(cs, "none", K),
                "fcfs": ga2.simulate(cs, "fcfs", K),
                "static": ga2.simulate(cs, "price", K, g=gS),
                "rent": ga2.simulate(cs, "rent", K, g=gR),
            }
            base_res[(v, K)]["tune_means"] = {
                "none": float(ga2.simulate(ct, "none", K)["cost"].mean()),
                "fcfs": float(mS[0]), "static": float(mS[gS]), "rent": float(mR[gR]),
            }
            for name in ("fcfs", "static", "rent"):
                ref = rows2[(v, K, name if name != "static" else "price")][0]
                check.append((v, K, name, float(base_res[(v, K)][name]["cost"].mean()), ref))
    worst = max(abs(a - b) for *_, a, b in check)
    print(f"reproduction vs ga2_table.csv: max abs diff of test means {worst:.2e}", flush=True)
    assert worst < 1e-6, "G-A3 baselines do not reproduce G-A2"

    jobs = []
    for v in VARIANTS_G3:
        fams = FAMILY_NAMES if v == "rand" else tuple(f for f in FAMILY_NAMES if f != "d_by_free_time_busy")
        for K in K_G3:
            for fam in fams:
                jobs.append((v, K, fam, static_g[(v, K)]))
    _G.update(ctx_tune=W["ctx_tune"], ctx_test=W["ctx_test"])
    with get_context("fork").Pool(N_PROCS) as pool:
        res_list = pool.map(_fam_job, jobs, chunksize=1)
    print(f"family searches done {time.time() - t0:.1f}s", flush=True)
    fam_res = {(r["variant"], r["K"], r["fam"]): r for r in res_list}

    _write(W, rows2, base_res, static_g, fam_res, check, time.time() - t0)


def _write(W, rows2, base_res, static_g, fam_res, check, runtime):
    grid, N = W["grid"], W["N"]
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_DIR / "ga3_table.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["variant", "K", "policy", "tuned_params", "tune_mean", "test_mean", "test_se",
                    "test_handoffs_per_day", "test_reuses_per_day", "paired_static_minus_policy",
                    "paired_se", "ratio_V_over_V_fcfs", "ratio_se"])
        for v in VARIANTS_G3:
            for K in K_G3:
                b = base_res[(v, K)]
                none_c, fc_c, st_c, rt_c = (b[n]["cost"] for n in ("none", "fcfs", "static", "rent"))
                for name in ("none", "fcfs", "static", "rent"):
                    c_ = b[name]["cost"]
                    pr = st_c - c_
                    rat = _ratio(none_c, c_, fc_c) if name != "none" else (float("nan"), float("nan"))
                    m_, se_ = _mean_se(c_)
                    w.writerow([v, K, name, "" if name in ("none", "fcfs") else
                                f"lam/rho idx {static_g[(v, K)] if name == 'static' else ''}",
                                "", f"{m_:.6f}", f"{se_:.6f}", f"{b[name]['handoffs'].mean():.6f}",
                                f"{b[name]['reuses'].mean():.6f}", f"{pr.mean():.6f}",
                                f"{pr.std(ddof=1) / math.sqrt(N):.6f}", f"{rat[0]:.6f}", f"{rat[1]:.6f}"])
                for fam in FAMILY_NAMES:
                    if (v, K, fam) not in fam_res:
                        continue
                    r = fam_res[(v, K, fam)]
                    c_ = r["test_cost"]
                    pr = st_c - c_
                    rat = _ratio(none_c, c_, fc_c)
                    m_, se_ = _mean_se(c_)
                    w.writerow([v, K, fam, " ".join(str(x) for x in r["params"]),
                                f"{r['tune_mean']:.6f}", f"{m_:.6f}", f"{se_:.6f}",
                                f"{r['test_handoffs'].mean():.6f}", f"{r['test_reuses'].mean():.6f}",
                                f"{pr.mean():.6f}", f"{pr.std(ddof=1) / math.sqrt(N):.6f}",
                                f"{rat[0]:.6f}", f"{rat[1]:.6f}"])

    L = _summary(W, rows2, base_res, static_g, fam_res, check, runtime)
    (RESULTS_DIR / "ga3_summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L), flush=True)


def _summary(W, rows2, base_res, static_g, fam_res, check, runtime):
    grid, N = W["grid"], W["N"]
    L = ["# G-A3 summary: headroom test by direct policy search over state-dependent prices", "",
         "Design: `papers/transvrp/ALGORITHM_V3_STANDBY.md` sections 7, 12, 13 and the G-A2 "
         "summary. Code: `papers/transvrp/code/transvrp/fleet/ga3.py` (imports `ga1.py`, `ga2.py`, "
         "`dual_bound.py`). Table: `ga3_table.csv`.", "",
         "## Setup", "",
         f"- Same world as G-A2: R = {W['R']} routes (default_rng(1)), a = 0.3, rho = 0.5, start "
         f"offsets default_rng(3), latest planned finish L = {W['L']:.4f}, test days N = {N} (seed 7), "
         f"tuning days N = 2000 (seed 11), return noise seeds (7, 99) and (11, 99).",
         f"- Time buckets: 4 equal-width buckets of [0, L]. Free-vehicle cells: j = 1, 2, 3+ "
         "(j = min(free vehicles, 3)).",
         f"- Price grid: 21 points on [0, {W['lam_max']:.4f}] (also the reserve grid).",
         f"- Coordinate descent: start from the best static price of the same (variant, K) "
         f"(tuned on tuning days in G-A2); each sweep tries all 21 values per cell and moves only "
         f"on strict improvement; at most {6} sweeps.", "",
         "## Reproduction of G-A2 baselines", "",
         "Test means of fcfs, static price and rent recomputed here, compared with `ga2_table.csv`:", "",
         "| variant | K | policy | recomputed | ga2_table.csv | abs diff |", "|---|---|---|---|---|---|"]
    for v, K, name, a, b in check:
        L.append(f"| {v} | {K} | {name} | {a:.6f} | {b:.6f} | {abs(a - b):.1e} |")
    L.append("")

    L += ["## Test results per variant and K", "",
          "Test mean cost (se). V = mean(none) - policy. Ratio = V(policy)/V(fcfs) with delta-method "
          "se on the paired days. Paired difference = static price minus policy (positive = policy is "
          "cheaper), with paired se over the 2,000 test days. Tuning mean = the tuning-day cost of the "
          "final table (overfitting check).", ""]
    for v in VARIANTS_G3:
        for K in K_G3:
            b = base_res[(v, K)]
            none_c, fc_c, st_c = b["none"]["cost"], b["fcfs"]["cost"], b["static"]["cost"]
            L += [f"### {v}, K = {K}", "",
                  "| policy | tuning mean | test mean (se) | V | V/V(fcfs) (se) | static - policy (se) | handoffs/day | reuses/day | sweeps, converged |",
                  "|---|---|---|---|---|---|---|---|---|"]
            V_none = none_c.mean()

            def row(name, tune, c_, ho, re_, tail="-"):
                m_, se_ = _mean_se(c_)
                V = V_none - m_
                if name == "none":
                    ratio_s = "-"
                elif name == "fcfs":
                    ratio_s = "1 (by definition)"
                else:
                    Rr, se_r = _ratio(none_c, c_, fc_c)
                    ratio_s = f"{Rr:.3f} ({se_r:.3f})"
                pr = st_c - c_
                pr_s = "-" if name == "none" else f"{pr.mean():+.3f} ({pr.std(ddof=1) / math.sqrt(N):.3f})"
                L.append(f"| {name} | {tune} | {m_:.3f} ({se_:.3f}) | {V:.3f} | {ratio_s} | "
                         f"{pr_s} | {ho:.3f} | {re_:.3f} | {tail} |")

            tm = b["tune_means"]
            gS = static_g[(v, K)]
            row("none", f"{tm['none']:.3f}", none_c, 0.0, 0.0)
            row("fcfs", f"{tm['fcfs']:.3f}", fc_c, b["fcfs"]["handoffs"].mean(), b["fcfs"]["reuses"].mean())
            row(f"static price (lam {grid[gS]:.3f}, idx {gS})", f"{tm['static']:.3f}", st_c,
                b["static"]["handoffs"].mean(), b["static"]["reuses"].mean())
            row("rent", f"{tm['rent']:.3f}", b["rent"]["cost"], b["rent"]["handoffs"].mean(),
                b["rent"]["reuses"].mean())
            for fam in FAMILY_NAMES:
                if (v, K, fam) not in fam_res:
                    continue
                r = fam_res[(v, K, fam)]
                conv = "yes" if r["converged"] else "no (6 sweeps)"
                row(FAMILY_LABEL[fam], f"{r['tune_mean']:.3f}", r["test_cost"], r["test_handoffs"].mean(),
                    r["test_reuses"].mean(), tail=f"{r['sweeps']} sweeps, {conv}")
            L.append("")
            if v == "oneshot" and K == 1:
                L.append("Note (K = 1): with one vehicle only j = 1 occurs, so family (a) is one price for "
                         "all times, the same policy as static; its tuned value is the static value.")
                L.append("")

    L += ["## Tuned tables", "",
          "Entries are the lam (or theta) values from the grid, with the grid index in brackets.", ""]
    for v in VARIANTS_G3:
        for K in K_G3:
            L.append(f"### {v}, K = {K}")
            L.append("")
            for fam in FAMILY_NAMES:
                if (v, K, fam) not in fam_res:
                    continue
                r = fam_res[(v, K, fam)]
                txt = _fmt_table(fam, r["params"], grid)
                idx = " ".join(str(x) for x in r["params"])
                L.append(f"- {FAMILY_LABEL[fam]}: {txt}  [indices {idx}]")
            L.append("")

    L += ["## Gap to the best bound (G-A2)", "",
          "Best bound = larger of the M = 0 and in-sample martingale bounds of G-A2 (`ga2_table.csv`). "
          "Gap = (cost - bound) / bound, %.", "",
          "| variant | K | best bound | source | fcfs | static | rent | best family by tuning (gap %) | best test policy (gap %) |",
          "|---|---|---|---|---|---|---|---|---|"]
    for v in VARIANTS_G3:
        for K in K_G3:
            bb, src = _best_bound(rows2, v, K)
            fams = [f for f in FAMILY_NAMES if (v, K, f) in fam_res]
            best_t = min(fams, key=lambda f: fam_res[(v, K, f)]["tune_mean"])
            best_s = min(fams, key=lambda f: fam_res[(v, K, f)]["test_cost"].mean())
            b = base_res[(v, K)]
            gp = lambda m_: 100 * (m_ - bb) / bb
            L.append(f"| {v} | {K} | {bb:.3f} | {src} | {gp(b['fcfs']['cost'].mean()):.2f} | "
                     f"{gp(b['static']['cost'].mean()):.2f} | {gp(b['rent']['cost'].mean()):.2f} | "
                     f"{FAMILY_LABEL[best_t]} ({gp(fam_res[(v, K, best_t)]['test_cost'].mean()):.2f}) | "
                     f"{FAMILY_LABEL[best_s]} ({gp(fam_res[(v, K, best_s)]['test_cost'].mean()):.2f}) |")
    L.append("")

    L += ["## Headline: is there material headroom over the static price? (K = 2)", ""]
    for v in ("oneshot", "rand"):
        K = 2
        b = base_res[(v, K)]
        none_c, fc_c, st_c = b["none"]["cost"], b["fcfs"]["cost"], b["static"]["cost"]
        fams = [f for f in FAMILY_NAMES if (v, K, f) in fam_res]
        best = min(fams, key=lambda f: fam_res[(v, K, f)]["tune_mean"])
        c_ = fam_res[(v, K, best)]["test_cost"]
        gain = st_c - c_
        gm, gse = gain.mean(), gain.std(ddof=1) / math.sqrt(N)
        Vf = none_c.mean() - fc_c.mean()
        L.append(f"- {v}, K = 2: best family by tuning cost = {FAMILY_LABEL[best]}. Test cost "
                 f"{c_.mean():.3f} against static {st_c.mean():.3f}: gain {gm:.3f} cost units "
                 f"({100 * gm / Vf:.2f}% of V(fcfs) = {Vf:.3f}); paired se {gse:.3f}; "
                 f"{'exceeds' if gm > PASS_SE * gse else 'does NOT exceed'} 3 paired se "
                 f"({gm / gse:.2f} se).")
    L.append("")

    L += ["## Judgment calls and deviations", "",
          "- Cells: j is the free-vehicle count before the handoff (min with 3); buckets use the event time "
          "t, which is the same for all days (offsets are fixed). The bucket width is L/4 with L the "
          "latest planned finish (max over routes of offset + duration).",
          "- Busy flag (family d): a vehicle is 'out for longer than 50% of its base' if it is still busy "
          "at t and t minus its start exceeds 0.5 x its planned base duration base[r][k] (the deterministic "
          "base of the handoff that sent it out). The flag is 1 if any vehicle qualifies.",
          "- Table families (a)-(d) start every cell at the static price of the same (variant, K). Reserve "
          "families start at theta = 0 (which is FCFS). Family (e) is a single theta, so one sweep over the "
          "21 values is exhaustive and the second sweep only confirms it.",
          "- Coordinate descent moves only on strict improvement, so no cell moves to a tie. It is "
          "monotone by construction: the test sets the tuning cost of each accepted move below the previous.",
          "- Family (a) at K = 1 uses only the j = 1 cell; the search over the other cells cannot change "
          "the cost, so those values stay at the static value.",
          "- Selection of the best family is on tuning days only; the test-day best is listed separately.",
          "- Reserve theta is the grid value on the same 21-point grid as the prices (the brief specifies the "
          "grid, not the theta range).",
          "- The rent baseline is the G-A2 tuned rent; the static price baseline is the G-A2 tuned price. "
          "Both are recomputed here; the test means agree with `ga2_table.csv` to within 5e-7 (the CSV "
          "rounding), see the reproduction table.",
          "- Only the constraint busy <= K is enforced by vehicle assignment (first free vehicle), as in "
          "G-A2; a handoff with no free vehicle does not end the route.",
          "", f"Runtime: {runtime:.1f} s."]
    return L


# ---------------------------------------------------------------- entry point

if __name__ == "__main__":
    main()
