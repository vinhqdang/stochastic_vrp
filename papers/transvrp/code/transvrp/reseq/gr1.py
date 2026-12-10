"""G-R1: online value of re-sequencing and the planning-versus-recourse control (ALGORITHM_V4_RESEQ.md, sec. 5).

One decision engine, three variants:
  (a) planned order kept; decision = hand off now or continue in the current order;
  (b) static peak-aware order chosen once per route at the depot (prior-predictive scenarios,
      S = 1024, local search from the planned order and from ascending prior-mean g), then (a)'s engine;
  (c) dynamic: at the depot and at every stop, candidates = {current, ascending conditional-mean g,
      best-improvement local search from the better of the first two (cap 50)}; hand off only from the
      candidates' minimum value, never at the depot.

Engine (all variants): after serving stop k (k <= m-1, no breach), for each candidate order sigma of the
remaining stops, value(sigma) = c * (travel(served + sigma) - travel(planned)) + mean over S posterior
scenarios of the base policy "continue, never hand off" cost (E of the full order at its first breach).
Hand off iff H_k of the current full order < min value; otherwise adopt the argmin candidate.

Conventions follow G-R0: recourse prices H and E are recomputed per full order at the engine c_km, the
price c = 0.90 $/km applies to extra travel; realised cost = c * (travel(final full order) - travel(planned))
+ H (handoff) or E (breach).
"""
from __future__ import annotations

import math
import time
from dataclasses import replace
from functools import lru_cache
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from ..fleet.dual_bound import posterior
from ..fleet.ga1 import RHO
from . import gr0
from .gr0 import (A_DEMAND, C_HIGH, COSTS, EXACT_MAX_M, TOL, Route, baton_online, draw_demand,
                  geometry, heuristic_search, load_routes, neighbour_maps, planned_quantities,
                  exact_search)

RESULTS_DIR = gr0.RESULTS_DIR
TEST_SEED_BASE = 3026
N_DAYS = 500
C_EXTRA = C_HIGH                 # 0.90 $/km
S_DEC = 256
S_STATIC = 1024
CAP_STATIC = 200
CAP_DYN = 50
N_BOOT = 2000
BOOT_SEED = 1
GO_THRESHOLD = 0.03
BAND = (0.05, 0.50)
VARIANTS = ("a", "b", "c")
N_WORKERS = 3          # 3 workers + main process = 4 processes


# ============================================================ posterior and scenarios

def _post(rt: Route, n_p: float, S_p: float, n_d: float, S_d: float):
    mu_p, sd_p = posterior(int(n_p), S_p)
    mu_d, sd_d = posterior(int(n_d), S_d)
    return float(mu_p), float(sd_p), float(mu_d), float(sd_d)


def scenario_g(rt: Route, obs, S: int, key) -> np.ndarray:
    """S posterior-predictive scenarios of g = p - d for every position, common-random-number seeded.
    obs = (n_p, S_p, n_d, S_d): stop count and factor-value sums observed so far."""
    mu_p, sd_p, mu_d, sd_d = _post(rt, *obs)
    rng = np.random.default_rng(np.random.SeedSequence(key))
    Zp = mu_p + sd_p * rng.standard_normal(S)
    Zd = mu_d + sd_d * rng.standard_normal(S)
    ep = rng.standard_normal((S, rt.m))
    ed = rng.standard_normal((S, rt.m))
    sq, cq, a = math.sqrt(RHO), math.sqrt(1.0 - RHO), A_DEMAND
    p = rt.pbar * np.exp(a * (sq * Zp[:, None] + cq * ep) - 0.5 * a * a)
    d = rt.dbar * np.exp(a * (sq * Zd[:, None] + cq * ed) - 0.5 * a * a)
    return p - d


def cond_mean_g(rt: Route, obs) -> np.ndarray:
    """Closed-form conditional mean of g_j = p_j - d_j for every position (lognormal means)."""
    mu_p, sd_p, mu_d, sd_d = _post(rt, *obs)
    sq, a = math.sqrt(RHO), A_DEMAND
    Ep = rt.pbar * np.exp(a * sq * mu_p + a * a * RHO * (sd_p ** 2 - 1.0) / 2.0)
    Ed = rt.dbar * np.exp(a * sq * mu_d + a * a * RHO * (sd_d ** 2 - 1.0) / 2.0)
    return Ep - Ed


# ============================================================ decision engine

class Decision:
    """Scenario-average value of completing the route via candidate orders of the remaining stops."""

    def __init__(self, rt: Route, served: np.ndarray, W0: float, G: np.ndarray):
        self.rt = rt
        self.served = served
        self.k = len(served)
        self.W0 = W0
        self.G = G                    # (S, m) scenario g per position
        self.travel0 = _travel0(rt)

    def values(self, orders: np.ndarray) -> np.ndarray:
        """orders (K, r) of remaining positions -> value (K,)."""
        rt, k = self.rt, self.k
        K = orders.shape[0]
        full = np.concatenate([np.broadcast_to(self.served, (K, k)), orders], axis=1)
        travel, _, E = geometry(rt.nodes, full, rt.Dn)
        Wr = self.W0 + np.cumsum(self.G[:, orders], axis=-1)           # (S, K, r)
        br = Wr > rt.B
        anyb = br.any(axis=-1)
        f = br.argmax(axis=-1)
        Eat = E[np.arange(K)[None, :], k + f]                           # (S, K)
        base = np.where(anyb, Eat, 0.0).mean(axis=0)
        return C_EXTRA * (travel - self.travel0) + base


def _travel0(rt: Route) -> float:
    travel, _, _ = geometry(rt.nodes, np.arange(rt.m)[None, :], rt.Dn)
    return float(travel[0])


@lru_cache(maxsize=None)
def _nbr(r: int) -> np.ndarray:
    return neighbour_maps(r)


def local_search(dec: Decision, start: np.ndarray, cap: int) -> np.ndarray:
    """Best-improvement or-opt/2-opt on the decision value, at most cap moves."""
    r = len(start)
    cur = start.copy()
    if r < 2:
        return cur
    M = _nbr(r)
    cv = dec.values(cur[None])[0]
    for _ in range(cap):
        nb = cur[M]
        vals = dec.values(nb)
        j = int(vals.argmin())
        if vals[j] < cv - TOL:
            cur, cv = nb[j], vals[j]
        else:
            break
    return cur


def candidates_dynamic(rt: Route, rem: np.ndarray, dec: Decision, obs) -> tuple[np.ndarray, np.ndarray]:
    cg = cond_mean_g(rt, obs)
    asc = rem[np.argsort(cg[rem], kind="stable")]
    V = dec.values(np.stack([rem, asc]))
    start = rem if V[0] <= V[1] else asc
    ls = local_search(dec, start, CAP_DYN)
    cands = np.stack([rem, asc, ls])
    return cands, dec.values(cands)


def static_order(rt: Route, pos: int) -> np.ndarray:
    """(b): one order per route, from S = 1024 prior-predictive scenarios at the depot."""
    G = scenario_g(rt, (0, 0.0, 0, 0.0), S_STATIC, [pos, 999_999, 0, 2])
    dec = Decision(rt, np.zeros(0, dtype=np.int64), 0.0, G)
    planned = np.arange(rt.m)
    asc = np.argsort(cond_mean_g(rt, (0, 0.0, 0, 0.0)), kind="stable")
    best, bv = None, np.inf
    for s in (planned, asc):
        sol = local_search(dec, s.astype(np.int64), CAP_STATIC)
        v = dec.values(sol[None])[0]
        if v < bv - TOL:
            best, bv = sol, v
    return best


# ============================================================ realised day

def run_day(rt: Route, p: np.ndarray, d: np.ndarray, day: int, variant: str,
            static_sig: np.ndarray | None) -> dict:
    """One realised day under one variant. p, d: (m,) realised demands per position."""
    m, B, pos_idx = rt.m, rt.B, rt.pos
    planned = np.arange(m)
    travel0 = _travel0(rt)
    rem = static_sig.copy() if variant == "b" else planned.copy()
    served = np.zeros(0, dtype=np.int64)
    W = 0.0
    obs = [0, 0.0, 0, 0.0]      # n_p, S_p, n_d, S_d (factor values x of served stops)
    rec = 0.0
    handoff = breach = False
    reord = 0
    a = A_DEMAND

    def decide(stage: int):
        G = scenario_g(rt, tuple(obs), S_DEC, [pos_idx, day, stage, 1])
        dec = Decision(rt, served, W, G)
        if variant == "c":
            return candidates_dynamic(rt, rem, dec, tuple(obs))
        cands = rem[None]
        return cands, dec.values(cands)

    if variant == "c":                     # depot re-ordering (no handoff at the depot)
        cands, vals = decide(0)
        new = cands[int(vals.argmin())]
        if not np.array_equal(new, rem):
            reord += 1
        rem = new

    for k in range(1, m + 1):
        pos = int(rem[0])
        rem = rem[1:]
        served = np.append(served, pos)
        pp, dd = p[pos], d[pos]
        W += pp - dd
        xp = (math.log(pp / rt.pbar[pos]) + a * a / 2) / a
        xd = (math.log(dd / rt.dbar[pos]) + a * a / 2) / a
        obs[0] += 1
        obs[1] += xp
        obs[2] += 1
        obs[3] += xd
        F = np.concatenate([served, rem])
        if W > B:
            _, _, EF = geometry(rt.nodes, F[None, :], rt.Dn)
            rec = float(EF[0, k - 1])
            breach = True
            break
        if k == m:
            break
        cands, vals = decide(k)
        _, HF, _ = geometry(rt.nodes, F[None, :], rt.Dn)
        Hk = float(HF[0, k - 1])
        if Hk < vals.min():
            rec = Hk
            handoff = True
            break
        new = cands[int(vals.argmin())]
        if not np.array_equal(new, rem):
            reord += 1
            rem = new

    F = np.concatenate([served, rem])
    tF = float(geometry(rt.nodes, F[None, :], rt.Dn)[0][0])
    dt = tF - travel0
    return {"cost": C_EXTRA * dt + rec, "rec": rec, "handoff": handoff, "breach": breach,
            "reord": reord > 0, "final_differs": not np.array_equal(F, planned), "dt": dt}


def run_variant(rt: Route, p: np.ndarray, d: np.ndarray, variant: str,
                static_sig: np.ndarray | None) -> dict[str, np.ndarray]:
    out: dict[str, list] = {k: [] for k in ("cost", "rec", "handoff", "breach", "reord", "final_differs", "dt")}
    for day in range(p.shape[0]):
        r = run_day(rt, p[day], d[day], day, variant, static_sig)
        for k in out:
            out[k].append(r[k])
    return {k: np.asarray(v, dtype=float if k in ("cost", "rec", "dt") else bool) for k, v in out.items()}


# ============================================================ per-route evaluation

def evaluate_route(rt: Route) -> dict:
    t0 = time.time()
    p, d = draw_demand(rt, TEST_SEED_BASE + rt.pos, N_DAYS)
    g = p - d
    travel0, H_id, E_id, R_plan, none_cost, any_b = planned_quantities(rt, g)
    baton = baton_online(rt, H_id, E_id, g, rt.pos)
    if rt.m <= EXACT_MAX_M:
        ex = exact_search(rt, g, travel0, costs=(C_EXTRA,))
        gain = R_plan - ex[C_EXTRA]["tot"]
        gmethod = "exact"
    else:
        hs = heuristic_search(rt, g, travel0, C_EXTRA, R_plan, neighbour_maps(rt.m))
        gain = R_plan - hs["tot"]
        gmethod = "heuristic"
    sig_b = static_order(rt, rt.pos)
    res = {v: run_variant(rt, p, d, v, sig_b) for v in VARIANTS}
    row = {"inst": rt.inst, "route_id": rt.route_id, "pos": rt.pos, "m": rt.m, "B": rt.B,
           "breach_rate_planned": float(any_b.mean()), "n_days": N_DAYS,
           "static_order": " ".join(map(str, sig_b.tolist())),
           "sum_baton": float(baton.sum()), "sum_none": float(none_cost.sum()),
           "sum_R_planned": float(R_plan.sum()), "sum_gain_G0": float(gain.sum()),
           "gain_method": gmethod, "runtime_s": 0.0}
    for v in VARIANTS:
        r = res[v]
        row[f"sum_{v}"] = float(r["cost"].sum())
        row[f"sum_rec_{v}"] = float(r["rec"].sum())
        row[f"share_breach_{v}"] = float(r["breach"].mean())
        row[f"share_handoff_{v}"] = float(r["handoff"].mean())
        row[f"share_reord_{v}"] = float(r["reord"].mean())
        row[f"share_final_differs_{v}"] = float(r["final_differs"].mean())
        ex_mask = r["final_differs"]
        row[f"sum_dt_{v}_on_differs"] = float(r["dt"][ex_mask].sum())
        row[f"n_differs_{v}"] = int(ex_mask.sum())
    row["runtime_s"] = time.time() - t0
    return row


def _evaluate_quiet(rt: Route) -> dict:
    return evaluate_route(rt)


# ============================================================ pooling and bootstrap

def _ratio_point(rows, num_fn, den_fn) -> float:
    den = sum(den_fn(r) for r in rows)
    return sum(num_fn(r) for r in rows) / den if den else float("nan")


def _boot(rows, num_fn, den_fn) -> tuple[float, float]:
    rng = np.random.default_rng(BOOT_SEED)
    nums = np.array([num_fn(r) for r in rows])
    dens = np.array([den_fn(r) for r in rows])
    n = len(rows)
    draws = np.empty(N_BOOT)
    for b in range(N_BOOT):
        pick = rng.integers(0, n, n)
        draws[b] = nums[pick].sum() / dens[pick].sum()
    return float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))


def contrasts(rows) -> dict:
    """Ratios of sums with route-bootstrap CIs. Each contrast is (X - Y) relative to a reference."""
    out = {}
    specs = {
        "(b)-(a) vs (a)": (lambda r: r["sum_b"] - r["sum_a"], lambda r: r["sum_a"]),
        "(c)-(b) vs (b)": (lambda r: r["sum_c"] - r["sum_b"], lambda r: r["sum_b"]),
        "(c)-(a) vs (a)": (lambda r: r["sum_c"] - r["sum_a"], lambda r: r["sum_a"]),
        "(a)-BATON vs BATON": (lambda r: r["sum_a"] - r["sum_baton"], lambda r: r["sum_baton"]),
    }
    for name, (nf, df) in specs.items():
        pt = _ratio_point(rows, nf, df)
        lo, hi = _boot(rows, nf, df)
        out[name] = (pt, lo, hi)
    return out


def ratios_to(rows, key: str) -> float:
    return _ratio_point(rows, lambda r: r[key], lambda r: r["sum_baton"])


def write_table(rows, path: Path) -> None:
    import csv
    keys = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if r[k] is None else (f"{r[k]:.6g}" if isinstance(r[k], float) else r[k]))
                        for k in keys})


def build_summary(rows, runtime: float) -> tuple[str, dict]:
    n_routes = len(rows)
    band = [r for r in rows if BAND[0] <= r["breach_rate_planned"] <= BAND[1]]
    all_c = contrasts(rows)
    band_c = contrasts(band) if band else {}
    cb_pt, cb_lo, cb_hi = all_c["(c)-(b) vs (b)"]
    go = (cb_pt <= -GO_THRESHOLD) and (cb_hi < 0.0)
    L = []
    L.append("# G-R1: online value of re-sequencing and the planning-versus-recourse control\n")
    L.append(f"Routes: {n_routes} (all eligible), {N_DAYS} test days each (seed 3026 + position), "
             f"one-factor lognormal demand (a = {A_DEMAND}, rho = {RHO}), c = {C_EXTRA} $/km for extra travel. "
             f"Runtime {runtime / 60:.1f} min.\n")
    L.append("## Pre-stated rule and verdict\n")
    L.append(f"GO iff (c) beats (b) by at least 3% of (b)'s pooled cost with the 95% route-bootstrap CI of the "
             f"difference excluding 0.\n")
    L.append(f"- All routes: (c)-(b) = {cb_pt * 100:.2f}% of (b) (CI [{cb_lo * 100:.2f}%, {cb_hi * 100:.2f}%]). "
             f"**{'GO' if go else 'NO-GO (not a recourse-paper result)'}**.")
    if band:
        bp, bl, bh = band_c["(c)-(b) vs (b)"]
        gob = (bp <= -GO_THRESHOLD) and (bh < 0.0)
        L.append(f"- Routes with breach rate in [5%, 50%] ({len(band)} routes): (c)-(b) = {bp * 100:.2f}% "
                 f"(CI [{bl * 100:.2f}%, {bh * 100:.2f}%]). {'GO' if gob else 'NO-GO'}.")
    L.append("")
    L.append("## Pooled costs per route-day\n")
    per = lambda key: sum(r[key] for r in rows) / (n_routes * N_DAYS)
    L.append("| quantity | per route-day | ratio to BATON |")
    L.append("|---|---|---|")
    base = per("sum_baton")
    L.append(f"| BATON online (planned order) | {base:.4f} | 1.000 |")
    L.append(f"| none (planned order) | {per('sum_none'):.4f} | {per('sum_none') / base:.3f} |")
    L.append(f"| fixed-order clairvoyant R(planned) | {per('sum_R_planned'):.4f} | {per('sum_R_planned') / base:.3f} |")
    for v, name in (("a", "(a) planned order fixed"), ("b", "(b) static peak-aware order"),
                    ("c", "(c) dynamic re-sequencing")):
        L.append(f"| {name} | {per('sum_' + v):.4f} | {per('sum_' + v) / base:.3f} |")
    L.append("")
    L.append("## Paired contrasts (ratio of sums, route-bootstrap 95% CI, 2000 draws, seed 1)\n")
    L.append("| contrast | relative to | point | CI low | CI high | breach band point | breach band CI |")
    L.append("|---|---|---|---|---|---|---|")
    rel = {"(b)-(a) vs (a)": "(a)", "(c)-(b) vs (b)": "(b)", "(c)-(a) vs (a)": "(a)",
           "(a)-BATON vs BATON": "BATON"}
    for name in ("(b)-(a) vs (a)", "(c)-(b) vs (b)", "(c)-(a) vs (a)", "(a)-BATON vs BATON"):
        pt, lo, hi = all_c[name]
        if band_c:
            bp, bl, bh = band_c[name]
            bstr = f"{bp * 100:.2f}% | [{bl * 100:.2f}%, {bh * 100:.2f}%]"
        else:
            bstr = "n/a | n/a"
        L.append(f"| {name} | {rel[name]} | {pt * 100:.2f}% | {lo * 100:.2f}% | {hi * 100:.2f}% | {bstr} |")
    L.append("")
    L.append("## Re-ordering, breaches and handoffs\n")
    L.append("| variant | breach share | handoff share | adopted re-order share | final order differs from plan | mean extra km when it differs |")
    L.append("|---|---|---|---|---|---|")
    for v in VARIANTS:
        br = sum(r[f"share_breach_{v}"] for r in rows) / n_routes
        ho = sum(r[f"share_handoff_{v}"] for r in rows) / n_routes
        ro = sum(r[f"share_reord_{v}"] for r in rows) / n_routes
        fd = sum(r[f"share_final_differs_{v}"] for r in rows) / n_routes
        nd = sum(r[f"n_differs_{v}"] for r in rows)
        dts = sum(r[f"sum_dt_{v}_on_differs"] for r in rows)
        ekm = dts / nd if nd else float("nan")
        L.append(f"| ({v}) | {br:.3f} | {ho:.3f} | {ro:.3f} | {fd:.3f} | {ekm:.3f} km |")
    L.append("")
    L.append("Shares are route averages of day shares. Breach share is the route-day share with W_k > B "
             "in the realised order.\n")
    L.append("## Share of the clairvoyant gain captured\n")
    gain_pool = sum(r["sum_gain_G0"] for r in rows)
    capb = (sum(r["sum_a"] - r["sum_b"] for r in rows)) / gain_pool
    capc = (sum(r["sum_a"] - r["sum_c"] for r in rows)) / gain_pool
    L.append(f"Clairvoyant re-sequencing gain (G-R0 quantity at c = 0.90, on these days, exact for m <= 9 and "
             f"heuristic otherwise): {gain_pool / (n_routes * N_DAYS):.4f} per route-day.")
    L.append(f"- Captured by (b) relative to (a): {capb * 100:.1f}% of the gain.")
    L.append(f"- Captured by (c) relative to (a): {capc * 100:.1f}% of the gain.")
    L.append("Captured = (cost(a) - cost(v)) / clairvoyant gain. A value above 100% is possible, since the "
             "online policy can benefit from its own decisions in ways the clairvoyant G-R0 gain does not "
             "bound; it is a ratio, not a proof of dominance.\n")
    return "\n".join(L) + "\n", {"go": go, "all": all_c, "band": band_c}


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    routes = load_routes()
    with Pool(N_WORKERS) as pool:
        rows = pool.map(_evaluate_quiet, routes, chunksize=1)
    runtime = time.time() - t0
    write_table(rows, RESULTS_DIR / "gr1_table.csv")
    summary, _ = build_summary(rows, runtime)
    (RESULTS_DIR / "gr1_summary.md").write_text(summary, encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    main()
