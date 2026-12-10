"""G-R0 go/no-go: clairvoyant value of re-sequencing a planned route (ALGORITHM_V4_RESEQ.md, sec. 3).

Conventions (judgment calls are listed in the summary):

* Position space: local index i is the customer planned at position i, so a demand draw
  belongs to the customer, and an order is a permutation of 0..m-1 giving the visit sequence.
* W_k = prefix sum of g = p - d in visit order; the breach is the first k with W_k > B.
* Fixed-order clairvoyant recourse R = min(E[f], min_{k<f} H[k]) with f the first breach
  (1-based); R = 0 without breach. H, E are the engine's per-stop prices of THAT order
  (route_cost_schedules logic, engine c_km = 0.10 via LastMileCosts()).
* total(order, day) = c * (travel(order) - travel(planned)) + R(order, day), c in $/km.
  Clairvoyant gain = R(planned) - min over orders of total >= 0.
"""
from __future__ import annotations

import csv
import itertools
import math
import time
from dataclasses import dataclass
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from ..baton.costs import LastMileCosts
from ..data import DATA_DIR, load_plans, parse_dethloff
from ..expa.paths import route_specs
from ..expd.mapping import eligible_routes
from ..fleet.ga1 import FleetRoute, fit_route, planned_clock, route_lagr, route_tables, stop_demand

CODE_DIR = Path(__file__).resolve().parents[2]
RESULTS_DIR = CODE_DIR / "results" / "reseq"

A_DEMAND = 0.3
N_DAYS = 1000
N_TRAIN = 20_000
TEST_SEED_BASE = 2026            # test days of the route at eligible-list position pos: 2026 + pos
TRAIN_SEED_BASE = 1_000_000      # BATON training days of that route: 1_000_000 + pos
C_LOW, C_HIGH = 0.10, 0.90       # $/km for extra travel (engine price; time-priced)
EXACT_MAX_M = 9
MAX_MOVES = 200
TOL = 1e-9
COSTS = LastMileCosts()
N_BOOT = 2000
BOOT_SEED = 1
GO_THRESHOLD = 0.03
BAND = (0.05, 0.50)


# ============================================================ routes and demand

@dataclass
class Route:
    inst: str
    route_id: int
    pos: int                 # position in the eligible list (seed offset)
    nodes: np.ndarray        # (m,) customer ids in planned order
    B: float                 # slack from the planned route: Q - sum dbar
    pbar: np.ndarray         # (m,) planned pickup means per position
    dbar: np.ndarray         # (m,) planned delivery means per position
    D: np.ndarray            # full integer distance matrix (depot 0)
    scale: float

    @property
    def m(self) -> int:
        return len(self.nodes)

    @property
    def Dn(self) -> np.ndarray:
        return self.D / self.scale


def load_routes() -> list[Route]:
    out: list[Route] = []
    cache: dict = {}
    for pos, (inst, rid) in enumerate(eligible_routes()):
        if inst not in cache:
            D, _, _, scale = parse_dethloff(DATA_DIR / f"{inst}.vrpspd")
            sol = load_plans(inst)
            specs = {s.route_id: s for s in route_specs(inst)}
            cache[inst] = (D, scale, sol, specs)
        D, scale, sol, specs = cache[inst]
        sp = specs[rid]
        nodes = np.array(sp.route, dtype=np.int64)
        out.append(Route(inst=inst, route_id=rid, pos=pos, nodes=nodes, B=float(sp.B),
                         pbar=np.asarray(sol["pbar"], float)[nodes],
                         dbar=np.asarray(sol["dbar"], float)[nodes],
                         D=D, scale=float(scale)))
    return out


def draw_demand(rt: Route, seed: int, n: int) -> tuple[np.ndarray, np.ndarray]:
    """One-factor lognormal demand (ga1 generator, a = 0.3, rho = 0.5), per planned position."""
    fr = FleetRoute(m=rt.m, B=rt.B, H=np.zeros(rt.m), E=np.zeros(rt.m), t=np.zeros(rt.m),
                    pbar=rt.pbar, dbar=rt.dbar)
    rng = np.random.default_rng(seed)
    Zp = rng.standard_normal(n)
    Zd = rng.standard_normal(n)
    ep = rng.standard_normal((n, rt.m))
    ed = rng.standard_normal((n, rt.m))
    return stop_demand(fr, A_DEMAND, Zp, Zd, ep, ed)


# ============================================================ order geometry and recourse

def geometry(nodes: np.ndarray, O: np.ndarray, Dn: np.ndarray):
    """Vectorised route_cost_schedules for orders O (..., m) of local indices.

    Returns travel (...,) km depot -> stops -> depot; H, E (..., m) with the engine's prices.
    rem[k] = km from stop k (0-based) to the depot, exactly as route_cost_schedules.
    """
    m = O.shape[-1]
    seq = nodes[O]
    nxt = np.concatenate([seq[..., 1:], np.zeros(seq.shape[:-1] + (1,), dtype=seq.dtype)], axis=-1)
    leg = Dn[seq, nxt]
    rem = np.cumsum(leg[..., ::-1], axis=-1)[..., ::-1]
    travel = Dn[0, seq[..., 0]] + rem[..., 0]
    H = COSTS.handoff_cost(rem)
    n_down = np.arange(m)[::-1]                     # m - 1 - k downstream customers
    E = COSTS.emergency_cost(rem, n_down)
    return travel, H, E


def recourse(W: np.ndarray, B: float, H: np.ndarray, E: np.ndarray) -> np.ndarray:
    """Fixed-order clairvoyant recourse R for prefix loads W (..., m) in visit order."""
    breach = W > B
    any_b = breach.any(axis=-1)
    f0 = breach.argmax(axis=-1)                     # 0-based index of the first breach
    cum = np.minimum.accumulate(H, axis=-1)
    PM = np.concatenate([np.full(H.shape[:-1] + (1,), np.inf), cum[..., :-1]], axis=-1)
    e_f = np.take_along_axis(E, f0[..., None], axis=-1)[..., 0]
    pm_f = np.take_along_axis(PM, f0[..., None], axis=-1)[..., 0]
    return np.where(any_b, np.minimum(e_f, pm_f), 0.0)


def eval_orders(rt: Route, g: np.ndarray, O: np.ndarray):
    """g (A, m) day demands, O (A, K, m) orders. Returns travel (A, K), R (A, K), maxW (A, K)."""
    A = g.shape[0]
    travel, H, E = geometry(rt.nodes, O, rt.Dn)
    Wg = np.cumsum(g[np.arange(A)[:, None, None], O], axis=-1)
    return travel, recourse(Wg, rt.B, H, E), Wg.max(axis=-1)


# ============================================================ min-peak rules

def rule_asc(g: np.ndarray) -> np.ndarray:
    """All stops by ascending g = p - d (exact for min max_k W_k; exchange argument)."""
    return np.argsort(g, kind="stable")


def rule_brief(p: np.ndarray, d: np.ndarray) -> np.ndarray:
    """Brief/design rule: p <= d by increasing p, then p > d by decreasing d."""
    idx = np.arange(len(p))
    g0 = idx[p <= d]
    g1 = idx[p > d]
    g0 = g0[np.argsort(p[g0], kind="stable")]
    g1 = g1[np.argsort(-d[g1], kind="stable")]
    return np.concatenate([g0, g1])


def rule_variant(p: np.ndarray, d: np.ndarray, first: str, second: str) -> np.ndarray:
    """Variants of the brief rule; first/second in {'p', 'g', 'dsub', 'dminus'} -> sort keys:
    'p' increasing p; 'g' increasing g; 'dsub' decreasing d; 'dminus' decreasing d - p."""
    idx = np.arange(len(p))
    g = p - d

    def order(sub, key):
        if key == "p":
            return sub[np.argsort(p[sub], kind="stable")]
        if key == "g":
            return sub[np.argsort(g[sub], kind="stable")]
        if key == "dsub":
            return sub[np.argsort(-d[sub], kind="stable")]
        if key == "dminus":
            return sub[np.argsort(-(d - p)[sub], kind="stable")]
        raise ValueError(key)

    return np.concatenate([order(idx[p <= d], first), order(idx[p > d], second)])


MINPEAK_RULES = {
    "brief (g<=0: +p; g>0: -d)": lambda p, d: rule_brief(p, d),
    "variant (g<=0: +p; g>0: -(d-p))": lambda p, d: rule_variant(p, d, "p", "dminus"),
    "variant (g<=0: +g; g>0: -d)": lambda p, d: rule_variant(p, d, "g", "dsub"),
    "variant (g<=0: +p; g>0: +p)": lambda p, d: rule_variant(p, d, "p", "p"),
    "ascending g (all stops)": lambda p, d: np.argsort(p - d, kind="stable"),
}


def max_prefix(g: np.ndarray, order: np.ndarray) -> float:
    return float(np.cumsum(g[order]).max())


def verify_minpeak(n_inst: int = 2000, m_max: int = 7, seed: int = 20261210) -> dict:
    """Brute-force check of each rule against min over all orders of max_k W_k (k = 1..m).

    Half the instances use continuous demands (U(0, 10)), half integer demands (0..9).
    Returns, per rule and demand type, the number of instances where the rule attains the
    brute-force minimum, plus the first counterexample found.
    """
    rng = np.random.default_rng(seed)
    res = {name: {"continuous": [0, 0], "integer": [0, 0], "counterexample": None}
           for name in MINPEAK_RULES}
    for t in range(n_inst):
        kind = "continuous" if t % 2 == 0 else "integer"
        m = int(rng.integers(2, m_max + 1))
        if kind == "continuous":
            p = rng.uniform(0.0, 10.0, m)
            d = rng.uniform(0.0, 10.0, m)
        else:
            p = rng.integers(0, 10, m).astype(float)
            d = rng.integers(0, 10, m).astype(float)
        g = p - d
        perms = np.array(list(itertools.permutations(range(m))))
        best = np.cumsum(g[perms], axis=1).max(axis=1).min()
        for name, rule in MINPEAK_RULES.items():
            order = rule(p, d)
            val = max_prefix(g, order)
            res[name][kind][1] += 1
            if val <= best + TOL:
                res[name][kind][0] += 1
            elif res[name]["counterexample"] is None:
                res[name]["counterexample"] = {
                    "p": np.round(p, 4).tolist(), "d": np.round(d, 4).tolist(),
                    "rule_order": order.tolist(), "rule_max_W": round(val, 4),
                    "brute_min_max_W": round(float(best), 4)}
    return res


# ============================================================ order search

def neighbour_maps(m: int) -> np.ndarray:
    """Or-opt (move one stop to another slot) and 2-opt (reverse a segment) index maps,
    sorted lexicographically (deterministic first-improvement order)."""
    base = list(range(m))
    maps = set()
    for i in range(m):
        for j in range(m):
            if i == j:
                continue
            q = base.copy()
            x = q.pop(i)
            q.insert(j, x)
            maps.add(tuple(q))
    for i in range(m):
        for j in range(i + 1, m):
            maps.add(tuple(base[:i] + base[i:j + 1][::-1] + base[j + 1:]))
    maps.discard(tuple(base))
    return np.array(sorted(maps), dtype=np.int64)


def local_search(rt: Route, g: np.ndarray, travel0: float, c: float, start: np.ndarray,
                 M: np.ndarray):
    """Vectorised over days: first-improvement on total(order, day) in the fixed neighbour
    order, until no improving move or MAX_MOVES per day. Returns orders, totals, moves."""
    N = g.shape[0]
    cur = start.copy()
    tr, R, _ = eval_orders(rt, g, cur[:, None, :])
    tot = c * (tr[:, 0] - travel0) + R[:, 0]
    moves = np.zeros(N, dtype=int)
    active = np.ones(N, dtype=bool)
    while active.any():
        idx = np.flatnonzero(active)
        O = cur[idx][:, M]
        tr_n, R_n, _ = eval_orders(rt, g[idx], O)
        tot_n = c * (tr_n - travel0) + R_n
        imp = tot_n < tot[idx, None] - TOL
        any_imp = imp.any(axis=1) & (moves[idx] < MAX_MOVES)
        first = imp.argmax(axis=1)
        sel = idx[any_imp]
        k = first[any_imp]
        cur[sel] = O[any_imp, k]
        tot[sel] = tot_n[any_imp, k]
        moves[sel] += 1
        active[idx[~any_imp]] = False
    return cur, tot, moves


def heuristic_search(rt: Route, g: np.ndarray, travel0: float, c: float, R_plan: np.ndarray,
                     M: np.ndarray) -> dict:
    """Min over {planned, LS(planned), LS(min-peak)} of total at price c (exact upper estimate
    of the minimum). Returns tot (N,), travel delta (N,), order (N, m), capped-day count."""
    N, m = g.shape
    ident = np.tile(np.arange(m), (N, 1))
    asc = np.argsort(g, axis=1, kind="stable")       # ascending-g min-peak order per day
    best_tot = R_plan.copy()
    best_ord = ident.copy()
    best_dt = np.zeros(N)
    capped = 0
    for start in (ident, asc):
        cur, tot, moves = local_search(rt, g, travel0, c, start, M)
        capped += int((moves >= MAX_MOVES).sum())
        tr, _, _ = eval_orders(rt, g, cur[:, None, :])
        better = tot < best_tot - TOL
        best_tot = np.where(better, tot, best_tot)
        best_ord[better] = cur[better]
        best_dt = np.where(better, tr[:, 0] - travel0, best_dt)
    return {"tot": best_tot, "dt": best_dt, "order": best_ord, "capped": capped}


def exact_search(rt: Route, g: np.ndarray, travel0: float, costs=(0.0, C_LOW, C_HIGH),
                 block: int = 512) -> dict:
    """Brute force over all m! orders for every day (m <= EXACT_MAX_M)."""
    N, m = g.shape
    perms = np.array(list(itertools.permutations(range(m))), dtype=np.int64)
    travel_p, H_p, E_p = geometry(rt.nodes, perms, rt.Dn)
    best = {c: (np.full(N, np.inf), np.zeros(N, dtype=np.int64)) for c in costs}
    best_maxW = np.full(N, np.inf)
    ar = np.arange(N)
    for s in range(0, len(perms), block):
        pb = perms[s:s + block]
        b = len(pb)
        Wg = np.cumsum(g[:, pb], axis=-1)
        Hb = np.broadcast_to(H_p[s:s + b][None], (N, b, m))
        Eb = np.broadcast_to(E_p[s:s + b][None], (N, b, m))
        R = recourse(Wg, rt.B, Hb, Eb)
        tr = travel_p[s:s + b][None]
        for c in costs:
            tot = c * (tr - travel0) + R
            j = tot.argmin(axis=1)
            v = tot[ar, j]
            cur_v, cur_i = best[c]
            better = v < cur_v - TOL
            cur_v[better] = v[better]
            cur_i[better] = s + j[better]
        mw = Wg.max(axis=-1)
        j = mw.argmin(axis=1)
        v = mw[ar, j]
        better = v < best_maxW - TOL
        best_maxW[better] = v[better]
    out = {"maxW_min": best_maxW}
    for c in costs:
        tot, idx = best[c]
        out[c] = {"tot": tot, "dt": travel_p[idx] - travel0, "order": perms[idx]}
    return out


# ============================================================ per-route evaluation

def planned_quantities(rt: Route, g: np.ndarray):
    ident = np.arange(rt.m)[None, :]
    travel_id, H_id, E_id = geometry(rt.nodes, ident, rt.Dn)
    travel0 = float(travel_id[0])
    W = np.cumsum(g, axis=1)
    breach = W > rt.B
    any_b = breach.any(axis=1)
    f0 = breach.argmax(axis=1)
    R_plan = recourse(W, rt.B, np.broadcast_to(H_id, W.shape), np.broadcast_to(E_id, W.shape))
    none_cost = np.where(any_b, E_id[0][f0], 0.0)
    return travel0, H_id[0], E_id[0], R_plan, none_cost, any_b


def baton_online(rt: Route, H: np.ndarray, E: np.ndarray, g_test: np.ndarray, pos: int):
    """BATON online cost (lam = 0, unlimited vehicles) with the planned order, as in ga1."""
    t = planned_clock(rt.D, rt.scale, rt.nodes)
    fr = FleetRoute(m=rt.m, B=rt.B, H=H, E=E, t=t, pbar=rt.pbar, dbar=rt.dbar,
                    inst=rt.inst, route_id=rt.route_id)
    g_train = draw_demand_g(rt, TRAIN_SEED_BASE + pos, N_TRAIN)
    tab = route_tables(fr, g_train, g_test, np.array([0.0]))
    cost, _ = route_lagr(fr, np.cumsum(g_test, axis=1), tab, np.array([0.0]))
    return cost[0]


def draw_demand_g(rt: Route, seed: int, n: int) -> np.ndarray:
    p, d = draw_demand(rt, seed, n)
    return p - d


def evaluate_route(rt: Route, verbose=print) -> dict:
    t0 = time.time()
    p, d = draw_demand(rt, TEST_SEED_BASE + rt.pos, N_DAYS)
    g = p - d
    travel0, H_id, E_id, R_plan, none_cost, any_b = planned_quantities(rt, g)
    M = neighbour_maps(rt.m)
    exact = rt.m <= EXACT_MAX_M

    baton = baton_online(rt, H_id, E_id, g, rt.pos)

    if exact:
        ex = exact_search(rt, g, travel0)
        best = {c: ex[c] for c in (0.0, C_LOW, C_HIGH)}
        maxW_min = ex["maxW_min"]
        method = "exact"
        capped = 0
    else:
        best = {}
        capped = 0
        for c in (0.0, C_LOW, C_HIGH):
            hs = heuristic_search(rt, g, travel0, c, R_plan, M)
            best[c] = {"tot": hs["tot"], "dt": hs["dt"], "order": hs["order"]}
            capped += hs["capped"]
        maxW_min = None
        method = "heuristic"

    # heuristic run for every route (agreement check and robustness row)
    heur = {}
    if exact:
        for c in (C_LOW, C_HIGH):
            hs = heuristic_search(rt, g, travel0, c, R_plan, M)
            heur[c] = hs["tot"]
        agree = {c: float(np.mean(np.abs(heur[c] - best[c]["tot"]) <= TOL)) for c in (C_LOW, C_HIGH)}
    else:
        hs = {c: best[c]["tot"] for c in (C_LOW, C_HIGH)}
        heur = hs
        agree = {C_LOW: None, C_HIGH: None}

    gain10 = R_plan - best[C_LOW]["tot"]
    gain90 = R_plan - best[C_HIGH]["tot"]
    ub = R_plan - best[0.0]["tot"]
    gain90_heur = R_plan - heur[C_HIGH]
    gain10_heur = R_plan - heur[C_LOW]

    # min-peak order (verified rule, ascending g) and the brief rule
    asc = np.argsort(g, axis=1, kind="stable")
    maxW_asc = np.cumsum(g[np.arange(N_DAYS)[:, None], asc], axis=1).max(axis=1)
    if exact:
        maxW_any = maxW_min
    else:
        maxW_any = maxW_asc
    breach_days = any_b
    nb = int(breach_days.sum())
    avoid_any = (maxW_any <= rt.B) & breach_days
    avoid_minpeak = (maxW_asc <= rt.B) & breach_days

    order90 = best[C_HIGH]["order"]
    ident = np.arange(rt.m)
    differs90 = (order90 != ident[None, :]).any(axis=1)
    dt90 = best[C_HIGH]["dt"]

    row = {
        "inst": rt.inst, "route_id": rt.route_id, "pos": rt.pos, "m": rt.m,
        "B": rt.B, "travel_planned_km": travel0,
        "n_days": N_DAYS, "breach_rate": float(any_b.mean()), "n_breach_days": nb,
        "mean_R_planned": float(R_plan.mean()),
        "mean_none_cost": float(none_cost.mean()),
        "mean_baton_online": float(baton.mean()),
        "mean_baton_minus_R_planned": float((baton - R_plan).mean()),
        "search": method,
        "mean_gain_c010": float(gain10.mean()),
        "mean_gain_c090": float(gain90.mean()),
        "mean_gain_c090_heuristic": float(gain90_heur.mean()),
        "mean_gain_c010_heuristic": float(gain10_heur.mean()),
        "mean_UB_gain": float(ub.mean()),
        "agree_c010": agree[C_LOW], "agree_c090": agree[C_HIGH],
        "share_breach_avoidable_any": float(avoid_any.sum() / nb) if nb else None,
        "share_breach_avoided_minpeak": float(avoid_minpeak.sum() / nb) if nb else None,
        "frac_days_reseq_c090": float(differs90.mean()),
        "mean_extra_km_c090_when_differs": float(dt90[differs90].mean()) if differs90.any() else None,
        "capped_days_heuristic": capped,
        "sum_R_planned": float(R_plan.sum()), "sum_none": float(none_cost.sum()),
        "sum_baton": float(baton.sum()), "sum_gain_c010": float(gain10.sum()),
        "sum_gain_c090": float(gain90.sum()), "sum_UB": float(ub.sum()),
        "runtime_s": time.time() - t0,
    }
    verbose(f"  {rt.inst} r{rt.route_id} m={rt.m} breach={row['breach_rate']:.3f} "
            f"R={row['mean_R_planned']:.3f} baton={row['mean_baton_online']:.3f} "
            f"gain90={row['mean_gain_c090']:.4f} ({method}) t={row['runtime_s']:.1f}s")
    return row


# ============================================================ pooling

def ratio_of_sums(rows: list[dict], num: str, den: str = "sum_baton") -> float:
    d = sum(r[den] for r in rows)
    return sum(r[num] for r in rows) / d if d else float("nan")


def bootstrap_ratio(rows: list[dict], num: str, den: str = "sum_baton") -> tuple[float, float]:
    rng = np.random.default_rng(BOOT_SEED)
    n = len(rows)
    nums = np.array([r[num] for r in rows])
    dens = np.array([r[den] for r in rows])
    draws = np.empty(N_BOOT)
    for b in range(N_BOOT):
        pick = rng.integers(0, n, n)
        draws[b] = nums[pick].sum() / dens[pick].sum()
    return float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))


def write_table(rows: list[dict], path: Path) -> None:
    keys = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if r[k] is None else (f"{r[k]:.6g}" if isinstance(r[k], float) else r[k]))
                        for k in keys})


N_PROCS = 3          # 3 workers + main process = 4 processes


def _evaluate_quiet(rt: Route) -> dict:
    return evaluate_route(rt, verbose=lambda msg: None)


def main(argv=None) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    log_path = RESULTS_DIR / "gr0.log"
    logf = log_path.open("w", encoding="utf-8")

    def log(msg: str) -> None:
        print(msg, flush=True)
        logf.write(msg + "\n")
        logf.flush()

    t_all = time.time()
    log("min-peak rule verification (brute force, 2000 instances, m in 2..7)")
    ver = verify_minpeak()
    for name, v in ver.items():
        log(f"  {name}: continuous {v['continuous'][0]}/{v['continuous'][1]}, "
            f"integer {v['integer'][0]}/{v['integer'][1]}; counterexample {v['counterexample']}")

    routes = load_routes()
    log(f"routes: {len(routes)}  (m range {min(r.m for r in routes)}..{max(r.m for r in routes)})")
    with Pool(N_PROCS) as pool:
        rows = pool.map(_evaluate_quiet, routes, chunksize=1)
    for r in rows:
        log(f"  {r['inst']} r{r['route_id']} m={r['m']} breach={r['breach_rate']:.3f} "
            f"R={r['mean_R_planned']:.3f} baton={r['mean_baton_online']:.3f} "
            f"gain90={r['mean_gain_c090']:.4f} ({r['search']}) t={r['runtime_s']:.1f}s")
    write_table(rows, RESULTS_DIR / "gr0_table.csv")
    summary = build_summary(rows, ver, time.time() - t_all)
    (RESULTS_DIR / "gr0_summary.md").write_text(summary, encoding="utf-8")
    log(f"done in {time.time() - t_all:.1f}s")
    logf.close()


def build_summary(rows: list[dict], ver: dict, runtime: float) -> str:
    L = []
    pooled = lambda rs, key: ratio_of_sums(rs, key)
    all_rows = rows
    band_rows = [r for r in rows if BAND[0] <= r["breach_rate"] <= BAND[1]]
    lo90, hi90 = bootstrap_ratio(all_rows, "sum_gain_c090")
    lo10, hi10 = bootstrap_ratio(all_rows, "sum_gain_c010")
    loU, hiU = bootstrap_ratio(all_rows, "sum_UB")
    r90 = pooled(all_rows, "sum_gain_c090")
    r10 = pooled(all_rows, "sum_gain_c010")
    rU = pooled(all_rows, "sum_UB")
    verdict = "DROP" if r90 < GO_THRESHOLD else "GO"
    m_exact = [r for r in rows if r["m"] <= EXACT_MAX_M]
    L.append("# G-R0: clairvoyant value of re-sequencing (ALGORITHM_V4_RESEQ.md, sec. 3)\n")
    L.append(f"Routes: {len(rows)} eligible routes, {N_DAYS} days each, one-factor lognormal demand "
             f"(a = {A_DEMAND}, rho = 0.5, test seed 2026 + position). Runtime {runtime / 60:.1f} min.\n")
    L.append("## Verdict\n")
    L.append(f"- Pooled gain(c = 0.90) / mean BATON online cost = **{r90 * 100:.2f}%** "
             f"(bootstrap 95% CI over routes [{lo90 * 100:.2f}%, {hi90 * 100:.2f}%]).")
    L.append(f"- **{verdict}** (threshold 3%).")
    if band_rows:
        rb90 = pooled(band_rows, "sum_gain_c090")
        lb, hb = bootstrap_ratio(band_rows, "sum_gain_c090")
        L.append(f"- Restricted to routes with breach rate in [5%, 50%] ({len(band_rows)} routes): "
                 f"gain(c = 0.90) / BATON = {rb90 * 100:.2f}% (CI [{lb * 100:.2f}%, {hb * 100:.2f}%]), "
                 f"{'below' if rb90 < GO_THRESHOLD else 'above'} the 3% threshold.")
    else:
        L.append("- No routes in the breach band [5%, 50%].")
    L.append(f"- gain(c = 0.10) / BATON = {r10 * 100:.2f}% (CI [{lo10 * 100:.2f}%, {hi10 * 100:.2f}%]).")
    L.append(f"- UB (ignores travel) / BATON = {rU * 100:.2f}% (CI [{loU * 100:.2f}%, {hiU * 100:.2f}%]).")
    r90h = pooled(all_rows, "sum_gain_c090")  # exact where m <= 9, heuristic otherwise
    L.append("- The gains use exact search for m <= 9 and the heuristic (lower estimate) otherwise; "
             "a heuristic-only version is in the table column `mean_gain_c090_heuristic`.\n")

    L.append("## Min-peak rule verification (brute force)\n")
    L.append("Objective: min over orders of max_k W_k (k = 1..m, W_k prefix sums of g = p - d). "
             "2000 random instances, m in 2..7, half continuous U(0,10), half integer 0..9.\n")
    L.append("| rule | continuous exact | integer exact |")
    L.append("|---|---|---|")
    for name, v in ver.items():
        L.append(f"| {name} | {v['continuous'][0]}/{v['continuous'][1]} | "
                 f"{v['integer'][0]}/{v['integer'][1]} |")
    L.append("")
    for name, v in ver.items():
        if v["counterexample"]:
            L.append(f"- First counterexample for `{name}`: {v['counterexample']}")
    L.append("")
    L.append("The brief's rule is not exact. Exchange argument: for adjacent stops with steps a before b "
             "and a > b, swapping them changes only the middle prefix (S + a becomes S + b < S + a), so "
             "the maximum never rises; sorting by ascending g = p - d is therefore optimal. The failing "
             "piece of the brief's rule is its first group key: the p <= d stops must be sorted by "
             "increasing g, not increasing p. The second group (g > 0) can be in any order once all "
             "negative steps come first, because the peak is then the final prefix sum. The ascending-g "
             "order is used as the min-peak order in the search.\n")

    L.append("## Per route and pooled means (per day)\n")
    L.append("Columns: R = fixed-order clairvoyant recourse of the planned order; none = no-recourse "
             "cost; BATON = online BATON cost (lam = 0); gain = clairvoyant re-sequencing gain "
             "(exact for m <= 9, else heuristic). Full per-route numbers: `gr0_table.csv`.\n")
    L.append("| inst | route | m | breach | R | none | BATON | gain c=0.10 | gain c=0.90 | UB | search |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        L.append(f"| {r['inst']} | {r['route_id']} | {r['m']} | {r['breach_rate']:.3f} | "
                 f"{r['mean_R_planned']:.4f} | {r['mean_none_cost']:.4f} | {r['mean_baton_online']:.4f} | "
                 f"{r['mean_gain_c010']:.5f} | {r['mean_gain_c090']:.5f} | {r['mean_UB_gain']:.5f} | "
                 f"{r['search']} |")
    n = len(rows)
    L.append("")
    L.append(f"Pooled mean over routes (unweighted): R {np.mean([r['mean_R_planned'] for r in rows]):.4f}, "
             f"none {np.mean([r['mean_none_cost'] for r in rows]):.4f}, "
             f"BATON {np.mean([r['mean_baton_online'] for r in rows]):.4f}, "
             f"gain c=0.10 {np.mean([r['mean_gain_c010'] for r in rows]):.5f}, "
             f"gain c=0.90 {np.mean([r['mean_gain_c090'] for r in rows]):.5f}, "
             f"UB {np.mean([r['mean_UB_gain'] for r in rows]):.5f}. Routes: {n}.\n")
    L.append("Context: mean BATON minus fixed-order clairvoyant R (the value of information plus "
             f"the handoff gap): {np.mean([r['mean_baton_minus_R_planned'] for r in rows]):.4f} per day.\n")

    L.append("## Breach days and the min-peak order\n")
    tot_breach = sum(r["n_breach_days"] for r in rows)
    def weighted(key):
        num = sum((r[key] or 0.0) * r["n_breach_days"] for r in rows if r[key] is not None)
        return num / tot_breach if tot_breach else float("nan")
    L.append(f"- Planned breach days: {tot_breach} of {n * N_DAYS} route-days "
             f"({100 * tot_breach / (n * N_DAYS):.2f}%).")
    L.append(f"- Share of breach days on which some order avoids the breach entirely "
             f"(exact for m <= 9; ascending-g order otherwise): {100 * weighted('share_breach_avoidable_any'):.1f}%.")
    L.append(f"- Share of breach days on which the min-peak (ascending-g) order avoids it: "
             f"{100 * weighted('share_breach_avoided_minpeak'):.1f}%.")
    L.append(f"- Mean extra km of the c = 0.90 chosen order on days where it differs from the planned "
             f"order (route average of per-route means): "
             f"{np.nanmean([r['mean_extra_km_c090_when_differs'] for r in rows if r['mean_extra_km_c090_when_differs'] is not None]):.4f} km.")
    L.append(f"- Share of route-days where the c = 0.90 chosen order differs from the planned one: "
             f"{100 * np.mean([r['frac_days_reseq_c090'] for r in rows]):.2f}%.\n")

    L.append("## Exact vs heuristic (m <= 9)\n")
    if m_exact:
        for r in m_exact:
            L.append(f"- inst {r['inst']} route {r['route_id']} (m = {r['m']}): heuristic equals exact on "
                     f"{100 * r['agree_c010']:.1f}% of days at c = 0.10 and {100 * r['agree_c090']:.1f}% at c = 0.90.")
    else:
        L.append("- No route with m <= 9.")
    L.append(f"- Heuristic capped (200-move) day counts: {sum(r['capped_days_heuristic'] for r in rows)}.\n")

    L.append("## Judgment calls\n")
    L.append("- Breach convention for re-sequenced orders: the first k (in the order in question) with "
             "W_k > B; B is the planned route's slack (order-independent).")
    L.append("- H and E are recomputed per order with the engine prices (LastMileCosts(), c_km = 0.10), "
             "as route_cost_schedules does for the order; the price c only prices extra travel. So the "
             "c = 0.90 case prices travel at the time-priced rate but keeps the engine's recourse prices.")
    L.append("- Gain is measured against the fixed-order clairvoyant R(planned), so it is a clairvoyant "
             "value of re-sequencing, not an online policy.")
    L.append("- Heuristic: candidates are the planned order and the ascending-g order, each improved by "
             "first-improvement or-opt/2-opt on total(order, day), with a 200-move cap; the min over these "
             "is a lower estimate of the clairvoyant gain. Each route uses a single demand draw (no "
             "common factors across routes).")
    L.append("- The UB ignores travel, so it is an upper bound on the gain only if no order is shorter "
             "than the planned order; a shorter order would make the c > 0 gain exceed the UB. This was "
             "not checked separately.")
    L.append("- BATON online cost: ga1 fit_route at lam = 0 on 20,000 training days (seed 1,000,000 + "
             "position), evaluated on the 1000 test days with the planned order.")
    L.append("- Bootstrap resamples routes with replacement (2000 draws, seed 1); ratios are ratios of sums.")
    L.append("- Routes with m >= 10 use the heuristic for the UB as well; labelled in the `search` column "
             "(the UB column is heuristic whenever search = heuristic).")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
