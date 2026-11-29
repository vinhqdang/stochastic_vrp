"""In-model numerical check of TEMPO Theorem 1 (revision 1).

Usage (from svrpspd_wdro/):
    python scripts/tempo_r1_theory.py [n_days=2000] [workers=2]
        [n_dethloff=8] [n_salhinagy=4] [n_city=4]
        [inst=Dethloff/CON3-0,City/HANOI-100-1] [out=<csv path>]

Per instance and route r (one PolicyLibrary per instance, seed 1, as in
scripts/tempo_pool_eval.py):

1. ell_r: Lipschitz constant of the action values in the pickup scale over
   the library grid. Q_a(k,W,c) = U_a(k+1,W), Q_a(k,W,r) = R[k-1] +
   U_a(k+1,0), Q_a(k,W,h) = H[k-1], for k = 1..m-1, W on the a = 1 load
   grid, a in A_GRID; ell_r = max over pairs a != a' of |Q_a - Q_a'| /
   |a - a'|.
2. In-model Monte Carlo at true a in {0.8, 1.0, 1.3}: single-factor gamma
   pickups (mean a pbar, CV 0.3) and deliveries (mean dbar, CV 0.3). Rule L
   is the per-route posterior mean of a under a N(0, 0.3^2) prior on log a
   (grid BG, pooling.loglik), quantised, then greedy with the same tie rules
   as pooling.simulate_policy. Per decision stop we record e_k = a_hat - a
   and Delta_k (second smallest minus smallest of Q_a(k, W, .) at the true
   a). J(pi_a) = U_a(1, 0) of the library policy; regret = mean cost of L
   minus J(pi_a), with a normal 95% interval from the per-day costs.
3. f_hat = max over t in the empirical quantiles of Delta (levels 0.05 to
   1.00) of F_hat(t)/t, pooled over days and decision stops of the route
   and true a. f_hat_err is the standard deviation of f_hat over 200 day
   bootstrap replicates. f_hat_nz is the same statistic restricted to the
   decision stops with |e_k| > 0 (the conditional check).
4. bound = 4 ell^2 f_hat sum_e2, where sum_e2 is the mean over days of
   sum_k e_k^2.

Output: results/tempo_pool/theory_check.csv (one row per instance, route and
true a) and a printed summary (median of bound / regret over rows with
regret > 0).
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
import sys
import csv
import math
import time
import zlib
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

_W = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_W))
from ev.fleet import A_GRID, CV, FleetPlan, PolicyLibrary, parse_instance, quantize_a  # noqa: E402
from ev.pooling import BG, gauss, loglik, post_mean  # noqa: E402

SEED = 20261129
OUT = _W / "results" / "tempo_pool" / "theory_check.csv"
TRUE_A = (0.8, 1.0, 1.3)
PRIOR_SD = 0.3          # prior sd of log a in the posterior-mean rule
BOOT_F = 200            # day bootstrap replicates for f_hat_err
LEVELS = np.linspace(0.05, 1.0, 96)
FAMILIES = [("Dethloff", "n_dethloff", 8), ("SalhiNagy", "n_salhinagy", 4),
            ("City", "n_city", 4)]
COLS = ["instance", "family", "route", "a_true", "ell", "f_hat", "f_hat_err",
        "sum_e2", "bound", "regret", "regret_lo", "regret_hi", "J_pi", "n_days",
        "f_hat_nz"]


# ============================================================
# Helpers
# ============================================================


def f_hat_of(D):
    """max_t F(t)/t over t = empirical quantiles of D at LEVELS (t > 0)."""
    D = np.sort(np.asarray(D, dtype=float))
    n = D.size
    if n == 0:
        return float("nan")
    t = np.quantile(D, LEVELS)
    F = np.searchsorted(D, t, side="right") / n
    ok = t > 0
    if not ok.any():
        return float("nan")
    return float(np.max(F[ok] / t[ok]))


def route_ell(lib: PolicyLibrary, r: int) -> float:
    """Lipschitz constant of Q_a in a over the a = 1 load grid (see module doc)."""
    rt = lib.fleet.routes[r]
    m = rt.m
    if m < 2:
        return 0.0
    grid = lib.get(r, 1.0).rv.grid
    A = np.array(A_GRID, dtype=float)
    Kn = m - 1
    C = np.empty((len(A), Kn, grid.size))
    Rs = np.empty((len(A), Kn))
    for i, a in enumerate(A_GRID):
        rv = lib.get(r, a).rv
        for k in range(1, m):
            C[i, k - 1] = [rv.U(k + 1, w) for w in grid]
            Rs[i, k - 1] = rt.R[k - 1] + rv.U(k + 1, 0.0)
    dA = np.abs(A[:, None] - A[None, :])
    np.fill_diagonal(dA, np.inf)            # diagonal pairs are excluded
    ell_c = (np.abs(C[:, None] - C[None, :]) / dA[:, :, None, None]).max()
    ell_r = (np.abs(Rs[:, None] - Rs[None, :]) / dA[:, :, None]).max()
    return float(max(ell_c, ell_r))


def simulate_route(lib: PolicyLibrary, r: int, a_true: float, n_days: int, seed_seq):
    """In-model Monte Carlo of rule L on route r at true scale a_true.

    Returns dict with per-day costs, per-day sum of e_k^2, per-day arrays of
    e_k and Delta_k over decision stops, and J(pi_a)."""
    fl = lib.fleet
    rt = fl.routes[r]
    m = rt.m
    rng = np.random.default_rng(seed_seq)
    lprior = np.log(gauss(BG, PRIOR_SD) + 1e-300)
    shape = 1.0 / CV ** 2
    shape_d = 1.0 / 0.3 ** 2
    rv_true = lib.get(r, a_true).rv
    J = rv_true.U(1, 0.0)
    pbar = np.asarray(rt.pbar, dtype=float)
    dbar = np.asarray(rt.dbar, dtype=float)
    cost = np.empty(n_days)
    sum_e2 = np.empty(n_days)
    e_days, D_days = [], []
    for d in range(n_days):
        pk = np.where(a_true * pbar > 0,
                      rng.gamma(shape, np.maximum(a_true * pbar, 1e-300) / shape, m), 0.0)
        dk = np.where(dbar > 0,
                      rng.gamma(shape_d, np.maximum(dbar, 1e-300) / shape_d, m), 0.0)
        lam = lprior.copy()
        W = 0.0
        c = 0.0
        e_day, D_day = [], []
        for k in range(1, m + 1):
            p, dem = float(pk[k - 1]), float(dk[k - 1])
            if pbar[k - 1] > 0:
                lam = lam + loglik(p, float(pbar[k - 1]))
            W += p - dem
            if W > rt.B:
                c += float(rt.E[k - 1])
                break
            if k == m:
                break
            a_hat = quantize_a(post_mean(lam))
            e_day.append(a_hat - a_true)
            # Delta_k at the true a (after observing stop k)
            cont_t = rv_true.U(k + 1, W)
            rest_t = float(rt.R[k - 1]) + rv_true.U(k + 1, 0.0)
            ho_t = float(rt.H[k - 1])
            q = sorted([cont_t, rest_t, ho_t])
            D_day.append(q[1] - q[0])
            # plug-in action: same tie rules as pooling.simulate_policy
            rv = lib.get(r, a_hat).rv
            cont = rv.U(k + 1, W)
            rest = float(rt.R[k - 1]) + rv.U(k + 1, 0.0)
            ho = float(rt.H[k - 1])
            if ho < cont and ho <= rest:
                c += ho
                break
            if rest < cont:
                c += float(rt.R[k - 1])
                W = 0.0
        cost[d] = c
        e_arr = np.asarray(e_day, dtype=float)
        sum_e2[d] = float((e_arr ** 2).sum())
        e_days.append(e_arr)
        D_days.append(np.asarray(D_day, dtype=float))
    return {"cost": cost, "sum_e2": sum_e2, "e": e_days, "D": D_days, "J": J}


def job(fam, path, n_days):
    """All routes of one instance. Returns (rows, seconds)."""
    t0 = time.time()
    path = Path(path)
    stem = path.stem
    fl = FleetPlan.from_instance(path)
    lib = PolicyLibrary(fl, seed=1)
    rows = []
    for r in range(len(fl.routes)):
        ell = route_ell(lib, r)
        for a_true in TRUE_A:
            ss = np.random.SeedSequence([SEED, zlib.crc32(stem.encode()), r,
                                         int(round(a_true * 10))])
            res = simulate_route(lib, r, a_true, n_days, ss)
            D_all = np.concatenate(res["D"])
            f_hat = f_hat_of(D_all)
            # check: only decision stops with a nonzero rounded error
            D_nz = np.concatenate([D[np.abs(e) > 0] for D, e in zip(res["D"], res["e"])])
            f_nz = f_hat_of(D_nz)
            # day bootstrap for f_hat_err
            rng_b = np.random.default_rng(ss.spawn(1)[0])
            boots = []
            for _ in range(BOOT_F):
                idx = rng_b.integers(0, n_days, n_days)
                boots.append(f_hat_of(np.concatenate([res["D"][i] for i in idx])))
            f_err = float(np.nanstd(boots, ddof=1))
            sum_e2 = float(res["sum_e2"].mean())
            bound = 4.0 * ell ** 2 * f_hat * sum_e2
            cost = res["cost"]
            J = res["J"]
            se = float(cost.std(ddof=1) / math.sqrt(n_days))
            reg = float(cost.mean() - J)
            rows.append({"instance": stem, "family": fam, "route": r,
                         "a_true": a_true, "ell": ell, "f_hat": f_hat,
                         "f_hat_err": f_err, "sum_e2": sum_e2, "bound": bound,
                         "regret": reg, "regret_lo": reg - 1.96 * se,
                         "regret_hi": reg + 1.96 * se, "J_pi": J,
                         "n_days": n_days, "f_hat_nz": f_nz})
    return rows, time.time() - t0


def select_instances(kw):
    """List of (family, path). Default: first n instances with cached plans."""
    if "inst" in kw:
        out = []
        for tok in kw["inst"].split(","):
            fam, stem = tok.strip().split("/")
            out.append((fam, _W / "data" / fam / f"{stem}.vrpspd"))
        return out
    out = []
    for fam, key, default in FAMILIES:
        n = int(kw.get(key, default))
        ps = [p for p in sorted((_W / "data" / fam).glob("*.vrpspd"))
              if (_W / "results" / "plans" / f"{p.stem}.json").exists()]
        out += [(fam, p) for p in ps[:n]]
    return out


def fmt(x):
    return "nan" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.6g}"


def main(kw):
    n_days = int(kw.get("n_days", 2000))
    workers = int(kw.get("workers", 2))
    out = Path(kw["out"]) if "out" in kw else OUT
    jobs = select_instances(kw)
    print(f"instances={len(jobs)} n_days={n_days} workers={workers} -> {out}", flush=True)
    t_all = time.time()
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(job, fam, str(p), n_days): (fam, p) for fam, p in jobs}
        for f in as_completed(futs):
            fam, p = futs[f]
            rs, secs = f.result()
            rows += rs
            print(f"done {p.stem}: {len(rs)} rows in {secs:.1f}s", flush=True)
    rows.sort(key=lambda x: (x["family"], x["instance"], x["route"], x["a_true"]))
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=COLS)
        wr.writeheader()
        for row in rows:
            wr.writerow({c: (fmt(row[c]) if isinstance(row[c], float) else row[c])
                         for c in COLS})
    pos = [x for x in rows if x["regret"] > 0]
    ratios = [x["bound"] / x["regret"] for x in pos]
    print(f"rows={len(rows)} wall={time.time() - t_all:.1f}s")
    if ratios:
        print(f"median bound/regret over {len(ratios)} rows with regret>0: "
              f"{np.median(ratios):.3g}")
    print(f"rows with regret<=0: {len(rows) - len(pos)}")
    print(f"rows with bound >= regret: {sum(x['bound'] >= x['regret'] for x in rows)}"
          f" / {len(rows)}")
    print(f"rows with bound >= regret_hi: "
          f"{sum(x['bound'] >= x['regret_hi'] for x in rows)} / {len(rows)}")
    print(f"wrote {out}")


if __name__ == "__main__":
    kw = dict(x.split("=", 1) for x in sys.argv[1:])
    main(kw)
