"""G2: does context beat uniform SAA for the courier-day pickup total?  ``python -m pickcast.g2``

Protocol: PROJECT.md section 9 (fixed before running).  Rolling origin: first 60% of the city's
sorted day indices train, the rest are test days with weekly refit; couriers need >= 20 training
days.  Best contextual arm among kNN / RF is chosen on the FIRST half of the test days (as is the
better uniform arm) and judged on the SECOND half.  Pass: >= 5% pinball improvement at q = 0.9
with CI95 (cluster bootstrap over couriers) excluding 0 in >= 2 of 3 cities.

Settings (nothing is tuned on the second half): RF 200 trees, min_samples_leaf 10,
max_features 0.5; GB 150 trees depth 3 lr 0.05 subsample 0.8 with 5-fold out-of-fold training
residuals; kNN k chosen from {5,10,25,50,100,200} on a time-ordered 75/25 split of the
initial training window (q = 0.9), then fixed.
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.model_selection import KFold

from . import context, courier_days, data, instances, weights

OUT_DIR = data.CODE_DIR / "results" / "g2"
QS = (0.9, 0.5)
MAIN_CITIES = ["sh", "hz", "cq"]
REGION_CITIES = ["sh", "hz", "yt", "cq"]
TRAIN_FRAC, MIN_TRAIN_DAYS, SEED, N_BOOT = 0.6, 20, 20261207, 2000
K_GRID = (5, 10, 25, 50, 100, 200)
ARMS = ["own", "pooled", "knn", "rf", "gb", "rf_nobooked", "rf_nodeliv"]
UNIFORM, CONTEXTUAL = ["own", "pooled"], ["knn", "rf"]
COUNT_FEATS = ["booked", "n_deliv", "lag1", "gap1", "lag7", "mean14", "n_hist"]


# ---------------------------------------------------------------- statistics
def cluster_bootstrap(cluster, loss_a, loss_b, n_boot: int = N_BOOT, seed: int = SEED):
    """Relative improvement 1 - sum(loss_a)/sum(loss_b) with a cluster bootstrap CI95.

    ``loss_a`` is the candidate, ``loss_b`` the benchmark, per row; clusters are resampled
    with replacement.  Returns (point, lo, hi)."""
    cl, inv = np.unique(np.asarray(cluster), return_inverse=True)
    A = np.bincount(inv, weights=np.asarray(loss_a, float), minlength=len(cl))
    B = np.bincount(inv, weights=np.asarray(loss_b, float), minlength=len(cl))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(cl), size=(n_boot, len(cl)))
    rel = 1.0 - A[idx].sum(1) / B[idx].sum(1)
    return float(1 - A.sum() / B.sum()), float(np.percentile(rel, 2.5)), float(np.percentile(rel, 97.5))


def half_split(day_idx: np.ndarray, test_days: np.ndarray) -> np.ndarray:
    """1 for the first half of the test days (ceil(n/2) of them), else 2."""
    cut = test_days[int(np.ceil(len(test_days) / 2))] if len(test_days) > 1 else np.inf
    return np.where(day_idx < cut, 1, 2)


# ---------------------------------------------------------------- arms
def _knn_matrix(X: pd.DataFrame) -> np.ndarray:
    M = X.drop(columns=["wd"]).copy()
    for c in COUNT_FEATS:
        M[c] = np.log1p(M[c])
    return M.to_numpy(float)


def _rf(seed=0):
    return RandomForestRegressor(n_estimators=200, min_samples_leaf=10, max_features=0.5,
                                 random_state=seed, n_jobs=1)


def _gb(seed=0):
    return GradientBoostingRegressor(n_estimators=150, max_depth=3, learning_rate=0.05,
                                     subsample=0.8, random_state=seed)


def tune_k(X: pd.DataFrame, y: np.ndarray, day: np.ndarray, cut: int, q: float = 0.9) -> int:
    """k for kNN weights: time-ordered 75/25 split of the training window (days < cut)."""
    days = np.unique(day[day < cut])
    c2 = days[int(0.75 * len(days))]
    tr, va = day < c2, (day >= c2) & (day < cut)
    M = _knn_matrix(X)
    best, bk = np.inf, K_GRID[0]
    for k in K_GRID:
        W = weights.knn_weights(M[tr], M[va], k)
        L = weights.pinball(y[va], weights.quantile_matrix(y[tr], W, q), q).mean()
        if L < best:
            best, bk = L, k
    return bk


def predict_block(Xtr, ytr, ent_tr, Xq, entq, k, seed=0, with_variants=True) -> dict:
    """Quantile forecasts {arm: {q: array}} for the query rows of one weekly block."""
    out = {a: {} for a in ARMS}
    pooled = {q: weights.uniform_quantile(ytr, q) for q in QS}
    own = {}
    for e in np.unique(entq):
        own[e] = {q: weights.uniform_quantile(ytr[ent_tr == e], q) for q in QS}
    Mtr, Mq = _knn_matrix(Xtr), _knn_matrix(Xq)
    Wk = weights.knn_weights(Mtr, Mq, k)
    rf = _rf(seed).fit(Xtr.to_numpy(float), ytr)
    Wr = weights.rf_weights(rf, Xtr.to_numpy(float), Xq.to_numpy(float))
    oof = np.zeros(len(ytr))
    for a, b in KFold(5, shuffle=True, random_state=seed).split(Xtr):
        oof[b] = _gb(seed).fit(Xtr.iloc[a], ytr[a]).predict(Xtr.iloc[b])
    gb = _gb(seed).fit(Xtr, ytr)
    pg = gb.predict(Xq)
    for q in QS:
        out["own"][q] = np.array([own[e][q] for e in entq])
        out["pooled"][q] = np.full(len(entq), pooled[q])
        out["knn"][q] = weights.quantile_matrix(ytr, Wk, q)
        out["rf"][q] = weights.quantile_matrix(ytr, Wr, q)
        out["gb"][q] = weights.gb_quantiles(pg, ytr - oof, q)
    if with_variants:
        for name, drop in (("rf_nobooked", "booked"), ("rf_nodeliv", "n_deliv")):
            cols = [c for c in Xtr.columns if c != drop]
            r = _rf(seed).fit(Xtr[cols].to_numpy(float), ytr)
            W = weights.rf_weights(r, Xtr[cols].to_numpy(float), Xq[cols].to_numpy(float))
            for q in QS:
                out[name][q] = weights.quantile_matrix(ytr, W, q)
    return out


# ---------------------------------------------------------------- one city
def run_series(rows: pd.DataFrame, builder: context.ContextBuilder, ent_col: str, day_map: dict,
               label: str, log=print) -> dict:
    """rows: one record per eligible entity-day with columns ent_col, ds, n_pickups."""
    n_days = len(day_map)
    cut = int(round(TRAIN_FRAC * n_days))
    rows = rows.copy()
    rows["day_idx"] = rows["ds"].map(day_map)
    rows = rows.sort_values(["day_idx", ent_col]).reset_index(drop=True)
    X = builder.frame(zip(rows[ent_col].astype(int), rows["day_idx"].astype(int)))
    y = rows["n_pickups"].to_numpy(float)
    day = rows["day_idx"].to_numpy(int)
    ent = rows[ent_col].to_numpy(int)
    ntr = pd.Series(ent[day < cut]).value_counts()
    elig = set(ntr[ntr >= MIN_TRAIN_DAYS].index)
    is_test = day >= cut
    test_ent = set(ent[is_test])
    counts = {"label": label, "n_days": n_days, "train_cut_day_idx": cut,
              "n_entities_total": int(len(set(ent))), "n_entities_with_test_rows": len(test_ent),
              "n_eligible_with_test_rows": len(test_ent & elig),
              "n_excluded": len(test_ent - elig),
              "n_excluded_test_days": int(np.isin(ent[is_test], list(test_ent - elig)).sum()),
              "n_rows": int(len(rows)), "n_train_rows": int((~is_test).sum())}
    k = tune_k(X, y, day, cut)
    counts["knn_k"] = int(k)
    test_days = np.unique(day[is_test])
    res = []
    block_of = (day - cut) // 7
    for b in np.unique(block_of[is_test]):
        s = cut + 7 * int(b)
        tr = day < s
        q_idx = np.where((block_of == b) & is_test & np.isin(ent, list(elig)))[0]
        if len(q_idx) == 0:
            continue
        pr = predict_block(X[tr].reset_index(drop=True), y[tr], ent[tr], X.iloc[q_idx].reset_index(drop=True),
                           ent[q_idx], k)
        df = pd.DataFrame({"entity": ent[q_idx], "day_idx": day[q_idx], "y": y[q_idx]})
        for a in ARMS:
            for q in QS:
                df[f"{a}_q{q}"] = pr[a][q]
                df[f"loss_{a}_q{q}"] = weights.pinball(y[q_idx], pr[a][q], q)
        res.append(df)
        log(f"  {label}: block {b} rows {len(q_idx)}")
    R = pd.concat(res, ignore_index=True)
    R["half"] = half_split(R["day_idx"].to_numpy(), test_days)
    counts["n_test_rows"] = int(len(R))
    counts["n_test_entities"] = int(R["entity"].nunique())
    counts["n_test_days"] = int(len(test_days))
    return {"rows": R, "counts": counts}


def run_city(city: str, modes=("courier", "region"), cache_dir=data.CACHE_DIR, log=print) -> dict:
    pk = data.load(city, "pickup", cache_dir)
    dl = data.load(city, "delivery", cache_dir)
    day_map = data.day_index(set(pk["ds"]) | set(dl["ds"]))
    out = {"city": city}
    if "courier" in modes:
        cd = courier_days.list_courier_days(pk, dl)
        cb = context.ContextBuilder(pk, dl, day_map, "courier_id")
        out["courier"] = run_series(cd, cb, "courier_id", day_map, f"{city}/courier", log)
        out["courier"]["counts"]["n_courier_days_all"] = int(len(cd))
    if "region" in modes:
        rd = instances.eligible_region_days(pk, dl)
        rb = context.ContextBuilder(pk, dl, day_map, "region_id", types=cb.types if "courier" in modes else None)
        out["region"] = run_series(rd, rb, "region_id", day_map, f"{city}/region", log)
    return out


# ---------------------------------------------------------------- analysis
def analyse(R: pd.DataFrame, cluster: pd.Series, n_boot=N_BOOT, seed=SEED) -> dict:
    """Selection on half 1, judgement on half 2 (q=0.9), plus all-arm descriptive table."""
    h1 = R[R.half == 1]
    sel_u = min(UNIFORM, key=lambda a: h1[f"loss_{a}_q0.9"].mean())
    sel_c = min(CONTEXTUAL, key=lambda a: h1[f"loss_{a}_q0.9"].mean())
    rows = []
    for half, sub in (("all", R), (1, R[R.half == 1]), (2, R[R.half == 2])):
        cl = cluster.loc[sub.index].to_numpy()
        for q in QS:
            base = sub[f"loss_{sel_u}_q{q}"]
            for a in ARMS:
                la = sub[f"loss_{a}_q{q}"]
                rel, lo, hi = cluster_bootstrap(cl, la, base, n_boot, seed)
                rows.append({"half": half, "q": q, "arm": a, "n_rows": len(sub),
                             "n_clusters": int(len(np.unique(cl))),
                             "mean_pinball": float(la.mean()),
                             "rel_vs_best_uniform": rel, "ci_lo": lo, "ci_hi": hi})
    T = pd.DataFrame(rows)
    j = T[(T.half == 2) & (T.q == 0.9) & (T.arm == sel_c)].iloc[0]
    return {"table": T, "best_uniform": sel_u, "best_contextual": sel_c,
            "improvement": float(j.rel_vs_best_uniform), "ci_lo": float(j.ci_lo), "ci_hi": float(j.ci_hi),
            "pass": bool(j.rel_vs_best_uniform >= 0.05 and j.ci_lo > 0)}


# ---------------------------------------------------------------- report
def _md_city(city, c, an):
    T = an["table"]
    lines = [f"### {city}", "",
             f"couriers with a both-files day: {c['n_entities_total']}; with test days: "
             f"{c['n_entities_with_test_rows']}; **eligible (>= {MIN_TRAIN_DAYS} training days): "
             f"{c['n_eligible_with_test_rows']}**; excluded: {c['n_excluded']} "
             f"({c['n_excluded_test_days']} test courier-days). Test courier-days: {c['n_test_rows']}; "
             f"day indices {c['n_days']} (train < {c['train_cut_day_idx']}); kNN k = {c['knn_k']}.", "",
             "| arm | pinball q=0.9 (half 2) | pinball q=0.5 (half 2) | pinball q=0.9 (all test) | vs best uniform, q=0.9, half 2 [CI95] |",
             "|---|---|---|---|---|"]
    for a in ARMS:
        g = lambda h, q: T[(T.half == h) & (T.q == q) & (T.arm == a)].iloc[0]
        r = g(2, 0.9)
        lines.append(f"| {a} | {r.mean_pinball:.3f} | {g(2, 0.5).mean_pinball:.3f} | {g('all', 0.9).mean_pinball:.3f} | "
                     f"{100 * r.rel_vs_best_uniform:+.1f}% [{100 * r.ci_lo:+.1f}, {100 * r.ci_hi:+.1f}] |")
    lines += ["", f"Selected on half 1: best uniform = **{an['best_uniform']}**, best contextual = "
              f"**{an['best_contextual']}**. Judged on half 2 at q = 0.9: improvement "
              f"**{100 * an['improvement']:+.1f}%**, CI95 [{100 * an['ci_lo']:+.1f}, {100 * an['ci_hi']:+.1f}] "
              f"-> {'PASS' if an['pass'] else 'FAIL'}.", ""]
    return lines


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=str(OUT_DIR))
    ap.add_argument("--cities", nargs="*", default=REGION_CITIES)
    ap.add_argument("--boot", type=int, default=N_BOOT)
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    def modes(c):
        return tuple(m for m, cs in (("courier", MAIN_CITIES), ("region", REGION_CITIES)) if c in cs)
    with ProcessPoolExecutor(max_workers=min(4, len(a.cities))) as ex:
        futs = {c: ex.submit(run_city, c, modes(c)) for c in a.cities}
        results = {c: f.result() for c, f in futs.items()}

    md = ["# G2 summary (courier-day design, PROJECT.md section 9)", "",
          "Pinball loss in parcels per courier-day. Judged half = second half of the test days. "
          "Uniform arms: own, pooled. Contextual arms: knn, rf (selected); gb and the rf variants are descriptive. "
          "`rf_nobooked` drops the booked-before-cutoff feature (leakage ablation); `rf_nodeliv` drops the "
          "day-d delivery count (a manifest assumption, see `context.py`). "
          "Caution: the >= 20 training-day rule keeps only a small minority of couriers (counts per city below), "
          "so the cluster bootstraps rest on 9-15 couriers; training pools for the contextual arms and the pooled "
          "arm still use all couriers' earlier days.", ""]
    verdict, tabs, cnts = {}, [], []
    for c in MAIN_CITIES:
        if c not in results:
            continue
        s = results[c]["courier"]
        cl = s["rows"]["entity"].astype(str)
        an = analyse(s["rows"], cl, a.boot)
        verdict[c] = an
        md += _md_city(c, s["counts"], an)
        T = an["table"].copy()
        T.insert(0, "city", c); T.insert(0, "series", "courier")
        tabs.append(T); cnts.append(s["counts"])
        s["rows"].to_csv(out / f"rows_courier_{c}.csv", index=False)
    n_pass = sum(v["pass"] for v in verdict.values())
    md += ["## Verdict", "", f"Cities passing: {n_pass} of {len(verdict)} (rule: >= 5% at q = 0.9, CI95 excluding 0, "
           f"in >= 2 of 3). **G2: {'PASS' if n_pass >= 2 else 'FAIL'}**", ""]
    # leakage ablation
    md += ["## Leakage ablation (arm iv, random forest, q = 0.9, judged half)", "",
           "| city | rf | rf without booked | change when booked is dropped | rf without n_deliv |", "|---|---|---|---|---|"]
    for c, an in verdict.items():
        T = an["table"]
        g = lambda arm: T[(T.half == 2) & (T.q == 0.9) & (T.arm == arm)].iloc[0].mean_pinball
        md.append(f"| {c} | {g('rf'):.3f} | {g('rf_nobooked'):.3f} | {100 * (g('rf_nobooked') / g('rf') - 1):+.1f}% | {g('rf_nodeliv'):.3f} |")
    md.append("")
    # region-day descriptive
    md += ["## Region-day robustness series (descriptive only)", ""]
    reg_rows = []
    for c in REGION_CITIES:
        if c not in results or "region" not in results[c]:
            continue
        s = results[c]["region"]
        an = analyse(s["rows"], s["rows"]["entity"].astype(str), a.boot)
        ct = s["counts"]
        T = an["table"].copy()
        T.insert(0, "city", c); T.insert(0, "series", "region")
        tabs.append(T); cnts.append(ct)
        s["rows"].to_csv(out / f"rows_region_{c}.csv", index=False)
        S = lambda arm: T[(T.half == 2) & (T.q == 0.9) & (T.arm == arm)].iloc[0].mean_pinball
        reg_rows.append(f"| {c} | {ct['n_eligible_with_test_rows']} / {ct['n_entities_with_test_rows']} | {ct['n_test_rows']} | "
                        f"{S('own'):.2f} | {S('pooled'):.2f} | {S('knn'):.2f} | {S('rf'):.2f} | {S('gb'):.2f} | "
                        f"{an['best_contextual']} vs {an['best_uniform']}: {100 * an['improvement']:+.1f}% "
                        f"[{100 * an['ci_lo']:+.1f}, {100 * an['ci_hi']:+.1f}] |")
    md += ["| city | regions eligible / with test days | test region-days | own | pooled | knn | rf | gb | best ctx vs best uniform (q=0.9, half 2) |",
           "|---|---|---|---|---|---|---|---|---|"] + reg_rows + [""]
    pd.concat(tabs, ignore_index=True).to_csv(out / "g2_arms.csv", index=False)
    pd.DataFrame(cnts).to_csv(out / "g2_counts.csv", index=False)
    (out / "g2_verdict.json").write_text(json.dumps(
        {c: {k: v for k, v in an.items() if k != "table"} for c, an in verdict.items()}, indent=2))
    (out / "g2_summary.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
