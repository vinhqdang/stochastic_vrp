"""G3: does pickup context change the routing decision and save cost?  ``python -m pickcast.g3``

Protocol: PROJECT.md section 10 (Amendment 2), fixed before running; deviations are listed in the
generated summary.  Unit = trip.  Rolling origin as G2: the first 60% of a city's day indices are
training, the rest test with weekly refit; couriers need >= 10 training days.

Arms (all plans start from the same distance-only tour over the same node set and use the same
fixed-iteration local search):
  a_point   GB mean forecast, one deterministic scenario
  own, pooled   uniform SAA (own training trips / all training trips); b_uniform = better of the two
            by total realised cost on the FIRST half of the test days
  c_rf      RF leaf weights SAA (ours)
  d_qbuf    deterministic plan, the point scenario with capacity Q - (RF 0.9 quantile of the trip
            pickups), floored at the delivery load + 1 (executed with the true Q)
  e_oracle  realised pickups known; warm-started from the best of the other arms' plans, so its
            realised cost is <= every arm's on each trip by construction
  tsp       distance-only tour, no optimisation (descriptive)
Judged on the SECOND half of the test days.
"""
from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.model_selection import KFold

from . import context, data, instances, routing, scenarios, trips, weights
from .g2 import cluster_bootstrap, half_split

OUT_DIR = data.CODE_DIR / "results" / "g3"
CITIES = ["sh", "hz", "cq"]
TRAIN_FRAC, MIN_TRAIN_DAYS, SEED, N_BOOT = 0.6, 10, 20261207, 2000
N_SCEN, N_ITER, MAX_STATION, TIME_CAP = 200, 1500, 3, 20.0
H_GRID, Q_GRID = (1.0, 2.0, 5.0), (60, 80, 90)
PRIMARY = (80, 2.0)
SAA_ARMS = ["own", "pooled", "c_rf"]
ALL_ARMS = ["tsp", "a_point", "own", "pooled", "c_rf", "d_qbuf", "e_oracle"]
GAPS = (30, 60)


# ====================================================================== stage A: forecasts
def _log(m):
    print(time.strftime("%H:%M:%S"), m, flush=True)


def _rf(seed=0):
    return RandomForestRegressor(n_estimators=200, min_samples_leaf=10, max_features=0.5,
                                 random_state=seed, n_jobs=1)


def _gb(seed=0):
    return GradientBoostingRegressor(n_estimators=150, max_depth=3, learning_rate=0.05,
                                     subsample=0.8, random_state=seed)


def forecast_block(Xtr, ytr, ent_tr, wl_tr, Xq, entq, wl_q, useeds, S, seed=0):
    """Per query trip: trip-pickup distribution samples per arm and descriptive pinball inputs.

    Returns a list of dicts (one per query row, in order)."""
    rf = _rf(seed).fit(Xtr.to_numpy(float), ytr)
    Wr = weights.rf_weights_sparse(rf, Xtr.to_numpy(float), Xq.to_numpy(float))
    oof = np.zeros(len(ytr))
    for a, b in KFold(5, shuffle=True, random_state=seed).split(Xtr):
        oof[b] = _gb(seed).fit(Xtr.iloc[a], ytr[a]).predict(Xtr.iloc[b])
    gb = _gb(seed).fit(Xtr, ytr)
    pg = gb.predict(Xq)
    res = ytr - oof
    Xw, Xqw = Xtr.assign(win_len=wl_tr), Xq.assign(win_len=wl_q)
    rfw = _rf(seed).fit(Xw.to_numpy(float), ytr)
    Ww = weights.rf_weights_sparse(rfw, Xw.to_numpy(float), Xqw.to_numpy(float))
    out = []
    own_idx = {e: np.flatnonzero(ent_tr == e) for e in np.unique(entq)}
    for i in range(len(Xq)):
        u = useeds[i]
        oi = own_idx[entq[i]]
        ri, rw = weights.sparse_row(Wr, i)
        wi, ww = weights.sparse_row(Ww, i)
        d = {"tot_own": scenarios.inverse_cdf(ytr[oi], np.ones(len(oi)), u),
             "tot_pooled": scenarios.inverse_cdf(ytr, np.ones(len(ytr)), u),
             "tot_rf": scenarios.inverse_cdf(ytr[ri], rw, u),
             "gb_mean": float(max(pg[i], 0.0)),
             "q90_rf": weights.weighted_quantile(ytr[ri], rw, 0.9)}
        for q in (0.9, 0.5):
            f = {"own": weights.weighted_quantile(ytr[oi], np.ones(len(oi)), q),
                 "pooled": weights.weighted_quantile(ytr, np.ones(len(ytr)), q),
                 "rf": weights.weighted_quantile(ytr[ri], rw, q),
                 "gb": float(weights.gb_quantiles(pg[i], res, q)),
                 "rf_winlen": weights.weighted_quantile(ytr[wi], ww, q)}
            for k, v in f.items():
                d[f"fc_{k}_q{q}"] = v
        out.append(d)
    return out


def aoi_coords(df, train_ds):
    """AOI centroids (median lng/lat) of ONE file over the training window.

    DATA FINDING: aoi_id, region_id and courier_id are numbered independently in the pickup and the
    delivery files (shared ids sit ~20 km apart, as far apart as random pairs), so AOIs are keyed
    per file and never pooled across files."""
    tr = df[df["ds"].isin(train_ds)][["aoi_id", "lng", "lat"]].dropna()
    cen = tr.groupby(tr["aoi_id"].astype(int)).agg(lng=("lng", "median"), lat=("lat", "median"))
    return {int(a): (float(r.lng), float(r.lat)) for a, r in cen.iterrows()}


def stage_a(city, S=N_SCEN, log=print, max_blocks=None, cache_dir=data.CACHE_DIR) -> dict:
    t0 = time.time()
    pk, dl = data.load(city, "pickup", cache_dir), data.load(city, "delivery", cache_dir)
    dm = data.day_index(set(pk["ds"]) | set(dl["ds"]))
    n_days = len(dm)
    cut = int(round(TRAIN_FRAC * n_days))
    train_ds = [s for s, d in dm.items() if d < cut]
    T, rep = trips.build_trip_table(pk, dl, dm)
    sens = {g: trips.build_trip_table(pk, dl, dm, gap=g, with_context=False)[1] for g in GAPS}
    log(f"[{city}] trips built: {len(T)} ({time.time() - t0:.0f}s)")
    feats = trips.feature_columns(T)
    cen_p, cen_d = aoi_coords(pk, train_ds), aoi_coords(dl, train_ds)
    # eligibility (courier-days with >= 1 trip in the training window)
    ntr = T[T.day_idx < cut].groupby("courier_id")["day_idx"].nunique()
    elig = set(ntr[ntr >= MIN_TRAIN_DAYS].index)
    test = T[T.day_idx >= cut]
    test_c = set(test["courier_id"])
    counts = {"city": city, "n_days": n_days, "train_cut_day_idx": cut,
              "n_couriers_total": int(T["courier_id"].nunique()),
              "n_couriers_with_test_trips": len(test_c),
              "n_eligible_with_test_trips": len(test_c & elig), "n_excluded": len(test_c - elig),
              "n_excluded_test_trips": int(test["courier_id"].isin(test_c - elig).sum()),
              "n_trips_all": int(len(T)), "n_train_trips": int((T.day_idx < cut).sum()),
              "n_test_trips_eligible": int(test["courier_id"].isin(elig).sum())}
    # capacities: percentiles of max(deliveries, pickups) per training trip
    trn = T[T.day_idx < cut]
    mx = np.maximum(trn["n_deliv"].to_numpy(), trn["T"].to_numpy())
    Qs = {p: float(max(np.ceil(np.percentile(mx, p)), 1.0)) for p in Q_GRID}
    # weekly refit forecasts
    Xall = T[feats].reset_index(drop=True)
    y = T["T"].to_numpy(float)
    day = T["day_idx"].to_numpy(int)
    ent = T["courier_id"].to_numpy(int)
    wl = T["win_len"].to_numpy(float)
    block = (day - cut) // 7
    jmax = int(y.max()) + 1
    seeds = np.array([scenarios.trip_seed(SEED, int(c), int(d), int(k))
                      for c, d, k in zip(T["courier_id"], T["day_idx"], T["k"])])
    usamp = {i: scenarios.draw_common(int(seeds[i]), S, 1)[0] for i in np.flatnonzero((day >= cut) & np.isin(ent, list(elig)))}
    rows = []
    blocks = np.unique(block[(day >= cut)])
    if max_blocks:
        blocks = blocks[:max_blocks]
    for b in blocks:
        s = cut + 7 * int(b)
        tr = day < s
        qi = np.flatnonzero((block == b) & (day >= cut) & np.isin(ent, list(elig)))
        if len(qi) == 0:
            continue
        fc = forecast_block(Xall[tr].reset_index(drop=True), y[tr], ent[tr], wl[tr],
                            Xall.iloc[qi].reset_index(drop=True), ent[qi], wl[qi],
                            [usamp[i] for i in qi], S)
        for i, d in zip(qi, fc):
            d["row"] = int(i)
            rows.append(d)
        log(f"[{city}] block {int(b)} ({s}): {len(qi)} test trips ({time.time() - t0:.0f}s)")
    F = pd.DataFrame(rows).set_index("row")
    Tq = T.loc[F.index].copy()
    test_days = np.unique(Tq["day_idx"].to_numpy())
    Tq["half"] = half_split(Tq["day_idx"].to_numpy(), test_days)
    Tq = pd.concat([Tq, F], axis=1)
    # courier histories and geometry
    pkv = pk.dropna(subset=["courier_id", "aoi_id"])
    pkv = pkv[pkv["courier_id"].astype(int).isin(elig)]
    hist = {}
    for (c, s), g in pkv.groupby([pkv["courier_id"].astype(int), "ds"]):
        u, cn = np.unique(g["aoi_id"].astype(int).to_numpy(), return_counts=True)
        hist.setdefault(int(c), {})[dm[s]] = (u, cn)
    dlt = dl[dl["ds"].isin(train_ds)].dropna(subset=["courier_id"])
    depots, dcent = {}, {}
    dlt_i = dlt.assign(_c=dlt["courier_id"].astype(int))
    for c, g in dlt_i.groupby("_c"):
        g = g[["lng", "lat"]].dropna()
        if c in elig and len(g):
            dcent[int(c)] = (float(g["lng"].median()), float(g["lat"].median()))
    for c in elig:
        g = dlt[dlt["courier_id"].astype(int) == c][["accept_gps_lng", "accept_gps_lat"]].dropna()
        if len(g) == 0:
            g = pk[(pk["courier_id"].astype("Int64") == c) & pk["ds"].isin(train_ds)][["accept_gps_lng", "accept_gps_lat"]].dropna()
        depots[c] = (float(g.iloc[:, 0].median()), float(g.iloc[:, 1].median())) if len(g) else None
    items = []
    for c, g in Tq.groupby("courier_id"):
        items.append({"city": city, "courier_id": int(c), "trips": g.to_dict("records"),
                      "hist": hist.get(int(c), {}), "depot": depots.get(int(c)), "dcent": dcent.get(int(c)),
                      "cut": cut, "jmax": jmax})
    log(f"[{city}] stage A done ({time.time() - t0:.0f}s)")
    return {"city": city, "counts": counts, "trip_report": rep, "sens": sens, "Qs": Qs,
            "forecast_rows": Tq.drop(columns=["tot_own", "tot_pooled", "tot_rf", "del_aoi", "del_cnt", "pk_aoi",
                                              "booked_aoi", "booked_cnt"]),
            "items": items, "cen_p": cen_p, "cen_d": cen_d,
            "train_trip_stats": {"T_mean": float(trn["T"].mean()), "n_deliv_mean": float(trn["n_deliv"].mean())}}


# ====================================================================== stage B: planning
def build_world(xy: np.ndarray):
    """(N, N) km matrix (haversine x 1.3) for rows of (lng, lat); row 0 = station."""
    return instances.haversine_matrix(xy[:, 0], xy[:, 1]) * 1.3


def courier_probs(hist_c: dict, s: int, aoi2idx: dict, N: int, cover: float = 0.8):
    """Training AOI frequencies of days < s: prob vector (N,), candidate indices, p_other."""
    cnt = Counter()
    for dd, (u, cn) in hist_c.items():
        if dd < s:
            for a, k in zip(u.tolist(), cn.tolist()):
                if a in aoi2idx:
                    cnt[a] += k
    tot = sum(cnt.values())
    prob = np.zeros(N)
    if tot == 0:
        prob[N - 1] = 1.0
        return prob, [], 1.0
    n1 = sum(1 for k in cnt.values() if k == 1)
    p_other = min(n1 / tot, 0.5)
    for a, k in cnt.items():
        prob[aoi2idx[a]] = k / tot * (1 - p_other)
    prob[N - 1] = p_other
    order = sorted(cnt.items(), key=lambda kv: (-kv[1], kv[0]))
    cand, cum = [], 0
    for a, k in order:
        cand.append(aoi2idx[a])
        cum += k
        if cum >= cover * tot:
            break
    return prob, cand, p_other


def vec(aoi, cnt, aoi2idx, N):
    v = np.zeros(N, np.int64)
    dropped = 0
    for a, k in zip(np.asarray(aoi).tolist(), np.asarray(cnt).tolist()):
        if a in aoi2idx:
            v[aoi2idx[a]] += k
        else:
            dropped += k
    return v, dropped


def plan_trip(deliv, booked, prob, cand, P_saa, P_point, P_real, D, Q, h, q90, tseed,
              n_iter=N_ITER, max_station=MAX_STATION, time_cap=TIME_CAP):
    """Plan every arm for one trip and execute it on the realised pickups.

    ``P_saa``: dict arm -> (S, N) scenario matrix.  Returns {arm: dict(seq, cost, nret, ...)}."""
    N = D.shape[0]
    nodes = sorted(set(np.flatnonzero(deliv > 0).tolist()) | set(np.flatnonzero(booked > 0).tolist())
                   | set(int(c) for c in cand))
    base = routing.initial_tour(nodes, D)
    dtot = int(deliv.sum())
    Qe = max(float(Q), dtot + 1.0)
    Qbuf = min(Qe, max(Qe - q90, dtot + 1.0))
    plans, capped = {}, 0

    def ls(arm_id, P, Qp):
        nonlocal capped
        seq, c, cp = routing.local_search(base, deliv, P, D, Qp, h, n_iter, tseed + 17 * arm_id,
                                          max_station, time_cap)
        capped += int(cp)
        return seq
    plans["tsp"] = base
    plans["a_point"] = ls(1, P_point[None, :], Q)
    plans["own"] = ls(2, P_saa["own"], Q)
    plans["pooled"] = ls(3, P_saa["pooled"], Q)
    plans["c_rf"] = ls(4, P_saa["c_rf"], Q)
    plans["d_qbuf"] = ls(5, P_point[None, :], Qbuf)
    real = P_real[None, :]
    costs0 = {a: routing.eval_plan(p, deliv, real, D, float(Q), h)[0] for a, p in plans.items()}
    start = plans[min(costs0, key=costs0.get)]
    plans["e_oracle"] = routing.local_search(start, deliv, real, D, Q, h, n_iter, tseed + 99,
                                             max_station, time_cap)[0]
    out = {}
    for a, p in plans.items():
        c, r = routing.run_one(np.asarray(p, np.int64), deliv, P_real, D, float(Q), float(h))
        out[a] = {"seq": np.asarray(p, np.int64), "cost": float(c), "nret": int(r)}
    out["_capped"] = capped
    return out


def core_sig(seq, deliv, booked):
    """Plan structure ignoring purely speculative candidate nodes: delivery/booked nodes + stations."""
    return tuple(int(x) for x in seq if x == 0 or deliv[x] > 0 or booked[x] > 0)


def run_courier(item: dict, Qs: dict, cen_d: dict, cen_p: dict, settings: dict) -> list[dict]:
    """All planning for one courier: every test trip x every (Q, h) combination requested.

    Universe: 0 station | delivery AOIs (delivery-file coordinates) | pickup AOIs (pickup-file
    coordinates) | 'other'.  settings['geometry']: 'raw' uses the two files' coordinates as they
    are; 'aligned' translates the courier's pickup geometry so that its training pickup centroid
    coincides with its training delivery centroid (a design deviation, see the summary)."""
    S = settings["S"]
    c = item["courier_id"]
    cut = item["cut"]
    trips_c = item["trips"]
    hist = item["hist"]
    DA, PA = set(), set()
    for tr in trips_c:
        DA |= set(np.asarray(tr["del_aoi"]).tolist())
        PA |= set(np.asarray(tr["pk_aoi"]).tolist()) | set(np.asarray(tr["booked_aoi"]).tolist())
    for dd, (u, _) in hist.items():
        PA |= set(u.tolist())
    d_ids = sorted(a for a in DA if a in cen_d)
    p_ids = sorted(a for a in PA if a in cen_p)
    d2idx = {a: i + 1 for i, a in enumerate(d_ids)}
    aoi2idx = {a: len(d_ids) + i + 1 for i, a in enumerate(p_ids)}
    N = len(d_ids) + len(p_ids) + 2
    cnt0 = Counter()
    for dd, (u, cn) in hist.items():
        if dd < cut:
            for a, k in zip(u.tolist(), cn.tolist()):
                if a in cen_p:
                    cnt0[a] += k
    if cnt0:
        w = np.array(list(cnt0.values()), float)
        xyc = np.array([cen_p[a] for a in cnt0])
        pcent = (float(np.average(xyc[:, 0], weights=w)), float(np.average(xyc[:, 1], weights=w)))
    elif p_ids:
        pcent = (float(np.mean([cen_p[a][0] for a in p_ids])), float(np.mean([cen_p[a][1] for a in p_ids])))
    else:
        pcent = (0.0, 0.0)
    dcent = item.get("dcent") or ((float(np.mean([cen_d[a][0] for a in d_ids])), float(np.mean([cen_d[a][1] for a in d_ids]))) if d_ids else pcent)
    shift = (dcent[0] - pcent[0], dcent[1] - pcent[1]) if settings.get("geometry") == "aligned" else (0.0, 0.0)
    depot = item["depot"] or dcent
    xy = np.array([depot] + [cen_d[a] for a in d_ids]
                  + [(cen_p[a][0] + shift[0], cen_p[a][1] + shift[1]) for a in p_ids]
                  + [(pcent[0] + shift[0], pcent[1] + shift[1])])
    D = build_world(xy)
    prob_cache, rows = {}, []
    combos = settings["combos"]
    for tr in trips_c:
        d, k = tr["day_idx"], tr["k"]
        s = cut + 7 * ((d - cut) // 7)
        if s not in prob_cache:
            prob_cache[s] = courier_probs(hist, s, aoi2idx, N)
        prob, cand, p_other = prob_cache[s]
        deliv, dd_drop = vec(tr["del_aoi"], tr["del_cnt"], d2idx, N)
        booked, bk_drop = vec(tr["booked_aoi"], tr["booked_cnt"], aoi2idx, N)
        pu, pc = trips.counts_by_aoi(tr["pk_aoi"])
        real, pk_drop = vec(pu, pc, aoi2idx, N)
        seed = scenarios.trip_seed(SEED, c, d, k)
        _u, U = scenarios.draw_common(seed, S, item["jmax"])
        P_saa = {a: scenarios.allocate(tr[f"tot_{a_}"], booked, prob, U)
                 for a, a_ in (("own", "own"), ("pooled", "pooled"), ("c_rf", "rf"))}
        P_point = scenarios.point_allocation(int(round(tr["gb_mean"])), booked, prob)
        for (qp, h) in combos:
            res = plan_trip(deliv, booked, prob, cand, P_saa, P_point, real, D, Qs[qp], h, tr["q90_rf"],
                            seed, settings["n_iter"], MAX_STATION, TIME_CAP)
            cd = res["e_oracle"]["cost"]
            diff_full = bool(not np.array_equal(res["c_rf"]["seq"], res["d_qbuf"]["seq"]))
            diff_core = core_sig(res["c_rf"]["seq"], deliv, booked) != core_sig(res["d_qbuf"]["seq"], deliv, booked)
            for a in ALL_ARMS:
                rows.append({"city": item["city"], "courier_id": c, "day_idx": d, "ds": tr["ds"], "k": k,
                             "half": tr["half"], "Qp": qp, "h": h, "arm": a, "cost": res[a]["cost"],
                             "nret": res[a]["nret"], "oracle_cost": cd,
                             "n_stations": int((res[a]["seq"] == 0).sum()),
                             "diff_full_cd": diff_full, "diff_core_cd": diff_core,
                             "deliv_total": int(deliv.sum()), "pk_real": int(real.sum()),
                             "dropped_del": dd_drop, "dropped_booked": bk_drop, "dropped_pk": pk_drop,
                             "capped": res["_capped"]})
    return rows


def _job(args):
    item, Qs, cen_d, cen_p, settings = args
    return run_courier(item, Qs, cen_d, cen_p, settings)


# ====================================================================== analysis
def holm(pvals):
    p = np.asarray(pvals, float)
    o = np.argsort(p)
    adj = np.empty(len(p))
    run = 0.0
    for r, i in enumerate(o):
        run = max(run, (len(p) - r) * p[i])
        adj[i] = min(run, 1.0)
    return adj


def paired_saving(cluster, cost_c, cost_base, n_boot=N_BOOT, seed=SEED):
    """Bootstrap draws of the relative saving 1 - sum(c)/sum(base) (courier clusters)."""
    cl, inv = np.unique(np.asarray(cluster), return_inverse=True)
    A = np.bincount(inv, weights=np.asarray(cost_c, float), minlength=len(cl))
    B = np.bincount(inv, weights=np.asarray(cost_base, float), minlength=len(cl))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(cl), size=(n_boot, len(cl)))
    rel = 1.0 - A[idx].sum(1) / B[idx].sum(1)
    return float(1 - A.sum() / B.sum()), rel


def courier_day_costs(R: pd.DataFrame, arm: str) -> pd.DataFrame:
    g = R[R.arm == arm].groupby(["courier_id", "day_idx"])["cost"].sum().rename(arm)
    return g.to_frame()


def analyse_city(R: pd.DataFrame, qp=PRIMARY[0], h=PRIMARY[1], n_boot=N_BOOT, seed=SEED) -> dict:
    """Primary-setting analysis of one city's trip rows (R filtered to (Qp, h))."""
    R = R[(R.Qp == qp) & (R.h == h)]
    h1 = R[R.half == 1]
    tot1 = {a: h1[h1.arm == a]["cost"].sum() for a in ("own", "pooled")}
    best_u = min(tot1, key=tot1.get)
    J = R[R.half == 2]
    wide = J.pivot_table(index=["courier_id", "day_idx"], columns="arm", values="cost", aggfunc="sum")
    wide["b_uniform"] = wide[best_u]
    clusters = wide.index.get_level_values("courier_id").to_numpy()
    out = {"best_uniform": best_u, "n_courier_days_judged": int(len(wide)),
           "n_couriers_judged": int(len(np.unique(clusters))), "comparisons": {}}
    base_names = {"a_point": "a_point", "b_uniform": "b_uniform", "d_qbuf": "d_qbuf"}
    pts, draws, pv = {}, {}, {}
    for name, col in base_names.items():
        pt, rel = paired_saving(clusters, wide["c_rf"], wide[col], n_boot, seed)
        pts[name], draws[name] = pt, rel
        pv[name] = float(min(1.0, 2 * (min((rel <= 0).sum(), (rel >= 0).sum()) + 1) / (len(rel) + 1)))
    adj = dict(zip(base_names, holm(list(pv.values()))))
    k = len(base_names)
    for name in base_names:
        rel = draws[name]
        out["comparisons"][name] = {
            "saving": pts[name], "ci95_lo": float(np.percentile(rel, 2.5)), "ci95_hi": float(np.percentile(rel, 97.5)),
            "bonf_lo": float(np.percentile(rel, 100 * 0.025 / k)), "bonf_hi": float(np.percentile(rel, 100 * (1 - 0.025 / k))),
            "p_raw": pv[name], "p_holm": float(adj[name]),
            "holm_reject": bool(adj[name] < 0.05),
            "ok": bool(pts[name] >= 0.01 and adj[name] < 0.05),
            "mean_cost_c": float(wide["c_rf"].mean()), "mean_cost_base": float(wide[col].mean())}
    out["pass"] = all(v["ok"] for v in out["comparisons"].values())
    out["mean_cost"] = {a: float(wide[a].mean()) for a in ALL_ARMS if a in wide}
    out["mean_cost"]["b_uniform"] = float(wide["b_uniform"].mean())
    orc = J[J.arm == "e_oracle"]["cost"].sum()
    out["oracle_gap"] = {a: float(J[J.arm == a]["cost"].sum() / orc - 1.0) for a in ALL_ARMS if a != "e_oracle"}
    out["overflow_trip_share"] = {a: float((J[J.arm == a]["nret"] > 0).mean()) for a in ALL_ARMS}
    out["mean_forced_returns"] = {a: float(J[J.arm == a]["nret"].mean()) for a in ALL_ARMS}
    out["mean_planned_stations"] = {a: float(J[J.arm == a]["n_stations"].mean()) for a in ALL_ARMS}
    cd = J[J.arm == "c_rf"]
    dd = J[J.arm == "d_qbuf"]
    out["share_plans_differ_c_d_full"] = float(cd["diff_full_cd"].mean())
    out["share_plans_differ_c_d_core"] = float(cd["diff_core_cd"].mean())
    out["share_realised_cost_differs_c_d"] = float((np.abs(cd["cost"].to_numpy() - dd["cost"].to_numpy()) > 1e-9).mean())
    out["n_trips_judged"] = int(len(cd))
    out["capped_plans"] = int(R["capped"].sum() / len(ALL_ARMS) if len(R) else 0)
    return out


# ====================================================================== report
def _fmt(v, p=1):
    return f"{100 * v:+.{p}f}%"


def summary_md(cities, an, counts, Qs, tripreps, sens, grid_md, forecast_tab, args) -> str:
    md = ["# G3 summary (trip-level routing, PROJECT.md section 10)", "",
          f"Settings: scenarios {args['S']} per trip (CRN across arms), local search {args['n_iter']} random moves per plan "
          f"(relocate / 2-opt / insert-remove station visit, max 3 planned station visits, identical for every arm), "
          f"bootstrap {args['boot']} over couriers (seed {SEED}), primary Q = p80, h = 2 km. Costs in km "
          f"(haversine x 1.3; h added per forced station round trip). Judged half = second half of the test days.", ""]
    md += ["## Data finding that limits what G3 can show (read first)", "",
           "`courier_id`, `region_id` and `aoi_id` are numbered **independently** in the pickup and the delivery files of LaDe. For the "
           "\"same\" courier-day (both files) the median pickup location and the median delivery location are about 22 km apart (sh), "
           "the same as for randomly re-paired courier-days (about 20 km); shared region ids lie 10-38 km apart; 98% of shared AOI ids "
           "disagree by more than 5 km. The courier-day pairing of Amendment 1 therefore joins records of **different** couriers. "
           "Every instance below is a synthetic pairing of one file's deliveries with another file's pickups. Consequences "
           "implemented here: AOIs are keyed per file (never pooled across files), and two geometries are run: **raw** (the two files' "
           "coordinates as recorded, literal protocol; the pickup cluster sits ~20 km from the delivery cluster) and **aligned** (each "
           "courier's pickup geometry translated so that its training pickup centroid equals its training delivery centroid). "
           f"This run: **{args['geometry']}** geometry. Forecast features derived from the delivery file (trip segmentation, deliveries per "
           "wave, trip index, start hour) describe an unrelated courier; only the pickup-side features (booked, picked, lags, AOI mix) "
           "are real for the pickup stream.", ""]
    md += ["## Protocol deviations and implementation choices", "",
           "1. **Window length is not a feature.** Section 10 lists it among the information at departure, but the window "
           "length is t_{k+1} - t_k, which depends on the next wave's accept times (after t_k) and fails the leakage guard. "
           "Every arm omits it; `rf_winlen` (descriptive pinball only, never planned) shows what it would add.",
           "2. **Booked = pending at departure** (accepted before t_k, not yet picked up at t_k). Some pending pickups are "
           "collected on a later trip. A scenario total is floored at the pending count, and pending AOIs are candidate nodes "
           "that are skipped at execution when nothing is realised there.",
           "3. **Forced return** from the node with the overflow: take what fits, then station round trip 2 d(node, station) + h "
           "per chunk. Effective capacity Qe = max(Q, trip deliveries + 1) so a vehicle can always carry its manifest.",
           "4. **Off-plan pickups** (realised AOIs not in the plan) are inserted at the cheapest position, heaviest first, before driving. "
           "Scenario parcels not at training AOIs go to an 'other' bucket (Good-Turing missing mass = share of training "
           "pickups at AOIs seen once) located at the pickup-weighted centroid of the courier's AOIs, inserted like any off-plan node.",
           "5. **Station** = courier's median delivery accept-GPS over the training window (own fallback: pickup accept GPS). "
           "AOIs without training-window coordinates are dropped from execution (counted below).",
           "6. **Oracle** is warm-started from the best of the other arms' plans, so oracle <= every arm on each trip by construction "
           "(it is a heuristic optimum, not a proof of optimality).",
           "7. **Quantile buffer (d)** plans the point scenario (same as a) under capacity Qe - q90_RF floored at deliveries + 1; "
           "it is executed under the true Q.",
           "8. **b_uniform** = better of own / pooled by total realised cost on the first half of the test days (per city). "
           "Sensitivity-grid cells reuse that choice and run on the judged half only.",
           "9. **Holm**: p-values are two-sided percentile-bootstrap p-values (cluster bootstrap over couriers, common resamples "
           "across the three comparisons); a comparison passes if saving >= 1% and the Holm step-down rejects (adjusted p < 0.05). "
           "A city passes only if all three comparisons pass (i.e. RF beats the best of a, b, d by >= 1%). "
           "Unadjusted CI95 and the Bonferroni 98.33% CI (conservative for Holm) are given.", ""]
    md += ["## Trips", ""]
    md += ["| city | courier-days | trips | trips / courier-day (p10/p50/p90) | pickups per trip mean (p10/p50/p90) | deliveries per trip mean | "
           "pickups in windows | pickups before first departure | after 21:00 | waves dropped (>=21:00) | missing pickup_time | missing AOI |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for c in cities:
        r = tripreps[c]
        q = r["trips_per_courier_day_quantiles"]
        tq = r["T_quantiles"]
        md.append(f"| {c} | {r['courier_days']} | {r['trips']} | {r['trips_per_courier_day_mean']:.2f} "
                  f"({q['0.1']:.0f}/{q['0.5']:.0f}/{q['0.9']:.0f}) | {r['T_mean']:.2f} ({tq['0.1']:.0f}/{tq['0.5']:.0f}/{tq['0.9']:.0f}) | "
                  f"{r['n_deliv_mean']:.2f} | {r['pickups_in_windows']} of {r['pickups_total_in_courier_days']} | "
                  f"{r['pickups_before_first_departure']} | {r['pickups_after_day_end_or_gap']} | {r['waves_dropped_after_day_end']} | "
                  f"{r['pickups_missing_pickup_time']} | {r['pickups_missing_aoi']} |")
    md += ["", "Gap sensitivity (trips; trips per courier-day mean; mean pickups per trip):", "",
           "| city | gap 30 | gap 45 | gap 60 |", "|---|---|---|---|"]
    for c in cities:
        f = lambda r: f"{r['trips']}; {r['trips_per_courier_day_mean']:.2f}; {r['T_mean']:.2f}"
        md.append(f"| {c} | {f(sens[c][30])} | {f(tripreps[c])} | {f(sens[c][60])} |")
    md += ["", "## Eligibility (>= 10 training days)", "",
           "| city | days | cut (train < ) | couriers | with test trips | eligible | excluded | excluded test trips | eligible test trips | train trips | Q p60 / p80 / p90 |",
           "|---|---|---|---|---|---|---|---|---|---|---|"]
    for c in cities:
        k = counts[c]
        md.append(f"| {c} | {k['n_days']} | {k['train_cut_day_idx']} | {k['n_couriers_total']} | {k['n_couriers_with_test_trips']} | "
                  f"{k['n_eligible_with_test_trips']} | {k['n_excluded']} | {k['n_excluded_test_trips']} | {k['n_test_trips_eligible']} | "
                  f"{k['n_train_trips']} | {Qs[c][60]:.0f} / {Qs[c][80]:.0f} / {Qs[c][90]:.0f} |")
    md += ["", "## Forecast quality of the trip pickup total (descriptive, judged half, pinball in parcels)", "", forecast_tab, "",
           "## G3 results at the primary setting (Q = p80, h = 2 km)", ""]
    for c in cities:
        a = an[c]
        md += [f"### {c}", "",
               f"Judged: {a['n_courier_days_judged']} courier-days, {a['n_trips_judged']} trips, {a['n_couriers_judged']} couriers. "
               f"Best uniform arm (first half): **{a['best_uniform']}**.", "",
               "| arm | mean realised cost per courier-day (km) | gap to oracle | trips with >= 1 forced return | forced returns / trip | planned stations / trip |",
               "|---|---|---|---|---|---|"]
        for arm in ["tsp", "a_point", "b_uniform", "c_rf", "d_qbuf", "e_oracle"]:
            src = a["best_uniform"] if arm == "b_uniform" else arm
            og = a["oracle_gap"].get(src)
            md.append(f"| {arm} | {a['mean_cost'][arm]:.2f} | {'' if og is None else _fmt(og)} | "
                      f"{100 * a['overflow_trip_share'][src]:.1f}% | {a['mean_forced_returns'][src]:.3f} | {a['mean_planned_stations'][src]:.2f} |")
        md += ["", "| RF (c) vs | saving | CI95 | Bonferroni CI (98.3%) | p (raw) | p (Holm) | >= 1% and Holm-significant |",
               "|---|---|---|---|---|---|---|"]
        for name, v in a["comparisons"].items():
            md.append(f"| {name} | {_fmt(v['saving'], 2)} | [{_fmt(v['ci95_lo'], 2)}, {_fmt(v['ci95_hi'], 2)}] | "
                      f"[{_fmt(v['bonf_lo'], 2)}, {_fmt(v['bonf_hi'], 2)}] | {v['p_raw']:.4f} | {v['p_holm']:.4f} | {'yes' if v['ok'] else 'no'} |")
        md += ["", f"City verdict: **{'PASS' if a['pass'] else 'FAIL'}**. Share of judged trips where the plans of (c) and (d) differ: "
               f"{100 * a['share_plans_differ_c_d_full']:.1f}% as full sequences, **{100 * a['share_plans_differ_c_d_core']:.1f}%** in the "
               f"structure (delivery/booked nodes and station visits, candidate-only nodes ignored); realised costs differ on "
               f"{100 * a['share_realised_cost_differs_c_d']:.1f}% of trips. Plans stopped by the time cap: {a['capped_plans']}.", ""]
    n_pass = sum(an[c]["pass"] for c in cities)
    md += ["## Verdict", "",
           f"Cities passing: {n_pass} of {len(cities)} (rule: saving >= 1% with Holm-adjusted CI excluding 0, in >= 2 of 3 cities). "
           f"**G3: {'PASS' if n_pass >= 2 else 'FAIL'}**", ""]
    md += grid_md
    return "\n".join(md)


def forecast_table(cities, FR) -> str:
    lines = ["| city | arm | pinball q=0.9 | pinball q=0.5 |", "|---|---|---|---|"]
    for c in cities:
        J = FR[c][FR[c].half == 2]
        for a in ("own", "pooled", "rf", "gb", "rf_winlen"):
            l9 = weights.pinball(J["T"], J[f"fc_{a}_q0.9"], 0.9).mean()
            l5 = weights.pinball(J["T"], J[f"fc_{a}_q0.5"], 0.5).mean()
            lines.append(f"| {c} | {a}{' (uses window length: leaks, ablation only)' if a == 'rf_winlen' else ''} | {l9:.3f} | {l5:.3f} |")
    return "\n".join(lines)


def grid_section(cities, ROWS, an, best_u) -> list[str]:
    md = ["## Sensitivity grid (descriptive; judged half; arm b fixed from the primary selection)", "",
          "Saving of RF (c) relative to each baseline, point estimate (no CI), by Q percentile and h.", "",
          "| city | Q | h (km) | c_rf cost per trip (km) | saving vs a | vs b | vs d | gap of c to oracle | trips judged |", "|---|---|---|---|---|---|---|---|---|"]
    for c in cities:
        R = ROWS[c]
        J = R[R.half == 2]
        for qp in Q_GRID:
            for h in H_GRID:
                S_ = J[(J.Qp == qp) & (J.h == h)]
                if len(S_) == 0:
                    continue
                tot = {a: S_[S_.arm == a]["cost"].sum() for a in ALL_ARMS}
                tot["b"] = tot[best_u[c]]
                n = int((S_.arm == "c_rf").sum())
                sv = lambda b: 1 - tot["c_rf"] / tot[b] if tot[b] > 0 else float("nan")
                md.append(f"| {c} | p{qp} | {h:g} | {tot['c_rf'] / n:.2f} | {_fmt(sv('a_point'))} | {_fmt(sv('b'))} | {_fmt(sv('d_qbuf'))} | "
                          f"{_fmt(tot['c_rf'] / tot['e_oracle'] - 1)} | {n} |")
    md.append("")
    return md


# ====================================================================== main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=str(OUT_DIR))
    ap.add_argument("--cities", nargs="*", default=CITIES)
    ap.add_argument("--scen", type=int, default=N_SCEN)
    ap.add_argument("--iter", type=int, default=N_ITER)
    ap.add_argument("--boot", type=int, default=N_BOOT)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--grid-frac", type=float, default=1.0, help="share of judged courier-days run on the non-primary grid")
    ap.add_argument("--max-couriers", type=int, default=0, help="debug: limit couriers per city")
    ap.add_argument("--max-blocks", type=int, default=0, help="debug: limit weekly blocks")
    ap.add_argument("--reuse-stage-a", action="store_true")
    ap.add_argument("--geometry", choices=["raw", "aligned"], default="raw")
    a = ap.parse_args(argv)
    out = Path(a.out)
    (out / "cache").mkdir(parents=True, exist_ok=True)
    log = _log
    t0 = time.time()

    # ---- stage A
    SA = {}
    todo = []
    for c in a.cities:
        pth = out / "cache" / f"stage_a_{c}.pkl"
        if a.reuse_stage_a and pth.exists():
            SA[c] = pd.read_pickle(pth)
        else:
            todo.append(c)
    if todo:
        with ProcessPoolExecutor(max_workers=min(a.workers, len(todo))) as ex:
            futs = {c: ex.submit(stage_a, c, a.scen, log, a.max_blocks or None) for c in todo}
            for c, f in futs.items():
                SA[c] = f.result()
                pd.to_pickle(SA[c], out / "cache" / f"stage_a_{c}.pkl")
    log(f"stage A complete ({time.time() - t0:.0f}s)")

    # ---- stage B: primary (all trips) + grid (judged half only, optionally subsampled)
    primary = [PRIMARY]
    grid = [(q, h) for q in Q_GRID for h in H_GRID if (q, h) != PRIMARY]
    jobs, meta = [], []
    for c in a.cities:
        sa = SA[c]
        items = sa["items"][: a.max_couriers] if a.max_couriers else sa["items"]
        for it in items:
            jobs.append((it, sa["Qs"], sa["cen_d"], sa["cen_p"], {"S": a.scen, "n_iter": a.iter, "combos": primary, "geometry": a.geometry}))
            meta.append(("primary", c))
    log(f"stage B primary: {len(jobs)} courier jobs")
    ROWS = {c: [] for c in a.cities}
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        for (kind, c), rows in zip(meta, ex.map(_job, jobs, chunksize=1)):
            ROWS[c] += rows
    for c in a.cities:
        pd.DataFrame(ROWS[c]).to_csv(out / f"rows_{c}.csv", index=False)
    log(f"stage B primary done ({time.time() - t0:.0f}s)")
    an, best_u = {}, {}
    for c in a.cities:
        R = pd.DataFrame(ROWS[c])
        ROWS[c] = R
        an[c] = analyse_city(R, n_boot=a.boot)
        best_u[c] = an[c]["best_uniform"]
        log(f"[{c}] primary verdict {an[c]['pass']}: " + json.dumps({k: round(v['saving'], 4) for k, v in an[c]['comparisons'].items()}))

    # grid on the judged half
    gjobs, gmeta = [], []
    for c in a.cities:
        sa = SA[c]
        items = sa["items"][: a.max_couriers] if a.max_couriers else sa["items"]
        for it in items:
            trs = [t for t in it["trips"] if t["half"] == 2]
            if a.grid_frac < 1.0:
                days = sorted({t["day_idx"] for t in trs})
                keep = {d for d in days if (hash((it["courier_id"], d, SEED)) % 1000) / 1000.0 < a.grid_frac}
                trs = [t for t in trs if t["day_idx"] in keep]
            if not trs:
                continue
            gjobs.append(({**it, "trips": trs}, sa["Qs"], sa["cen_d"], sa["cen_p"], {"S": a.scen, "n_iter": a.iter, "combos": grid, "geometry": a.geometry}))
            gmeta.append(c)
    log(f"stage B grid: {len(gjobs)} courier jobs x {len(grid)} combos")
    GR = {c: [] for c in a.cities}
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        for c, rows in zip(gmeta, ex.map(_job, gjobs, chunksize=1)):
            GR[c] += rows
    ALLROWS = {}
    for c in a.cities:
        G = pd.DataFrame(GR[c])
        G.to_csv(out / f"rows_grid_{c}.csv", index=False)
        ALLROWS[c] = pd.concat([ROWS[c], G], ignore_index=True)
    log(f"stage B grid done ({time.time() - t0:.0f}s)")

    # ---- reports
    counts = {c: SA[c]["counts"] for c in a.cities}
    Qs = {c: SA[c]["Qs"] for c in a.cities}
    FR = {c: SA[c]["forecast_rows"] for c in a.cities}
    for c in a.cities:
        FR[c].drop(columns=[col for col in FR[c].columns if FR[c][col].dtype == object], errors="ignore") \
            .to_csv(out / f"forecasts_{c}.csv", index=False)
    drop = {c: {k: int(ROWS[c][ROWS[c].arm == "c_rf"][k].sum()) for k in ("dropped_del", "dropped_booked", "dropped_pk", "deliv_total", "pk_real")}
            for c in a.cities}
    grid_md = grid_section(a.cities, ALLROWS, an, best_u)
    args = {"S": a.scen, "n_iter": a.iter, "boot": a.boot, "geometry": a.geometry}
    md = summary_md(a.cities, an, counts, Qs, {c: SA[c]["trip_report"] for c in a.cities},
                    {c: SA[c]["sens"] for c in a.cities}, grid_md, forecast_table(a.cities, FR), args).split("\n")
    md += ["", "## Dropped parcels at execution (AOI without training-window coordinates), test trips of eligible couriers", "",
           "| city | deliveries dropped / routable total | booked dropped | realised pickups dropped / routable total |", "|---|---|---|---|"]
    for c in a.cities:
        d = drop[c]
        md.append(f"| {c} | {d['dropped_del']} / {d['deliv_total']} | {d['dropped_booked']} | {d['dropped_pk']} / {d['pk_real']} |")
    (out / "g3_summary.md").write_text("\n".join(md))
    n_pass = sum(an[c]["pass"] for c in a.cities)
    (out / "g3_verdict.json").write_text(json.dumps(
        {"verdict": "PASS" if n_pass >= 2 else "FAIL", "cities_passing": int(n_pass), "primary": {"Q_pct": PRIMARY[0], "h_km": PRIMARY[1]},
         "scenarios": a.scen, "iterations": a.iter, "cities": an, "counts": counts, "Q": {c: {str(k): v for k, v in Qs[c].items()} for c in Qs}},
        indent=2, default=float))
    pd.DataFrame([{"city": c, **v} for c, v in counts.items()]).to_csv(out / "g3_counts.csv", index=False)
    pd.DataFrame([{"city": c, "comparison": k, **v} for c in a.cities for k, v in an[c]["comparisons"].items()]) \
        .to_csv(out / "g3_comparisons.csv", index=False)
    log(f"done ({time.time() - t0:.0f}s)")
    print((out / "g3_summary.md").read_text())


if __name__ == "__main__":
    main()
