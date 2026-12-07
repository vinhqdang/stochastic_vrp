"""Trip segmentation and trip-level context (PROJECT.md section 10, Amendment 2).

A trip is one loading wave of a courier-day.  Delivery accept times of a courier-day are sorted; a
new wave starts when the gap between consecutive accepts exceeds ``gap`` minutes (45 default).  The
departure time is ``t_k`` = last accept of the wave + ``delay`` (10) minutes.  The trip window is
``[t_k, t_{k+1})``; the last window ends at ``day_end`` (21:00 = 1260).  A wave whose departure is at
or after ``day_end`` has an empty window and is dropped (counted).

Pickups of a trip are the courier's pickups with ``pickup_time`` inside the window, by AOI.  Pickups
with a missing ``pickup_time`` or missing ``aoi_id`` are counted and dropped; pickups before the first
departure or after 21:00 belong to no window (counted).

Information at departure (everything passes ``leakage.filter_records`` with cutoff ``t_k`` and is
re-checked with ``assert_no_leakage``):

booked      pickups ACCEPTED before t_k that are NOT YET PICKED UP at t_k (``pickup_time >= t_k``).
            "Not yet picked up" is observable at t_k; the pickup time of such a record is used only
            through this comparison.  It need not fall in this window (it may be collected on a later
            trip): "booked for this window" cannot be known at t_k, so the pending set is the booking
            information.  ``booked_aoi``/``booked_cnt`` give it by AOI.
picked      pickups made before t_k today (accepted before t_k, ``pickup_time < t_k``).
picked_prev pickups made in the previous window [t_{k-1}, t_k) (0 for the first trip).
n_deliv     deliveries of this wave (accepted before t_k);  n_deliv_sofar: all deliveries accepted
            before t_k today.
trip_idx, start_hour (t_k / 60), gap_prev (t_k - t_{k-1}, 0 for the first trip).
G2 lag features (lag1, gap1, lag7, mean14, n_hist, wd, wd_sin, wd_cos, mix_*) from
``context.ContextBuilder`` evaluated with cutoff = the day's FIRST departure t_0 (<= t_k, so a subset
of what is admissible at t_k); its day-d ``booked`` and day-total ``n_deliv`` columns are discarded.

PROTOCOL DEVIATION (reported in the G3 summary): section 10 lists "window length" among the
features at departure.  The window length is ``t_{k+1} - t_k`` and depends on the NEXT wave's accept
times, which are after t_k, so it fails the leakage guard and is NOT a feature of any arm.  The
column ``win_len`` is kept for the descriptive ablation ``rf_winlen`` only.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import context, courier_days, leakage

DAY_END = 1260.0
GAP, DELAY = 45.0, 10.0
STATE_FEATURES = ["booked", "picked", "picked_prev", "n_deliv", "n_deliv_sofar", "trip_idx",
                  "start_hour", "gap_prev"]


# ------------------------------------------------------------------ pure helpers
def segment(acc, gap: float = GAP, delay: float = DELAY, day_end: float = DAY_END):
    """Waves of sorted accept times.

    Returns (wave_of, t_dep, t_end, keep): ``wave_of[i]`` the wave index of the i-th sorted accept,
    per-wave departure, window end and keep flag (departure < day_end)."""
    acc = np.sort(np.asarray(acc, float))
    if len(acc) == 0:
        z = np.zeros(0)
        return np.zeros(0, int), z, z, np.zeros(0, bool)
    new = np.concatenate([[True], np.diff(acc) > gap])
    wave_of = np.cumsum(new) - 1
    starts = np.flatnonzero(new)
    last = np.concatenate([starts[1:], [len(acc)]]) - 1
    t_dep = acc[last] + delay
    t_end = np.minimum(np.concatenate([t_dep[1:], [day_end]]), day_end)
    return wave_of, t_dep, t_end, t_dep < day_end


def window_of(pick, t_dep, t_end):
    """Index of the window containing each pickup time (-1 if none).  Windows are [t_dep, t_end)."""
    pick = np.asarray(pick, float)
    if len(t_dep) == 0:
        return np.full(len(pick), -1)
    k = np.searchsorted(t_dep, pick, side="right") - 1
    ok = (k >= 0) & (pick < t_end[np.clip(k, 0, None)])
    return np.where(ok, k, -1)


def _guarded(acc_abs_df: pd.DataFrame, d: int, t_k: float) -> pd.DataFrame:
    """Records admissible at departure t_k of day d (strictly accepted before it)."""
    rec = leakage.filter_records(acc_abs_df, d, t_k)
    leakage.assert_no_leakage({"pickups": rec}, d, t_k)
    return rec


def booked_state(pk_day: pd.DataFrame, d: int, t_k: float, t_prev: float | None = None) -> dict:
    """Pickup-side information at departure t_k of day d.

    ``pk_day``: the courier's pickup records of day d with columns ``day_idx``, ``accept_time_min``,
    ``accept_time_off``, ``pick_min`` (minutes of the pickup on day d), ``aoi_id``.  Returns
    booked (pending) AOI ids, picked-today and picked-in-previous-window counts."""
    rec = _guarded(pk_day, d, t_k)
    pm = rec["pick_min"].to_numpy(float)
    pend = pm >= t_k                       # status "not yet picked up by t_k"
    done = ~pend
    prev = done & (pm >= (t_prev if t_prev is not None else np.inf))
    aoi = rec["aoi_id"].to_numpy()
    return {"booked_aoi_all": aoi[pend], "n_booked": int(pend.sum()),
            "n_picked": int(done.sum()), "n_picked_prev": int(prev.sum())}


def counts_by_aoi(aoi) -> tuple[np.ndarray, np.ndarray]:
    aoi = np.asarray(aoi)
    if len(aoi) == 0:
        return np.zeros(0, np.int64), np.zeros(0, np.int64)
    u, c = np.unique(aoi.astype(np.int64), return_counts=True)
    return u, c.astype(np.int64)


# ------------------------------------------------------------------ table builder
def build_trip_table(pk: pd.DataFrame, dl: pd.DataFrame, day_map: dict, gap: float = GAP,
                     delay: float = DELAY, day_end: float = DAY_END, with_context: bool = True,
                     builder: context.ContextBuilder | None = None):
    """All trips of all courier-days present in both files.  Returns (trips DataFrame, report dict).

    Columns: courier_id, ds, day_idx, k, t_dep, t_end, win_len, del_aoi, del_cnt, pk_aoi (realised
    pickups' AOIs in the window), booked_aoi, booked_cnt (pending at departure), T (realised pickup
    total), plus the STATE_FEATURES and (with_context) the lag/mix features."""
    cd = courier_days.list_courier_days(pk, dl)
    keys = set(zip(cd.courier_id.astype(int), cd.ds))
    pkk = pk.dropna(subset=["courier_id"]).copy()
    dlk = dl.dropna(subset=["courier_id"]).copy()
    pkk["_c"], dlk["_c"] = pkk["courier_id"].astype(int), dlk["courier_id"].astype(int)
    pkk = pkk[[(c, s) in keys for c, s in zip(pkk["_c"], pkk["ds"])]]
    dlk = dlk[[(c, s) in keys for c, s in zip(dlk["_c"], dlk["ds"])]]
    dlk = dlk.assign(acc=dlk["accept_time_off"] * 1440.0 + dlk["accept_time_min"])
    pkk = pkk.assign(acc=pkk["accept_time_off"] * 1440.0 + pkk["accept_time_min"],
                     pick=pkk["pickup_time_off"] * 1440.0 + pkk["pickup_time_min"])
    rep = {"gap": gap, "courier_days": int(len(cd)),
           "pickups_missing_pickup_time": int(pkk["pickup_time_missing"].sum()),
           "pickups_missing_aoi": int(pkk["aoi_id"].isna().sum()),
           "pickups_total_in_courier_days": int(len(pkk)),
           "deliveries_missing_aoi": int(dlk["aoi_id"].isna().sum()),
           "deliveries_total_in_courier_days": int(len(dlk)),
           "waves_dropped_after_day_end": 0, "deliveries_in_dropped_waves": 0,
           "pickups_before_first_departure": 0, "pickups_after_day_end_or_gap": 0,
           "pickups_in_windows": 0}
    pkk = pkk[~pkk["pickup_time_missing"] & pkk["aoi_id"].notna()]
    dlk = dlk[dlk["aoi_id"].notna()]
    pk_g = {k: g for k, g in pkk.groupby(["_c", "ds"], sort=False)}
    rows = []
    for (c, s), g in dlk.groupby(["_c", "ds"], sort=False):
        d = day_map[s]
        g = g.sort_values("acc")
        acc = g["acc"].to_numpy(float)
        wave_of, t_dep, t_end, keep = segment(acc, gap, delay, day_end)
        rep["waves_dropped_after_day_end"] += int((~keep).sum())
        rep["deliveries_in_dropped_waves"] += int(np.isin(wave_of, np.flatnonzero(~keep)).sum())
        kept = np.flatnonzero(keep)
        if len(kept) == 0:
            continue
        t_dep, t_end = t_dep[kept], t_end[kept]
        aoi_d = g["aoi_id"].to_numpy().astype(np.int64)
        p = pk_g.get((c, s))
        if p is None:
            p = pkk.iloc[0:0]
        pick = p["pick"].to_numpy(float)
        win = window_of(pick, t_dep, t_end)
        rep["pickups_in_windows"] += int((win >= 0).sum())
        rep["pickups_before_first_departure"] += int((pick < t_dep[0]).sum())
        rep["pickups_after_day_end_or_gap"] += int(((win < 0) & (pick >= t_dep[0])).sum())
        pk_day = pd.DataFrame({"day_idx": d, "accept_time_min": p["accept_time_min"].to_numpy(float),
                               "accept_time_off": p["accept_time_off"].to_numpy(float),
                               "pick_min": pick, "aoi_id": p["aoi_id"].to_numpy().astype(np.int64)})
        for j, w in enumerate(kept):
            t = t_dep[j]
            sel = wave_of == w
            du, dc = counts_by_aoi(aoi_d[sel])
            st = booked_state(pk_day, d, t, t_dep[j - 1] if j > 0 else None)
            bu, bc = counts_by_aoi(st["booked_aoi_all"])
            n_so_far = int((acc < t).sum())
            pu = p["aoi_id"].to_numpy().astype(np.int64)[win == j]
            rows.append({
                "courier_id": c, "ds": s, "day_idx": d, "k": j, "t_dep": float(t), "t_end": float(t_end[j]),
                "win_len": float(t_end[j] - t), "del_aoi": du, "del_cnt": dc, "pk_aoi": pu,
                "booked_aoi": bu, "booked_cnt": bc, "T": int(len(pu)),
                "booked": float(st["n_booked"]), "picked": float(st["n_picked"]),
                "picked_prev": float(st["n_picked_prev"]) if j > 0 else 0.0,
                "n_deliv": float(sel.sum()), "n_deliv_sofar": float(n_so_far),
                "trip_idx": float(j), "start_hour": float(t / 60.0),
                "gap_prev": float(t - t_dep[j - 1]) if j > 0 else 0.0})
    T = pd.DataFrame(rows)
    if with_context and len(T):
        if builder is None:
            builder = context.ContextBuilder(pk, dl, day_map, "courier_id")
        lag = {}
        for (c, d), g in T.groupby(["courier_id", "day_idx"]):
            builder.cutoff = float(g["t_dep"].min())      # first departure of the day
            lag[(c, d)] = builder.features(c, int(d))
        builder.cutoff = context.CUTOFF
        lcols = [f for f in builder.feature_names if f not in ("booked", "n_deliv")]
        L = pd.DataFrame([lag[(c, d)] for c, d in zip(T["courier_id"], T["day_idx"])], columns=lcols)
        T = pd.concat([T.reset_index(drop=True), L], axis=1)
    rep["trips"] = int(len(T))
    if len(T):
        per = T.groupby(["courier_id", "ds"]).size()
        rep["trips_per_courier_day_mean"] = float(per.mean())
        rep["trips_per_courier_day_quantiles"] = {str(q): float(per.quantile(q)) for q in (0.1, 0.5, 0.9)}
        for col in ("T", "n_deliv", "win_len"):
            rep[f"{col}_mean"] = float(T[col].mean())
            rep[f"{col}_quantiles"] = {str(q): float(T[col].quantile(q)) for q in (0.1, 0.5, 0.9)}
    return T, rep


def feature_columns(trips: pd.DataFrame) -> list[str]:
    """Columns used as features by every arm (window length excluded: see module docstring)."""
    lag = [c for c in trips.columns if c in context.LAG_FEATURES or c in ("wd", "wd_sin", "wd_cos")
           or c.startswith("mix_")]
    return STATE_FEATURES + lag
