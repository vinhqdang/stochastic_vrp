"""Recorded courier operations for TEMPO experiment R (Meituan, Ele.me).

Implements the data layer of ``papers/tempo/EXPERIMENT_REAL.md`` sections 1, 2
and 3 (data, zones, counts, on-board profiles). Nothing here reads outcomes of
the Ele.me evaluation days; those are gated in ``ev/real_r1.py``.

Conventions (chosen once, fixed before outcomes)
-----------------------------------------------
* Local time is Beijing time, UTC+8 (no DST). Checked on the Meituan data: the
  hour-of-day profile of ``fetch_time`` peaks at 11:00-12:00 and 18:00 local,
  and the Ele.me action times start near 11:00 local on 2020-02-01.
* A day is the local calendar day of Meituan ``dt`` (or the Ele.me file date).
* Usable Meituan event: an order with ``fetch_time > 0``, ``arrive_time > 0``,
  ``fetch_time <= arrive_time`` and both inside the local day. Others are
  dropped and counted per reason in ``meituan_usable_info``.
* Usable Ele.me event: an action point of type PICKUP or DELIVERY with a
  finite positive time on the file's local date, coordinates inside a box
  around Beijing. Ele.me gives no order id, so the unit is the action, not a
  paired order (stated as a limitation). ASSIGN actions are not events.
* Time slots: 30 minutes, 08:00-24:00 local, 32 slots (slot i starts at
  08:00 + 30 i min). Pickups are counted by their pickup time (``fetch_time``
  or the PICKUP action time). Events outside 08:00-24:00 are not counted in
  slots but do enter the on-board profile.
* Courier on-board profile of a courier-day: +1 at each usable pickup, -1 at
  each usable delivery, ordered by time; at equal times the drop (-1) is
  processed first, so the peak is not overstated. The peak is the maximum of
  the cumulative count, starting from 0.
* Ele.me zones: k-means (random_state 0, n_init 10) on the pickup coordinates
  of the HISTORY days only (days 1-14), in a km projection about their
  centroid, with K = max(8, round(orders per day / 2500)) where orders per day
  is the mean number of usable pickups on the history days. All pickups of all
  days are then assigned to the fitted centres.
* Meituan zones: ``da_id`` values with at least 200 usable pickups per day on
  average over the 8 days. Pickups in other zones are excluded from the
  analysis (they are reported).

Downloads are pinned: ``svrpspd_wdro/data/real_pins.json`` holds SHA-256 and
byte size of every raw file. Raw files and derived count tables live in
``svrpspd_wdro/data/meituan/`` and ``svrpspd_wdro/data/eleme/``, which are
git-ignored.
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
import math
import os
import urllib.request
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

ROOT = Path(__file__).resolve().parents[1]          # svrpspd_wdro/
DATA = ROOT / "data"
MEITUAN_DIR = DATA / "meituan"
ELEME_DIR = DATA / "eleme"
PINS_PATH = DATA / "real_pins.json"
RESULTS = ROOT / "results" / "tempo_real"

MEITUAN_ZIP_NAME = "all_waybill_info_meituan_0322.csv.zip"
MEITUAN_CSV_NAME = "all_waybill_info_meituan_0322.csv"
MEITUAN_REPO = "meituan/Meituan-INFORMS-TSL-Research-Challenge"
MEITUAN_REPO_COMMIT = "1f9b4288cee5a78d1e5da007fc306bbaa662fc6d"
ELEME_DOI = "10.6084/m9.figshare.29314796.v1"
ELEME_ARTICLE = 29314796

TZ_OFFSET = 8 * 3600                  # Beijing, UTC+8
DAY_S = 86400
OPEN_S = 8 * 3600                     # 08:00 local
SLOT_S = 1800
N_SLOTS = 32                          # 08:00-24:00 in 30-minute slots
MIN_ZONE_PICKUPS_PER_DAY = 200.0
ELEME_HISTORY_DAYS = 14
ELEME_DAYS = 28
BJ_BOX = (115.4, 117.6, 39.4, 41.2)   # lng0, lng1, lat0, lat1
ELEME_PICKUP_PER_ZONE = 2500.0
ELEME_MIN_K = 8
ELEME_ACTION_TYPES = ("PICKUP", "DELIVERY")


# ============================================================
# Pins and downloads
# ============================================================


def sha256_file(path, chunk: int = 1 << 20):
    """(sha256 hex, byte size) of a file, streamed."""
    h = hashlib.sha256()
    n = 0
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
            n += len(b)
    return h.hexdigest(), n


def load_pins(path=PINS_PATH) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def verify_pin(path, pins: dict, key: str) -> None:
    """Raise ValueError unless the file matches its pinned SHA-256 and size."""
    want = pins["files"][key]
    sha, n = sha256_file(path)
    if n != want["bytes"] or sha != want["sha256"]:
        raise ValueError(f"pin mismatch for {key}: got {sha} / {n} bytes")


def download_checked(url: str, dest, size: int, md5: str | None = None,
                     timeout: int = 900) -> dict:
    """Stream ``url`` to ``dest`` (atomic rename). Checks the byte size and,
    when given, the MD5 supplied by the host. Returns the SHA-256 and size."""
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size == size:
        sha, n = sha256_file(dest)
        return {"sha256": sha, "bytes": n}
    part = dest.with_name(dest.name + ".part")
    h_md5, h_sha = hashlib.md5(), hashlib.sha256()
    n = 0
    req = urllib.request.Request(url, headers={"User-Agent": "research-download"})
    with urllib.request.urlopen(req, timeout=timeout) as r, open(part, "wb") as f:
        while True:
            b = r.read(1 << 20)
            if not b:
                break
            f.write(b)
            h_md5.update(b)
            h_sha.update(b)
            n += len(b)
    if n != size or (md5 is not None and h_md5.hexdigest() != md5):
        part.unlink(missing_ok=True)
        raise ValueError(f"download check failed for {dest.name}: {n} bytes")
    os.replace(part, dest)
    return {"sha256": h_sha.hexdigest(), "bytes": n}


def figshare_eleme_files() -> list:
    """Daily route files of the Ele.me Figshare article (name, url, size, md5).

    The all-days merged file and the HTML visualisation are excluded: the
    daily files are the same data, and the merged file alone is 1.34 GB."""
    url = f"https://api.figshare.com/v2/articles/{ELEME_ARTICLE}"
    with urllib.request.urlopen(url, timeout=120) as r:
        art = json.loads(r.read().decode("utf-8"))
    out = []
    for f in art["files"]:
        if f["name"].startswith("DeliveryRoutes_2020") and f["name"].endswith(".geojson"):
            out.append((f["name"], f["download_url"], int(f["size"]), f["supplied_md5"]))
    return sorted(out)


# ============================================================
# Time helpers
# ============================================================


def local_day_start(dt_int: int) -> int:
    """Epoch seconds of local midnight (UTC+8) of a yyyymmdd integer."""
    s = str(int(dt_int))
    d = _dt.datetime(int(s[:4]), int(s[4:6]), int(s[6:8]),
                     tzinfo=_dt.timezone(_dt.timedelta(seconds=TZ_OFFSET)))
    return int(d.timestamp())


def slot_index(t, day_start) -> np.ndarray:
    """30-minute slot (0..31) of epoch times ``t`` on the day starting at
    ``day_start`` (local midnight), or -1 outside 08:00-24:00 or the day."""
    t = np.asarray(t, dtype=float)
    rel = t - day_start - OPEN_S
    inside_day = (t - day_start >= 0) & (t - day_start < DAY_S)
    idx = np.floor(rel / SLOT_S).astype(int)
    ok = inside_day & (rel >= 0) & (idx < N_SLOTS)
    return np.where(ok, idx, -1)


def ymd_to_epoch_day(y: int, m: int, d: int) -> int:
    """Days since 1970-01-01 of a calendar date (used for Ele.me local dates)."""
    return (_dt.date(y, m, d) - _dt.date(1970, 1, 1)).days


def local_epoch_day(t) -> np.ndarray:
    """Local (UTC+8) day number of epoch times."""
    return np.floor((np.asarray(t, dtype=float) + TZ_OFFSET) / DAY_S).astype(int)


# ============================================================
# Meituan
# ============================================================

MT_COLS = ["dt", "order_id", "courier_id", "da_id", "is_courier_grabbed",
           "poi_id", "fetch_time", "arrive_time", "sender_lng", "sender_lat"]


def read_meituan(zip_path=None) -> pd.DataFrame:
    """Waybill table with the columns used here (all 654,343 rows)."""
    zip_path = MEITUAN_DIR / MEITUAN_ZIP_NAME if zip_path is None else Path(zip_path)
    with zipfile.ZipFile(zip_path) as z:
        with z.open(MEITUAN_CSV_NAME) as f:
            df = pd.read_csv(f, usecols=MT_COLS)
    df["dt"] = df["dt"].astype(np.int64)
    for c in ("fetch_time", "arrive_time"):
        df[c] = df[c].astype(np.float64)
    return df.reset_index(drop=True)


def meituan_usable(df: pd.DataFrame):
    """Usable mask and a dict of counts per filter (see module docstring)."""
    dts = np.sort(df["dt"].unique())
    ds = {int(d): local_day_start(d) for d in dts}
    ds_row = df["dt"].map(ds).to_numpy(dtype=float)
    f = df["fetch_time"].to_numpy(dtype=float)
    a = df["arrive_time"].to_numpy(dtype=float)
    both = (f > 0) & (a > 0)
    order = both & (f <= a)
    inday = (f - ds_row >= 0) & (f - ds_row < DAY_S) & (a - ds_row >= 0) & (a - ds_row < DAY_S)
    usable = order & inday
    info = {
        "waybills": int(len(df)),
        "days": int(len(dts)),
        "couriers": int(df["courier_id"].nunique()),
        "zones_all": int(df["da_id"].nunique()),
        "both_times_nonzero": int(both.sum()),
        "fetch_le_arrive": int(order.sum()),
        "inside_local_day": int(usable.sum()),
        "usable": int(usable.sum()),
        "usable_share": float(usable.mean()),
        "usable_share_of_nonzero": float(usable.sum() / max(both.sum(), 1)),
        "grabbed_waybills": int((df["is_courier_grabbed"] == 1).sum()),
    }
    # G1 definition (EXPERIMENT_REAL.md changelog 2026-12-13): the share is taken over
    # waybills assigned to a courier (is_courier_grabbed == 1) that carry event times.
    # Waybills never picked up (no fetch or arrive time) are offers that did not become
    # tours: they are excluded from the denominator and counted separately.
    assigned = (df["is_courier_grabbed"] == 1).to_numpy()
    denom = assigned & both
    info.update({
        "assigned": int(assigned.sum()),
        "assigned_with_times": int(denom.sum()),
        "assigned_without_times": int((assigned & ~both).sum()),
        "never_picked_up": int((~both).sum()),
        "usable_assigned": int((usable & denom).sum()),
        "usable_share_assigned": float((usable & denom).sum() / max(denom.sum(), 1)),
    })
    return usable, info


def meituan_day_list(df: pd.DataFrame) -> list:
    return [int(d) for d in np.sort(df["dt"].unique())]


def meituan_zones(df_usable: pd.DataFrame, days: list) -> tuple:
    """Qualifying da_id values (>= MIN_ZONE_PICKUPS_PER_DAY usable pickups per
    day on average over ``days``), sorted, and their mean daily pickups."""
    counts = df_usable.groupby("da_id").size() / float(len(days))
    qual = counts[counts >= MIN_ZONE_PICKUPS_PER_DAY].sort_index()
    return [int(z) for z in qual.index], qual


def meituan_pickup_counts(df_usable: pd.DataFrame, zones: list, days: list):
    """N[z, s, t]: usable pickups by zone (da_id), 30-minute slot (fetch time)
    and day index (position in ``days``). Zones outside ``zones`` are ignored.
    Returns (N, zone_ids, days)."""
    zi = {z: i for i, z in enumerate(zones)}
    di = {d: i for i, d in enumerate(days)}
    N = np.zeros((len(zones), N_SLOTS, len(days)), dtype=np.int64)
    dts = df_usable["dt"].to_numpy()
    ds_map = {d: local_day_start(d) for d in days}
    fet = df_usable["fetch_time"].to_numpy(dtype=float)
    das = df_usable["da_id"].to_numpy()
    for d in days:
        m = (dts == d) & np.isin(das, zones)
        if not m.any():
            continue
        s = slot_index(fet[m], ds_map[d])
        zz = np.array([zi[int(x)] for x in das[m]], dtype=int)
        ok = s >= 0
        np.add.at(N, (zz[ok], s[ok], di[d]), 1)
    return N, list(zones), list(days)


def onboard_events(courier, day_key, t, delta) -> pd.DataFrame:
    """Sorted courier-day event table (drops before pickups at equal times).
    Columns: courier, day, t, delta, cum (on-board count after the event)."""
    ev = pd.DataFrame({"courier": np.asarray(courier), "day": np.asarray(day_key),
                       "t": np.asarray(t, dtype=float),
                       "delta": np.asarray(delta, dtype=int)})
    ev = ev.sort_values(["courier", "day", "t", "delta"], kind="mergesort")
    ev["cum"] = ev.groupby(["courier", "day"])["delta"].cumsum()
    return ev.reset_index(drop=True)


def courier_day_profile(ev: pd.DataFrame) -> pd.DataFrame:
    """Per courier-day from a sorted event table (``onboard_events`` output):
    number of pickups, peak on-board count (>= 0) and a flag for a load that
    rises again after a fall (a drop followed later by a pickup)."""
    keys = [ev["courier"], ev["day"]]
    peak = ev.groupby(keys)["cum"].max().clip(lower=0)
    n_pick = (ev["delta"] > 0).groupby(keys).sum()
    seen_drop = (ev["delta"] < 0).groupby(keys).cumsum()
    rise_after = ((ev["delta"] > 0) & (seen_drop > 0)).groupby(keys).any()
    out = pd.DataFrame({"peak": peak, "n_pickups": n_pick,
                        "rises_after_fall": rise_after})
    out.index.names = ["courier", "day"]
    return out.reset_index()


def meituan_profiles(df_usable: pd.DataFrame) -> pd.DataFrame:
    """Courier-day profiles of usable Meituan orders: +1 at fetch, -1 at arrive."""
    n = len(df_usable)
    ev = onboard_events(
        np.concatenate([df_usable["courier_id"].to_numpy()] * 2),
        np.concatenate([df_usable["dt"].to_numpy()] * 2),
        np.concatenate([df_usable["fetch_time"].to_numpy(),
                        df_usable["arrive_time"].to_numpy()]),
        np.concatenate([np.ones(n, int), -np.ones(n, int)]))
    return courier_day_profile(ev)


# ============================================================
# Ele.me
# ============================================================


def parse_eleme_file(path) -> dict:
    """Action points and route count of one daily Ele.me GeoJSON file."""
    with open(path, "rb") as f:
        d = json.load(f)
    rows = []
    n_routes = 0
    for ft in d["features"]:
        p = ft.get("properties") or {}
        kind = p.get("feature_type")
        if kind == "route":
            n_routes += 1
            continue
        if kind != "action_point":
            continue
        lng, lat = ft["geometry"]["coordinates"][:2]
        rows.append((p.get("courier_id"), p.get("Route_id"), p.get("date"),
                     p.get("action_type"), p.get("act_time"), p.get("act_order"),
                     lng, lat))
    df = pd.DataFrame(rows, columns=["courier", "route", "date", "action",
                                     "t", "act_order", "lng", "lat"])
    return {"name": Path(path).name, "routes": n_routes, "actions": df}


def parse_eleme_all(files: list, workers: int = 3) -> dict:
    """Parse daily files (paths) with a small process pool; cache-free."""
    out = {}
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for res in ex.map(parse_eleme_file, files):
            out[res["name"]] = res
    return out


def eleme_usable(actions: pd.DataFrame, file_date: int) -> tuple:
    """Usable mask for one file's actions, and counts. ``file_date`` is yyyymmdd."""
    y, m, d = int(str(file_date)[:4]), int(str(file_date)[4:6]), int(str(file_date)[6:8])
    want = ymd_to_epoch_day(y, m, d)
    t = actions["t"].to_numpy(dtype=float) if len(actions) else np.array([])
    fin = np.isfinite(t) & (t > 0)
    lng = actions["lng"].to_numpy(dtype=float) if len(actions) else np.array([])
    lat = actions["lat"].to_numpy(dtype=float) if len(actions) else np.array([])
    box = (lng >= BJ_BOX[0]) & (lng <= BJ_BOX[1]) & (lat >= BJ_BOX[2]) & (lat <= BJ_BOX[3])
    is_ev = actions["action"].isin(ELEME_ACTION_TYPES).to_numpy() if len(actions) else np.array([], bool)
    sameday = np.zeros(len(t), dtype=bool)
    if fin.any():
        sameday[fin] = local_epoch_day(t[fin]) == want
    usable = is_ev & fin & sameday & box
    is_pick = (actions["action"] == "PICKUP").to_numpy() if len(actions) else np.array([], bool)
    info = {"events": int(is_ev.sum()), "pickups": int(is_pick.sum()),
            "usable": int(usable.sum()),
            "usable_share": float(usable.sum() / max(is_ev.sum(), 1))}
    return usable, info


def eleme_km(lng, lat, lng0, lat0) -> np.ndarray:
    x = (np.asarray(lng) - lng0) * 111.32 * math.cos(math.radians(lat0))
    y = (np.asarray(lat) - lat0) * 110.57
    return np.column_stack([x, y])


def eleme_k(orders_per_day: float) -> int:
    """K = max(8, round(orders per day / 2500))."""
    return int(max(ELEME_MIN_K, round(orders_per_day / ELEME_PICKUP_PER_ZONE)))


def eleme_fit_zones(hist_pickups: pd.DataFrame, K: int, seed: int = 0):
    """Fit k-means on history pickup coordinates. Returns (model, lng0, lat0)."""
    lng0 = float(hist_pickups["lng"].mean())
    lat0 = float(hist_pickups["lat"].mean())
    X = eleme_km(hist_pickups["lng"], hist_pickups["lat"], lng0, lat0)
    model = KMeans(n_clusters=K, n_init=10, random_state=seed).fit(X)
    return model, lng0, lat0


def eleme_assign(model, lng0, lat0, pickups: pd.DataFrame) -> np.ndarray:
    return model.predict(eleme_km(pickups["lng"], pickups["lat"], lng0, lat0))


def eleme_pickup_counts(pick: pd.DataFrame, labels: np.ndarray, K: int, days: list):
    """N[z, s, t] for Ele.me pickups. ``pick`` has columns date (yyyymmdd) and t."""
    N = np.zeros((K, N_SLOTS, len(days)), dtype=np.int64)
    di = {d: i for i, d in enumerate(days)}
    for d in days:
        m = (pick["date"].to_numpy() == d)
        if not m.any():
            continue
        s = slot_index(pick["t"].to_numpy(dtype=float)[m], local_day_start(d))
        z = labels[m]
        ok = s >= 0
        np.add.at(N, (z[ok], s[ok], di[d]), 1)
    return N


def eleme_profiles(events: pd.DataFrame) -> pd.DataFrame:
    """Courier-day profiles from usable PICKUP (+1) and DELIVERY (-1) actions.
    ``events`` columns: courier, date, t, action."""
    delta = np.where(events["action"].to_numpy() == "PICKUP", 1, -1)
    ev = onboard_events(events["courier"].to_numpy(), events["date"].to_numpy(),
                        events["t"].to_numpy(dtype=float), delta)
    return courier_day_profile(ev)
