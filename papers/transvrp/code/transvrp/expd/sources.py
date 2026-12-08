"""D1: recorded unit-day count sources (EXPERIMENT_D.md sections 2.1 to 2.3).

Four sources: LaDe pickups and deliveries for cities hz, cq, sh (AOI units), and Divvy
Chicago bike share in 2024 (station units, one shared unit list for pickups and
deliveries). Each source gives unit-day count matrices, unit coordinates, the usable
day list (chronological), its weekday per usable day and the 50/15/35 split.

Data rule: this module computes only what the filters of sections 2.1 and 2.2 need and
returns the arrays. The CLI prints counts and dates only.

Self-contained: nothing is imported from papers/pickcast or svrpspd_wdro. The LaDe
day-order and download-pin logic is copied in spirit from pickcast/code/pickcast/data.py.

Judgment calls (recorded in the D1 report):
- LaDe weekday: the year is not in the data, so weekday = (1-based day of year of ds,
  fixed non-leap calendar) mod 7. Only relative weekday classes matter for the ratios.
- Divvy weekday: the true 2024 weekday (Monday = 0), since the dates are known.
- Divvy "at least one start and one end on 90% of days" is read as: on at least 90% of
  days the station has both at least one start and at least one end.
- Divvy usable days: every calendar day in the monthly files (2024-04-01 to 2024-10-31,
  214 days), as section 2.2 states that all days are usable.
- LaDe unit coordinates are medians over the unit's records on usable days.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

SOURCES = ("hz", "cq", "sh", "divvy")

CODE_DIR = Path(__file__).resolve().parents[2]
CACHE_DIR = CODE_DIR / "data_cache"
PINS_LADE = CODE_DIR / "data_pins_lade.json"
PINS_DIVVY = CODE_DIR / "data_pins_divvy.json"

# --- rule constants (section 2) -------------------------------------------------------
LADE_WINDOW = 60          # last 60 distinct ds values for the usable-day median
LADE_USABLE_FRAC = 0.5    # city totals at least 0.5 x median
LADE_ACTIVE_DAY_FRAC = 0.8
LADE_ACTIVE_MEAN = 3.0
DIVVY_ACTIVE_DAY_FRAC = 0.9
DIVVY_ACTIVE_MEAN = 5.0
HIST_FRAC_NUM, HIST_FRAC_DEN = 50, 100   # 50% history
DEV_FRAC_NUM, DEV_FRAC_DEN = 15, 100     # 15% dev, rest test

# --- LaDe download (same commit and file layout as pickcast) -------------------------
LADE_COMMIT = "be2cec02775cafc8d52230303f32134382bcc50b"
LADE_BASE_URL = f"https://huggingface.co/datasets/Cainiao-AI/LaDe/resolve/{LADE_COMMIT}"
LADE_COLS = ["aoi_id", "ds", "lng", "lat"]

# --- Divvy ---------------------------------------------------------------------------
DIVVY_BASE_URL = "https://divvy-tripdata.s3.amazonaws.com"
DIVVY_MONTHS = ["202404", "202405", "202406", "202407", "202408", "202409", "202410"]
DIVVY_START = "2024-04-01"
DIVVY_END = "2024-10-31"

_MONTH_START = np.concatenate([[0], np.cumsum([31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30])])


class PinMismatch(RuntimeError):
    """Downloaded or cached file does not match its recorded SHA-256 pin."""


@dataclass
class UnitDay:
    ids: np.ndarray      # (n,) str unit identifiers (AOI id, or station id)
    xy: np.ndarray       # (n, 2) (lat, lng) medians
    counts: np.ndarray   # (n, n_days) float counts over usable days


@dataclass
class Source:
    name: str
    days: list           # usable day labels, chronological
    split: dict          # 'history' | 'dev' | 'test' -> int index arrays into days
    dow: np.ndarray      # (n_days,) weekday per usable day (int)
    pick: UnitDay
    deliv: UnitDay

    @property
    def n_days(self) -> int:
        return len(self.days)


# ======================================================================================
# Pure rules (testable without any download)
# ======================================================================================

def split_indices(n: int) -> dict:
    """Section 2.3: floor(50%) history, floor(15%) dev, rest test, in date order."""
    n_hist = (HIST_FRAC_NUM * n) // HIST_FRAC_DEN
    n_dev = (DEV_FRAC_NUM * n) // DEV_FRAC_DEN
    return {
        "history": np.arange(0, n_hist),
        "dev": np.arange(n_hist, n_hist + n_dev),
        "test": np.arange(n_hist + n_dev, n),
    }


def usable_day_mask(pick_tot, deliv_tot, window: int | None = None,
                    frac: float | None = None) -> np.ndarray:
    """Section 2.1: day usable when the pickup total and the delivery total are each at
    least ``frac`` times the median of that total over the last ``window`` days.
    Defaults are read at call time from the module constants."""
    window = LADE_WINDOW if window is None else window
    frac = LADE_USABLE_FRAC if frac is None else frac
    pick_tot = np.asarray(pick_tot, dtype=float)
    deliv_tot = np.asarray(deliv_tot, dtype=float)
    med_p = np.median(pick_tot[-window:])
    med_d = np.median(deliv_tot[-window:])
    return (pick_tot >= frac * med_p) & (deliv_tot >= frac * med_d)


def lade_active_mask(counts) -> np.ndarray:
    """Section 2.1: positive count on at least 80% of usable days and mean >= 3 per day."""
    counts = np.asarray(counts, dtype=float)
    if counts.shape[1] == 0:
        return np.zeros(counts.shape[0], dtype=bool)
    pos_frac = (counts > 0).mean(axis=1)
    return (pos_frac >= LADE_ACTIVE_DAY_FRAC) & (counts.mean(axis=1) >= LADE_ACTIVE_MEAN)


def divvy_active_mask(starts, ends) -> np.ndarray:
    """Section 2.2: on at least 90% of days the station has >= 1 start and >= 1 end,
    and mean starts >= 5 and mean ends >= 5 per day."""
    starts = np.asarray(starts, dtype=float)
    ends = np.asarray(ends, dtype=float)
    both = ((starts > 0) & (ends > 0)).mean(axis=1) >= DIVVY_ACTIVE_DAY_FRAC
    return both & (starts.mean(axis=1) >= DIVVY_ACTIVE_MEAN) & (ends.mean(axis=1) >= DIVVY_ACTIVE_MEAN)


def _count_table(units, days_, ids, days) -> np.ndarray:
    """(len(ids), len(days)) counts of records whose (unit, day) fall in the index."""
    ui = pd.Index(ids).get_indexer(units)
    di = pd.Index(days).get_indexer(days_)
    ok = (ui >= 0) & (di >= 0)
    C = np.zeros((len(ids), len(days)))
    np.add.at(C, (ui[ok], di[ok]), 1.0)
    return C


def _median_xy(units, lat, lng, ids) -> np.ndarray:
    df = pd.DataFrame({"u": units, "lat": lat, "lng": lng})
    med = df.groupby("u")[["lat", "lng"]].median()
    return med.reindex(list(ids)).to_numpy(dtype=float)


def lade_dow(ds: str) -> int:
    """Weekday class of a LaDe day key MMDD under a fixed non-leap calendar."""
    m, d = int(ds[:2]), int(ds[2:])
    return int((_MONTH_START[m - 1] + d) % 7)


def lade_day_order(ds_values) -> list:
    """Chronological order of MMDD keys (rotated if the span wraps the year)."""
    uniq = sorted(set(ds_values))
    doy = [int(_MONTH_START[int(s[:2]) - 1] + int(s[2:])) for s in uniq]
    if len(uniq) > 1:
        gaps = [(doy[(i + 1) % len(doy)] - doy[i]) % 365 for i in range(len(doy))]
        i = int(np.argmax(gaps))
        if gaps[i] > 180:
            uniq = uniq[i + 1:] + uniq[:i + 1]
    return uniq


def _lade_label(ds: str) -> str:
    return f"{ds[:2]}-{ds[2:]}"


# ======================================================================================
# Frame -> Source builders (pure; used by the loaders and by tests)
# ======================================================================================

def _lade_unit_table(df: pd.DataFrame, days_sel: list):
    """Unit ids (sorted), median (lat, lng) and counts over ``days_sel``."""
    sub = df[df["ds"].isin(days_sel)].dropna(subset=["aoi_id"])
    ids = np.array(sorted(sub["aoi_id"].unique()), dtype=str)
    counts = _count_table(sub["aoi_id"].to_numpy(), sub["ds"].to_numpy(), ids, days_sel)
    xy = _median_xy(sub["aoi_id"].to_numpy(), sub["lat"].to_numpy(float),
                    sub["lng"].to_numpy(float), ids)
    return ids, xy, counts


def lade_from_frames(name: str, pick_df: pd.DataFrame, deliv_df: pd.DataFrame,
                     window: int | None = None) -> Source:
    """Build a LaDe source from typed frames with columns aoi_id (str), ds (MMDD str),
    lng, lat. Pickup and delivery frames are the two files of one city."""
    days_all = lade_day_order(list(pick_df["ds"]) + list(deliv_df["ds"]))
    pos = {d: i for i, d in enumerate(days_all)}
    pick_tot = np.bincount([pos[d] for d in pick_df["ds"]], minlength=len(days_all)).astype(float)
    deliv_tot = np.bincount([pos[d] for d in deliv_df["ds"]], minlength=len(days_all)).astype(float)
    usable = usable_day_mask(pick_tot, deliv_tot, window=window)
    days = [days_all[i] for i in np.flatnonzero(usable)]
    if not days:
        raise ValueError(f"{name}: no usable days")

    p_ids, p_xy, p_c = _lade_unit_table(pick_df, days)
    d_ids, d_xy, d_c = _lade_unit_table(deliv_df, days)
    p_keep = lade_active_mask(p_c)
    d_keep = lade_active_mask(d_c)

    pick = UnitDay(p_ids[p_keep], p_xy[p_keep], p_c[p_keep])
    deliv = UnitDay(d_ids[d_keep], d_xy[d_keep], d_c[d_keep])
    return Source(
        name=name,
        days=[_lade_label(d) for d in days],
        split=split_indices(len(days)),
        dow=np.array([lade_dow(d) for d in days], dtype=int),
        pick=pick,
        deliv=deliv,
    )


def divvy_from_frames(starts: pd.DataFrame, ends: pd.DataFrame, days: list,
                      name: str = "divvy") -> Source:
    """Build the Divvy source. ``starts`` has columns station (str), day (YYYY-MM-DD),
    lat, lng (trip start coordinates); ``ends`` has station and day. Records whose
    station id is missing must already be dropped. Every day of ``days`` is usable."""
    stations = np.array(sorted(set(starts["station"]) | set(ends["station"])), dtype=str)
    s_c = _count_table(starts["station"].to_numpy(), starts["day"].to_numpy(), stations, days)
    e_c = _count_table(ends["station"].to_numpy(), ends["day"].to_numpy(), stations, days)
    keep = divvy_active_mask(s_c, e_c)
    xy = _median_xy(starts["station"].to_numpy(), starts["lat"].to_numpy(float),
                    starts["lng"].to_numpy(float), stations)
    ids = stations[keep]
    unit_pick = UnitDay(ids, xy[keep], s_c[keep])
    unit_deliv = UnitDay(ids.copy(), xy[keep].copy(), e_c[keep])
    dow = np.array([pd.Timestamp(d).weekday() for d in days], dtype=int)
    return Source(name=name, days=list(days), split=split_indices(len(days)), dow=dow,
                  pick=unit_pick, deliv=unit_deliv)


# ======================================================================================
# Downloads with SHA-256 pins
# ======================================================================================

def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _read_pins(pins_path) -> dict:
    p = Path(pins_path)
    return json.loads(p.read_text()) if p.exists() else {}


def verify_pin(path, key: str, pins_path, extra: dict | None = None) -> str:
    """Check ``path`` against the pin for ``key``. Trust on first use: a missing pin is
    recorded. Raises PinMismatch when a recorded pin disagrees."""
    digest = sha256_file(path)
    pins = _read_pins(pins_path)
    if key in pins:
        if pins[key]["sha256"] != digest:
            raise PinMismatch(f"{key}: sha256 {digest} != pinned {pins[key]['sha256']}")
    else:
        pins[key] = {"sha256": digest, "bytes": os.path.getsize(path), **(extra or {})}
        Path(pins_path).write_text(json.dumps(pins, indent=2, sort_keys=True) + "\n")
    return digest


def _stream_download(url: str, dest: Path) -> None:
    """Stream ``url`` into ``dest`` (the caller owns the temporary name and the rename)."""
    with urllib.request.urlopen(url, timeout=120) as r, open(dest, "wb") as f:
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)


def fetch_lade(kind: str, city: str, cache_dir=CACHE_DIR, pins_path=PINS_LADE) -> Path:
    """Cached LaDe CSV (download if absent), verified against its pin."""
    dest = Path(cache_dir) / "lade" / f"{kind}_{city}.csv"
    key = f"{kind}_{city}"
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        url = f"{LADE_BASE_URL}/{kind}/{kind}_{city}.csv"
        tmp = dest.with_name(dest.name + ".part")
        _stream_download(url, tmp)
        try:
            verify_pin(tmp, key, pins_path, {"commit": LADE_COMMIT, "url": url})
        except PinMismatch:
            tmp.unlink(missing_ok=True)
            raise
        tmp.rename(dest)
    else:
        verify_pin(dest, key, pins_path, {"commit": LADE_COMMIT})
    return dest


def fetch_divvy(month: str, cache_dir=CACHE_DIR, pins_path=PINS_DIVVY) -> Path:
    """Cached Divvy monthly zip (download if absent), trust-on-first-use pinned."""
    dest = Path(cache_dir) / "divvy" / f"{month}-divvy-tripdata.zip"
    key = f"divvy_{month}"
    dest.parent.mkdir(parents=True, exist_ok=True)
    url = f"{DIVVY_BASE_URL}/{month}-divvy-tripdata.zip"
    if not dest.exists():
        tmp = dest.with_name(dest.name + ".part")
        _stream_download(url, tmp)
        try:
            verify_pin(tmp, key, pins_path, {"url": url})
        except PinMismatch:
            tmp.unlink(missing_ok=True)
            raise
        tmp.rename(dest)
    else:
        verify_pin(dest, key, pins_path, {"url": url})
    return dest


def _read_divvy_month(zip_path: Path) -> pd.DataFrame:
    """Read the single CSV member of a monthly zip (read in memory, nothing extracted)."""
    cols = ["started_at", "ended_at", "start_station_id", "end_station_id",
            "start_lat", "start_lng"]
    with zipfile.ZipFile(zip_path) as z:
        members = [n for n in z.namelist() if n.lower().endswith(".csv") and not n.startswith("__MACOSX")]
        if len(members) != 1:
            raise ValueError(f"{zip_path.name}: expected one CSV member, found {len(members)}")
        with z.open(members[0]) as f:
            return pd.read_csv(f, dtype=str, usecols=cols)


_DAY_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def divvy_frames_from_raw(raw: pd.DataFrame):
    """Starts and ends frames from raw trip rows (one month or several). Day = local date
    string of started_at (starts) or ended_at (ends). Rows with a missing station id on
    the relevant side, or a malformed date, are dropped."""
    def _text(col):
        return raw[col].fillna("").astype(str).str.strip()

    st_id, en_id = _text("start_station_id"), _text("end_station_id")
    st_day, en_day = _text("started_at").str.slice(0, 10), _text("ended_at").str.slice(0, 10)
    ok_s = ((st_id != "") & st_day.str.match(_DAY_RE.pattern)).to_numpy()
    ok_e = ((en_id != "") & en_day.str.match(_DAY_RE.pattern)).to_numpy()
    starts = pd.DataFrame({
        "station": st_id.to_numpy()[ok_s],
        "day": st_day.to_numpy()[ok_s],
        "lat": pd.to_numeric(raw["start_lat"], errors="coerce").to_numpy(float)[ok_s],
        "lng": pd.to_numeric(raw["start_lng"], errors="coerce").to_numpy(float)[ok_s],
    })
    ends = pd.DataFrame({
        "station": en_id.to_numpy()[ok_e],
        "day": en_day.to_numpy()[ok_e],
    })
    return starts, ends


def divvy_days() -> list:
    return [d.strftime("%Y-%m-%d") for d in pd.date_range(DIVVY_START, DIVVY_END, freq="D")]


# ======================================================================================
# Loading, caching and the public entry point
# ======================================================================================

def _build_lade(city: str, cache_dir: Path) -> Source:
    pick = pd.read_csv(fetch_lade("pickup", city, cache_dir), usecols=LADE_COLS,
                       dtype={"aoi_id": str, "ds": str, "lng": float, "lat": float})
    deliv = pd.read_csv(fetch_lade("delivery", city, cache_dir), usecols=LADE_COLS,
                        dtype={"aoi_id": str, "ds": str, "lng": float, "lat": float})
    for df in (pick, deliv):
        df["ds"] = df["ds"].str.strip().str.zfill(4)
    return lade_from_frames(city, pick, deliv)


def _build_divvy(cache_dir: Path) -> Source:
    raws = [_read_divvy_month(fetch_divvy(m, cache_dir)) for m in DIVVY_MONTHS]
    raw = pd.concat(raws, ignore_index=True)
    starts, ends = divvy_frames_from_raw(raw)
    return divvy_from_frames(starts, ends, divvy_days(), name="divvy")


def _cache_paths(name: str, cache_dir: Path):
    return cache_dir / f"expd_{name}.npz", cache_dir / f"expd_{name}.json"


def save_source(src: Source, cache_dir=CACHE_DIR) -> None:
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    npz, js = _cache_paths(src.name, cache_dir)
    np.savez_compressed(
        npz,
        dow=src.dow,
        pick_xy=src.pick.xy, pick_counts=src.pick.counts,
        deliv_xy=src.deliv.xy, deliv_counts=src.deliv.counts,
        split_history=src.split["history"], split_dev=src.split["dev"], split_test=src.split["test"],
    )
    meta = {"name": src.name, "days": src.days,
            "pick_ids": [str(x) for x in src.pick.ids],
            "deliv_ids": [str(x) for x in src.deliv.ids]}
    js.write_text(json.dumps(meta))


def load_source(name: str, cache_dir=CACHE_DIR) -> Source:
    cache_dir = Path(cache_dir)
    npz, js = _cache_paths(name, cache_dir)
    z = np.load(npz)
    meta = json.loads(js.read_text())
    return Source(
        name=name,
        days=list(meta["days"]),
        split={"history": z["split_history"], "dev": z["split_dev"], "test": z["split_test"]},
        dow=z["dow"],
        pick=UnitDay(np.array(meta["pick_ids"], dtype=str), z["pick_xy"], z["pick_counts"]),
        deliv=UnitDay(np.array(meta["deliv_ids"], dtype=str), z["deliv_xy"], z["deliv_counts"]),
    )


def build_source(name: str, cache_dir=CACHE_DIR, rebuild: bool = False) -> Source:
    """Source ``name`` from the cache (``expd_<name>.npz`` + ``.json``), building it from
    the pinned raw files when absent or when ``rebuild`` is True."""
    if name not in SOURCES:
        raise ValueError(f"unknown source {name!r}; expected one of {SOURCES}")
    cache_dir = Path(cache_dir)
    npz, js = _cache_paths(name, cache_dir)
    if not rebuild and npz.exists() and js.exists():
        return load_source(name, cache_dir)
    src = _build_divvy(cache_dir) if name == "divvy" else _build_lade(name, cache_dir)
    save_source(src, cache_dir)
    return src


def summary_lines(sources) -> list:
    out = []
    for src in sources:
        out.append(
            f"{src.name}: usable_days={src.n_days} "
            f"history={len(src.split['history'])} dev={len(src.split['dev'])} "
            f"test={len(src.split['test'])} first={src.days[0]} last={src.days[-1]} "
            f"active_pickup_units={len(src.pick.ids)} active_delivery_units={len(src.deliv.ids)}"
        )
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="EXPERIMENT D source builder")
    ap.add_argument("--summary", action="store_true",
                    help="build all sources and print counts and dates only")
    ap.add_argument("--rebuild", action="store_true", help="ignore the npz cache")
    args = ap.parse_args(argv)
    if not args.summary:
        ap.print_help()
        return 1
    srcs = [build_source(n, rebuild=args.rebuild) for n in SOURCES]
    for line in summary_lines(srcs):
        print(line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
