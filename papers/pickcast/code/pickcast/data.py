"""M1: LaDe fetch (SHA-256 pinned) and typed loading.

Times in LaDe look like "MM-DD HH:MM:SS" with no year.  Each time column ``X``
becomes two columns: ``X_min`` (minutes since midnight of the *time's own*
date) and ``X_off`` (whole days between that date and the record's ``ds`` day;
negative = earlier day).  Year wrap (Dec/Jan) is handled with a 365-day cycle.
NaN/missing times give NaN minutes and an offset of 0 with the flag in the audit.
"""
from __future__ import annotations

import hashlib
import json
import os
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

COMMIT = "be2cec02775cafc8d52230303f32134382bcc50b"
BASE_URL = f"https://huggingface.co/datasets/Cainiao-AI/LaDe/resolve/{COMMIT}"
CITIES = ["sh", "hz", "cq", "jl", "yt"]
KINDS = ["pickup", "delivery"]

CODE_DIR = Path(__file__).resolve().parent.parent
CACHE_DIR = CODE_DIR / "data_cache"
PINS_PATH = CODE_DIR / "data_pins.json"

TIME_COLS = {
    "pickup": ["accept_time", "time_window_start", "time_window_end", "pickup_time",
               "pickup_gps_time", "accept_gps_time"],
    "delivery": ["accept_time", "accept_gps_time", "delivery_time", "delivery_gps_time"],
}
INT_COLS = ["order_id", "region_id", "courier_id", "aoi_id", "aoi_type"]
FLOAT_COLS = ["lng", "lat", "pickup_gps_lng", "pickup_gps_lat", "accept_gps_lng",
              "accept_gps_lat", "delivery_gps_lng", "delivery_gps_lat"]

_MONTH_START = np.concatenate([[0], np.cumsum([31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30])])


class PinMismatch(RuntimeError):
    """Downloaded/cached file does not match its committed SHA-256 pin."""


def url(city: str, kind: str) -> str:
    return f"{BASE_URL}/{kind}/{kind}_{city}.csv"


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _read_pins(pins_path) -> dict:
    p = Path(pins_path)
    return json.loads(p.read_text()) if p.exists() else {}


def _write_pins(pins_path, pins: dict) -> None:
    Path(pins_path).write_text(json.dumps(pins, indent=2, sort_keys=True) + "\n")


def verify_pin(path, key: str, pins_path=PINS_PATH) -> str:
    """Verify ``path`` against the pin for ``key``.  Trust-on-first-use: if the
    key has no pin yet, record the hash.  Raises PinMismatch on disagreement."""
    digest = sha256_file(path)
    pins = _read_pins(pins_path)
    if key in pins:
        if pins[key]["sha256"] != digest:
            raise PinMismatch(f"{key}: sha256 {digest} != pinned {pins[key]['sha256']}")
    else:
        pins[key] = {"sha256": digest, "bytes": os.path.getsize(path), "commit": COMMIT}
        _write_pins(pins_path, pins)
    return digest


def fetch(city: str, kind: str, cache_dir=CACHE_DIR, pins_path=PINS_PATH,
          source_url: str | None = None) -> Path:
    """Return the cached CSV path, downloading (streamed) if absent, and verify its pin."""
    if city not in CITIES or kind not in KINDS:
        raise ValueError(f"unknown city/kind: {city}/{kind}")
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    dest = cache_dir / f"{kind}_{city}.csv"
    key = f"{kind}_{city}"
    if not dest.exists():
        tmp = dest.with_suffix(".part")
        with urllib.request.urlopen(source_url or url(city, kind), timeout=120) as r, open(tmp, "wb") as f:
            while True:
                chunk = r.read(1 << 20)
                if not chunk:
                    break
                f.write(chunk)
        try:
            verify_pin(tmp, key, pins_path)
        except PinMismatch:
            tmp.unlink(missing_ok=True)
            raise
        tmp.rename(dest)
    else:
        verify_pin(dest, key, pins_path)
    return dest


def parse_time(s: pd.Series, ds: pd.Series) -> tuple[pd.Series, pd.Series]:
    """Parse "MM-DD HH:MM:SS" -> (minutes since midnight of its own date, day offset vs ds MMDD)."""
    s = s.astype("string")
    mo = pd.to_numeric(s.str.slice(0, 2), errors="coerce")
    dd = pd.to_numeric(s.str.slice(3, 5), errors="coerce")
    hh = pd.to_numeric(s.str.slice(6, 8), errors="coerce")
    mi = pd.to_numeric(s.str.slice(9, 11), errors="coerce")
    ss = pd.to_numeric(s.str.slice(12, 14), errors="coerce").fillna(0)
    minutes = hh * 60 + mi + ss / 60.0
    doy = _doy(mo, dd)
    ds_s = ds.astype("string").str.zfill(4)
    ds_doy = _doy(pd.to_numeric(ds_s.str.slice(0, 2), errors="coerce"),
                  pd.to_numeric(ds_s.str.slice(2, 4), errors="coerce"))
    diff = doy - ds_doy
    off = ((diff + 182) % 365) - 182  # wrap-around for year boundary
    off = off.where(doy.notna() & ds_doy.notna(), 0)
    return minutes.astype("float64"), off.fillna(0).astype("int64")


def _doy(mo: pd.Series, dd: pd.Series) -> pd.Series:
    m = mo.to_numpy(dtype="float64", na_value=np.nan)
    d = dd.to_numpy(dtype="float64", na_value=np.nan)
    ok = ~np.isnan(m) & ~np.isnan(d) & (m >= 1) & (m <= 12)
    out = np.full(len(m), np.nan)
    out[ok] = _MONTH_START[m[ok].astype(int) - 1] + d[ok]
    return pd.Series(out, index=mo.index)


def to_typed(raw: pd.DataFrame, kind: str) -> pd.DataFrame:
    """Typed frame from a raw LaDe frame (all string columns).  Pure; used by tests."""
    df = pd.DataFrame(index=raw.index)
    ds = raw["ds"].astype("string").str.strip().str.zfill(4)
    df["ds"] = ds.astype("object")
    for c in INT_COLS:
        if c in raw:
            df[c] = pd.to_numeric(raw[c], errors="coerce").astype("Int64")
    for c in FLOAT_COLS:
        if c in raw:
            df[c] = pd.to_numeric(raw[c], errors="coerce").astype("float64")
    for c in TIME_COLS[kind]:
        if c in raw:
            m, o = parse_time(raw[c], ds)
            df[f"{c}_min"] = m
            df[f"{c}_off"] = o
            df[f"{c}_missing"] = raw[c].isna() | (raw[c].astype("string").str.strip() == "")
    df["city"] = raw["city"].astype("object") if "city" in raw else None
    return df


def load(city: str, kind: str, cache_dir=CACHE_DIR, pins_path=PINS_PATH) -> pd.DataFrame:
    path = fetch(city, kind, cache_dir, pins_path)
    raw = pd.read_csv(path, dtype=str, keep_default_na=True)
    return to_typed(raw, kind)


def audit(df: pd.DataFrame, kind: str) -> dict:
    """Anomaly counts for a typed frame (missing values, cross-day records, duplicates)."""
    a = {"rows": int(len(df)), "n_ds": int(df["ds"].nunique())}
    key_cols = ["order_id", "region_id", "courier_id", "aoi_id", "aoi_type", "lng", "lat", "ds"]
    a["missing_key_fields"] = {c: int(df[c].isna().sum()) for c in key_cols if df[c].isna().any()}
    a["missing_times"] = {c: int(df[f"{c}_missing"].sum()) for c in TIME_COLS[kind]
                          if f"{c}_missing" in df and df[f"{c}_missing"].any()}
    a["cross_day_accept"] = int((df["accept_time_off"] != 0).sum())
    a["accept_before_ds"] = int((df["accept_time_off"] < 0).sum())
    a["accept_after_ds"] = int((df["accept_time_off"] > 0).sum())
    ev = "pickup_time" if kind == "pickup" else "delivery_time"
    a["event_cross_day"] = int((df[f"{ev}_off"] != 0).sum())
    a["duplicate_order_id"] = int(df["order_id"].duplicated().sum())
    return a


def day_index(ds_values) -> dict[str, int]:
    """Map MMDD strings to a 0-based day index (relative; no calendar year assumed).

    Sorted by day-of-year; if the span has a gap > 180 days (year wrap), the order is
    rotated so the late-year block comes first."""
    uniq = sorted(set(ds_values))
    doy = [int(_MONTH_START[int(s[:2]) - 1] + int(s[2:])) for s in uniq]
    if len(uniq) > 1:
        gaps = [(doy[(i + 1) % len(doy)] - doy[i]) % 365 for i in range(len(doy))]
        i = int(np.argmax(gaps))
        if gaps[i] > 180:
            uniq = uniq[i + 1:] + uniq[:i + 1]
    return {s: i for i, s in enumerate(uniq)}


def weekday_class(idx: int, offset: int = 0) -> int:
    """Relative weekday class (idx + offset) mod 7.  The true weekday is unknown (no year)."""
    return (idx + offset) % 7
