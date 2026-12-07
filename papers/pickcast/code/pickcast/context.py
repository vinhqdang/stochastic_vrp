"""Context features for (entity, day d), entity = courier (main) or region (robustness).

Every feature is computed from records that passed ``leakage.filter_records`` (days < d, plus
day-d records with absolute accept time < cutoff) and the admitted records are re-checked with
``assert_no_leakage``.  Definitions (pickup file of the entity; "working day" = a day with >= 1
admissible pickup record):

booked     pickups of day d (by ds) with absolute accept time < d*1440 + cutoff
lag1       total on the most recent working day before d (0 if none)
gap1       days between d and that working day (d+1 if none, i.e. "never")
lag7       total on day d-7 (0 if no pickup record that day: the entity did not work)
mean14     mean daily total over WORKING days in [d-14, d-1] (0 if none)
n_hist     number of working days before d
wd         day index mod 7 (relative class; no calendar year is ever used); wd_sin, wd_cos
mix_t      share of admissible pickup records (expanding history) per AOI type t
n_deliv    delivery records of the entity on day d.  Delivery accept times mostly fall after
           08:00, so this feature CANNOT pass the cutoff guard; it is the dispatched manifest
           (PROJECT.md section 9: "known in the morning") and is exempted by an explicit,
           documented assumption.  The ablation ``rf_nodeliv`` shows its influence.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import leakage

CUTOFF = 480.0
LAG_FEATURES = ["lag1", "gap1", "lag7", "mean14", "n_hist"]


class ContextBuilder:
    def __init__(self, pickups: pd.DataFrame, deliveries: pd.DataFrame, day_map: dict,
                 entity: str = "courier_id", types=None, cutoff: float = CUTOFF):
        self.entity, self.cutoff = entity, cutoff
        self.types = list(types) if types is not None else \
            sorted(int(t) for t in pickups["aoi_type"].dropna().unique())
        pk = pickups.dropna(subset=[entity]).copy()
        pk["day_idx"] = pk["ds"].map(day_map)
        pk["_ent"] = pk[entity].astype(int)
        pk["_type"] = pk["aoi_type"].astype("float64")
        cols = ["_ent", "day_idx", "accept_time_min", "accept_time_off", "_type"]
        self._pk = {e: g[cols[1:]].reset_index(drop=True) for e, g in pk[cols].groupby("_ent")}
        dl = deliveries.dropna(subset=[entity]).copy()
        dl["day_idx"] = dl["ds"].map(day_map)
        self._dl = dl.groupby([dl[entity].astype(int), "day_idx"]).size().to_dict()
        self._empty = pd.DataFrame(columns=cols[1:], dtype=float)
        self.feature_names = ["booked", "n_deliv"] + LAG_FEATURES + ["wd", "wd_sin", "wd_cos"] + \
            [f"mix_{t}" for t in self.types]

    def admissible(self, ent: int, d: int) -> pd.DataFrame:
        pk = self._pk.get(int(ent), self._empty)
        rec = leakage.filter_records(pk, d, self.cutoff) if len(pk) else pk
        leakage.assert_no_leakage({f"pickups[{ent}]": rec}, d, self.cutoff)
        return rec

    def features(self, ent: int, d: int) -> dict:
        rec = self.admissible(ent, d)
        di = rec["day_idx"].to_numpy(dtype=float)
        past = rec[di < d]
        daily = past.groupby("day_idx").size()
        f = {"booked": float((di == d).sum()), "n_deliv": float(self._dl.get((int(ent), d), 0))}
        if len(daily):
            last = int(daily.index.max())
            f["lag1"], f["gap1"], f["n_hist"] = float(daily.loc[last]), float(d - last), float(len(daily))
            w = daily[(daily.index >= d - 14) & (daily.index <= d - 1)]
            f["mean14"] = float(w.mean()) if len(w) else 0.0
            f["lag7"] = float(daily.get(d - 7, 0))
        else:
            f.update(lag1=0.0, gap1=float(d + 1), lag7=0.0, mean14=0.0, n_hist=0.0)
        f["wd"] = float(d % 7)
        f["wd_sin"], f["wd_cos"] = np.sin(2 * np.pi * (d % 7) / 7), np.cos(2 * np.pi * (d % 7) / 7)
        t = past["_type"].to_numpy(dtype=float)
        t = t[~np.isnan(t)]
        for ty in self.types:
            f[f"mix_{ty}"] = float((t == ty).sum() / len(t)) if len(t) else 0.0
        return f

    def frame(self, keys) -> pd.DataFrame:
        """Feature matrix for an iterable of (ent, day_idx)."""
        rows = [self.features(e, d) for e, d in keys]
        return pd.DataFrame(rows, columns=self.feature_names)
