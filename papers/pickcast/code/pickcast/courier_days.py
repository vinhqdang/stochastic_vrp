"""Courier-day instance builder (PROJECT.md section 9, Amendment 1).

An instance is (city, courier_id, ds) present in BOTH the delivery and the pickup file.
Deliveries of the courier-day, aggregated by AOI, are the morning manifest; pickups by AOI
are realised; ``booked`` counts pickups whose absolute accept time precedes the cutoff
(08:00 of day d; accepts of the previous evening count, as in ``leakage``).
AOI coordinates and the depot proxy come from the TRAINING window only (city-wide records).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .instances import haversine_matrix


@dataclass
class CourierDayInstance:
    city: str
    courier_id: int
    ds: str
    cutoff_min: float
    detour: float
    aoi_ids: np.ndarray
    aoi_type: np.ndarray
    coords: np.ndarray
    depot: np.ndarray
    deliveries: np.ndarray
    pickups: np.ndarray
    booked: np.ndarray
    dist: np.ndarray              # (n+1, n+1) km, index 0 = depot
    dropped_deliveries: int = 0
    dropped_pickups: int = 0
    meta: dict = field(default_factory=dict)


def list_courier_days(pickups: pd.DataFrame, deliveries: pd.DataFrame,
                      cutoff_min: float = 480.0) -> pd.DataFrame:
    """All eligible courier-days: columns courier_id, ds, n_deliveries, n_pickups, n_booked."""
    pk = pickups.dropna(subset=["courier_id"])
    dl = deliveries.dropna(subset=["courier_id"])
    booked = (pk["accept_time_off"] * 1440 + pk["accept_time_min"]) < cutoff_min
    p = pk.groupby(["courier_id", "ds"]).size().rename("n_pickups")
    b = pk[booked].groupby(["courier_id", "ds"]).size().rename("n_booked")
    d = dl.groupby(["courier_id", "ds"]).size().rename("n_deliveries")
    both = pd.concat([d, p], axis=1, join="inner").join(b).fillna({"n_booked": 0}).reset_index()
    both["n_booked"] = both["n_booked"].astype(int)
    both["courier_id"] = both["courier_id"].astype(int)
    return both[["courier_id", "ds", "n_deliveries", "n_pickups", "n_booked"]]\
        .sort_values(["courier_id", "ds"]).reset_index(drop=True)


def count_by_city(pickups: pd.DataFrame, deliveries: pd.DataFrame) -> dict:
    cd = list_courier_days(pickups, deliveries)
    return {"courier_days": int(len(cd)), "couriers": int(cd["courier_id"].nunique())}


def build_courier_day_instance(pickups: pd.DataFrame, deliveries: pd.DataFrame, courier_id: int,
                               ds: str, train_ds, cutoff_min: float = 480.0, detour: float = 1.3,
                               city: str = "") -> CourierDayInstance:
    train = set(train_ds)
    if ds in train:
        raise ValueError("instance day must not be in the training window")
    pk_d = pickups[(pickups["courier_id"] == courier_id) & (pickups["ds"] == ds)]
    dl_d = deliveries[(deliveries["courier_id"] == courier_id) & (deliveries["ds"] == ds)]
    if len(pk_d) == 0 or len(dl_d) == 0:
        raise ValueError("courier-day must appear in both files")
    pk_t = pickups[pickups["ds"].isin(train)]
    dl_t = deliveries[deliveries["ds"].isin(train)]
    tr = pd.concat([pk_t[["aoi_id", "aoi_type", "lng", "lat"]],
                    dl_t[["aoi_id", "aoi_type", "lng", "lat"]]]).dropna(subset=["aoi_id", "lng", "lat"])
    cen = tr.groupby("aoi_id").agg(lng=("lng", "median"), lat=("lat", "median"))
    typ = tr.dropna(subset=["aoi_type"]).groupby("aoi_id")["aoi_type"].agg(lambda s: int(s.mode().iloc[0]))
    wanted = set(dl_d["aoi_id"].dropna().astype(int)) | set(pk_d["aoi_id"].dropna().astype(int))
    aoi = np.array(sorted(a for a in wanted if a in cen.index), dtype=np.int64)
    known = set(aoi.tolist())

    def counts(df):
        c = df["aoi_id"].dropna().astype(int).value_counts()
        return np.array([int(c.get(a, 0)) for a in aoi], dtype=np.int64)

    booked_abs = pk_d["accept_time_off"] * 1440 + pk_d["accept_time_min"]
    dep = None
    for fr in (pk_t, dl_t):
        g = fr[["accept_gps_lng", "accept_gps_lat"]].dropna()
        if len(g):
            dep = np.array([g["accept_gps_lng"].median(), g["accept_gps_lat"].median()])
            break
    if dep is None:
        dep = np.array([cen["lng"].median(), cen["lat"].median()])
    coords = cen.loc[aoi, ["lng", "lat"]].to_numpy(float) if len(aoi) else np.zeros((0, 2))
    lng = np.concatenate([[dep[0]], coords[:, 0]])
    lat = np.concatenate([[dep[1]], coords[:, 1]])
    dist = haversine_matrix(lng, lat) * detour
    return CourierDayInstance(
        city, int(courier_id), ds, cutoff_min, detour, aoi,
        np.array([typ.get(a, -1) for a in aoi], dtype=np.int64), coords, dep,
        counts(dl_d), counts(pk_d), counts(pk_d[booked_abs < cutoff_min]), dist,
        int((~dl_d["aoi_id"].dropna().astype(int).isin(known)).sum()),
        int((~pk_d["aoi_id"].dropna().astype(int).isin(known)).sum()))
