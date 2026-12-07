"""M2: region-day instance builder.

Planning-time information only: delivery counts per AOI (known in the morning),
booked-before-cutoff pickup counts; realised pickup counts are the replay target.
AOI coordinates and the depot come from the TRAINING window only.

Node set = AOIs that have training-window coordinates among
(delivery AOIs of the day) | (pickup AOIs seen in the region in training) |
(AOIs with realised pickups on the day).  AOIs without training coordinates are
dropped and their parcels counted in ``dropped_deliveries`` / ``dropped_pickups``.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

R_EARTH_KM = 6371.0088


@dataclass
class RegionDayInstance:
    city: str
    region_id: int
    ds: str
    cutoff_min: float
    detour: float
    aoi_ids: np.ndarray           # (n,)
    aoi_type: np.ndarray          # (n,) modal type over training window
    coords: np.ndarray            # (n, 2) lng, lat (training-window medians)
    depot: np.ndarray             # (2,) lng, lat
    deliveries: np.ndarray        # (n,) known in the morning
    pickups: np.ndarray           # (n,) realised on day ds
    booked: np.ndarray            # (n,) booked before cutoff
    dist: np.ndarray              # (n+1, n+1) km; index 0 = depot
    dropped_deliveries: int = 0
    dropped_pickups: int = 0
    meta: dict = field(default_factory=dict)


def haversine_matrix(lng: np.ndarray, lat: np.ndarray) -> np.ndarray:
    la = np.radians(np.asarray(lat, float))
    lo = np.radians(np.asarray(lng, float))
    dlat = la[:, None] - la[None, :]
    dlon = lo[:, None] - lo[None, :]
    a = np.sin(dlat / 2) ** 2 + np.cos(la)[:, None] * np.cos(la)[None, :] * np.sin(dlon / 2) ** 2
    D = 2 * R_EARTH_KM * np.arcsin(np.sqrt(np.clip(a, 0, 1)))
    D = (D + D.T) / 2
    np.fill_diagonal(D, 0.0)
    return D


def eligible_region_days(pickups: pd.DataFrame, deliveries: pd.DataFrame) -> pd.DataFrame:
    """(region_id, ds, n_deliveries, n_pickups) for region-days with both > 0."""
    p = pickups.groupby(["region_id", "ds"]).size().rename("n_pickups")
    d = deliveries.groupby(["region_id", "ds"]).size().rename("n_deliveries")
    both = pd.concat([d, p], axis=1, join="inner").reset_index()
    return both[(both.n_deliveries > 0) & (both.n_pickups > 0)].reset_index(drop=True)


def _train(df: pd.DataFrame, region_id: int, train_ds) -> pd.DataFrame:
    return df[(df["region_id"] == region_id) & df["ds"].isin(set(train_ds))]


def build_instance(pickups: pd.DataFrame, deliveries: pd.DataFrame, region_id: int, ds: str,
                   train_ds, cutoff_min: float = 480.0, detour: float = 1.3,
                   city: str = "") -> RegionDayInstance:
    if ds in set(train_ds):
        raise ValueError("test day must not be in the training window")
    pk_d = pickups[(pickups["region_id"] == region_id) & (pickups["ds"] == ds)]
    dl_d = deliveries[(deliveries["region_id"] == region_id) & (deliveries["ds"] == ds)]
    pk_t = _train(pickups, region_id, train_ds)
    dl_t = _train(deliveries, region_id, train_ds)

    # training-window AOI coordinates (median over both files) and modal type
    tr = pd.concat([pk_t[["aoi_id", "aoi_type", "lng", "lat"]],
                    dl_t[["aoi_id", "aoi_type", "lng", "lat"]]])
    tr = tr.dropna(subset=["aoi_id", "lng", "lat"])
    cen = tr.groupby("aoi_id").agg(lng=("lng", "median"), lat=("lat", "median"))
    typ = (tr.dropna(subset=["aoi_type"]).groupby("aoi_id")["aoi_type"]
             .agg(lambda s: int(s.mode().iloc[0])))

    wanted = set(dl_d["aoi_id"].dropna().astype(int)) | set(pk_d["aoi_id"].dropna().astype(int)) \
        | set(pk_t["aoi_id"].dropna().astype(int))
    aoi = np.array(sorted(a for a in wanted if a in cen.index), dtype=np.int64)
    known = set(aoi.tolist())

    def counts(df):
        s = df["aoi_id"].dropna().astype(int)
        c = s.value_counts()
        return np.array([int(c.get(a, 0)) for a in aoi], dtype=np.int64)

    deliveries_v = counts(dl_d)
    pickups_v = counts(pk_d)
    booked_abs = pk_d["accept_time_off"] * 1440 + pk_d["accept_time_min"]
    booked_v = counts(pk_d[booked_abs < cutoff_min])
    dropped_dl = int((~dl_d["aoi_id"].dropna().astype(int).isin(known)).sum())
    dropped_pk = int((~pk_d["aoi_id"].dropna().astype(int).isin(known)).sum())

    # depot proxy: median accept_gps location over the training window
    depot = None
    for fr in (pk_t, dl_t):
        g = fr[["accept_gps_lng", "accept_gps_lat"]].dropna()
        if len(g):
            depot = np.array([g["accept_gps_lng"].median(), g["accept_gps_lat"].median()])
            break
    if depot is None:
        if len(cen) == 0:
            raise ValueError("no training data for region; cannot place depot")
        depot = np.array([cen["lng"].median(), cen["lat"].median()])

    coords = cen.loc[aoi, ["lng", "lat"]].to_numpy(float) if len(aoi) else np.zeros((0, 2))
    lng = np.concatenate([[depot[0]], coords[:, 0]])
    lat = np.concatenate([[depot[1]], coords[:, 1]])
    dist = haversine_matrix(lng, lat) * detour
    types = np.array([typ.get(a, -1) for a in aoi], dtype=np.int64)
    return RegionDayInstance(city, int(region_id), ds, cutoff_min, detour, aoi, types, coords,
                             depot, deliveries_v, pickups_v, booked_v, dist, dropped_dl, dropped_pk)
