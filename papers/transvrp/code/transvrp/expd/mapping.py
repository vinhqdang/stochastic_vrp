"""D2: route-to-unit mappings, weekday-normalised ratios and route paths (EXPERIMENT_D.md
section 3).

A mapping (source, route, q) draws a centre pickup unit uniformly, assigns the m nearest
pickup units (haversine, centre included) to the stops in a seeded random order, and
assigns delivery units: LaDe, the m nearest delivery units to the centre in an independent
seeded order; Divvy, the stop's own station (the same unit list serves both).

Route paths of a split: p[t, j] = pbar[route_j] * r_pick[a_j, t] and
d[t, j] = dbar[route_j] * r_deliv[b_j, t], with r_u,t = count_u,t / w_u(dow(t)).
The weekday weight w_u(k) is the unit's mean count on history days of weekday k, replaced
by its overall history mean when below 0.5, and floored at 0.5.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from ..data import load_plans
from ..expa.paths import Paths, RouteSpec
from .sources import CODE_DIR, Source, UnitDay

ELIGIBILITY_CSV = CODE_DIR / "results" / "expA" / "eligibility_dev.csv"

WEEKDAY_FLOOR = 0.5       # weekday weights are floored at this value
WEEKDAY_FALLBACK = 0.5    # w_u(k) below this uses the unit's overall history mean
EARTH_RADIUS_KM = 6371.0088


def stable_hash(*parts) -> int:
    """Deterministic 32-bit hash of the string forms of ``parts`` (md5, first 8 hex digits)."""
    data = "|".join(str(p) for p in parts).encode("utf-8")
    return int(hashlib.md5(data).hexdigest()[:8], 16)


def eligible_routes(path: Path = ELIGIBILITY_CSV) -> list:
    """(inst, route_id) of the eligible routes of experiment A, in file order."""
    df = pd.read_csv(path)
    flag = df["eligible"].astype(str).str.strip().str.lower() == "true"
    return [(str(r.inst), int(r.route_id)) for r in df[flag].itertuples(index=False)]


def haversine_km(lat1, lng1, lat2, lng2) -> np.ndarray:
    """Great-circle distance in km; arrays broadcast."""
    lat1, lng1, lat2, lng2 = (np.radians(np.asarray(x, dtype=float)) for x in (lat1, lng1, lat2, lng2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lng2 - lng1) / 2) ** 2
    return 2.0 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


@dataclass(frozen=True)
class Mapping:
    source: str
    inst: str
    route_id: int
    q: int
    seed: int
    centre: int            # index into source.pick
    pick_idx: np.ndarray   # (m,) pickup unit index per stop
    deliv_idx: np.ndarray  # (m,) delivery unit index per stop


def _nearest(unit: UnitDay, lat: float, lng: float, k: int) -> np.ndarray:
    d = haversine_km(lat, lng, unit.xy[:, 0], unit.xy[:, 1])
    order = np.argsort(d, kind="stable")
    return order[:k]


def mapping(source: Source, spec: RouteSpec, q: int) -> Mapping:
    m = int(spec.m)
    seed = stable_hash(source.name, spec.inst, spec.route_id, q)
    rng = np.random.default_rng(seed)

    n_pick = len(source.pick.ids)
    if n_pick < m:
        raise ValueError(f"{source.name}: {n_pick} pickup units, route needs {m}")
    centre = int(rng.integers(n_pick))
    c_lat, c_lng = source.pick.xy[centre]

    # nearest m pickup units, centre forced in (distance 0 unless duplicated coordinates)
    order = _nearest(source.pick, c_lat, c_lng, n_pick)
    pick_set = np.concatenate([[centre], order[order != centre][: m - 1]])
    pick_idx = rng.permutation(pick_set).astype(int)

    if source.name == "divvy":
        deliv_idx = pick_idx.copy()          # the stop's own station
    else:
        n_del = len(source.deliv.ids)
        if n_del < m:
            raise ValueError(f"{source.name}: {n_del} delivery units, route needs {m}")
        deliv_set = _nearest(source.deliv, c_lat, c_lng, m)
        deliv_idx = rng.permutation(deliv_set).astype(int)

    return Mapping(source=source.name, inst=spec.inst, route_id=int(spec.route_id), q=int(q),
                   seed=seed, centre=centre, pick_idx=pick_idx, deliv_idx=deliv_idx)


def weekday_weights(unit: UnitDay, source: Source) -> np.ndarray:
    """(n_units, 7) weight w_u(k) from HISTORY days only."""
    hist = source.split["history"]
    C = unit.counts[:, hist]
    dows = source.dow[hist]
    overall = C.mean(axis=1)
    W = np.empty((C.shape[0], 7))
    for k in range(7):
        sel = dows == k
        w_k = C[:, sel].mean(axis=1) if sel.any() else overall
        W[:, k] = np.where(w_k < WEEKDAY_FALLBACK, overall, w_k)
    return np.maximum(W, WEEKDAY_FLOOR)


def route_paths(source: Source, spec: RouteSpec, mp: Mapping, split_name: str) -> Paths:
    """Paths of the days of one split, shape (n_days_in_split, m), route order."""
    if split_name not in ("history", "dev", "test"):
        raise ValueError(f"unknown split {split_name!r}")
    if mp.source != source.name or mp.inst != spec.inst or mp.route_id != spec.route_id:
        raise ValueError("mapping does not belong to this source and route")
    days = source.split[split_name]
    dw = source.dow[days]
    plans = load_plans(spec.inst)
    route = np.asarray(spec.route, dtype=int)
    pbar = np.asarray(plans["pbar"], dtype=float)[route]
    dbar = np.asarray(plans["dbar"], dtype=float)[route]

    Wp = weekday_weights(source.pick, source)
    Wd = weekday_weights(source.deliv, source)
    rp = source.pick.counts[np.ix_(mp.pick_idx, days)] / Wp[np.ix_(mp.pick_idx, dw)]
    rd = source.deliv.counts[np.ix_(mp.deliv_idx, days)] / Wd[np.ix_(mp.deliv_idx, dw)]
    p = (pbar[:, None] * rp).T
    d = (dbar[:, None] * rd).T
    return Paths(p=np.ascontiguousarray(p), d=np.ascontiguousarray(d))
