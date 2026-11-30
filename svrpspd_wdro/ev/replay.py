"""Real-data replay: Divvy station pickups driving a Dethloff-style plan.

Replaces the synthetic day generator of ``ev/pooling.py`` with observed
bike-share pickup counts. Each customer of a fleet plan is mapped to a
Divvy station; the day's planned pickup of a customer is its planned mean
times the station's observed ratio to its weekday profile.

Conventions
-----------
* Weekday index ``dow``: Monday = 0 ... Sunday = 6.
* Station coordinates ``xy`` are in km (equirectangular projection about
  the station centroid).
* Ratio R[s, t] = counts[s, t] / pbar_s(dow_t), where pbar_s(w) is the mean
  count of station s over history days (t < n_hist) with weekday w.
* The customer-to-station map comes from a classical MDS embedding of the
  plan's distance matrix, aligned to the stations by centring, RMS scaling
  and a greedy nearest-free-station assignment (see ``map_customers``).
  MDS coordinates are only defined up to rotation and reflection, so the
  map inherits that arbitrariness (see the module notes in ``map_customers``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

from ev.fleet import CV
from ev.pooling import SHAPE_D, Day, weighted_factor

ROOT = Path(__file__).resolve().parent.parent / "data" / "divvy"
N_HIST_DEFAULT = 120


# ============================================================
# Data
# ============================================================


@dataclass
class DivvyData:
    ids: np.ndarray       # (n_s,) station ids (str)
    xy: np.ndarray        # (n_s, 2) km coordinates
    dates: np.ndarray     # (T,) datetime64[D]
    dow: np.ndarray       # (T,) weekday, Monday = 0
    counts: np.ndarray    # (n_s, T) float daily pickup counts


def load_divvy(root=None) -> DivvyData:
    """Load ``pickups_station_day.csv`` and ``stations.csv`` from ``root``
    (default: ``svrpspd_wdro/data/divvy``)."""
    root = ROOT if root is None else Path(root)
    pk = pd.read_csv(root / "pickups_station_day.csv", index_col=0)
    st = pd.read_csv(root / "stations.csv", index_col=0)
    pk.index = pk.index.astype(str)
    st.index = st.index.astype(str)
    if not set(pk.index) <= set(st.index):
        raise ValueError("stations.csv lacks coordinates for some pickup stations")
    st = st.loc[pk.index]
    lat = st["lat"].to_numpy(float)
    lng = st["lng"].to_numpy(float)
    mlat, mlng = float(lat.mean()), float(lng.mean())
    x = (lng - mlng) * 111.32 * math.cos(math.radians(mlat))
    y = (lat - mlat) * 110.57
    xy = np.column_stack([x, y])
    dates = pd.to_datetime(pk.columns.astype(str)).values.astype("datetime64[D]")
    # 1970-01-01 was a Thursday (Python weekday 3); shift so Monday = 0.
    dow = ((dates.astype("int64") + 3) % 7).astype(int)
    counts = pk.to_numpy(dtype=float)
    return DivvyData(ids=pk.index.to_numpy(), xy=xy, dates=dates, dow=dow,
                     counts=counts)


# ============================================================
# Ratios
# ============================================================


def _weekday_means(dd: DivvyData, n_hist: int) -> np.ndarray:
    """(n_s, 7) history weekday profile pbar_s(w). A zero weekday mean is
    replaced by the station's overall history mean; a station whose overall
    history mean is also zero is an error."""
    T = dd.counts.shape[1]
    if not 7 <= n_hist <= T:
        raise ValueError(f"n_hist must lie in [7, {T}]")
    hist = dd.counts[:, :n_hist]
    hdow = dd.dow[:n_hist]
    overall = hist.mean(axis=1)
    PB = np.zeros((dd.counts.shape[0], 7))
    for w in range(7):
        m = hdow == w
        if m.any():
            PB[:, w] = hist[:, m].mean(axis=1)
    for w in range(7):
        bad = PB[:, w] <= 0
        PB[bad, w] = overall[bad]
    if not (PB > 0).all():
        raise AssertionError("station with no pickups in the history window")
    return PB


def ratios(dd: DivvyData, n_hist: int = N_HIST_DEFAULT) -> np.ndarray:
    """R[s, t] = counts[s, t] / pbar_s(dow_t), shape (n_s, T)."""
    PB = _weekday_means(dd, n_hist)
    return dd.counts / PB[:, dd.dow]


# ============================================================
# Customer-to-station map
# ============================================================


def mds_coords(D, customers) -> np.ndarray:
    """Classical 2-D MDS of the symmetrised distance matrix restricted to
    ``customers`` (node indices into D), in the order given. Same algebra as
    ``ev.pooling.customer_zones``. Returns an (n, 2) array."""
    cust = np.asarray([int(c) for c in customers], dtype=int)
    n = len(cust)
    Dc = np.asarray(D, dtype=float)[np.ix_(cust, cust)]
    Dc = 0.5 * (Dc + Dc.T)
    J = np.eye(n) - np.ones((n, n)) / n
    Bm = -0.5 * J @ (Dc ** 2) @ J
    w, V = np.linalg.eigh(Bm)
    top = np.argsort(w)[::-1][:2]
    coords = V[:, top] * np.sqrt(np.clip(w[top], 0.0, None))
    if coords.shape[1] < 2:
        coords = np.hstack([coords, np.zeros((n, 2 - coords.shape[1]))])
    return coords


def _unit_rms(P: np.ndarray) -> np.ndarray:
    c = P - P.mean(axis=0)
    r = math.sqrt(float((c ** 2).sum(axis=1).mean()))
    if r <= 0.0:
        raise ValueError("degenerate point set (zero spread)")
    return c / r


def map_customers(cust_xy, station_xy) -> np.ndarray:
    """Station index for every customer (unique, deterministic).

    Both point sets are centred at their centroids and scaled to unit RMS
    radius. Then, repeatedly, among the unassigned customers the one whose
    nearest FREE station is closest is assigned that station (distances are
    recomputed after every assignment; ties go to the lower customer index).

    Note: the customer coordinates come from MDS and are therefore defined
    only up to rotation and reflection; no alignment is performed, as the
    specification requires. The resulting map is deterministic but its
    geographic meaning depends on that arbitrary orientation.
    """
    C = _unit_rms(np.asarray(cust_xy, dtype=float))
    S = _unit_rms(np.asarray(station_xy, dtype=float))
    n, m = len(C), len(S)
    if n > m:
        raise ValueError(f"{n} customers but only {m} stations")
    d = np.sqrt(((C[:, None, :] - S[None, :, :]) ** 2).sum(axis=-1))
    free = np.ones(m, dtype=bool)
    out = np.full(n, -1, dtype=int)
    todo = np.arange(n)
    while todo.size:
        fidx = np.flatnonzero(free)
        sub = d[np.ix_(todo, fidx)]
        j = sub.argmin(axis=1)
        dist = sub[np.arange(todo.size), j]
        pick = int(np.argmin(dist))
        c = int(todo[pick])
        s = int(fidx[j[pick]])
        out[c] = s
        free[s] = False
        todo = np.delete(todo, pick)
    assert len(set(out.tolist())) == n
    return out


# ============================================================
# Replay instance
# ============================================================


class ReplayInstance:
    """A fleet plan replayed on Divvy pickups.

    Flat customer order is the concatenation of ``rt.customers`` over
    ``fl.routes`` (the order of ``st.zc`` and ``st.pb``).
    """

    def __init__(self, fl, D, st, dd: DivvyData, n_hist: int = N_HIST_DEFAULT,
                 orient: int = 0):
        """orient in 0..7: the customer coordinates are rotated by
        (orient % 4) * 90 degrees and mirrored if orient >= 4 before the
        mapping to stations (the MDS orientation is arbitrary)."""
        self.fl = fl
        self.dd = dd
        self.n_hist = int(n_hist)
        self.R = ratios(dd, self.n_hist)
        self.T = dd.counts.shape[1]
        self.Z = int(st.Z)

        self.customers = np.array([c for rt in fl.routes for c in rt.customers],
                                  dtype=int)
        self.n = len(self.customers)
        self.pb = np.concatenate([rt.pbar for rt in fl.routes]).astype(float)
        self.db = np.concatenate([rt.dbar for rt in fl.routes]).astype(float)
        if not np.array_equal(self.pb, np.asarray(st.pb, dtype=float)):
            raise ValueError("st.pb does not match the plan's flat pickup means")
        self.zc = np.asarray(st.zc, dtype=int)
        if len(self.zc) != self.n:
            raise ValueError("st.zc does not match the plan's customers")
        self.offsets = np.cumsum([0] + [rt.m for rt in fl.routes])

        xy = mds_coords(D, self.customers)
        k = int(orient) % 4
        c, s_ = [(1, 0), (0, 1), (-1, 0), (0, -1)][k]
        xy = xy @ np.array([[c, s_], [-s_, c]], dtype=float)
        if int(orient) >= 4:
            xy = xy * np.array([1.0, -1.0])
        self.station = map_customers(xy, dd.xy)

    # --- history and test split -------------------------------------

    def history(self, P=None) -> np.ndarray:
        """Planned-law pickups over the history window, shape (n_hist, n):
        pbar_i * R[station_i, t]. The argument ``P`` is accepted for call
        compatibility and ignored; the window is fixed by the instance."""
        return (self.R[self.station, :self.n_hist] * self.pb[:, None]).T

    def test_days(self) -> list:
        return list(range(self.n_hist, self.T))

    # --- day generation ---------------------------------------------

    def _zone_factor(self, p_flat: np.ndarray) -> np.ndarray:
        """Hindsight zone factor a_z = sum_{pbar>0} p / sum pbar over zone z.
        A zone without planned pickups gets 1.0; a zero ratio is an error."""
        num = np.bincount(self.zc, weights=np.where(self.pb > 0, p_flat, 0.0),
                          minlength=self.Z)
        den = np.bincount(self.zc, weights=self.pb, minlength=self.Z)
        a = np.ones(self.Z)
        ok = den > 0
        a[ok] = num[ok] / den[ok]
        if (a[ok] <= 0).any():
            raise ValueError("zone with zero realised pickups on this day")
        return a

    def day(self, t: int, rng) -> Day:
        """Replayed day t. Pickups are deterministic given t; deliveries use
        one ``rng.gamma(SHAPE_D, 1, m)`` draw per route, in route order."""
        t = int(t)
        if not 0 <= t < self.T:
            raise IndexError(f"day {t} outside 0..{self.T - 1}")
        p_flat = self.pb * self.R[self.station, t]
        a_z = self._zone_factor(p_flat)
        af_flat = a_z[self.zc]
        P, Dl, DK, AF = [], [], [], []
        for r, rt in enumerate(self.fl.routes):
            lo, hi = int(self.offsets[r]), int(self.offsets[r + 1])
            m = rt.m
            bd = rng.gamma(SHAPE_D, 1.0, m) / SHAPE_D
            Dl.append(rt.dbar * bd)
            P.append(p_flat[lo:hi].copy())
            af = af_flat[lo:hi].copy()
            AF.append(af)
            dk = np.ones(m)
            for k in range(1, m):
                dk[k - 1] = weighted_factor(rt.pbar[k:], af[k:])
            DK.append(dk)
        B = np.broadcast_to(np.log(a_z)[None, :],
                            (self.fl.m_max, self.Z)).copy()
        return Day(P, Dl, DK, AF, B)

    # --- oracle variances -------------------------------------------

    def oracle_variances(self):
        """Method-of-moments (s_c, s_z) on the TEST days' pickups, with the
        formula of ``ev.pooling.history_estimate`` (CV = 0.3)."""
        Z, zc, pb = self.Z, self.zc, self.pb
        zsum = np.bincount(zc, weights=pb, minlength=Z)
        zsq = np.bincount(zc, weights=pb ** 2, minlength=Z)
        keep = zsum > 0
        if keep.sum() < 2:
            return 0.0, 0.0
        v = CV ** 2 * zsq[keep] / zsum[keep] ** 2
        Zk = int(keep.sum())
        days = self.test_days()
        B = np.zeros((len(days), Zk))
        for i, t in enumerate(days):
            p = pb * self.R[self.station, t]
            sp = np.bincount(zc, weights=p, minlength=Z)
            B[i] = np.log(sp[keep] / zsum[keep])
        if not np.isfinite(B).all():
            raise ValueError("non-finite zone log ratio on a test day")
        within = B.var(axis=1, ddof=1).mean()
        vbar = float(v.mean())
        sz2 = max(0.0, float(within - vbar))
        sc2 = max(0.0, float(B.mean(axis=1).var(ddof=1) - (sz2 + vbar) / Zk))
        return math.sqrt(sc2), math.sqrt(sz2)


# ============================================================
# Data description
# ============================================================


def summary(dd: DivvyData, n_hist: int = N_HIST_DEFAULT) -> dict:
    """Descriptive statistics of the daily log factors.

    City factor of day t: log( sum_s counts[s,t] / sum_s pbar_s(dow_t) ).
    Split statistics use history (t < n_hist) and test days. Zone and
    station statistics use all days. Zones are k-means (k = 4,
    random_state 0) on the station coordinates; a zone's deviation is its
    log ratio minus the city log factor. Station residuals are
    log R[s,t] minus the city log factor, pooled over stations with mean
    count >= 20 per day; station-days with zero count (log undefined) are
    dropped and counted in ``n_resid_zero_days_dropped``.
    """
    PB = _weekday_means(dd, n_hist)
    C = dd.counts
    S, T = C.shape
    PBd = PB[:, dd.dow]
    city = np.log(C.sum(axis=0) / PBd.sum(axis=0))
    c_hist, c_test = city[:n_hist], city[n_hist:]
    ar1 = float(np.corrcoef(city[:-1], city[1:])[0, 1])

    lab = KMeans(n_clusters=4, n_init=10, random_state=0).fit(dd.xy).labels_
    zone_sizes, zone_dev_sd = [], []
    for z in range(4):
        m = lab == z
        zone_sizes.append(int(m.sum()))
        zl = np.log(C[m].sum(axis=0) / PBd[m].sum(axis=0))
        zone_dev_sd.append(float((zl - city).std(ddof=1)))

    big = C.mean(axis=1) >= 20.0
    pos = big[:, None] & (C > 0)            # log undefined at zero counts
    resid = np.log(C[pos] / PBd[pos]) - city[np.nonzero(pos)[1]]
    if not np.isfinite(resid).all():
        raise ValueError("non-finite station residual")

    return {
        "n_stations": int(S),
        "n_days": int(T),
        "n_hist": int(n_hist),
        "n_test": int(T - n_hist),
        "city_logfactor_sd_hist": float(c_hist.std(ddof=1)),
        "city_logfactor_sd_test": float(c_test.std(ddof=1)),
        "test_mean_shift": float(c_test.mean() - c_hist.mean()),
        "city_logfactor_ar1": ar1,
        "zone_k": 4,
        "zone_sizes": zone_sizes,
        "zone_dev_sd": zone_dev_sd,
        "n_stations_resid": int(big.sum()),
        "n_resid_zero_days_dropped": int((big[:, None] & (C == 0)).sum()),
        "station_resid_logsd": float(resid.std(ddof=1)),
    }
