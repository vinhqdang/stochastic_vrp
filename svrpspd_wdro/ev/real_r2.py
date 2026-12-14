"""TEMPO experiment R, part 2: replay adapter (R2), RD2 and G2.

Specification: ``papers/tempo/EXPERIMENT_REAL.md`` sections 4 and 5.

Units and day ratios
--------------------
* Meituan unit: a restaurant ``poi_id`` with at least 5 usable pickups per day on
  average over the 8 days, and at least one pickup on every day (so every
  nested baseline is positive). Unit position: the mean sender coordinates of
  its waybills (degrees, projected to km about the centroid). Unit count on a
  day: its usable pickups that day (all hours).
* Ele.me unit: a cell of a fixed square grid over the HISTORY pickups (days
  1-14 only). Cell size rule: the largest size, searched from 3000 m down in
  25 m steps, for which at least ``n_min`` cells have a mean of >= 5 pickups per
  history day and a pickup on every history day, where ``n_min`` is the number of
  customers of the largest instance used (400, the City family). The grid origin
  is the minimum history projected coordinate. Unit position: cell centre (km).
  Unit count on a day: PICKUP actions in the cell that day.

Ratios (both datasets, one rule)
--------------------------------
Given history days ``base`` (ordered) and the replayed day ``target``:
* a base day u has ratio count[u] / mean(count over base minus {u});
* the target has ratio count[target] / mean(count over base).
So the replayed day never enters its own baseline, and no history day's ratio
uses the replayed day. Leave-one-day-out (Meituan; Ele.me history) takes base =
all dataset days minus the target; chronological mode (Ele.me evaluation) takes
base = history days 1-14. Weekday profiles are not used (too few days per
weekday; the all-day mean is the baseline), as the specification requires.

Replay machinery
----------------
``UnitReplay`` subclasses ``ev.replay.ReplayInstance``: the same instances, plans,
policy library, customer-to-unit map (MDS + ``map_customers``, four orientations),
day generation, and simulation (``ev.pooling_ext.simulate_day_ext``) as the
bike-share replay. Only the ratio matrix ``R`` is replaced by the unit ratios
above. Estimators: fixed (fixed law), route (per-vehicle learning), hier_eb
(TEMPO pooled), known (oracle factors).

Variance hyperparameters: the bike-share replay gives the ``true``-variance rules
the oracle variances of the replayed days. A single replayed day cannot identify
(s_c, s_z), so here the ``true`` inputs (s_c, s_z) and the history inputs
(sc_hat, sz_hat) both use the method-of-moments estimate on the base days'
ratios (``ev.pooling_ext.mom_from_pickups`` on the base-day pickups). This removes
the oracle advantage of the paper's replay for the per-vehicle rule; it is a
stated deviation.

Estimands (RD2): per instance and day, saving = (cost_route - cost_hier_eb) /
cost_fixed x 100; RD2 is its mean over instances and days. CI95 is a two-way
bootstrap over instances and days (10,000 draws, seed 20261213). Margin 0.5 (in
percentage points of the fixed cost). Decision words: 'pooled better' if the CI
lies above 0; 'equivalent' if the CI lies inside +-0.5; otherwise 'inconclusive'.
Holm over the 3 families within a dataset (and over both datasets in the
combined table). Gap closed toward the oracle: (fixed - policy) / (fixed - known)
of the family means.
"""

from __future__ import annotations

import math
import time
import zlib
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from ev import realdata as R
from ev.fleet import FleetPlan, PolicyLibrary, parse_instance
from ev.pooling import build_structure
from ev.pooling_ext import (ExtContext, estimate_cv, hist_log_mean,
                            ml_from_pickups, mom_from_pickups, simulate_day_ext)
from ev.replay import DivvyData, ReplayInstance
from ev.real_r1 import holm

ROOT = R.ROOT
W = ROOT
PLANS = ROOT / "results" / "plans"
FAMILIES = ("Dethloff", "SalhiNagy", "City")
ORIENTS = (0, 1, 2, 4)
RD2_POLICIES = ("fixed", "route", "hier_eb", "known")
MIN_PER_DAY = 5.0
BOOT_DRAWS = 10_000
BOOT_SEED = 20261213
MARGIN = 0.5
GRID_MAX_M = 3000
GRID_MIN_M = 50
GRID_STEP_M = 25


@dataclass
class UnitData:
    name: str
    ids: np.ndarray        # (n_u,) unit ids (str)
    xy: np.ndarray         # (n_u, 2) km
    counts: np.ndarray     # (n_u, T) daily counts, columns in ``days`` order
    days: list             # yyyymmdd integers, one per column


# ============================================================
# Units
# ============================================================


def _km(lng, lat, lng0, lat0):
    return R.eleme_km(lng, lat, lng0, lat0)


def build_meituan_units(df_usable: pd.DataFrame, df_all: pd.DataFrame, days: list) -> UnitData:
    """Restaurants (poi_id) with >= MIN_PER_DAY usable pickups per day on average
    and at least one pickup on every day."""
    cnt = (df_usable.groupby(["poi_id", "dt"]).size().unstack(fill_value=0)
           .reindex(columns=days, fill_value=0))
    ok = (cnt.mean(axis=1) >= MIN_PER_DAY) & (cnt > 0).all(axis=1)
    pois = cnt.index[ok].to_numpy()
    loc = df_all[df_all["poi_id"].isin(pois)].groupby("poi_id")[["sender_lng", "sender_lat"]].mean()
    loc = loc.loc[pois] / np.array([1e6, 1e6])
    lng0, lat0 = float(loc["sender_lng"].mean()), float(loc["sender_lat"].mean())
    xy = _km(loc["sender_lng"].to_numpy(), loc["sender_lat"].to_numpy(), lng0, lat0)
    return UnitData("meituan", pois.astype(str), xy, cnt.loc[pois].to_numpy(dtype=float), list(days))


def grid_cell_size(Xh: np.ndarray, hist_dates: np.ndarray, hist_days: list, n_min: int):
    """Largest cell size (m) with >= n_min qualifying cells on the history pickups."""
    x0, y0 = Xh.min(axis=0)
    best = (GRID_MAX_M, -1)
    for s_m in range(GRID_MAX_M, GRID_MIN_M - 1, -GRID_STEP_M):
        s = s_m / 1000.0
        ix = np.floor((Xh[:, 0] - x0) / s).astype(np.int64)
        iy = np.floor((Xh[:, 1] - y0) / s).astype(np.int64)
        key = ix * 1_000_000 + iy
        tab = pd.crosstab(key, hist_dates).reindex(columns=hist_days, fill_value=0)
        ok = (tab.mean(axis=1) >= MIN_PER_DAY) & (tab > 0).all(axis=1)
        n_ok = int(ok.sum())
        if n_ok >= n_min:
            return s_m, x0, y0
        if n_ok > best[1]:
            best = (s_m, n_ok)
    # Rule added 2026-12-14 (EXPERIMENT_REAL.md changelog), before any R2 outcome:
    # if no size reaches n_min, take the size with the most qualifying cells; the
    # cells are then tiled (build_eleme_units) so that several customers may share
    # one cell.
    return best[0], x0, y0


def build_eleme_units(pick: pd.DataFrame, hist_days: list, days: list, n_min: int,
                      lng0: float, lat0: float) -> UnitData:
    """Grid cells over history pickups; counts on ``days`` (must be history days
    in history mode). ``pick`` columns: date, lng, lat (usable PICKUP actions)."""
    X = _km(pick["lng"].to_numpy(), pick["lat"].to_numpy(), lng0, lat0)
    dates = pick["date"].to_numpy()
    hmask = np.isin(dates, hist_days)
    s_m, x0, y0 = grid_cell_size(X[hmask], dates[hmask], hist_days, n_min)
    s = s_m / 1000.0
    ix = np.floor((X[:, 0] - x0) / s).astype(np.int64)
    iy = np.floor((X[:, 1] - y0) / s).astype(np.int64)
    key = ix * 1_000_000 + iy
    tab_h = pd.crosstab(key[hmask], dates[hmask]).reindex(columns=hist_days, fill_value=0)
    ok_keys = tab_h.index[((tab_h.mean(axis=1) >= MIN_PER_DAY) & (tab_h > 0).all(axis=1))]
    tab = pd.crosstab(key, dates).reindex(index=ok_keys, columns=days, fill_value=0)
    kx = ok_keys // 1_000_000
    ky = ok_keys % 1_000_000
    xy = np.column_stack([x0 + (kx + 0.5) * s, y0 + (ky + 0.5) * s])
    ids = np.array([f"{a}_{b}" for a, b in zip(kx, ky)])
    counts = tab.to_numpy(dtype=float)
    reps = int(np.ceil(n_min / max(len(ids), 1)))
    if reps > 1:  # tile cells so the one-to-one customer map can share a cell
        ids = np.concatenate([np.char.add(ids, f"_r{r}") for r in range(reps)])
        xy = np.tile(xy, (reps, 1))
        counts = np.tile(counts, (reps, 1))
    return UnitData(f"eleme_cell_{s_m}m_x{reps}", ids, xy, counts, list(days))


def eleme_pickups(dates_keep: list | None = None) -> tuple:
    """Usable PICKUP actions (date, lng, lat). Optionally restricted to ``dates_keep``
    before any further use. Returns (DataFrame, dates list)."""
    A = pd.read_pickle(R.ELEME_DIR / "derived" / "eleme_actions.pkl")
    parts, dates = [], []
    for f in sorted(A["file"].unique()):
        date = int(f.split("_")[1].split(".")[0])
        if dates_keep is not None and date not in dates_keep:
            continue
        g = A[A["file"] == f].drop(columns="file").reset_index(drop=True)
        u, _ = R.eleme_usable(g, date)
        p = g.loc[u & (g["action"] == "PICKUP").to_numpy(), ["lng", "lat"]].copy()
        p["date"] = date
        parts.append(p)
        dates.append(date)
    return pd.concat(parts, ignore_index=True), dates


# ============================================================
# Ratios and the replay adapter
# ============================================================


def ratio_matrix(counts: np.ndarray, base: list, target: int) -> np.ndarray:
    """(n_u, len(base) + 1) unit ratios; columns: base days in order, then target.
    Base day u: count[u] / mean over base minus {u}. Target: count[t] / mean over base.
    Raises if a baseline is not positive."""
    counts = np.asarray(counts, dtype=float)
    base = list(base)
    cols = []
    for u in base:
        rest = [d for d in base if d != u]
        b = counts[:, rest].mean(axis=1)
        if (b <= 0).any():
            raise ValueError("non-positive baseline")
        cols.append(counts[:, u] / b)
    b = counts[:, base].mean(axis=1)
    if (b <= 0).any():
        raise ValueError("non-positive baseline")
    cols.append(counts[:, target] / b)
    return np.column_stack(cols)


class UnitReplay(ReplayInstance):
    """ReplayInstance whose day ratios are the unit ratios of ``ratio_matrix``."""

    def __init__(self, fl, D, st, unit: UnitData, base: list, target: int, orient: int = 0):
        order = list(base) + [int(target)]
        iso = [f"{int(unit.days[j]) // 10000:04d}-{(int(unit.days[j]) // 100) % 100:02d}-{int(unit.days[j]) % 100:02d}"
               for j in order]
        dates = np.array(iso, dtype="datetime64[D]")
        dow = ((dates.astype("datetime64[D]").astype("int64") + 3) % 7).astype(int)
        dd = DivvyData(ids=unit.ids, xy=unit.xy, dates=dates, dow=dow,
                       counts=unit.counts[:, order].copy())
        super().__init__(fl, D, st, dd, n_hist=len(base), orient=orient)
        self.R = ratio_matrix(unit.counts, base, int(target))


def _estimates(st, P):
    sc_hat, sz_hat = mom_from_pickups(st.zc, st.pb, st.Z, P)
    cv_ml = estimate_cv(st.zc, st.pb, P)
    sc_ml, sz_ml = ml_from_pickups(st.zc, st.pb, st.Z, P, cv_ml)
    return dict(sc_hat=sc_hat, sz_hat=sz_hat, sc_ml=sc_ml, sz_ml=sz_ml,
                cv_ml=cv_ml, m_hist=hist_log_mean(st.pb, P))


def plan_paths(family: str) -> list:
    return [p for p in sorted((W / "data" / family).glob("*.vrpspd"))
            if (PLANS / f"{p.stem}.json").exists()]


def _job(args):
    """All targets and orientations of one instance. Returns row dicts."""
    unit, dataset, family, path, mode, targets, base_days, orients = args
    path = Path(path)
    fl = FleetPlan.from_instance(path)
    D = parse_instance(path)[0]
    st = build_structure(fl, D)
    lib = PolicyLibrary(fl, seed=1)
    seed = zlib.crc32(f"{path.stem}|{dataset}".encode())
    rows = []
    for orient in orients:
        for t in targets:
            if mode == "loo":
                base = [d for d in base_days if d != t]
            else:
                base = list(base_days)
            rp = UnitReplay(fl, D, st, unit, base, t, orient=orient)
            est = _estimates(st, rp.history())
            rng = np.random.default_rng(np.random.SeedSequence([seed, 2, orient, t]))
            day = rp.day(rp.test_days()[0], rng)
            ctx = ExtContext(s_c=est["sc_hat"], s_z=est["sz_hat"],
                             rng_policy=(seed, 3, orient, t), **est)
            res = simulate_day_ext(fl, lib, st, day, ctx, pols=list(RD2_POLICIES))
            row = {"dataset": dataset, "family": family, "instance": path.stem,
                   "orient": orient, "target": unit.days[t], "K": st.K, "Z": st.Z,
                   "n_customers": rp.n, "n_units": len(unit.ids),
                   "s_c": ctx.s_c, "s_z": ctx.s_z}
            for pol in RD2_POLICIES:
                row[f"cost_{pol}"] = res[pol]["cost"]
            rows.append(row)
    return rows


PRIMARY_ORIENTS = (0,)   # changelog 2026-12-14: orientation 0 is primary


def _cache_file(dataset: str, fam: str, path: str, orients) -> Path:
    tag = "o" + "".join(str(o) for o in orients)
    return R.RESULTS / "_cache" / dataset / tag / f"{fam}__{Path(path).stem}.pkl"


def run_dataset(unit: UnitData, dataset: str, mode: str, targets: list, base_days: list,
                orients=PRIMARY_ORIENTS, workers: int = 3, families=FAMILIES, log=print) -> pd.DataFrame:
    """Runs one job per instance; each instance's rows are cached on disk
    (results/tempo_real/_cache, git-ignored) so an interrupted run resumes."""
    jobs, done = [], []
    for fam in families:
        for p in plan_paths(fam):
            f = _cache_file(dataset, fam, str(p), orients)
            if f.exists():
                done.append(pd.read_pickle(f))
            else:
                jobs.append(((unit, dataset, fam, str(p), mode, targets, base_days, list(orients)), f))
    log(f"{dataset}: {len(done)} instances cached, {len(jobs)} to run")
    out = [r for d in done for r in d]
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for k, (rows, (_, f)) in enumerate(zip(ex.map(_job, [j for j, _ in jobs], chunksize=1), jobs)):
            f.parent.mkdir(parents=True, exist_ok=True)
            tmp = f.with_suffix(".tmp")
            pd.to_pickle(rows, tmp)
            tmp.replace(f)
            out += rows
            log(f"{dataset}: {k + 1}/{len(jobs)} instances, {time.time() - t0:.0f}s")
    return pd.DataFrame(out)


# ============================================================
# RD2 and G2
# ============================================================


def two_way_draws(M: np.ndarray, seed=BOOT_SEED, draws=BOOT_DRAWS) -> np.ndarray:
    """M: (n_instances, n_days). Bootstrap resampling instances and days
    independently; returns the mean of each resample."""
    rng = np.random.default_rng(seed)
    ni, nd = M.shape
    ii = rng.integers(0, ni, size=(draws, ni))
    dd = rng.integers(0, nd, size=(draws, nd))
    out = np.empty(draws)
    for b in range(draws):
        out[b] = M[np.ix_(ii[b], dd[b])].mean()
    return out


def decide_margin(lo: float, hi: float, margin: float = MARGIN) -> str:
    if lo > 0:
        return "pooled better"
    if lo >= -margin and hi <= margin:
        return "equivalent"
    return "inconclusive"


def rd2_cells(rows: pd.DataFrame, orient: int = 0) -> pd.DataFrame:
    out = []
    sub = rows[rows["orient"] == orient]
    for fam, g in sub.groupby("family"):
        inst = sorted(g["instance"].unique())
        tg = sorted(g["target"].unique())
        piv = g.pivot_table(index="instance", columns="target", values=["cost_fixed", "cost_route", "cost_hier_eb", "cost_known"])
        piv = piv.reindex(inst)
        fixed = piv["cost_fixed"][tg].to_numpy()
        route = piv["cost_route"][tg].to_numpy()
        hier = piv["cost_hier_eb"][tg].to_numpy()
        known = piv["cost_known"][tg].to_numpy()
        # Normalise by each instance's mean fixed-law cost over days, as in the
        # bike-share replay (a single day's fixed cost can be zero).
        denom = fixed.mean(axis=1, keepdims=True)
        keep = denom[:, 0] > 0
        M = (route - hier)[keep] / denom[keep] * 100.0
        draws = two_way_draws(M)
        lo, hi = np.percentile(draws, [2.5, 97.5])
        p = 2.0 * min(float(np.mean(draws <= 0)), float(np.mean(draws >= 0)))
        p = max(min(p, 1.0), 1.0 / len(draws))
        fm, rm, hm, km = fixed.mean(), route.mean(), hier.mean(), known.mean()
        out.append({
            "family": fam, "instances": int(keep.sum()), "days": len(tg),
            "rd2_saving_pct": float(M.mean()), "ci_lo": float(lo), "ci_hi": float(hi),
            "p_two_sided": p, "decision": decide_margin(lo, hi),
            "fixed_mean": float(fm), "route_mean": float(rm), "hier_eb_mean": float(hm),
            "known_mean": float(km),
            "gap_closed_route": float((fm - rm) / (fm - km)) if fm > km else float("nan"),
            "gap_closed_hier_eb": float((fm - hm) / (fm - km)) if fm > km else float("nan"),
        })
    df = pd.DataFrame(out)
    if len(df):
        df["holm_p"] = holm(df["p_two_sided"].tolist())
    return df


def g2_check(rows: pd.DataFrame, orient: int = 0) -> dict:
    """G2 (changelog 2026-12-14): the known-factor policy is optimal in expectation, not
    pathwise, so the gate compares means pooled over instances and days per family;
    per-instance violations are reported as diagnostics only."""
    sub = rows[rows["orient"] == orient]
    fam = sub.groupby("family")[[f"cost_{p}" for p in RD2_POLICIES]].mean()
    fam_viol = [{"family": f, "policy": pol, "gap": float(fam.loc[f, f"cost_{pol}"] - fam.loc[f, "cost_known"])}
                for f in fam.index for pol in ("fixed", "route", "hier_eb")
                if fam.loc[f, f"cost_{pol}"] - fam.loc[f, "cost_known"] < -1e-9]
    per = sub.groupby(["family", "instance"])[[f"cost_{p}" for p in RD2_POLICIES]].mean()
    viol = []
    for pol in ("fixed", "route", "hier_eb"):
        d = per[f"cost_{pol}"] - per["cost_known"]
        for idx, v in d.items():
            if v < -1e-9:
                viol.append({"family": idx[0], "instance": idx[1], "policy": pol, "mean_gap": float(v)})
    return {"n_instances": int(len(per)), "violations": viol, "family_violations": fam_viol,
            "pass": len(fam_viol) == 0 and len(per) > 0}


# ============================================================
# Outputs
# ============================================================


def _md(df: pd.DataFrame, fmt="{:.4f}") -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for row in df.itertuples(index=False):
        lines.append("| " + " | ".join(fmt.format(v) if isinstance(v, (float, np.floating)) else str(v)
                                         for v in row) + " |")
    return "\n".join(lines)


def write_r2(rows: pd.DataFrame, name: str, title: str, notes: list, outdir=None) -> pd.DataFrame:
    outdir = R.RESULTS if outdir is None else Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    cells = rd2_cells(rows, 0)
    cells.to_csv(outdir / f"{name}_rd2.csv", index=False)
    sec = []
    for o in ORIENTS:
        c = rd2_cells(rows, o)
        c.insert(0, "orient", o)
        sec.append(c)
    sec = pd.concat(sec, ignore_index=True)
    sec.to_csv(outdir / f"{name}_rd2_orientations.csv", index=False)
    rows.to_csv(outdir / f"{name}_instance_costs.csv", index=False)
    md = [f"# {title}", ""] + notes + [
        "",
        "## RD2, primary orientation (0): saving of TEMPO (hier_eb) over per-vehicle learning (route), % of fixed-law cost",
        "",
        _md(cells[["family", "instances", "days", "rd2_saving_pct", "ci_lo", "ci_hi", "p_two_sided",
                   "holm_p", "decision", "gap_closed_route", "gap_closed_hier_eb"]]),
        "",
        "Cost means per day (orientation 0):",
        "",
        _md(cells[["family", "fixed_mean", "route_mean", "hier_eb_mean", "known_mean"]], fmt="{:.3f}"),
        "",
        "## Secondary: four map orientations",
        "",
        _md(sec[["orient", "family", "rd2_saving_pct", "ci_lo", "ci_hi", "decision", "gap_closed_route", "gap_closed_hier_eb"]]),
        "",
    ]
    (outdir / f"{name}.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return cells


def write_g2(rows: pd.DataFrame, outdir=None) -> dict:
    outdir = R.RESULTS if outdir is None else Path(outdir)
    res = g2_check(rows, 0)
    v = pd.DataFrame(res["violations"]) if res["violations"] else pd.DataFrame(columns=["family", "instance", "policy", "mean_gap"])
    v.to_csv(outdir / "g2_violations.csv", index=False)
    status = "PASS" if res["pass"] else "FAIL"
    md = ["# G2 pipeline gate (Ele.me history days 1-14)", "", f"G2 status: {status}", "",
          "Criterion (section 5, as revised 2026-12-14): the replay runs end to end, and the known-factor",
          "policy is not costlier than fixed, route or hier_eb in mean cost pooled over instances and days",
          "within each family. It is optimal in expectation, not pathwise, so per-instance exceptions are",
          "diagnostics, not failures.",
          "",
          f"- Instances checked: {res['n_instances']} (orientation 0).",
          f"- Family-level violations: {len(res['family_violations'])}: {res['family_violations']}",
          f"- Per-instance exceptions (diagnostic): {len(res['violations'])} (listed in g2_violations.csv).",
          ""]
    if res["violations"]:
        md += ["| family | instance | policy | mean cost gap (policy minus oracle) |", "|---|---|---|---|"]
        md += [f"| {x['family']} | {x['instance']} | {x['policy']} | {x['mean_gap']:.4f} |" for x in res["violations"]]
    (outdir / "g2.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return res


# ============================================================
# Drivers
# ============================================================

ELEME_HISTORY = [20200201 + i for i in range(R.ELEME_HISTORY_DAYS)]
ELEME_ALL = [20200201 + i for i in range(R.ELEME_DAYS)]


def max_customers() -> int:
    n = 0
    for fam in FAMILIES:
        for p in plan_paths(fam):
            fl = FleetPlan.from_instance(p)
            n = max(n, sum(len(rt.customers) for rt in fl.routes))
    return n


def meituan_units():
    df = R.read_meituan()
    usable, _ = R.meituan_usable(df)
    days = R.meituan_day_list(df)
    return build_meituan_units(df[usable], df, days), days


def eleme_units(mode: str):
    """mode 'history': counts and grid from days 1-14 only (no evaluation day is loaded).
    mode 'eval': grid from history days; counts on all 28 days (after the gate only)."""
    keep = ELEME_HISTORY if mode == "history" else ELEME_ALL
    pick, _ = eleme_pickups(dates_keep=keep)
    hist = pick[pick["date"].isin(ELEME_HISTORY)]
    lng0, lat0 = float(hist["lng"].mean()), float(hist["lat"].mean())
    unit = build_eleme_units(pick, ELEME_HISTORY, keep, max_customers(), lng0, lat0)
    return unit, keep


def run_meituan_r2(workers=3, log=print) -> pd.DataFrame:
    unit, days = meituan_units()
    idx = list(range(len(days)))
    rows = run_dataset(unit, "meituan", "loo", idx, idx, workers=workers, log=log)
    write_r2(rows, "r2_meituan", "R2 Meituan (leave-one-day-out, 8 days)", [
        "Replay of the bike-share machinery on Meituan restaurants (see ev/real_r2.py). Leave-one-day-out;",
        "no untouched days exist (disclosed). Units: restaurants with >= 5 usable pickups/day and a pickup on every day.",
        f"Units: {len(unit.ids)} restaurants. Orientation 0 is primary; orientations 1, 2, 4 are secondary.",
    ])
    return rows


def run_eleme_history_r2(workers=3, log=print) -> pd.DataFrame:
    unit, keep = eleme_units("history")
    idx = list(range(len(keep)))
    rows = run_dataset(unit, "eleme_history", "loo", idx, idx, workers=workers, log=log)
    write_r2(rows, "r2_eleme_history", "R2 Ele.me, history days only (leave-one-day-out within days 1-14)", [
        "Pipeline and history check only; evaluation days 15-28 were NOT read. Not the confirmatory Ele.me result.",
        f"Grid: {unit.name}, units: {len(unit.ids)} cells with >= 5 pickups/day on history days.",
    ])
    write_g2(rows)
    return rows


def run_eleme_eval_r2(workers=3, log=print) -> pd.DataFrame:
    """Chronological: baselines and variances from days 1-14, replayed days 15-28."""
    unit, keep = eleme_units("eval")
    hist = list(range(R.ELEME_HISTORY_DAYS))
    targets = list(range(R.ELEME_HISTORY_DAYS, R.ELEME_DAYS))
    rows = run_dataset(unit, "eleme_eval", "chrono", targets, hist, workers=workers, log=log)
    write_r2(rows, "r2_eleme_eval", "R2 Ele.me evaluation days 15-28 (chronological)", [
        "Baselines and variances from history days 1-14 only (confirmatory Ele.me result, section 4).",
        f"Grid: {unit.name}, units: {len(unit.ids)}.",
    ])
    return rows


def combined_holm6(out=None) -> pd.DataFrame:
    """Holm over datasets x families (spec section 4) from the two orientation-0 tables."""
    out = R.RESULTS if out is None else Path(out)
    parts = []
    for name, ds in (("r2_meituan", "Meituan"), ("r2_eleme_history", "Ele.me history")):
        f = out / f"{name}_rd2.csv"
        if f.exists():
            d = pd.read_csv(f)
            d.insert(0, "dataset", ds)
            parts.append(d)
    df = pd.concat(parts, ignore_index=True)
    df["holm6_p"] = holm(df["p_two_sided"].tolist())
    df.to_csv(out / "r2_holm.csv", index=False)
    return df
