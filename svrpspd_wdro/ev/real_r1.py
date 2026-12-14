"""TEMPO experiment R: descriptive checks (R0), estimation layer (R1), freeze gate.

Specification: ``papers/tempo/EXPERIMENT_REAL.md`` sections 2, 3 and 5.
Data layer: ``ev/realdata.py``.

Model used for R1 (per zone z, day t, checkpoint tau)
-----------------------------------------------------
* Count model: pickups in slot s are Poisson with mean a_z * B_{z,s}, where
  B_{z,s} is the baseline (mean count of the history days in that zone-slot)
  and a_z is the zone's day factor. The log-likelihood of a zone on the grid
  BG of ``ev.pooling`` for the slots before tau is
  sum_s [N_s * g - exp(g) * B_s] (constants dropped), so the zone's
  observations enter the same grid machinery as the bike-share replay.
* Estimators of the rest-of-day factor (posterior mean of a_z):
  - prior: a_z = 1 (the baseline);
  - own (primary): the zone's own likelihood with prior N(0, s_z^2) on the log
    factor, i.e. the zone variance only, as the specification words it. The
    city variance s_c^2 is not used anywhere in this estimator;
  - own_marginal (sensitivity only): the same with prior N(0, s_c^2 + s_z^2),
    the zone's marginal variance (the "zone" estimator of ``ev.pooling``).
    Added after the first run showed that the conclusion depends on this
    choice; the choice was not fixed before outcomes and is disclosed in the
    report;
  - pooled: ``ev.pooling.hier_means`` (city + zone two-level posterior mean)
    with s_c, s_z from the history days.
* Error: RMSE over zones of (log of the predicted factor) minus (log ratio of
  the realised rest-of-day pickups to their baseline), weighted by the
  rest-of-day baseline volume of each zone.
* History moments (s_c, s_z), method of moments as in
  ``ev.pooling.history_estimate``: for each history day u, the day's zone log
  ratio uses a baseline built WITHOUT the held-out day and without u (nested
  leave-one-day-out, so no held-out information enters). Sampling variance of
  a zone-day log ratio is the Poisson value 1 / (baseline volume of the day).
  The zone component is the across-zone variance within a day less the mean
  sampling variance; the city component is the variance of the day means
  less (s_z^2 + mean v) / Z; both truncated at 0.

R0 (descriptive) uses the same moments on the full-day zone log ratios with a
leave-one-day-out baseline: the city factor m_t is log(total pickups / total
baseline) and a zone's deviation is its log ratio minus m_t.

Freeze gate (for Ele.me evaluation days): ``check_freeze_gate`` requires the
last line ``FROZEN COMMIT R: <40-hex>`` in ``papers/tempo/RESEARCH_LOG.md`` to
equal HEAD or an ancestor of HEAD from which only that log has changed, the working tree to be clean (including untracked files), and
``results/tempo_real/g1.md`` to record ``G1 status: PASS``.
"""

from __future__ import annotations

import argparse
import math
import re
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd

from ev import realdata as R
from ev.pooling import BG, gauss, hier_means, post_mean

BOOT_DRAWS = 10_000
BOOT_SEED = 20261213
EQ_MARGIN = 0.02                       # equivalence band: +-2% of mean RMSE(own)
CHECKPOINTS = [("10:00", 4), ("12:00", 8), ("14:00", 12), ("17:00", 18), ("19:00", 22)]
ESTIMATORS = ("prior", "own", "own_marginal", "pooled")
REPO = R.ROOT.parent
RESEARCH_LOG = REPO / "papers" / "tempo" / "RESEARCH_LOG.md"
G1_REPORT = R.RESULTS / "g1.md"


class FreezeGateError(RuntimeError):
    pass


# ============================================================
# Moments and grid estimators
# ============================================================


def day_logratio(n_day, B) -> np.ndarray:
    """Zone log ratios of one day: log(sum_s n) - log(sum_s B), per zone."""
    return np.log(n_day.sum(axis=1)) - np.log(B.sum(axis=1))


def moments(L, v):
    """(s_c, s_z) from zone log ratios L (H, Z) with sampling variances v (H, Z).
    Same algebra as ``ev.pooling.history_estimate``."""
    L = np.asarray(L, dtype=float)
    H, Z = L.shape
    within = L.var(axis=1, ddof=1).mean()
    vbar = float(np.asarray(v, dtype=float).mean())
    sz2 = max(0.0, float(within - vbar))
    sc2 = max(0.0, float(L.mean(axis=1).var(ddof=1) - (sz2 + vbar) / Z))
    return math.sqrt(sc2), math.sqrt(sz2)


def base_mean(N, days) -> np.ndarray:
    """Baseline B[z, s]: mean count over the given day indices."""
    return N[:, :, list(days)].mean(axis=2)


def moments_over(N, base) -> tuple:
    """(s_c, s_z) from the days ``base``. Each day u in base has a baseline
    built from base minus {u} (nested leave-one-day-out)."""
    Ls, vs = [], []
    for u in base:
        rest = [d for d in base if d != u]
        B = base_mean(N, rest)
        Ls.append(day_logratio(N[:, :, u], B))
        vs.append(1.0 / B.sum(axis=1))
    return moments(np.array(Ls), np.array(vs))


def loglik_grid(n_obs, B_obs) -> np.ndarray:
    """(Z, G) Poisson log-likelihood of the day factor on grid BG, slots observed:
    sum_s [N_s g - exp(g) B_s], constants dropped."""
    return np.outer(n_obs.sum(axis=1), BG) - np.outer(B_obs.sum(axis=1), np.exp(BG))


def estimates(Lz, s_c, s_z) -> dict:
    """Posterior-mean factors a_z for the three estimators."""
    Z = Lz.shape[0]
    lp_zone = np.log(gauss(BG, s_z) + 1e-300)
    lp_marg = np.log(gauss(BG, math.hypot(s_c, s_z)) + 1e-300)
    own = np.array([post_mean(lp_zone + Lz[z]) for z in range(Z)])
    own_marg = np.array([post_mean(lp_marg + Lz[z]) for z in range(Z)])
    pooled = np.array(hier_means(Lz, s_c, s_z))
    return {"prior": np.ones(Z), "own": own, "own_marginal": own_marg, "pooled": pooled}


def rmse_weighted(pred_log, y, w) -> float:
    w = np.asarray(w, dtype=float)
    return float(np.sqrt(np.sum(w * (np.asarray(pred_log) - y) ** 2) / np.sum(w)))


# ============================================================
# R1 engine
# ============================================================


def r1_rows(N, targets, base_for, label, checkpoints=CHECKPOINTS) -> tuple:
    """Rows (day, checkpoint, estimator, rmse) and per-day moments.

    ``targets``: day indices to evaluate. ``base_for(t)``: history day indices
    used for the baseline and the moments when day t is evaluated (leave-one-day-
    out: all other days; chronological: the history days for every target)."""
    rows, mom = [], []
    for t in targets:
        base = list(base_for(t))
        B = base_mean(N, base)
        s_c, s_z = moments_over(N, base)
        mom.append({"day": label(t), "s_c": s_c, "s_z": s_z, "n_base_days": len(base)})
        for name, c in checkpoints:
            Lz = loglik_grid(N[:, :c, t], B[:, :c])
            est = estimates(Lz, s_c, s_z)
            rest_n = N[:, c:, t].sum(axis=1)
            rest_b = B[:, c:].sum(axis=1)
            if (rest_n <= 0).any():
                raise ValueError("zone with no rest-of-day pickups")
            y = np.log(rest_n) - np.log(rest_b)
            for e in ESTIMATORS:
                rows.append({"day": label(t), "checkpoint": name, "estimator": e,
                             "rmse": rmse_weighted(np.log(est[e]), y, rest_b)})
    return pd.DataFrame(rows), pd.DataFrame(mom)


def r1_loo(N, days, label, checkpoints=CHECKPOINTS):
    days = list(days)
    return r1_rows(N, days, lambda t: [d for d in days if d != t], label, checkpoints)


def r1_chrono(N, hist, evaluation, label, checkpoints=CHECKPOINTS):
    hist = list(hist)
    return r1_rows(N, evaluation, lambda t: hist, label, checkpoints)


# ============================================================
# Estimand RD1, bootstrap, Holm, decision words
# ============================================================


def day_gap(rmse_df: pd.DataFrame, a: str, b: str, checkpoints=None) -> pd.Series:
    """Per day: mean over checkpoints of RMSE(a) - RMSE(b)."""
    w = rmse_df.pivot_table(index=["day", "checkpoint"], columns="estimator", values="rmse")
    if checkpoints is not None:
        w = w.xs(checkpoints, level="checkpoint", drop_level=False)
    g = (w[a] - w[b]).groupby(level="day").mean()
    return g


def bootstrap_days(d: np.ndarray, seed=BOOT_SEED, draws=BOOT_DRAWS) -> np.ndarray:
    d = np.asarray(d, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(draws, len(d)))
    return d[idx].mean(axis=1)


def two_sided_p(boot: np.ndarray) -> float:
    p = 2.0 * min(float(np.mean(boot <= 0)), float(np.mean(boot >= 0)))
    return max(min(p, 1.0), 1.0 / len(boot))


def holm(pvals) -> list:
    p = np.asarray(pvals, dtype=float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj.tolist()


def decide(lo: float, hi: float, own_mean_rmse: float) -> str:
    band = EQ_MARGIN * own_mean_rmse
    if lo > 0:
        return "pooled better"
    if lo >= -band and hi <= band:
        return "equivalent"
    return "inconclusive"


def rd1_summary(rmse_df: pd.DataFrame) -> dict:
    d_own = day_gap(rmse_df, "own", "pooled")
    d_prior = day_gap(rmse_df, "prior", "pooled")
    d_marg = day_gap(rmse_df, "own_marginal", "pooled")
    own_mean = float(rmse_df[rmse_df.estimator == "own"]["rmse"].mean())
    out = {"n_days": int(d_own.size), "rmse_own_mean": own_mean,
           "rmse_own_marginal_mean": float(rmse_df[rmse_df.estimator == "own_marginal"]["rmse"].mean()),
           "rmse_pooled_mean": float(rmse_df[rmse_df.estimator == "pooled"]["rmse"].mean()),
           "rmse_prior_mean": float(rmse_df[rmse_df.estimator == "prior"]["rmse"].mean())}
    for key, d in (("own_minus_pooled", d_own), ("prior_minus_pooled", d_prior),
                   ("own_marginal_minus_pooled", d_marg)):
        boot = bootstrap_days(d.to_numpy())
        lo, hi = np.percentile(boot, [2.5, 97.5])
        out[key] = {"estimate": float(d.mean()), "ci_lo": float(lo), "ci_hi": float(hi),
                    "p_two_sided": two_sided_p(boot),
                    "decision": decide(lo, hi, own_mean)}
    per_cp = []
    for name, _ in CHECKPOINTS:
        dc = day_gap(rmse_df, "own", "pooled", checkpoints=name)
        boot = bootstrap_days(dc.to_numpy())
        lo, hi = np.percentile(boot, [2.5, 97.5])
        per_cp.append({"checkpoint": name, "own_minus_pooled": float(dc.mean()),
                       "ci_lo": float(lo), "ci_hi": float(hi)})
    out["per_checkpoint"] = per_cp
    return out


# ============================================================
# R0 descriptive
# ============================================================


def decomposition(N, days) -> dict:
    """Leave-one-day-out day-factor decomposition over ``days`` (indices)."""
    days = list(days)
    Ls, vs, ms = [], [], []
    for t in days:
        B = base_mean(N, [d for d in days if d != t])
        Ls.append(day_logratio(N[:, :, t], B))
        vs.append(1.0 / B.sum(axis=1))
        ms.append(math.log(N[:, :, t].sum()) - math.log(B.sum()))
    L = np.array(Ls)
    m = np.array(ms)
    e = L - m[:, None]
    s_c, s_z = moments(L, np.array(vs))
    return {"n_days": len(days), "n_zones": int(N.shape[0]),
            "city_sd": float(m.std(ddof=1)),
            "zone_dev_sd": float(e.std(axis=0, ddof=1).mean()),
            "s_c": s_c, "s_z": s_z, "s_c2": s_c ** 2, "s_z2": s_z ** 2}


def bike_comparison() -> dict:
    """Divvy values from ``ev.replay.summary`` (weekday-profile baseline, 4 zones)."""
    from ev.replay import load_divvy, summary
    s = summary(load_divvy())
    return {"city_sd_hist": s["city_logfactor_sd_hist"],
            "city_sd_test": s["city_logfactor_sd_test"],
            "zone_dev_sd": float(np.mean(s["zone_dev_sd"])), "zone_k": s["zone_k"]}


def peak_stats(prof: pd.DataFrame) -> dict:
    p = prof["peak"]
    return {"courier_days": int(len(prof)), "couriers": int(prof["courier"].nunique()),
            "peak_median": float(p.median()), "peak_p90": float(p.quantile(0.9)),
            "peak_p99": float(p.quantile(0.99)), "peak_max": int(p.max()),
            "rises_after_fall_share": float(prof["rises_after_fall"].mean())}


# ============================================================
# Dataset preparation
# ============================================================


def prepare_meituan() -> dict:
    df = R.read_meituan()
    usable, info = R.meituan_usable(df)
    du = df[usable].reset_index(drop=True)
    days = R.meituan_day_list(df)
    zones, qual = R.meituan_zones(du, days)
    N, zones, days = R.meituan_pickup_counts(du, zones, days)
    prof = R.meituan_profiles(du)
    prof.insert(0, "dataset", "meituan")
    in_slots = int(N.sum())
    return {"name": "meituan", "N": N, "zones": zones, "days": days,
            "info": info, "profile": prof, "qual": qual,
            "usable_pickups": int((du["fetch_time"] > 0).sum()),
            "usable_pickups_in_zones": int(du["da_id"].isin(zones).sum()),
            "pickups_in_slots": in_slots,
            "zone_fraction_pickups": float(du["da_id"].isin(zones).mean())}


def prepare_eleme() -> dict:
    A = pd.read_pickle(R.ELEME_DIR / "derived" / "eleme_actions.pkl")
    pc = pd.read_csv(R.ELEME_DIR / "derived" / "eleme_parse_counts.csv")
    files = sorted(A["file"].unique())
    dates = [int(f.split("_")[1].split(".")[0]) for f in files]
    usable_parts, file_info = [], []
    for f, date in zip(files, dates):
        g = A[A["file"] == f].drop(columns="file").reset_index(drop=True)
        u, info = R.eleme_usable(g, date)
        info.update({"date": date, "routes": int(pc.loc[pc["file"] == f, "routes"].iloc[0])})
        file_info.append(info)
        part = g.loc[u].copy()
        part["date"] = date
        usable_parts.append(part)
    U = pd.concat(usable_parts, ignore_index=True)
    hist_dates = dates[:R.ELEME_HISTORY_DAYS]
    pick_all = U[U["action"] == "PICKUP"].reset_index(drop=True)
    pick_hist = pick_all[pick_all["date"].isin(hist_dates)].reset_index(drop=True)
    orders_per_day = float(pick_hist.groupby("date").size().mean())
    K = R.eleme_k(orders_per_day)
    model, lng0, lat0 = R.eleme_fit_zones(pick_hist, K, seed=0)
    labels = R.eleme_assign(model, lng0, lat0, pick_all)
    N = R.eleme_pickup_counts(pick_all, labels, K, dates)
    ev_all = U[U["action"].isin(["PICKUP", "DELIVERY"])].reset_index(drop=True)
    hist_ev = ev_all[ev_all["date"].isin(hist_dates)].reset_index(drop=True)
    prof = R.eleme_profiles(hist_ev)
    prof.insert(0, "dataset", "eleme_history")
    return {"name": "eleme", "N": N, "zones": list(range(K)), "dates": dates,
            "hist_dates": hist_dates, "K": K, "orders_per_day_hist": orders_per_day,
            "file_info": pd.DataFrame(file_info), "profile": prof,
            "pickups_in_slots": int(N.sum()),
            "pickups_outside_slots": int(len(pick_all) - N.sum()),
            "waves": int(pc["routes"].sum()),
            "action_points": int(len(A))}


# ============================================================
# Freeze gate
# ============================================================


def _git(args, cwd) -> str:
    out = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, check=True)
    return out.stdout


def check_freeze_gate(repo=REPO, log=RESEARCH_LOG, g1_report=G1_REPORT, g2_report=None) -> str:
    """Return HEAD if the Ele.me evaluation days may be read; otherwise raise
    FreezeGateError. Requires: last ``FROZEN COMMIT R:`` line in ``log`` equals
    HEAD (full hash); working tree clean including untracked files; the G1
    report says ``G1 status: PASS``."""
    repo = Path(repo)
    head = _git(["rev-parse", "HEAD"], repo).strip()
    dirty = _git(["status", "--porcelain", "--untracked-files=all"], repo).strip()
    if dirty:
        raise FreezeGateError("working tree is not clean; commit before reading Ele.me evaluation days")
    log = Path(log)
    if not log.exists():
        raise FreezeGateError(f"{log} does not exist; no FROZEN COMMIT R line")
    lines = re.findall(r"^FROZEN COMMIT R:\s*([0-9a-f]{40})\s*$", log.read_text(encoding="utf-8"),
                       flags=re.MULTILINE)
    if not lines:
        raise FreezeGateError("no FROZEN COMMIT R line in the research log")
    frozen = lines[-1]
    if frozen != head:
        # The line naming the frozen commit cannot be inside that commit, so it is
        # added in a later commit. Allow that, provided the frozen commit is an
        # ancestor of HEAD and nothing but the research log changed since.
        try:
            subprocess.run(["git", "merge-base", "--is-ancestor", frozen, head], cwd=repo,
                           check=True, capture_output=True)
        except subprocess.CalledProcessError:
            raise FreezeGateError(f"FROZEN COMMIT R {frozen} differs from HEAD {head} and is not an ancestor of it")
        changed = [f for f in _git(["diff", "--name-only", frozen, head], repo).split() if f]
        top = Path(_git(["rev-parse", "--show-toplevel"], repo).strip()).resolve()
        try:
            rel = str(log.resolve().relative_to(top))
        except ValueError:
            rel = None
        extra = [f for f in changed if f != rel]
        if extra:
            raise FreezeGateError(f"files changed since FROZEN COMMIT R {frozen}: {extra}")
    g1 = Path(g1_report)
    if not g1.exists() or "G1 status: PASS" not in g1.read_text(encoding="utf-8"):
        raise FreezeGateError("G1 has not passed (results/tempo_real/g1.md)")
    g2 = Path(R.RESULTS / "g2.md" if g2_report is None else g2_report)
    if not g2.exists() or "G2 status: PASS" not in g2.read_text(encoding="utf-8"):
        raise FreezeGateError("G2 has not passed (results/tempo_real/g2.md)")
    return head


# ============================================================
# Output
# ============================================================


def _md_table(df: pd.DataFrame, fmt: str = "{:.4f}") -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for row in df.itertuples(index=False):      # keeps per-column dtypes (no upcast)
        cells = []
        for v in row:
            cells.append(fmt.format(v) if isinstance(v, (float, np.floating)) else str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def write_g1(meituan: dict, eleme: dict) -> dict:
    R.RESULTS.mkdir(parents=True, exist_ok=True)
    info = meituan["info"]
    peaks = peak_stats(meituan["profile"])
    mt_ok = {
        "waybills 654,343": info["waybills"] == 654343,
        "8 days": info["days"] == 8,
        "4,955 couriers": info["couriers"] == 4955,
        "peak median 3": peaks["peak_median"] == 3,
        "peak p90 6": peaks["peak_p90"] == 6,
        "peak p99 8": peaks["peak_p99"] == 8,
        "peak max 14": peaks["peak_max"] == 14,
    }
    share = info["usable_share_assigned"]
    usable_pass = share >= 0.90
    g1_pass = usable_pass and all(mt_ok.values())
    eu = eleme["file_info"]
    e_events = int(eu["events"].sum())
    e_usable_share = float(eu["usable"].sum() / e_events)
    counts = pd.DataFrame([
        {"dataset": "Meituan", "item": "waybills", "value": info["waybills"], "reference": 654343},
        {"dataset": "Meituan", "item": "days", "value": info["days"], "reference": 8},
        {"dataset": "Meituan", "item": "couriers", "value": info["couriers"], "reference": 4955},
        {"dataset": "Meituan", "item": "both times nonzero", "value": info["both_times_nonzero"], "reference": ""},
        {"dataset": "Meituan", "item": "usable (fetch<=arrive, inside local day)", "value": info["usable"], "reference": ""},
        {"dataset": "Meituan", "item": "usable share of all waybills (diagnostic)", "value": round(info["usable_share"], 4), "reference": ""},
        {"dataset": "Meituan", "item": "usable share of waybills with nonzero times", "value": round(info["usable_share_of_nonzero"], 4), "reference": ""},
        {"dataset": "Meituan", "item": "assigned waybills (is_courier_grabbed=1)", "value": info["assigned"], "reference": ""},
        {"dataset": "Meituan", "item": "assigned with event times (denominator)", "value": info["assigned_with_times"], "reference": ""},
        {"dataset": "Meituan", "item": "usable share of assigned with times (G1)", "value": round(share, 4), "reference": ">= 0.90"},
        {"dataset": "Meituan", "item": "never picked up (excluded, separate)", "value": info["never_picked_up"], "reference": ""},
        {"dataset": "Meituan", "item": "zones (da_id) with >= 200 usable pickups/day", "value": len(meituan["zones"]), "reference": ""},
        {"dataset": "Meituan", "item": "usable pickups inside zones and slots", "value": meituan["pickups_in_slots"], "reference": ""},
        {"dataset": "Meituan", "item": "courier-days", "value": peaks["courier_days"], "reference": ""},
        {"dataset": "Meituan", "item": "peak median / p90 / p99 / max", "value": f"{peaks['peak_median']:.0f} / {peaks['peak_p90']:.0f} / {peaks['peak_p99']:.0f} / {peaks['peak_max']}", "reference": "3 / 6 / 8 / 14"},
        {"dataset": "Ele.me (all 28 days, data QA only)", "item": "daily files", "value": len(eu), "reference": 28},
        {"dataset": "Ele.me (all 28 days, data QA only)", "item": "waves (routes)", "value": eleme["waves"], "reference": 79648},
        {"dataset": "Ele.me (all 28 days, data QA only)", "item": "PICKUP actions", "value": int(eu["pickups"].sum()), "reference": 267529},
        {"dataset": "Ele.me (all 28 days, data QA only)", "item": "PICKUP+DELIVERY actions", "value": e_events, "reference": ""},
        {"dataset": "Ele.me (all 28 days, data QA only)", "item": "usable share of PICKUP+DELIVERY", "value": round(e_usable_share, 4), "reference": ">= 0.90"},
        {"dataset": "Ele.me (all 28 days, data QA only)", "item": "zones K (history rule)", "value": eleme["K"], "reference": ">= 8"},
        {"dataset": "Ele.me (all 28 days, data QA only)", "item": "orders per day, history mean", "value": round(eleme["orders_per_day_hist"], 1), "reference": ""},
    ])
    counts.to_csv(R.RESULTS / "g1_counts.csv", index=False)
    md = [
        "# G1 data gate (experiment R)",
        "",
        f"G1 status: {'PASS' if g1_pass else 'FAIL'}",
        "",
        "Gate (EXPERIMENT_REAL.md section 5, definition corrected 2026-12-13): usable-order share >= 90%, over waybills",
        "assigned to a courier with event times; waybills never picked up are excluded and counted separately.",
        "R0 must reproduce the 654,343 Meituan waybills and the peak distribution of DATA_CANDIDATES.md.",
        "",
        f"- Meituan usable share (corrected denominator): {share:.4f} ({'meets' if usable_pass else 'BELOW'} 0.90): "
        f"{info['usable_assigned']:,} usable of {info['assigned_with_times']:,} assigned waybills with event times.",
        f"- Excluded, never picked up (no fetch or arrive time): {info['never_picked_up']:,} waybills.",
        f"- Assigned but without event times (excluded from the denominator): {info['assigned_without_times']:,}.",
        f"- Diagnostic, all waybills (old definition): {info['usable_share']:.4f}.",
        "- Meituan reproduction: " + "; ".join(f"{k}: {'yes' if v else 'no'}" for k, v in mt_ok.items()) + ".",
        f"- Ele.me usable share of PICKUP+DELIVERY actions: {e_usable_share:.4f} (all 28 files; "
        "this is data QA on counts, not an outcome).",
        "",
        "## Counts",
        "",
        _md_table(counts[["dataset", "item", "value", "reference"]], fmt="{:.4f}"),
        "",
        "Usable Ele.me actions are counted per action (no order id in the source; see realdata.py).",
    ]
    (R.RESULTS / "g1.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return {"g1_pass": g1_pass, "usable_share": info["usable_share"], "mt_ok": mt_ok}


def write_r0(meituan: dict, eleme: dict) -> None:
    R.RESULTS.mkdir(parents=True, exist_ok=True)
    mt_peak = peak_stats(meituan["profile"])
    el_peak = peak_stats(eleme["profile"])
    peaks = pd.DataFrame([{"dataset": "Meituan (8 days)", **mt_peak},
                          {"dataset": "Ele.me (history days 1-14)", **el_peak}])
    peaks.to_csv(R.RESULTS / "r0_peaks.csv", index=False)
    mt_dec = decomposition(meituan["N"], range(meituan["N"].shape[2]))
    el_days = list(range(R.ELEME_HISTORY_DAYS))
    el_dec = decomposition(eleme["N"], el_days)
    bike = bike_comparison()
    var = pd.DataFrame([
        {"dataset": "Meituan (LOO, 8 days)", "zones": mt_dec["n_zones"], "city_sd": mt_dec["city_sd"],
         "zone_dev_sd": mt_dec["zone_dev_sd"], "s_c_hat": mt_dec["s_c"], "s_z_hat": mt_dec["s_z"]},
        {"dataset": "Ele.me (LOO within history, 14 days)", "zones": el_dec["n_zones"], "city_sd": el_dec["city_sd"],
         "zone_dev_sd": el_dec["zone_dev_sd"], "s_c_hat": el_dec["s_c"], "s_z_hat": el_dec["s_z"]},
        {"dataset": "Divvy bike-share (replay.summary, hist days, weekday baseline)", "zones": bike["zone_k"],
         "city_sd": bike["city_sd_hist"], "zone_dev_sd": bike["zone_dev_sd"], "s_c_hat": float("nan"), "s_z_hat": float("nan")},
    ])
    var.to_csv(R.RESULTS / "r0_variance.csv", index=False)
    md = [
        "# R0 descriptive (experiment R)",
        "",
        "## Courier-day on-board load",
        "",
        "On-board count: +1 at pickup (fetch or PICKUP action), -1 at delivery, by time within the courier-day.",
        "'Rises after fall' = a delivery followed later in the same courier-day by a pickup.",
        "",
        _md_table(peaks, fmt="{:.3f}"),
        "",
        "## Day-factor variance decomposition",
        "",
        "Zone-day log ratio to a leave-one-day-out baseline (zone-slot baseline summed over the day's slots).",
        "City factor m_t = log(total / total baseline); zone deviation = zone log ratio minus m_t.",
        "city_sd: sd over days of m_t. zone_dev_sd: per zone, sd over days of the deviation, averaged over zones.",
        "s_c_hat, s_z_hat: method-of-moments estimates as in ev.pooling.history_estimate.",
        "Bike-share row uses ev.replay.summary (weekday-profile baseline, not leave-one-day-out, 4 k-means zones), so it is a",
        "comparison of magnitude, not an identical estimator. Ele.me uses history days only.",
        "",
        _md_table(var, fmt="{:.4f}"),
        "",
    ]
    (R.RESULTS / "r0.md").write_text("\n".join(md) + "\n", encoding="utf-8")


def _write_r1(name: str, title: str, rmse_df, mom_df, rd, notes: list) -> None:
    rmse_df.to_csv(R.RESULTS / f"{name}_rmse.csv", index=False)
    rd_rows = []
    for key in ("own_minus_pooled", "prior_minus_pooled", "own_marginal_minus_pooled"):
        x = rd[key]
        rd_rows.append({"estimand": key, "estimate": x["estimate"], "ci_lo": x["ci_lo"],
                        "ci_hi": x["ci_hi"], "p_two_sided": x["p_two_sided"],
                        "decision": x["decision"]})
    rd_df = pd.DataFrame(rd_rows)
    rd_df.to_csv(R.RESULTS / f"{name}_rd1.csv", index=False)
    pc = pd.DataFrame(rd["per_checkpoint"])
    pc.to_csv(R.RESULTS / f"{name}_rd1_checkpoints.csv", index=False)
    rmse_tab = rmse_df.groupby(["checkpoint", "estimator"])["rmse"].mean().unstack("estimator")
    rmse_tab = rmse_tab[list(ESTIMATORS)].reset_index()
    rmse_tab.to_csv(R.RESULTS / f"{name}_rmse_by_checkpoint.csv", index=False)
    md = [f"# {title}", ""] + notes + [
        "",
        "## RMSE by estimator and checkpoint (mean over days, log-factor scale)",
        "",
        _md_table(rmse_tab, fmt="{:.5f}"),
        "",
        f"Mean RMSE: own {rd['rmse_own_mean']:.5f}, own_marginal {rd['rmse_own_marginal_mean']:.5f}, "
        f"pooled {rd['rmse_pooled_mean']:.5f}, prior {rd['rmse_prior_mean']:.5f}. "
        f"Days: {rd['n_days']}.",
        "",
        "## Estimand RD1 (bootstrap over days, 10,000 draws, seed 20261213)",
        "",
        _md_table(rd_df, fmt="{:.5f}"),
        "",
        "Decision words as in the specification: 'pooled better' if CI95 lies above 0; 'equivalent' if CI95 lies inside "
        "+-2% of mean RMSE(own); otherwise 'inconclusive'. A CI wholly below 0 is reported as 'inconclusive' by that rule.",
        "",
        "own = prior variance s_z^2 (primary, the specification's 'zone variance only'); own_marginal = prior variance "
        "s_c^2 + s_z^2 (sensitivity; chosen after the first run, not fixed in advance).",
        "",
        "## RD1 by checkpoint (own minus pooled, primary)",
        "",
        _md_table(pc, fmt="{:.5f}"),
        "",
        "## Moments per evaluated day (method of moments, history days only)",
        "",
        _md_table(mom_df, fmt="{:.4f}"),
        "",
    ]
    (R.RESULTS / f"{name}.md").write_text("\n".join(md) + "\n", encoding="utf-8")


def run_meituan_r1(meituan: dict) -> dict:
    N = meituan["N"]
    days = list(range(N.shape[2]))
    label = lambda t: meituan["days"][t]
    rmse_df, mom = r1_loo(N, days, label)
    rd = rd1_summary(rmse_df)
    _write_r1("r1_meituan", "R1 Meituan (leave-one-day-out, 8 days)", rmse_df, mom, rd, [
        "Folds: leave-one-day-out over the 8 Meituan days. There are no untouched days, so this result",
        "is disclosed as leave-one-day-out (EXPERIMENT_REAL.md section 5). Zones: da_id with >= 200 usable pickups/day.",
        f"Zones: {len(meituan['zones'])}. Checkpoints: 10:00, 12:00, 14:00, 17:00, 19:00.",
    ])
    return rd


def run_eleme_history_r1(eleme: dict) -> dict:
    N = eleme["N"]
    hist = list(range(R.ELEME_HISTORY_DAYS))
    label = lambda t: eleme["dates"][t]
    rmse_df, mom = r1_loo(N, hist, label)
    rd = rd1_summary(rmse_df)
    _write_r1("r1_eleme_history", "R1 Ele.me, history days only (leave-one-day-out within days 1-14)", rmse_df, mom, rd, [
        "Pipeline and history check only. Evaluation days 15-28 were NOT read. This is not the confirmatory",
        "Ele.me result; that requires the FROZEN COMMIT R gate (`--eleme-eval`).",
        f"Zones: K = {eleme['K']} k-means zones fitted on history pickups (orders per day {eleme['orders_per_day_hist']:.1f}).",
    ])
    return rd


def run_eleme_eval(eleme: dict) -> dict:
    """Chronological evaluation on days 15-28 (baseline and moments from days 1-14),
    plus the leave-one-day-out secondary over all 28 days. Refuses unless the gate passes."""
    check_freeze_gate()
    N = eleme["N"]
    hist = list(range(R.ELEME_HISTORY_DAYS))
    ev_days = list(range(R.ELEME_HISTORY_DAYS, R.ELEME_DAYS))
    label = lambda t: eleme["dates"][t]
    rmse_df, mom = r1_chrono(N, hist, ev_days, label)
    rd = rd1_summary(rmse_df)
    _write_r1("r1_eleme_eval", "R1 Ele.me evaluation days 15-28 (chronological)", rmse_df, mom, rd, [
        "Baseline and moments from history days 1-14 only. Confirmatory Ele.me result (section 3).",
    ])
    all_days = list(range(R.ELEME_DAYS))
    rmse2, mom2 = r1_loo(N, all_days, label)
    rd2 = rd1_summary(rmse2)
    _write_r1("r1_eleme_loo28", "R1 Ele.me secondary (leave-one-day-out, 28 days)", rmse2, mom2, rd2, [
        "Secondary check only (section 3).",
    ])
    return rd


# ============================================================
# CLI
# ============================================================


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--g1", action="store_true")
    ap.add_argument("--r0", action="store_true")
    ap.add_argument("--r1-meituan", action="store_true")
    ap.add_argument("--r1-eleme-history", action="store_true")
    ap.add_argument("--eleme-eval", action="store_true",
                    help="confirmatory Ele.me days 15-28; refuses unless the freeze gate passes")
    ap.add_argument("--r2-meituan", action="store_true")
    ap.add_argument("--r2-eleme-history", action="store_true", help="also writes g2.md")
    ap.add_argument("--all", action="store_true", help="g1, r0, r1, r2 (history modes), g2")
    a = ap.parse_args(argv)
    if a.eleme_eval:
        try:
            check_freeze_gate()                  # refuses before any evaluation day is read
        except FreezeGateError as e:
            print(f"REFUSED: Ele.me evaluation days not read. {e}")
            return 3
    if a.all:
        a.g1 = a.r0 = a.r1_meituan = a.r1_eleme_history = a.r2_meituan = a.r2_eleme_history = True
    if not any([a.g1, a.r0, a.r1_meituan, a.r1_eleme_history, a.eleme_eval, a.r2_meituan, a.r2_eleme_history]):
        ap.print_help()
        return 1
    t0 = time.time()
    mt = prepare_meituan() if (a.g1 or a.r0 or a.r1_meituan or a.all) else None
    el = prepare_eleme() if (a.g1 or a.r0 or a.r1_eleme_history or a.eleme_eval or a.all) else None
    if a.g1 or a.all:
        g = write_g1(mt, el)
        print("G1", g["g1_pass"], round(g["usable_share"], 4), flush=True)
    if a.r0 or a.all:
        write_r0(mt, el)
        print("R0 written", round(time.time() - t0, 1), flush=True)
    if a.r1_meituan or a.all:
        print("R1 Meituan", run_meituan_r1(mt), round(time.time() - t0, 1), flush=True)
    if a.r1_eleme_history or a.all:
        print("R1 Ele.me history", run_eleme_history_r1(el), round(time.time() - t0, 1), flush=True)
    if a.r2_meituan:
        from ev.real_r2 import run_meituan_r2, combined_holm6
        run_meituan_r2()
        print("R2 Meituan written", round(time.time() - t0, 1), flush=True)
    if a.r2_eleme_history:
        from ev.real_r2 import run_eleme_history_r2, combined_holm6
        run_eleme_history_r2()
        print("R2 Ele.me history written; G2 written", round(time.time() - t0, 1), flush=True)
    if a.r2_meituan or a.r2_eleme_history:
        from ev.real_r2 import combined_holm6
        combined_holm6()
    if a.eleme_eval:
        print("R1 Ele.me eval", run_eleme_eval(el), flush=True)
        from ev.real_r2 import run_eleme_eval_r2
        run_eleme_eval_r2()
        print("R2 Ele.me eval written", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
