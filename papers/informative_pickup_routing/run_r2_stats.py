"""R2 aggregation: reads manuscript_results/r2/e4/<variant>_<city>_<i>.csv (run_r2_snapshots.py) and the R1 dedup cells;
writes manuscript_results/r2/r2_tables.md and r2a_*.csv .. r2e_*.csv.

Definitions (as in run_r1_stats): base cell = more than one feasible first visit; changed cell = base cell, combined bound > 1e-9,
exact search attempted, fitted regret > 1e-9, plan changed.  Gain = realised cost of the prior-mean plan minus realised cost of
the alternative plan (positive = alternative cheaper).  Gain per base cell = sum of applied gains / number of base cells.
Day-cluster bootstrap: days (MM-DD labels, shared across cities) resampled with replacement, 2000 resamples, seed 0.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from r1_lib import TOL, trimmed_mean, top_share

HERE = Path(__file__).resolve().parent
R1E4 = HERE / "manuscript_results" / "r1" / "e4"
R2 = HERE / "manuscript_results" / "r2"
E4 = R2 / "e4"
NAMES = {"jl": "Jilin", "yt": "Yantai", "sh": "Shanghai", "hz": "Hangzhou", "cq": "Chongqing"}
KEY = ["city", "strict_open", "standbys", "date", "region", "plan_hour"]
B = 2000


def load(prefix, folder=E4):
    parts = []
    for c, name in NAMES.items():
        fs = [f for f in sorted(folder.glob(f"{prefix}_{c}_*.csv")) if f.stat().st_size > 0]
        if not fs:
            continue
        d = pd.concat([pd.read_csv(f, on_bad_lines="skip") for f in fs])
        d["city"] = name
        d["region"] = d["region"].astype(str)
        parts.append(d.drop_duplicates([k for k in KEY]))
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def changed_mask(d):
    return ((d.multioption > 0) & (d.combined_bound > TOL) & d.exact_status.isin(["exact_complete", "exact_unfinished"])
            & (d.exact_regret > TOL) & (d.plan_changed == 1) & d.holdout_gain.notna())


# ------------------------------------------------------------------ bootstrap
def boot_ratio(days, num, den=None, B=B, seed=0):
    """Day-cluster bootstrap of sum(num)/sum(den) (den = cell counts when None); returns (point, lo, hi)."""
    days = np.asarray(days)
    num = np.asarray(num, float)
    den = np.ones(len(num)) if den is None else np.asarray(den, float)
    if len(num) == 0:
        return (np.nan, np.nan, np.nan)
    uniq, inv = np.unique(days, return_inverse=True)
    n = np.bincount(inv, weights=num)
    m = np.bincount(inv, weights=den)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(uniq), size=(B, len(uniq)))
    with np.errstate(invalid="ignore", divide="ignore"):
        r = n[idx].sum(1) / m[idx].sum(1)
    lo, hi = np.nanpercentile(r, [2.5, 97.5])
    return (n.sum() / m.sum(), lo, hi)


def gstats(g, col="holdout_gain", regret="exact_regret"):
    """Realised-gain statistics of a frame of changed cells (required list of the task)."""
    v = g[col].values.astype(float)
    n = len(v)
    if n == 0:
        return {"n": 0}
    big = v[np.abs(v) > 1]
    mean, lo, hi = boot_ratio(g.date.values, v)
    rs, rlo, rhi = boot_ratio(g.date.values, v, g.prior_cost.values)
    return {"n": n, "share_small<0.1": float((np.abs(v) < 0.1).mean()), "n_big>1": len(big),
            "big_win_share": float((big > 0).mean()) if len(big) else np.nan,
            "big_loss_share": float((big < 0).mean()) if len(big) else np.nan,
            "mean_win": float(big[big > 0].mean()) if (big > 0).any() else np.nan,
            "mean_loss": float(big[big < 0].mean()) if (big < 0).any() else np.nan,
            "median": float(np.median(v)), "trim10": trimmed_mean(v), "mean": mean, "mean_lo": lo, "mean_hi": hi,
            "top5_share": top_share(v, 0.05), "ratio_of_sums_%": 100 * rs, "ros_lo": 100 * rlo, "ros_hi": 100 * rhi,
            "fitted_regret_mean": float(g[regret].mean()) if regret in g else np.nan,
            "share_gain_pos": float((v > TOL).mean())}


def groups(d):
    for c in NAMES.values():
        g = d[d.city == c]
        if len(g):
            yield c, g
    yield "Pooled", d


def md(df, ff=3):
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            cells.append("" if pd.isna(v) else (f"{v:.{ff}f}" if isinstance(v, (float, np.floating)) else str(v)))
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out)


# ------------------------------------------------------------------ per-cell policy gains
def attach(d):
    """Add per-cell realised gains of the policies (0 where the policy keeps the prior-mean plan)."""
    if not len(d):
        return d
    d = d.copy()
    d["base"] = d.multioption > 0
    d["g_searched"] = np.where(changed_mask(d), d.holdout_gain, 0.0)
    d["g_recorded"] = np.where(d.base & d.rec_cost.notna(), d.prior_cost - d.rec_cost, np.nan)
    d["g_joint"] = np.where(d.base & d.joint_cost.notna(), d.prior_cost - d.joint_cost, np.nan)
    return d


def a_summary(d, label, prior_cost_ok=True):
    rows = []
    for c, g in groups(d):
        mo = g[g.multioption > 0]
        ch = g[changed_mask(g)] if prior_cost_ok else g.iloc[0:0]
        att = mo[mo.exact_status.isin(["exact_complete", "exact_unfinished"])]
        row = {"variant": label, "city": c, "multioption_cells": len(mo),
               "cert_share": float((mo.exact_status == "certified").mean()),
               "skipped_unfinished_share": float(mo.exact_status.isin(["skipped", "exact_unfinished"]).mean()),
               "improvable_share_of_uncert": float((att.exact_regret > TOL).sum() / max(1, (mo.exact_status != "certified").sum())),
               "changed": len(ch), "changed_share_of_base": len(ch) / max(1, len(mo)),
               "mean_overflow_freq": float(mo.mean_overflow.mean()) if "mean_overflow" in mo else np.nan}
        row.update({k: v for k, v in gstats(ch).items() if k != "n"} if len(ch) else {})
        rows.append(row)
    return pd.DataFrame(rows)


def per_base_cell(d, gcol):
    """gain per base cell with day-cluster CI per city and pooled."""
    rows = []
    for c, g in groups(d):
        b = g[g.base & g[gcol].notna()]
        m, lo, hi = boot_ratio(b.date.values, b[gcol].values)
        rs, rlo, rhi = boot_ratio(b.date.values, b[gcol].values, b.prior_cost.values)
        rows.append({"city": c, "base_cells": len(b), "gain_per_base_cell": m, "lo": lo, "hi": hi,
                     "ratio_of_sums_%": 100 * rs, "ros_lo": 100 * rlo, "ros_hi": 100 * rhi})
    return pd.DataFrame(rows)


def paired_diff(a, b, ga, gb, label):
    """Mean difference ga(a) - gb(b) per base cell on matched cells, day-cluster CI; per city + pooled."""
    m = a[a.base].merge(b[b.base], on=KEY, suffixes=("_a", "_b"))
    rows = []
    for c in list(NAMES.values()) + ["Pooled"]:
        g = m if c == "Pooled" else m[m.city == c]
        if not len(g):
            continue
        x = g[ga + "_a"].fillna(0).values - g[gb + "_b"].fillna(0).values
        mean, lo, hi = boot_ratio((g.date if "date" in g else g.date_a).values, x)
        rows.append({"comparison": label, "city": c, "n_base_cells": len(g), "mean_diff": mean, "lo": lo, "hi": hi})
    return pd.DataFrame(rows)


def main():
    out, outputs = [], {}
    base = attach(load("base"))
    r1 = load("dedup", R1E4)
    out.append(f"Base cells loaded: {len(base)} rows, {int(base.base.sum())} with >1 feasible first visit\n")

    # ---------------- R2-a
    ra = a_summary(base, "R2-a")
    r1c = r1.copy()
    r1c["rel"] = 1
    ra1 = a_summary(r1c, "R1-a (dedup, area whole-morning count)")
    A_ = pd.concat([ra1, ra])
    A_.to_csv(R2 / "r2a_summary.csv", index=False)
    out += ["## R2-a: base screen and realised gain of changed cells (R1-a dedup for comparison)\n", md(A_)]
    # fitted vs realised
    # ---------------- R2-b capacity sweep
    sweep = {}
    for v in ("base", "p75", "p90", "uncap"):
        d = base if v == "base" else attach(load(v))
        if len(d):
            sweep[v] = d
    if len(sweep) > 1:
        days = None
        for v, d in sweep.items():
            if v == "base":
                continue
            k = set(zip(d.city, d.date))
            days = k if days is None else days & k
        rows = []
        pol = []
        for v, d in sweep.items():
            dd = d[[(c, t) in days for c, t in zip(d.city, d.date)]]
            sub = a_summary(dd, {"base": "p50"}.get(v, v))
            rows.append(sub)
            pb = per_base_cell(dd, "g_searched")
            pb.insert(0, "variant", {"base": "p50"}.get(v, v))
            pol.append(pb)
        S_ = pd.concat(rows)
        P_ = pd.concat(pol)
        S_.to_csv(R2 / "r2b_capacity_sweep.csv", index=False)
        P_.to_csv(R2 / "r2b_capacity_gain_per_cell.csv", index=False)
        out += ["\n## R2-b: capacity sweep (common days; p50 = base restricted to the same days)\n", md(S_),
                "\n### gain per base cell of the searched plan (never = 0)\n", md(P_)]
    # ---------------- R2-c status-quo comparator
    b = base[base.base].copy()
    rows = []
    for c, g in groups(b):
        n = len(g)
        routes_known, routes_missing = g.rec_known.sum(), g.rec_missing.sum()
        strict = g[g.rec_missing == 0]
        row = {"city": c, "base_cells": n, "recorded_in_menu_route_share": routes_known / max(1, routes_known + routes_missing),
               "cells_all_known_share": len(strict) / n, "rec_equals_prior_share(filled)": float((g.rec_differs == 0).mean())}
        for name, gg in (("filled", g), ("strict", strict)):
            for pol, col in (("searched", "g_searched"), ("recorded", "g_recorded")):
                m, lo, hi = boot_ratio(gg.date.values, gg[col].fillna(0).values)
                rs, rlo, rhi = boot_ratio(gg.date.values, gg[col].fillna(0).values, gg.prior_cost.values)
                row[f"{name}_{pol}_per_cell"] = m
                row[f"{name}_{pol}_lo"], row[f"{name}_{pol}_hi"] = lo, hi
                row[f"{name}_{pol}_%ofprior"] = 100 * rs
            x = (gg.g_searched.fillna(0) - gg.g_recorded.fillna(0)).values
            m, lo, hi = boot_ratio(gg.date.values, x)
            row[f"{name}_searched_minus_recorded"], row[f"{name}_diff_lo"], row[f"{name}_diff_hi"] = m, lo, hi
        row["mean_prior_cost"] = float(g.prior_cost.mean())
        row["mean_cost_searched"] = float((g.prior_cost - g.g_searched).mean())
        row["mean_cost_recorded"] = float((g.prior_cost - g.g_recorded.fillna(0)).mean())
        row["recorded_beats_prior_share_of_differing"] = float((g[g.rec_differs == 1].g_recorded > TOL).mean())
        rows.append(row)
    C_ = pd.DataFrame(rows)
    C_.to_csv(R2 / "r2c_three_way.csv", index=False)
    out += ["\n## R2-c: three-way comparison per base cell (gain vs prior-mean plan; never-change = 0)\n", md(C_)]
    # distribution of recorded-vs-prior among cells where they differ
    diff = b[(b.rec_differs == 1) & (b.rec_missing == 0)].assign(gain=lambda x: x.g_recorded)
    rows = []
    for c, g in groups(diff):
        s = gstats(g, "gain", "gain")
        s.pop("fitted_regret_mean", None)
        rows.append({"city": c, **s})
    D_ = pd.DataFrame(rows)
    D_.to_csv(R2 / "r2c_recorded_distribution.csv", index=False)
    out += ["\n### distribution of the realised gain of the recorded plan where it differs from the prior-mean plan (all multi-option routes in menu)\n", md(D_)]
    # ---------------- R2-d out-of-sample
    out += d_section(base)
    # ---------------- R2-e rolling refit
    e = {}
    for v in ("base", "roll92", "win28", "win28c"):
        dd = base if v == "base" else attach(load(v))
        if len(dd):
            e[v] = dd
    if len(e) > 1:
        keys = None
        for v, dd in e.items():
            if v != "base":
                k = set(zip(dd.city, dd.date))
                keys = k if keys is None else keys & k
        rows, pol, diffs = [], [], []
        ref = e["base"][[(c, t) in keys for c, t in zip(e["base"].city, e["base"].date)]]
        for v, dd in e.items():
            sub = dd[[(c, t) in keys for c, t in zip(dd.city, dd.date)]]
            rows.append(a_summary(sub, {"base": "fixed 92d"}.get(v, v)))
            pb = per_base_cell(sub, "g_searched")
            pb.insert(0, "variant", {"base": "fixed 92d"}.get(v, v))
            pol.append(pb)
            if v != "base":
                diffs.append(paired_diff(sub, ref, "g_searched", "g_searched", f"{v} minus fixed"))
        E1 = pd.concat(rows)
        E2 = pd.concat(pol)
        E3 = pd.concat(diffs)
        E1.to_csv(R2 / "r2e_refit_summary.csv", index=False)
        E2.to_csv(R2 / "r2e_refit_gain_per_cell.csv", index=False)
        E3.to_csv(R2 / "r2e_refit_paired.csv", index=False)
        out += ["\n## R2-e: refit (same cells; capacity from the fixed window unless variant says otherwise)\n", md(E1),
                "\n### gain per base cell\n", md(E2), "\n### paired differences (day-cluster CI)\n", md(E3)]
    (R2 / "r2_tables.md").write_text("\n".join(out) + "\n")
    print("\n".join(out)[:20000])


# ------------------------------------------------------------------ R2-d
GRID = (0, 50, 60, 70, 80, 90)


def rule_gain(g, tau, col="exact_regret"):
    """Per-base-cell gain of 'change only if uncertified, exact plan differs and fitted regret >= tau'."""
    ok = changed_mask(g) & (g[col] >= tau)
    return np.where(ok, g.holdout_gain, 0.0)


def d_section(base):
    out = ["\n## R2-d: out-of-sample decision rule (chronological split of snapshot days)\n"]
    b = base[base.base].copy()
    days = sorted(b.date.unique())
    k = int(round(0.6 * len(days)))
    tune_days, test_days = set(days[:k]), set(days[k:])
    out.append(f"Snapshot days {days[0]}..{days[-1]} ({len(days)} distinct dates); tuning = first {k} ({days[0]}..{days[k-1]}), "
               f"test = remaining {len(days)-k} ({days[k]}..{days[-1]}).\n")
    tune, test = b[b.date.isin(tune_days)], b[b.date.isin(test_days)]
    ch_t = tune[changed_mask(tune)]
    rows, taus = [], {}
    def pick(tu, ch, label):
        best = None
        for q in GRID:
            tau = float(np.percentile(ch.exact_regret, q)) if len(ch) else 0.0
            gp = rule_gain(tu, tau).sum() / max(1, len(tu))
            rows.append({"scope": label, "quantile": q, "tau": tau, "tuning_gain_per_base_cell": gp})
            if best is None or gp > best[1] + 1e-12:
                best = (tau, gp, q)
        return best
    pooled = pick(tune, ch_t, "pooled")
    taus["Pooled"] = pooled[0]
    percity = {}
    for c in NAMES.values():
        t = tune[tune.city == c]
        if len(t):
            percity[c] = pick(t, t[changed_mask(t)], c)
    T_ = pd.DataFrame(rows)
    T_.to_csv(R2 / "r2d_tuning_grid.csv", index=False)
    out += ["tuning grid (gain per base cell of the tuning days, tau = quantile of fitted regret among changed tuning cells)\n", md(T_)]
    out.append(f"\nchosen pooled tau = {pooled[0]:.3f} (quantile {pooled[2]}); per-city tau: " +
               ", ".join(f"{c} {v[0]:.3f} (q{v[2]})" for c, v in percity.items()) + "\n")
    # test
    res = []
    for scope in ("pooled tau", "per-city tau"):
        for c, g in groups(test):
            tau = pooled[0] if scope == "pooled tau" else percity.get(c, (np.nan,))[0] if c != "Pooled" else None
            if scope == "per-city tau" and c == "Pooled":
                gain = np.concatenate([rule_gain(test[test.city == cc], percity[cc][0]) for cc in percity])
                gg = pd.concat([test[test.city == cc] for cc in percity])
            else:
                gain = rule_gain(g, tau)
                gg = g
            alw = np.where(changed_mask(gg), gg.holdout_gain, 0.0)
            row = {"scope": scope, "city": c, "test_base_cells": len(gg), "tau": tau if tau is not None else np.nan}
            for name, vec in (("rule", gain), ("always_change", alw), ("never", np.zeros(len(gg)))):
                m, lo, hi = boot_ratio(gg.date.values, vec)
                row[f"{name}_per_cell"], row[f"{name}_lo"], row[f"{name}_hi"] = m, lo, hi
            m, lo, hi = boot_ratio(gg.date.values, gain - alw)
            row["rule_minus_always"], row["diff_lo"], row["diff_hi"] = m, lo, hi
            m, lo, hi = boot_ratio(gg.date.values, gain)
            row["rule_changes"] = int((gain != 0).sum())
            row["always_changes"] = int((alw != 0).sum())
            rs, rlo, rhi = boot_ratio(gg.date.values, gain, gg.prior_cost.values)
            row["rule_%ofprior"] = 100 * rs
            rs, rlo, rhi = boot_ratio(gg.date.values, alw, gg.prior_cost.values)
            row["always_%ofprior"] = 100 * rs
            res.append(row)
    R_ = pd.DataFrame(res)
    R_.to_csv(R2 / "r2d_test_rule.csv", index=False)
    out += ["\n### test days: rule versus always-change versus never-change (gain per base cell)\n", md(R_)]
    # distribution on the test days of the rule-selected changes
    sel = test[changed_mask(test) & (test.exact_regret >= pooled[0])]
    s = gstats(sel)
    out += ["\n### realised-gain statistics of the changes the pooled-tau rule selects on the test days\n", md(pd.DataFrame([s]))]
    # joint-law certificate variant
    jt = b[b.joint_regret.notna()].copy()
    jt["jchg"] = (jt.joint_changed == 1) & (jt.joint_regret > TOL)
    jt["g_j"] = np.where(jt.jchg, jt.prior_cost - jt.joint_cost, 0.0)
    out.append("\n### aligned empirical joint law as certificate (change to the joint-law optimum iff joint regret > tau)\n")
    rows = []
    tuneJ, testJ = jt[jt.date.isin(tune_days)], jt[jt.date.isin(test_days)]
    chj = tuneJ[tuneJ.jchg]
    bestJ = None
    grid = []
    for q in GRID:
        tau = float(np.percentile(chj.joint_regret, q)) if len(chj) else 0.0
        gp = np.where(tuneJ.jchg & (tuneJ.joint_regret >= tau), tuneJ.g_j, 0.0).sum() / max(1, len(tuneJ))
        grid.append({"quantile": q, "tau": tau, "tuning_gain_per_base_cell": gp})
        if bestJ is None or gp > bestJ[1] + 1e-12:
            bestJ = (tau, gp, q)
    out += [md(pd.DataFrame(grid)), f"\nchosen joint-law tau = {bestJ[0]:.3f} (quantile {bestJ[2]})\n"]
    for c, g in groups(testJ):
        pass
    for label, frame in (("test days", testJ), ("all days", jt)):
        for c, g in groups(frame):
            row = {"days": label, "city": c, "base_cells": len(g), "joint_certified_share": float((g.joint_regret <= TOL).mean()),
                   "joint_exact_share": float(g.joint_exact.mean())}
            gj = g.g_j.values
            gjt = np.where(g.jchg & (g.joint_regret >= bestJ[0]), g.g_j, 0.0)
            gs = np.where(changed_mask(g), g.holdout_gain, 0.0)
            for name, vec in (("joint_always", gj), ("joint_tau", gjt), ("product_always", gs)):
                m, lo, hi = boot_ratio(g.date.values, vec)
                row[f"{name}_per_cell"], row[f"{name}_lo"], row[f"{name}_hi"] = m, lo, hi
            m, lo, hi = boot_ratio(g.date.values, gj - gs)
            row["joint_minus_product"], row["jp_lo"], row["jp_hi"] = m, lo, hi
            row["joint_changes"] = int((gj != 0).sum())
            row["product_changes"] = int((gs != 0).sum())
            ch = g[g.jchg]
            row["joint_changed_loss_share"] = float((ch.g_j < -TOL).mean()) if len(ch) else np.nan
            row["joint_changed_mean_gain"] = float(ch.g_j.mean()) if len(ch) else np.nan
            rows.append(row)
    J_ = pd.DataFrame(rows)
    J_.to_csv(R2 / "r2d_joint_certificate.csv", index=False)
    out += ["\n", md(J_)]
    return out


if __name__ == "__main__":
    main()
