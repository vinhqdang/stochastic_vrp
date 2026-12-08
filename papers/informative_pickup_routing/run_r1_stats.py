"""R1-a/b/c/d aggregation: reads manuscript_results/r1/e4/*.csv (run_r1_snapshots.py) and r1d_e1_*.csv; writes tables.

Changed cell = same selection as phase2_summarize.e4() / run_phase2_e4_ci.py: more than one feasible first visit,
combined bound > 1e-9, exact search attempted (complete or unfinished), fitted regret > 1e-9, plan changed, holdout defined.
Gain = realised cost of the prior-mean plan minus that of the searched plan on the snapshot day (cost units; positive = the
searched plan is cheaper).  Relative gain = gain / realised cost of the prior-mean plan, in percent.
Day-cluster bootstrap: days resampled with replacement, 2000 resamples, seed 0 (cells of a drawn day enter; pooled rows
resample days jointly over cities).
Outputs: manuscript_results/r1/r1b_*.csv, r1a_*.csv, r1c_*.csv, r1d_*.csv and r1_tables.md
"""
from pathlib import Path

import numpy as np
import pandas as pd

from r1_lib import TOL, day_bootstrap, describe

HERE = Path(__file__).resolve().parent
R1 = HERE / "manuscript_results" / "r1"
E4 = R1 / "e4"
NAMES = {"jl": "Jilin", "yt": "Yantai", "sh": "Shanghai", "hz": "Hangzhou", "cq": "Chongqing"}
KEY = ["strict_open", "standbys", "date", "region", "plan_hour"]


def load(prefix):
    parts = []
    for c, name in NAMES.items():
        fs = sorted(E4.glob(f"{prefix}_{c}_*.csv"))
        fs = [f for f in fs if f.stat().st_size > 0]
        if not fs:
            continue
        d = pd.concat([pd.read_csv(f, on_bad_lines="skip") for f in fs])
        d = d.drop_duplicates(KEY)
        d["city"] = name
        parts.append(d)
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def changed(d):
    m = d[(d.multioption > 0) & (d.combined_bound > TOL) & d.exact_status.isin(["exact_complete", "exact_unfinished"])]
    m = m[(m.exact_regret > TOL) & (m.plan_changed == 1)].dropna(subset=["holdout_gain"]).copy()
    m["rel_gain"] = 100.0 * m.holdout_gain / m.prior_cost
    return m


def groups(m):
    """(label, frame) pairs: each city, pooled."""
    for c in NAMES.values():
        g = m[m.city == c]
        if len(g):
            yield c, g
    yield "Pooled", m


def ratio_of_sums(days, gain, cost, B=2000, seed=0):
    """Aggregate relative gain 100*sum(gain)/sum(prior cost) with a day-cluster bootstrap interval."""
    days = np.asarray(days)
    uniq, inv = np.unique(days, return_inverse=True)
    g = np.bincount(inv, weights=np.asarray(gain, float))
    c = np.bincount(inv, weights=np.asarray(cost, float))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(uniq), size=(B, len(uniq)))
    r = 100.0 * g[idx].sum(1) / c[idx].sum(1)
    lo, hi = np.percentile(r, [2.5, 97.5])
    return {"n": len(gain), "mean": 100.0 * g.sum() / c.sum(), "mean_lo": lo, "mean_hi": hi}


def b_table(m, variant):
    rows = []
    for cls, sel in (("all", m), ("complete", m[m.exact_status == "exact_complete"]),
                     ("unfinished", m[m.exact_status == "exact_unfinished"])):
        for label, g in groups(sel):
            for metric, col in (("absolute", "holdout_gain"), ("relative_%", "rel_gain")):
                rows.append({"variant": variant, "class": cls, "city": label, "metric": metric,
                             **describe(g.date.values, g[col].values)})
            rows.append({"variant": variant, "class": cls, "city": label, "metric": "ratio_of_sums_%",
                         **ratio_of_sums(g.date.values, g.holdout_gain.values, g.prior_cost.values)})
    return pd.DataFrame(rows)


def a_table(d, variant):
    rows = []
    for label, g in list(groups(d)):
        mo = g[g.multioption > 0]
        att = mo[mo.exact_status.isin(["exact_complete", "exact_unfinished"])]
        ch = changed(g)
        rows.append({"variant": variant, "city": label, "cells": len(g), "multioption": len(mo),
                     "certified": int((mo.exact_status == "certified").sum()),
                     "cert_share": float((mo.exact_status == "certified").mean()),
                     "skipped": int((mo.exact_status == "skipped").sum()),
                     "complete": int((mo.exact_status == "exact_complete").sum()),
                     "unfinished": int((mo.exact_status == "exact_unfinished").sum()),
                     "unfinished_or_skipped_share": float(mo.exact_status.isin(["exact_unfinished", "skipped"]).mean()),
                     "improvable": int((att.exact_regret > TOL).sum()),
                     "changed": len(ch), "changed_complete": int((ch.exact_status == "exact_complete").sum()),
                     "changed_unfinished": int((ch.exact_status == "exact_unfinished").sum()),
                     "mean_fitted_regret": float(att.exact_regret.mean()) if len(att) else np.nan,
                     "mean_prior_cost_changed": float(ch.prior_cost.mean()) if len(ch) else np.nan})
    return pd.DataFrame(rows)


def policies(d):
    """Gain per base cell under never / always / rule(Hoeffding) / rule(plug-in), base = cells with >1 feasible visit."""
    base = d[d.multioption > 0].copy()
    ch = changed(d)
    out = {"never": base.iloc[0:0], "always (exact incl. unfinished)": ch,
           "always (complete exact only)": ch[ch.exact_status == "exact_complete"],
           "rule: certified lower bound > 0": ch[ch.cert_lower > 0],
           "rule: plug-in estimate > 0 (radius 0)": ch[ch.cert_est > 0]}
    return base, out


def c_table(d, variant):
    rows = []
    for label, g in groups(d):
        base, pol = policies(g)
        n = len(base)
        for name, sel in pol.items():
            vals = np.zeros(n)
            # per-base-cell value vector for the cluster bootstrap of the mean gain per cell
            gain_by = sel.set_index(KEY + ["city"]).holdout_gain if len(sel) else pd.Series(dtype=float)
            bidx = base.set_index(KEY + ["city"]).index
            vals = gain_by.reindex(bidx).fillna(0.0).values if len(sel) else np.zeros(n)
            (lo, hi), _ = day_bootstrap(base.date.values, vals) if n else ((np.nan, np.nan), None)
            row = {"variant": variant, "city": label, "policy": name, "base_cells": n, "changes": len(sel),
                   "change_rate": len(sel) / n if n else np.nan, "gain_per_cell": float(vals.mean()) if n else np.nan,
                   "gain_per_cell_lo": lo, "gain_per_cell_hi": hi}
            if len(sel):
                s = describe(sel.date.values, sel.holdout_gain.values)
                row.update({"loss_rate": s["share_neg"], "win_rate": s["share_pos"], "median": s["median"],
                            "mean_of_changes": s["mean"], "mean_lo": s["mean_lo"], "mean_hi": s["mean_hi"],
                            "trim10": s["trim10"], "trim_lo": s["trim_lo"], "trim_hi": s["trim_hi"],
                            "top5_share": s["top5_share"],
                            "rel_mean_%": float(sel.rel_gain.mean()), "rel_median_%": float(sel.rel_gain.median())})
            rows.append(row)
        # what the rule avoids
        ch = changed(g)
        avoided = ch[~(ch.cert_lower > 0)]
        rows.append({"variant": variant, "city": label, "policy": "changes avoided by the rule", "base_cells": n,
                     "changes": len(avoided), "change_rate": len(avoided) / n if n else np.nan,
                     **({"loss_rate": float((avoided.holdout_gain < -TOL).mean()),
                         "win_rate": float((avoided.holdout_gain > TOL).mean()),
                         "median": float(avoided.holdout_gain.median()), "mean_of_changes": float(avoided.holdout_gain.mean())}
                        if len(avoided) else {})})
    return pd.DataFrame(rows)


def d_table(d, variant):
    """Certificate flips on E4 snapshot cells: independent-law screen versus exact aligned-joint-law regret."""
    rows = []
    mo = d[(d.multioption > 0) & d.joint_regret.notna()]
    for label, g in groups(mo):
        cert = g.exact_status == "certified"
        jr = g.joint_regret
        att = g[g.exact_status.isin(["exact_complete", "exact_unfinished"])]
        rows.append({
            "variant": variant, "city": label, "cells": len(g), "joint_exact_share": float(g.joint_exact.mean()),
            "indep_certified": int(cert.sum()), "cert_share_indep": float(cert.mean()),
            "joint_regret_zero_share": float((jr <= TOL).mean()),
            "certified_but_joint_regret_pos": int((cert & (jr > TOL)).sum()),
            "certified_joint_regret_mean": float(jr[cert].mean()) if cert.any() else np.nan,
            "certified_joint_regret_max": float(jr[cert].max()) if cert.any() else np.nan,
            "uncertified_but_joint_regret_zero": int((~cert & (jr <= TOL)).sum()),
            "uncertified": int((~cert).sum()),
            "bound_violated_under_joint": int((~cert & (jr > g.combined_bound + 1e-9)).sum()),
            "mean_indep_exact_regret": float(att.exact_regret.mean()) if len(att) else np.nan,
            "mean_joint_regret_same_cells": float(att.joint_regret.mean()) if len(att) else np.nan,
            "corr_regrets": float(np.corrcoef(att.exact_regret, att.joint_regret)[0, 1]) if len(att) > 2 else np.nan,
        })
    return pd.DataFrame(rows)


def e1_table():
    rows = []
    for c, name in NAMES.items():
        f = R1 / f"r1d_e1_{c}.csv"
        if not f.exists():
            continue
        d = pd.read_csv(f)
        d["city"] = name
        rows.append(d)
    if not rows:
        return pd.DataFrame(), pd.DataFrame()
    d = pd.concat(rows)
    out = []
    for label, g in list(d.groupby("city", sort=False)) + [("Pooled", d)]:
        cert = g.indep_certified == 1
        jr = g.joint_regret
        att_pos = g.exact_regret > TOL
        out.append({"city": label, "settings": len(g), "indep_certified": int(cert.sum()),
                    "cert_share_indep": float(cert.mean()), "joint_regret_zero": int((jr <= TOL).sum()),
                    "joint_zero_share": float((jr <= TOL).mean()),
                    "certified_but_joint_pos": int((cert & (jr > TOL)).sum()),
                    "certified_joint_regret_mean": float(jr[cert].mean()) if cert.any() else np.nan,
                    "certified_joint_regret_max": float(jr[cert].max()) if cert.any() else np.nan,
                    "uncertified_but_joint_zero": int((~cert & (jr <= TOL)).sum()),
                    "bound_violated_under_joint": int((~cert & (jr > g.combined_bound + 1e-9)).sum()),
                    "improvable_indep": int(att_pos.sum()), "mean_indep_exact_regret": float(g.exact_regret.mean()),
                    "mean_joint_regret": float(jr.mean()), "median_route_load_corr": float(g.route_load_corr.median()),
                    "joint_exact_share": float(g.joint_exact.mean())})
    return d, pd.DataFrame(out)


def md(df, floatfmt=3):
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            cells.append("" if pd.isna(v) else (f"{v:.{floatfmt}f}" if isinstance(v, (float, np.floating)) else str(v)))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main():
    out = []
    variants = {}
    for v in ("orig", "dedup", "recent", "dedup10"):
        d = load(v)
        if len(d):
            variants[v] = d
    if "recent" in variants and "dedup" in variants:
        days = set(variants["recent"].date)
        variants["dedup_samedays"] = variants["dedup"][variants["dedup"].date.isin(days)]
    # archived E4 for reproduction check
    arch = []
    for c, name in NAMES.items():
        fs = sorted((HERE / "manuscript_results" / "phase2" / "e4").glob(f"snapshots_{c}*.csv"))
        a = pd.concat([pd.read_csv(f, on_bad_lines="skip") for f in fs]).drop_duplicates(KEY)
        a["city"] = name
        arch.append(a)
    arch = pd.concat(arch)
    if "orig" in variants:
        o = variants["orig"]
        m = o.merge(arch, on=KEY + ["city"], suffixes=("", "_a"))
        same = ((m.exact_status == m.exact_status_a) & (m.plan_changed == m.plan_changed_a)
                & ((m.holdout_gain - m.holdout_gain_a).abs().fillna(0) < 1e-9))
        out.append(f"Reproduction of archived E4 by the rerun: {len(o)} rerun cells, {len(m)} matched to archive, "
                   f"{int(same.sum())} identical in (status, changed, gain); mismatches by status: "
                   f"{m[~same].exact_status.value_counts().to_dict()}\n")
    ta, tb, tc, td = [], [], [], []
    for v, d in variants.items():
        ta.append(a_table(d, v))
        if v != "dedup_samedays":
            tb.append(b_table(changed(d), v))
        tc.append(c_table(d, v))
        if d.joint_regret.notna().any():
            td.append(d_table(d, v))
    light = load("light")
    if len(light):
        a2 = arch.merge(light[KEY + ["city", "prior_cost"]], on=KEY + ["city"], how="left")
        ch = changed(a2)
        out.append(f"Archived E4 changed cells: {len(changed(arch.assign(prior_cost=1.0)))}; with prior_cost from the light pass: {len(ch)}\n")
        ta.append(a_table(arch.assign(prior_cost=np.nan, variant="archive"), "archive"))
        tb.append(b_table(ch, "archive"))
    A_, B_, C_ = pd.concat(ta), pd.concat(tb), pd.concat(tc)
    A_.to_csv(R1 / "r1a_screen_summary.csv", index=False)
    B_.to_csv(R1 / "r1b_gain_distribution.csv", index=False)
    C_.to_csv(R1 / "r1c_policies.csv", index=False)
    out += ["## R1-a: screen and search summary\n", md(A_), "\n## R1-b: realised gain of changed cells\n", md(B_),
            "\n## R1-c: decision rule\n", md(C_)]
    if td:
        D_ = pd.concat(td)
        D_.to_csv(R1 / "r1d_e4_flips.csv", index=False)
        out += ["\n## R1-d (E4 cells): independent-law certificate versus aligned joint law\n", md(D_)]
    qrows = []
    for v in ("orig", "dedup", "recent"):
        if v in variants:
            ch = changed(variants[v])
            ch["quintile"] = pd.qcut(ch.exact_regret, 5, labels=False, duplicates="drop") + 1
            for q, g in ch.groupby("quintile"):
                qrows.append({"variant": v, "fitted_regret_quintile": int(q), "regret_lo": g.exact_regret.min(),
                              "regret_hi": g.exact_regret.max(), "n": len(g), "mean_gain": g.holdout_gain.mean(),
                              "median_gain": g.holdout_gain.median(), "loss_rate": float((g.holdout_gain < -TOL).mean()),
                              "mean_cert_est": g.cert_est.mean()})
    if qrows:
        Q = pd.DataFrame(qrows)
        Q.to_csv(R1 / "r1c_gain_by_fitted_regret.csv", index=False)
        out += ["\n## R1-c diagnostic: realised gain by quintile of the fitted regret (post hoc, not a tuned rule)\n", md(Q)]
    raw, E1 = e1_table()
    if len(E1):
        E1.to_csv(R1 / "r1d_e1_flips.csv", index=False)
        out += ["\n## R1-d (E1 workload menus)\n", md(E1)]
    # Shanghai 10 s versus 2 s on the same cells
    if "dedup10" in variants and "dedup" in variants:
        s2 = variants["dedup"][variants["dedup"].city == "Shanghai"]
        s10 = variants["dedup10"]
        m = s2.merge(s10, on=KEY, suffixes=("_2", "_10"))
        m = m[m.multioption_2 > 0]
        tab = pd.crosstab(m.exact_status_2, m.exact_status_10)
        out += ["\n## Shanghai 10 s versus 2 s (dedup, same cells)\n", f"cells matched {len(m)}\n", md(tab.reset_index().rename(columns={"exact_status_2": "2s \\ 10s"}), 0)]
        rows = []
        for name, sel in (("all matched", m), ("unfinished at 2 s", m[m.exact_status_2 == "exact_unfinished"]),
                          ("unfinished at 2 s and 10 s", m[(m.exact_status_2 == "exact_unfinished") & (m.exact_status_10 == "exact_unfinished")]),
                          ("complete at 2 s", m[m.exact_status_2 == "exact_complete"])):
            ch2 = sel[(sel.exact_regret_2 > TOL) & (sel.plan_changed_2 == 1)]
            ch10 = sel[(sel.exact_regret_10 > TOL) & (sel.plan_changed_10 == 1)]
            rows.append({"cells": name, "n": len(sel), "changed_2s": len(ch2), "changed_10s": len(ch10),
                         "same_plan": int((sel.exact_plan_2.fillna("") == sel.exact_plan_10.fillna("")).sum()),
                         "mean_fitted_regret_2s": float(sel.exact_regret_2.mean()), "mean_fitted_regret_10s": float(sel.exact_regret_10.mean()),
                         "mean_gain_changed_2s": float(ch2.holdout_gain_2.mean()) if len(ch2) else np.nan,
                         "mean_gain_changed_10s": float(ch10.holdout_gain_10.mean()) if len(ch10) else np.nan,
                         "median_gain_changed_2s": float(ch2.holdout_gain_2.median()) if len(ch2) else np.nan,
                         "median_gain_changed_10s": float(ch10.holdout_gain_10.median()) if len(ch10) else np.nan,
                         "loss_rate_2s": float((ch2.holdout_gain_2 < -TOL).mean()) if len(ch2) else np.nan,
                         "loss_rate_10s": float((ch10.holdout_gain_10 < -TOL).mean()) if len(ch10) else np.nan})
        t10 = pd.DataFrame(rows)
        t10.to_csv(R1 / "r1a_shanghai_10s.csv", index=False)
        out += ["\n", md(t10)]
    (R1 / "r1_tables.md").write_text("\n".join(out) + "\n")
    print("\n".join(out)[:6000])


if __name__ == "__main__":
    main()
