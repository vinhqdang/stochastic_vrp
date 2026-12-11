"""R7 aggregation: MUST 1 and MUST 2 of reviews/internal_review_round7_2026-12-11.md.

MUST 1: the 'screen' timing covers three bounds (row, box, combined) plus the graph audit, not the combined bound alone.
MUST 2: pipeline table D1 of r6 mislabelled row (ii); rows (iii)/(iv) never ran the LP on certified cells (gain 0, time imputed).

Reads only files with a .done marker:
  manuscript_results/r7/e4/h20tim_*   per-part screen timing (t_row_bound, t_box_bound, t_combined_bound, t_graph_audit) on every cell
                                      and the LP proposal + paired sample certificate (sk_lp_*, sk_pc_*) on certified cells
  manuscript_results/r3/e4/h20_*      headline run: exact status (certified / searched / skipped), exact-search seconds and gains
  manuscript_results/r5/e4/h20skm_*   uncertified cells: LP / sample certificate numbers, graph_product
  manuscript_results/r5/e4/h20cert_*  certified cells: cert_exact_seconds, cert_exact_regret; screen_seconds of the headline run
Cells = rows of the headline run whose KEY is in a completed h20tim file (PARTIAL when fewer than 12 files).

Statistics as in run_r6_stats: gain per base cell (never-change = 0), ratio of sums as % of prior cost, day-cluster bootstrap over the
snapshot days present (10,000 resamples, seed 0), wk7 = non-overlapping 7-day blocks; paired contrasts resample days jointly;
Holm over the contrasts reported together.  Writes manuscript_results/r7/r7_tables.md and r7_*.csv (the CSVs hold every table).

  python run_r7_stats.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

import run_r5b_stats as B5
import run_r6_stats as S6
from run_r2_stats import KEY, NAMES, TOL, md
from run_r3_stats import holm

HERE = Path(__file__).resolve().parent
R7 = HERE / "manuscript_results" / "r7"
E7 = R7 / "e4"
E3, E5 = B5.E3, B5.E5
MAXP = S6.MAX_PRODUCT
CITIES = S6.CITIES
f, fc, sel, boot, per_cell, pct = S6.f, S6.fc, S6.sel, S6.boot, S6.per_cell, S6.pct
TCOLS = ["t_row_bound", "t_box_bound", "t_combined_bound", "t_graph_audit"]


def save(df, name):
    df.to_csv(R7 / f"r7_{name}.csv", index=False)


def contrast(b, ga, gb, T, method="day"):
    """pipeline b minus pipeline a on the same base cells: (per cell, pp of prior cost)."""
    d = (b[gb] - b[ga]).values
    return (boot(b.didx.values, T, [d, np.ones(len(b))], lambda x, n: x / n, method),
            boot(b.didx.values, T, [d, b.prior_cost.values], lambda x, p: 100 * x / p, method))


# =============================================================== data
def build(files7):
    """cell table X: headline cells restricted to the completed h20tim files, with everything merged on KEY."""
    D0 = B5.load(B5.done_files(E3, "h20"))
    dates_all = sorted(set(D0.date))
    dpos_all = {d: i for i, d in enumerate(dates_all)}
    D = B5.prep(D0, dpos_all)
    N = B5.load(files7)
    N["didx"] = 0
    S = B5.load(B5.done_files(E5, "h20skm"))
    C = B5.load(B5.done_files(E5, "h20cert"))
    return D, N, S, C


def sec_sanity(D, N, S, C, out):
    out.append("\n## S. Sanity\n")
    ncols = ["row_bound", "box_bound", "combined_bound", "prior_cost", "multioption", "routes", "components"]
    m = N.merge(D[KEY + ncols + ["exact_status"]], on=KEY, how="left", suffixes=("", "_h"), indicator=True)
    mt = m[m._merge == "both"]
    rows = [{"check": "rows in h20tim files (done)", "value": len(N)},
            {"check": "matched to headline (KEY)", "value": len(mt)},
            {"check": "unmatched", "value": int((m._merge != "both").sum())},
            {"check": "duplicate KEYs in h20tim", "value": int(N.duplicated(KEY).sum())},
            {"check": "duplicate KEYs in headline", "value": int(D.duplicated(KEY).sum())}]
    for c in ncols:
        a, b = mt[c].astype(float), mt[c + "_h"].astype(float)
        bad = ~np.isclose(a, b, rtol=1e-9, atol=1e-9, equal_nan=True)
        diff = np.nanmax(np.abs((a - b).values)) if len(mt) else np.nan
        rows.append({"check": f"mismatches {c} (max abs diff {diff:.3g})", "value": int(bad.sum())})
    for col in TCOLS:
        rows.append({"check": f"{col}: missing values", "value": int(N[col].isna().sum())})
    tsum = N[TCOLS].sum(axis=1)
    rows.append({"check": "sum of t_* total (s)", "value": float(tsum.sum())})
    rows.append({"check": "screen_seconds total, new run (s)", "value": float(N.screen_seconds.sum())})
    rows.append({"check": "sum t_* / screen_seconds, new run", "value": float(tsum.sum() / N.screen_seconds.sum())})
    rows.append({"check": "max abs (sum t_* - screen_seconds) per cell (s)", "value": float((tsum - N.screen_seconds).abs().max())})
    sc = pd.concat([S[KEY + ["screen_seconds"]], C[KEY + ["screen_seconds"]]], ignore_index=True)
    sc = N[KEY + ["screen_seconds"]].merge(sc, on=KEY, how="left", suffixes=("", "_h"))
    have = sc.screen_seconds_h.notna()
    rows.append({"check": "cells of the new run with a headline-run screen time (R5 skm/cert)", "value": int(have.sum())})
    rows.append({"check": "screen_seconds total, headline run, same cells (s)", "value": float(sc.screen_seconds_h.sum())})
    rows.append({"check": "screen_seconds total, new run, same cells (s)", "value": float(sc.screen_seconds[have].sum())})
    rows.append({"check": "ratio new / headline (machine noise)", "value": float(sc.screen_seconds[have].sum() / sc.screen_seconds_h.sum())})
    St = pd.DataFrame(rows)
    save(St, "s_sanity")
    out.append("Expect, on a complete run: 13,524 matched, 0 unmatched, 0 duplicates, 0 mismatches.\n")
    out.append(md(St.assign(value=St.value.map(lambda v: f"{v:.6g}" if isinstance(v, float) else str(v))), 3) + "\n")
    hs = mt.exact_status_h if "exact_status_h" in mt else mt.exact_status
    out.append("Status in the new run vs headline (headline status in rows):\n")
    out.append(md(pd.crosstab(mt.exact_status_h, mt.exact_status).reset_index(), 0) + "\n")


def cell_table(D, N, S, C, dates):
    """one row per cell of the new run, with the headline status/gains and all pipeline ingredients."""
    keep = ["cat", "base", "g_searched", "prior_cost", "exact_seconds", "exact_status", "combined_bound"]
    nsk = ["sk_lp_status", "sk_lp_seconds", "sk_lp_changed", "sk_lp_holdout_gain", "sk_pc_seconds", "sk_pc_adopt", "sk_pc_holdout_gain"]
    X = N[KEY + TCOLS + ["screen_seconds", "graph_product", "multioption"] + nsk].rename(columns={c: c + "_n" for c in nsk}).merge(
        D[KEY + keep], on=KEY, how="inner", validate="one_to_one")
    S2 = S[KEY + ["screen_seconds", "sk_lp_status", "sk_lp_seconds", "sk_lp_changed", "sk_lp_holdout_gain", "sk_pc_seconds", "sk_pc_adopt", "sk_pc_holdout_gain",
                  "graph_product"]].add_suffix("_u").rename(columns={k + "_u": k for k in KEY})
    C2 = C[KEY + ["cert_exact_seconds", "cert_exact_regret", "screen_seconds"]].rename(columns={"screen_seconds": "screen_seconds_c"})
    X = X.merge(S2, on=KEY, how="left", validate="one_to_one").merge(C2, on=KEY, how="left", validate="one_to_one")
    present = sorted(set(X.date))
    X["didx"] = X.date.map({d: i for i, d in enumerate(present)}).astype(int)
    unc = X.cat.isin(["searched", "skipped"])
    cert = X.cat == "certified"
    X["unc"], X["certc"] = unc, cert
    # LP / certificate ingredients, measured on every cell (uncertified: R5 skm file; certified: h20tim)
    for c in ["sk_lp_status", "sk_lp_seconds", "sk_lp_changed", "sk_lp_holdout_gain", "sk_pc_seconds", "sk_pc_adopt", "sk_pc_holdout_gain"]:
        X[c + "_any"] = np.where(cert, X[c + "_n"], X[c + "_u"])
    X["lp_t"] = X.sk_lp_seconds_any.astype(float).fillna(0.0)
    X["lp_g"] = X.sk_lp_holdout_gain_any.astype(float).fillna(0.0)
    X["pc_t"] = X.lp_t + X.sk_pc_seconds_any.astype(float).fillna(0.0)
    X["pc_g"] = X.sk_pc_holdout_gain_any.astype(float).fillna(0.0)
    X["exact_t"] = np.where(X.cat == "searched", X.exact_seconds.fillna(0), 0.0)          # exact search time, searched cells
    X["cert_ex_t"] = np.where(cert, X.cert_exact_seconds.fillna(0), 0.0)                    # exact search time, certified cells
    X["tb_all"] = X[TCOLS].sum(axis=1)                                                      # three bounds + audit
    X["tb_comb"] = X.t_combined_bound
    X["gp"] = X.graph_product.fillna(X.graph_product_u)
    # headline-machine times: the headline screen time of each cell, split into parts by the new run's shares;
    # times measured only on the new machine (LP/certificate on certified cells) scaled by the global machine ratio
    X["screen_h"] = X.screen_seconds_u.fillna(X.screen_seconds_c).astype(float)
    X.attrs["machine_ratio"] = float(X.screen_seconds.sum() / X.screen_h.sum())
    sh = np.where(X.tb_all > 0, X.t_combined_bound / X.tb_all.where(X.tb_all > 0, 1.0), 1.0)
    X["tb_all_h"] = X.screen_h
    X["tb_comb_h"] = X.screen_h * sh
    r = X.attrs["machine_ratio"]
    X["lp_t_h"] = np.where(cert, X.lp_t / r, X.lp_t)
    X["pc_t_h"] = np.where(cert, X.pc_t / r, X.pc_t)
    return X, present


# =============================================================== T. timing
def sec_t(X, out):
    out.append("\n## T. Timing decomposition of the screen (new run, seconds)\n")
    rows = []
    groups = [("certified", X.cat == "certified"), ("searched", X.cat == "searched"), ("skipped", X.cat == "skipped"), ("all", np.ones(len(X), bool))]
    for lab, mk in groups:
        g = X[mk]
        for c in TCOLS + ["tb_all", "screen_seconds"]:
            rows.append({"status": lab, "part": c, "cells": len(g), "total_s": g[c].sum(), "median_s": g[c].median(), "p90_s": g[c].quantile(.9),
                         "share_of_sum_t": g[c].sum() / g.tb_all.sum() if c != "screen_seconds" else np.nan})
    T1 = pd.DataFrame(rows)
    save(T1, "t_parts_by_status")
    out.append("### T1. Per-part time by status (status from the headline run; `tb_all` = sum of the four t_*)\n")
    out.append(md(T1, 5) + "\n")
    ex_s = X.exact_t[X.cat == "searched"]
    ex_c = X.cert_ex_t[X.cat == "certified"]
    sc = X.cat.isin(["searched", "certified"])
    den_sc = X.exact_t.sum() + X.cert_ex_t.sum()
    R = [{"quantity": "exact search seconds, searched cells (total / median / n)", "total": ex_s.sum(), "median": ex_s.median(), "n": len(ex_s)},
         {"quantity": "exact search seconds, certified cells (cert_exact_seconds)", "total": ex_c.sum(), "median": ex_c.median(), "n": len(ex_c)},
         {"quantity": "combined bound alone, searched+certified cells", "total": X.tb_comb[sc].sum(), "median": X.tb_comb[sc].median(), "n": int(sc.sum())},
         {"quantity": "combined bound alone, all cells", "total": X.tb_comb.sum(), "median": X.tb_comb.median(), "n": len(X)},
         {"quantity": "all three bounds + audit, all cells", "total": X.tb_all.sum(), "median": X.tb_all.median(), "n": len(X)}]
    R = pd.DataFrame(R)
    save(R, "t_vs_exact")
    out.append("### T2. Bound time against exact-search time\n")
    out.append(md(R, 4) + "\n")
    rat = [{"ratio": "combined bound alone (searched+certified cells) / exact search (searched + certified)", "value": X.tb_comb[sc].sum() / den_sc},
           {"ratio": "combined bound alone (all cells) / exact search (searched + certified)", "value": X.tb_comb.sum() / den_sc},
           {"ratio": "combined bound alone (searched+certified cells) / exact search on searched cells only", "value": X.tb_comb[sc].sum() / max(ex_s.sum(), 1e-12)},
           {"ratio": "combined bound alone (all cells) / exact search on searched cells only", "value": X.tb_comb.sum() / max(ex_s.sum(), 1e-12)},
           {"ratio": "three bounds + audit (all cells) / exact search (searched + certified)", "value": X.tb_all.sum() / den_sc}]
    Ra = pd.DataFrame(rat)
    save(Ra, "t_ratios")
    out.append("### T3. Ratios\n")
    out.append(md(Ra, 3) + "\n")
    X = X.copy()
    X["dec"] = pd.qcut(X.gp.rank(method="first"), 10, labels=False) + 1
    rows = []
    for k, g in X.groupby("dec"):
        rows.append({"decile": int(k), "gp_min": g.gp.min(), "gp_max": g.gp.max(), "cells": len(g), "share_certified": float((g.cat == "certified").mean()),
                     "share_skipped": float((g.cat == "skipped").mean()), "combined_median_s": g.tb_comb.median(), "combined_p90_s": g.tb_comb.quantile(.9),
                     "combined_total_s": g.tb_comb.sum(), "exact_total_s": g.exact_t.sum(), "cert_exact_total_s": g.cert_ex_t.sum(),
                     "combined_over_exact": g.tb_comb.sum() / (g.exact_t.sum() + g.cert_ex_t.sum()) if (g.exact_t.sum() + g.cert_ex_t.sum()) > 0 else np.nan})
    DC = pd.DataFrame(rows)
    save(DC, "t_by_decile")
    for c in ("decile", "gp_min", "gp_max", "cells"):
        DC[c] = DC[c].astype(int).astype(str)
    out.append("### T4. Combined bound only, by graph_product decile (rank deciles over all cells)\n")
    out.append(md(DC, 4) + "\n")


# =============================================================== L. LP on certified cells
def sec_l(X, T, out):
    out.append("\n## L. LP proposal and sample certificate on certified cells (measured)\n")
    Cc = X[X.cat == "certified"].copy()
    out.append(f"Certified cells in the run: {len(Cc)} (base cells among them: {int(Cc.base.sum())}); LP rows present (sk_lp_status not missing): "
               f"{int(Cc.sk_lp_status_n.notna().sum())}.  Gains: unchanged = 0; cells without an LP result count 0.  Day-cluster CIs, per certified cell.\n")
    rows = []
    for city in CITIES:
        g = sel(Cc, city)
        if not len(g):
            continue
        g = g.copy()
        g["lpg"] = g.sk_lp_holdout_gain_n.astype(float).fillna(0.0)
        g["pcg"] = g.sk_pc_holdout_gain_n.astype(float).fillna(0.0)
        ch = g.sk_lp_changed_n.astype(float).fillna(0) > 0
        ad = g.sk_pc_adopt_n.astype(float).fillna(0) > 0
        lg = per_cell(g, "lpg", T)
        pg = per_cell(g, "pcg", T)
        rows.append({"city": city, "certified_cells": len(g), "lp_status_ok_share": float((g.sk_lp_status_n == "ok").mean()),
                     "share_changed": float(ch.mean()), "lp_gain_per_cell": lg[0], "lp_lo": lg[1], "lp_hi": lg[2],
                     "changed_cells": int(ch.sum()), "share_changes_losing": float((g.lpg[ch] < -TOL).mean()) if ch.any() else np.nan,
                     "share_changes_gaining": float((g.lpg[ch] > TOL).mean()) if ch.any() else np.nan,
                     "pc_adopt_share": float(ad.mean()), "pc_adopted_cells": int(ad.sum()), "pc_gain_per_cell": pg[0], "pc_lo": pg[1], "pc_hi": pg[2],
                     "pc_adopted_losing_share": float((g.pcg[ad] < -TOL).mean()) if ad.any() else np.nan,
                     "lp_total_s": g.sk_lp_seconds_n.sum(), "lp_median_s": g.sk_lp_seconds_n.median(), "pc_total_s": g.sk_pc_seconds_n.sum(),
                     "pc_median_s": g.sk_pc_seconds_n.median()})
    L = pd.DataFrame(rows)
    save(L, "l_certified_lp")
    d1 = [{"city": r.city, "certified cells": int(r.certified_cells), "LP ok": f(r.lp_status_ok_share, 3), "changed": f"{int(r.changed_cells)} ({100*r.share_changed:.2f}%)",
           "LP gain/cell [CI]": fc((r.lp_gain_per_cell, r.lp_lo, r.lp_hi), 4), "changes losing": f(r.share_changes_losing, 2),
           "cert adopt": f"{int(r.pc_adopted_cells)} ({100*r.pc_adopt_share:.2f}%)", "cert gain/cell [CI]": fc((r.pc_gain_per_cell, r.pc_lo, r.pc_hi), 4),
           "adopted losing": f(r.pc_adopted_losing_share, 2), "LP total s": f"{r.lp_total_s:.1f}", "LP median s": f"{r.lp_median_s:.4f}"} for _, r in L.iterrows()]
    out.append(md(pd.DataFrame(d1)) + "\n")
    # certified status checks: exact search on certified cells changes nothing
    cr = Cc.cert_exact_regret
    out.append(f"Exact search on certified cells (R5 cert file, `cert_exact_regret`): rows with a value {int(cr.notna().sum())} of {len(Cc)}; "
               f"max {cr.max():.3g}; cells with regret > {TOL}: {int((cr > TOL).sum())}.\n")
    return L


# =============================================================== D. pipelines
PIPES = ["(0) exact search where graph_product <= 16384, nothing else",
         "(i) three bounds + audit on all cells, exact where small (paper)",
         "(i-c) combined bound only on all cells, exact where small and not certified",
         "(ii) bounds + audit on small cells only, exact where small and not certified, LP on large cells",
         "(ii-c) as (ii), combined bound only",
         "(v) exact where small, LP where large, no bound",
         "(iii) all bounds on all cells, LP on every uncertified cell",
         "(iv) LP on every cell, no bound (measured LP time and gain on certified cells)",
         "(iv-c) LP on every cell plus the sample certificate (adopt only if lower > 0), measured"]


def pipelines(X, h=False):
    if h:   # headline-machine times
        X = X.assign(tb_all=X.tb_all_h, tb_comb=X.tb_comb_h, lp_t=X.lp_t_h, pc_t=X.pc_t_h)
    big = (X.gp > MAXP).values
    cert = X.certc.values
    unc = X.unc.values
    ex_small = np.where(cert, X.cert_ex_t, X.exact_t)          # exact search where small (certified: cert_exact_seconds)
    ex_small_nc = X.exact_t.values                              # exact search on small cells that are not certified
    gs = X.g_searched.values
    P = {}
    P[PIPES[0]] = (np.where(big, 0.0, ex_small), np.where(big, 0.0, gs))
    P[PIPES[1]] = (X.tb_all.values + ex_small_nc, gs)
    P[PIPES[2]] = (X.tb_comb.values + ex_small_nc, gs)
    P[PIPES[3]] = (np.where(big, X.lp_t, X.tb_all + ex_small_nc), np.where(big, X.lp_g, gs))
    P[PIPES[4]] = (np.where(big, X.lp_t, X.tb_comb + ex_small_nc), np.where(big, X.lp_g, gs))
    P[PIPES[5]] = (np.where(big, X.lp_t, ex_small), np.where(big, X.lp_g, gs))
    P[PIPES[6]] = (X.tb_all.values + np.where(unc, X.lp_t, 0.0), np.where(unc, X.lp_g, 0.0))
    P[PIPES[7]] = (X.lp_t.values, X.lp_g.values)
    P[PIPES[8]] = (X.pc_t.values, X.pc_g.values)
    return P


def sec_d(X, T, out):
    out.append("\n## D. Corrected pipeline table (per base cell; time summed over all cells)\n")
    P = pipelines(X)
    miss_u = int((X.unc & X.sk_lp_holdout_gain_u.isna()).sum())
    out.append(f"Cells {len(X)} (base {int(X.base.sum())}).  Uncertified cells without an LP gain (counted 0): {miss_u}; certified cells without an LP gain: "
               f"{int((X.certc & X.sk_lp_holdout_gain_n.isna()).sum())}.  Small = graph_product <= {MAXP} (graph_product assumed free to compute).  "
               "Gain: g_searched (headline) for exact-search cells (certified/skipped = 0), measured LP holdout gain for LP cells, measured certificate-adopted "
               "gain for (iv-c).  Times: bounds from the new run (t_*), exact search from the headline file (searched) and R5 cert file (certified), LP and "
               "certificate times as measured (uncertified cells: R5 skm file; certified: new run).\n")
    rows = []
    for name, (t, g) in P.items():
        X["_t"], X["_g"] = np.asarray(t, float), np.asarray(g, float)
        for city in CITIES:
            s = sel(X, city)
            b = s[s.base]
            if not len(b):
                continue
            gp, pp, pw = per_cell(b, "_g", T), pct(b, "_g", T), pct(b, "_g", T, "wk7")
            rows.append({"pipeline": name, "city": city, "base_cells": len(b), "cells": len(s), "total_seconds": s._t.sum(), "median_s_per_cell": s._t.median(),
                         "p90_s_per_cell": s._t.quantile(.9), "gain_per_base_cell": gp[0], "gpc_lo": gp[1], "gpc_hi": gp[2], "pct_of_prior": pp[0],
                         "pct_lo": pp[1], "pct_hi": pp[2], "pct_wk7_lo": pw[1], "pct_wk7_hi": pw[2]})
    PD = pd.DataFrame(rows)
    save(PD, "d_pipelines")
    Pp = PD[PD.city == "Pooled"]
    out.append("### D1. Pipelines, pooled\n")
    out.append(md(pd.DataFrame([{"pipeline": r.pipeline, "total s": f"{r.total_seconds:.0f}", "median s/cell": f"{r.median_s_per_cell:.5f}",
                                 "p90 s/cell": f"{r.p90_s_per_cell:.4f}", "gain/base cell [day CI]": fc((r.gain_per_base_cell, r.gpc_lo, r.gpc_hi)),
                                 "% prior [day CI]": fc((r.pct_of_prior, r.pct_lo, r.pct_hi), 2), "wk7 CI": f"[{r.pct_wk7_lo:.2f}, {r.pct_wk7_hi:.2f}]"}
                                for _, r in Pp.iterrows()])) + "\n")
    out.append("### D1b. Same, per city (gain per base cell and % of prior; times are per-city totals)\n")
    out.append(md(pd.DataFrame([{"pipeline": r.pipeline.split(")")[0] + ")", "city": r.city, "base": int(r.base_cells), "total s": f"{r.total_seconds:.0f}",
                                 "gain/base cell [CI]": fc((r.gain_per_base_cell, r.gpc_lo, r.gpc_hi)), "% prior [CI]": fc((r.pct_of_prior, r.pct_lo, r.pct_hi), 2)}
                                for _, r in PD[PD.city != "Pooled"].iterrows()])) + "\n")
    # headline-machine time version (gains identical)
    Ph = pipelines(X, h=True)
    rows = []
    for name, (t, g) in Ph.items():
        tt = pd.Series(np.asarray(t, float))
        rows.append({"pipeline": name, "total_seconds_headline_machine": tt.sum(), "median_s_per_cell": tt.median(), "p90_s_per_cell": tt.quantile(.9),
                     "total_seconds_new_machine": float(np.asarray(P[name][0], float).sum())})
    PH = pd.DataFrame(rows)
    save(PH, "d_pipelines_headline_machine")
    out.append(f"### D1h. Times on the headline machine (bounds: each cell's headline screen time split by the new run's part shares; LP and certificate "
               f"on certified cells scaled by 1/{X.attrs['machine_ratio']:.3f}; everything else was measured on the headline machine). Gains as in D1.\n")
    out.append(md(pd.DataFrame([{"pipeline": r.pipeline, "total s (headline machine)": f"{r.total_seconds_headline_machine:.0f}",
                                 "median s/cell": f"{r.median_s_per_cell:.5f}", "p90 s/cell": f"{r.p90_s_per_cell:.4f}",
                                 "total s (D1, mixed)": f"{r.total_seconds_new_machine:.0f}"} for _, r in PH.iterrows()])) + "\n")
    for i, name in enumerate(P):
        X[f"G{i}"] = np.asarray(P[name][1], float)
    cons = [("(iv) minus (v)", 5, 7), ("(iv-c) minus (v)", 5, 8), ("(v) minus (0)", 0, 5)]
    rows = []
    for lab, a, b in cons:
        for city in CITIES:
            s = sel(X, city)
            s = s[s.base]
            if not len(s):
                continue
            c, p = contrast(s, f"G{a}", f"G{b}", T)
            w = contrast(s, f"G{a}", f"G{b}", T, "wk7")[1]
            rows.append({"contrast": lab, "city": city, "base_cells": len(s), "per_cell": c[0], "pc_lo": c[1], "pc_hi": c[2], "pc_p": c[3],
                         "pp": p[0], "pp_lo": p[1], "pp_hi": p[2], "pp_p": p[3], "pp_wk7_lo": w[1], "pp_wk7_hi": w[2]})
    CD = pd.DataFrame(rows)
    CD["holm_pp_pooled"] = np.nan
    pm = CD.city == "Pooled"
    CD.loc[pm, "holm_pp_pooled"] = holm(CD.loc[pm, "pp_p"].values)
    save(CD, "d_contrasts")
    out.append("### D2. Paired contrasts on the same base cells (pp of prior cost; day-cluster CI, p two-sided bootstrap; Holm over the three pooled contrasts)\n")
    out.append(md(pd.DataFrame([{"contrast": r.contrast, "city": r.city, "base cells": int(r.base_cells), "per cell [CI]": fc((r.per_cell, r.pc_lo, r.pc_hi), 4),
                                 "pp [CI]": fc((r.pp, r.pp_lo, r.pp_hi), 3), "p": f(r.pp_p, 4), "Holm p (pooled)": f(r.holm_pp_pooled, 4),
                                 "wk7 pp CI": f"[{r.pp_wk7_lo:.3f}, {r.pp_wk7_hi:.3f}]"} for _, r in CD.iterrows()]).fillna("")) + "\n")
    # components
    comp = [{"component": "t_row_bound", "s": X.t_row_bound.sum()}, {"component": "t_box_bound", "s": X.t_box_bound.sum()},
            {"component": "t_combined_bound", "s": X.t_combined_bound.sum()}, {"component": "t_graph_audit", "s": X.t_graph_audit.sum()},
            {"component": "exact search, searched cells", "s": X.exact_t.sum()}, {"component": "exact search, certified cells (cert_exact_seconds)", "s": X.cert_ex_t.sum()},
            {"component": "LP, uncertified cells", "s": X.lp_t[X.unc].sum()}, {"component": "LP, certified cells", "s": X.lp_t[X.certc].sum()},
            {"component": "LP, large cells", "s": X.lp_t[X.gp > MAXP].sum()}, {"component": "certificate, all cells (beyond LP)", "s": (X.pc_t - X.lp_t).sum()}]
    save(pd.DataFrame(comp), "d_components")
    out.append("### D3. Components (seconds)\n")
    out.append(md(pd.DataFrame(comp), 1) + "\n")
    return PD


# =============================================================== I. increment decomposition
def sec_i(X, T, out):
    out.append("\n## I. Increment of (v) over (0)\n")
    P = pipelines(X)
    g0, gv = P[PIPES[0]][1], P[PIPES[5]][1]
    X["inc"] = np.asarray(gv, float) - np.asarray(g0, float)
    rows = []
    for city in CITIES:
        s = sel(X, city)
        b = s[s.base]
        if not len(b):
            continue
        sk = b[b.cat == "skipped"]
        inc_tot = b.inc.sum()
        c, p = contrast(b.assign(a=0.0, b=b.inc), "a", "b", T)
        row = {"city": city, "base_cells": len(b), "skipped_base_cells": len(sk), "big_base_cells": int((b.gp > MAXP).sum()), "increment_total": inc_tot,
               "per_base_cell": c[0], "pbc_lo": c[1], "pbc_hi": c[2], "pp_of_prior": p[0], "pp_lo": p[1], "pp_hi": p[2]}
        if len(sk):
            cs, ps = contrast(sk.assign(a=0.0, b=sk.inc), "a", "b", T)
            row.update(per_skipped_cell=cs[0], psc_lo=cs[1], psc_hi=cs[2], pp_of_skipped_prior=ps[0], pps_lo=ps[1], pps_hi=ps[2])
        row["share_of_pooled_increment"] = np.nan
        rows.append(row)
    I = pd.DataFrame(rows)
    tot = I.loc[I.city == "Pooled", "increment_total"].iloc[0]
    I["share_of_pooled_increment"] = I.increment_total / tot if tot else np.nan
    save(I, "i_increment")
    out.append("Increment = (v) gain minus (0) gain on each base cell (= LP holdout gain on large cells, 0 elsewhere).  Day-cluster CIs.\n")
    out.append(md(pd.DataFrame([{"city": r.city, "base cells": int(r.base_cells), "skipped base": int(r.skipped_base_cells), "large base": int(r.big_base_cells),
                                 "total increment": f(r.increment_total, 1), "share of pooled": f(r.share_of_pooled_increment, 3),
                                 "per base cell [CI]": fc((r.per_base_cell, r.pbc_lo, r.pbc_hi), 4), "pp prior [CI]": fc((r.pp_of_prior, r.pp_lo, r.pp_hi), 3),
                                 "per skipped cell [CI]": "" if pd.isna(r.get("per_skipped_cell", np.nan)) else fc((r.per_skipped_cell, r.psc_lo, r.psc_hi), 4),
                                 "pp of skipped cells' prior [CI]": "" if pd.isna(r.get("pp_of_skipped_prior", np.nan)) else fc((r.pp_of_skipped_prior, r.pps_lo, r.pps_hi), 3)}
                                for _, r in I.iterrows()])) + "\n")


# =============================================================== main
def main():
    R7.mkdir(parents=True, exist_ok=True)
    files7 = B5.done_files(E7, "h20tim")
    raw7 = len(list(E7.glob("h20tim_*.csv"))) if E7.exists() else 0
    if not files7:
        print("no h20tim file has a .done marker yet")
        return
    D, N, S, C = build(files7)
    X, present = cell_table(D, N, S, C, None)
    T = len(present)
    partial = len(files7) < 12
    head = ["# R7 tables: screen timing decomposition (MUST 1) and corrected pipelines (MUST 2)\n",
            ("**PARTIAL**: " if partial else "") + f"{len(files7)} of 12 h20tim files used (csv files present: {raw7}): "
            + ", ".join(f"{c}_{p}" for (c, p) in sorted(files7)) + ".",
            f"Cells joined: {len(X)} (base {int(X.base.sum())}; certified {int((X.cat=='certified').sum())}, searched {int((X.cat=='searched').sum())}, "
            f"skipped {int((X.cat=='skipped').sum())}, other {int((X.cat=='other').sum())}) over {T} days ({present[0]}..{present[-1]}).  "
            "Bootstrap: 10,000 resamples, seed 0, day-cluster over the days present; wk7 = 7-day blocks.\n"]
    out = list(head)
    sec_sanity(D, N, S, C, out)
    sec_t(X, out)
    sec_l(X, T, out)
    sec_d(X, T, out)
    sec_i(X, T, out)
    (R7 / "r7_tables.md").write_text("\n".join(out))
    print("\n".join(out))


if __name__ == "__main__":
    main()
