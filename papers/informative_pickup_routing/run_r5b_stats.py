"""R5b aggregation: items M3 (sensitivity), S1/S2 (cells the exact search skips) and screen timing of the round-5 review
(reviews/internal_review_round5_2026-12-10.md).  Reads only files with a .done marker:

  manuscript_results/r3/e4/h20_<city>_<i>.csv          default run (H = 20, p50, all days): the reference
  manuscript_results/r5/e4/h20skm_*                    uncertified rows only: LP proposal (sk_lp_*), paired sample certificate
                                                       (sk_pc_*), retained-plan counts (sk_ps_*, only if --simultaneous was used)
  manuscript_results/r5/e4/h20cert_*                   certified rows only: exact search timed (cert_exact_seconds/regret)
  manuscript_results/r5/e4/h20{feehi,feelo,spd15,spd40,resp15,resp4}_*   sensitivity variants (one assumed input changed);
                                                       used only when every city/part file of the default run has a .done marker.

Writes manuscript_results/r5/r5b_tables.md and r5b_*.csv.  Statistics: gain per base cell (never-change = 0, g_searched of
run_r2_stats.attach), ratio of sums as % of prior cost, day-cluster bootstrap over the 92 snapshot days (10,000 resamples,
seed 0; wk7 = non-overlapping 7-day blocks), helpers from run_r5_stats / run_r2_stats / run_r3_stats.  Rerunnable.

  python run_r5b_stats.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

import run_r5_stats as S5
from run_r2_stats import KEY, NAMES, TOL, attach, md
from run_r3_stats import boot_p, holm

HERE = Path(__file__).resolve().parent
R5 = HERE / "manuscript_results" / "r5"
E3 = HERE / "manuscript_results" / "r3" / "e4"
E5 = R5 / "e4"
CITIES = list(NAMES.values()) + ["Pooled"]
VARIANTS = ["feelo", "feehi", "spd15", "spd40", "resp4", "resp15"]
DESC = {"feelo": "transfer fee 2.5 (default 5)", "feehi": "transfer fee 10", "spd15": "speed 15 km/h (default 25)",
        "spd40": "speed 40 km/h", "resp4": "response 4 min (default 8)", "resp15": "response 15 min"}


# ------------------------------------------------------------------ loading
def done_files(folder, prefix):
    """{(city_code, part): path} of non-empty files with a .done marker."""
    out = {}
    for c in NAMES:
        for f in sorted(folder.glob(f"{prefix}_{c}_*.csv")):
            if f.stat().st_size > 0 and f.with_name(f.name + ".done").exists():
                out[(c, f.stem.rsplit("_", 1)[1])] = f
    return out


def load(files):
    parts = []
    for (c, _), f in sorted(files.items()):
        d = pd.read_csv(f, on_bad_lines="skip")
        d["city"] = NAMES[c]
        d["region"] = d["region"].astype(str)
        parts.append(d)
    d = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    return d.drop_duplicates(KEY) if len(d) else d


def category(d):
    return np.select([d.exact_status == "certified", d.exact_status == "skipped", d.exact_status.isin(["exact_complete", "exact_unfinished"])],
                     ["certified", "skipped", "searched"], "other")


def prep(d, dpos):
    d = attach(d)
    d["cat"] = category(d)
    d["didx"] = d.date.map(dpos)
    assert d.didx.notna().all(), "dates outside the default run"
    d["didx"] = d.didx.astype(int)
    return d


# ------------------------------------------------------------------ bootstrap helpers
def boot(didx, T, cols, fn, method="day"):
    """fn applied to day-level sums of cols; returns (point, lo, hi, p)."""
    sums = [np.bincount(didx, weights=np.asarray(c, float), minlength=T) for c in cols]
    W = S5.weights(method, T)
    with np.errstate(invalid="ignore", divide="ignore"):
        r = fn(*[W @ s for s in sums])
        pt = fn(*[s.sum() for s in sums])
    lo, hi = S5.ci(r)
    return float(pt), float(lo), float(hi), boot_p(r)


def f(a, k=3):
    return "" if a is None or (isinstance(a, float) and np.isnan(a)) else f"{a:.{k}f}"


def fc(t, k=3):
    return f"{t[0]:.{k}f} [{t[1]:.{k}f}, {t[2]:.{k}f}]"


def sel(d, city):
    return d if city == "Pooled" else d[d.city == city]


def per_cell(d, g, T, method="day"):
    return boot(d.didx.values, T, [d[g].values, np.ones(len(d))], lambda a, b: a / b, method)


def pct(d, g, T, method="day"):
    return boot(d.didx.values, T, [d[g].values, d.prior_cost.values], lambda a, b: 100 * a / b, method)


def pct_contrast(m, ga, gb, pa, pb, T, method="day"):
    return boot(m.didx.values, T, [m[ga].values, m[gb].values, m[pa].values, m[pb].values],
                lambda na, nb, ca, cb: 100 * (nb / cb - na / ca), method)


def cell_contrast(m, ga, gb, T, method="day"):
    return boot(m.didx.values, T, [m[gb].values - m[ga].values, np.ones(len(m))], lambda a, b: a / b, method)


def qs(x):
    x = np.asarray(x, float)
    return (float(np.median(x)), float(np.percentile(x, 90)), float(x.sum())) if len(x) else (np.nan, np.nan, 0.0)


# ------------------------------------------------------------------ section A
def sec_a(D, dpos, T, out):
    out.append("\n## A. Sensitivity of the headline to assumed inputs (M3)\n")
    done_default = set(done_files(E3, "h20"))
    out.append(f"Default run: {len(done_default)} city/part files done. A variant is used only when all of the same city/part files are done "
               f"in `manuscript_results/r5/e4/`.\n")
    status, used = [], {}
    for v in VARIANTS:
        fl = done_files(E5, f"h20{v}")
        raw = len(list(E5.glob(f"h20{v}_*.csv")))
        ok = set(fl) >= done_default and len(done_default) > 0
        status.append({"variant": v, "changed_input": DESC[v], "csv_files": raw, "done": len(fl), "needed": len(done_default),
                       "used": "yes" if ok else "SKIPPED (incomplete)"})
        if ok:
            used[v] = prep(load({k: fl[k] for k in done_default}), dpos)
    St = pd.DataFrame(status)
    St.to_csv(R5 / "r5b_a_variant_status.csv", index=False)
    out += [md(St), ""]
    skipped = [r["variant"] for r in status if r["used"] != "yes"]
    out.append(f"Variants used: {', '.join(used) or 'none'}; skipped as incomplete: {', '.join(skipped) or 'none'}.\n")
    B0 = D[D.base]
    rows, disp = [], []
    allv = {"default": D, **used}
    for name, d in allv.items():
        Bv = d[d.base]
        for city in CITIES:
            b = sel(Bv, city)
            gp, gl, gh, _ = per_cell(b, "g_searched", T)
            pp, pl, ph, _ = pct(b, "g_searched", T)
            wp, wl, wh, _ = pct(b, "g_searched", T, "wk7")
            n = len(b)
            r = {"variant": name, "city": city, "base_cells": n, "gain_per_cell": gp, "gpc_lo": gl, "gpc_hi": gh,
                 "pct_of_prior": pp, "pct_lo": pl, "pct_hi": ph, "pct_wk7_lo": wl, "pct_wk7_hi": wh,
                 "share_certified": (b.cat == "certified").mean(), "share_searched": (b.cat == "searched").mean(),
                 "share_skipped": (b.cat == "skipped").mean(), "share_other": (b.cat == "other").mean()}
            if name != "default":
                m = sel(B0.reset_index(drop=True), city).merge(b, on=KEY, suffixes=("_d", "_v"))
                m["didx"] = m.didx_d
                cg = cell_contrast(m, "g_searched_d", "g_searched_v", T)
                cp = pct_contrast(m, "g_searched_d", "g_searched_v", "prior_cost_d", "prior_cost_v", T)
                cw = pct_contrast(m, "g_searched_d", "g_searched_v", "prior_cost_d", "prior_cost_v", T, "wk7")
                allc = sel(D, city).merge(sel(d, city), on=KEY, suffixes=("_d", "_v"))
                r.update(matched_base=len(m), only_default_base=len(b0 := sel(B0, city)) - len(m),
                         only_variant_base=n - len(m), contrast_per_cell=cg[0], con_lo=cg[1], con_hi=cg[2], con_p=cg[3],
                         contrast_pp=cp[0], pp_lo=cp[1], pp_hi=cp[2], pp_p=cp[3], pp_wk7_lo=cw[1], pp_wk7_hi=cw[2],
                         cells_both=len(allc), status_changed=int((allc.cat_d != allc.cat_v).sum()),
                         status_changed_share=float((allc.cat_d != allc.cat_v).mean()) if len(allc) else np.nan)
            rows.append(r)
    R = pd.DataFrame(rows)
    pooled = R[(R.city == "Pooled") & (R.variant != "default")]
    R["holm_pp_pooled"] = np.nan
    if len(pooled):
        R.loc[pooled.index, "holm_pp_pooled"] = holm(pooled.pp_p.values)
    R.to_csv(R5 / "r5b_a_sensitivity.csv", index=False)
    for _, r in R.iterrows():
        d = {"variant": r.variant, "city": r.city, "base cells": int(r.base_cells),
             "gain/cell [CI]": fc((r.gain_per_cell, r.gpc_lo, r.gpc_hi)), "% prior [CI day]": fc((r.pct_of_prior, r.pct_lo, r.pct_hi)),
             "wk7 CI": f"[{r.pct_wk7_lo:.3f}, {r.pct_wk7_hi:.3f}]",
             "cert/searched/skipped %": f"{100*r.share_certified:.1f}/{100*r.share_searched:.1f}/{100*r.share_skipped:.1f}"}
        if r.variant != "default":
            d.update({"matched base": int(r.matched_base), "contrast gain/cell [CI]": fc((r.contrast_per_cell, r.con_lo, r.con_hi)),
                      "contrast pp [CI]": fc((r.contrast_pp, r.pp_lo, r.pp_hi)), "p": f(r.pp_p, 4),
                      "wk7 pp CI": f"[{r.pp_wk7_lo:.3f}, {r.pp_wk7_hi:.3f}]",
                      "status changed (n, %)": f"{int(r.status_changed)} ({100*r.status_changed_share:.1f}%)"})
            if r.city == "Pooled":
                d["Holm p (pooled)"] = f(r.holm_pp_pooled, 4)
        disp.append(d)
    out.append("Headline per variant: gain per base cell (cost units) and % of prior cost, each variant on its own base cells; day-cluster CI "
               "(10,000 resamples, seed 0), wk7 = 7-day block CI of the % statistic.  Contrast = variant minus default on cells that are base in "
               "both (join on KEY), in cost units per matched cell and in percentage points of prior cost.  Status = certified / searched "
               "(exact search run) / skipped (graph product > 16384); 'status changed' counts cells present in both files (base or not) whose status differs.\n")
    out.append(md(pd.DataFrame(disp).fillna("")))
    out.append("")


# ------------------------------------------------------------------ section B
def sec_b(D, S, dpos, T, out):
    out.append("\n## B. Cells the exact search skips (S1/S2)\n")
    out.append("`skm` rows (all uncertified cells, no exact search) joined to the default h20 rows on KEY; default status decides searched vs skipped. "
               "Realised gains are holdout gains of the plan (prior cost minus plan cost) per base cell, 0 when the plan is not used. "
               "Exact-search gain = `g_searched` of the default file (holdout_gain where changed_mask, else 0).\n")
    Dk = D.set_index(KEY)
    s = S.merge(D[KEY + ["cat", "base", "g_searched", "prior_cost", "exact_seconds"]].rename(columns={"prior_cost": "prior_cost_def"}), on=KEY, how="left")
    s = s[s.cat.notna()].copy()
    s["g_lp"] = s.sk_lp_holdout_gain
    s["g_pc"] = s.sk_pc_holdout_gain
    s["g_ex"] = s.g_searched
    sk = s[(s.cat == "skipped") & s.base].copy()
    se = s[(s.cat == "searched") & s.base].copy()
    out.append(f"Joined skm base cells: skipped {len(sk)}, searched {len(se)}.\n")
    # B1: skipped cells, LP and pc
    rows, rows2 = [], []
    for city in CITIES:
        b = sel(sk, city)
        if not len(b):
            rows.append({"city": city, "skipped_cells": 0})
            continue
        lp = per_cell(b, "g_lp", T)
        lpp = pct(b, "g_lp", T)
        lpw = pct(b, "g_lp", T, "wk7")
        pc = per_cell(b, "g_pc", T)
        pcp = pct(b, "g_pc", T)
        pcw = pct(b, "g_pc", T, "wk7")
        ad = b[b.sk_pc_adopt == 1]
        t_med, t_p90, t_tot = qs(b.sk_lp_seconds)
        rows.append({"city": city, "skipped_cells": len(b), "lp_status": "; ".join(f"{k}:{v}" for k, v in b.sk_lp_status.value_counts().items()),
                     "lp_sec_median": t_med, "lp_sec_p90": t_p90, "lp_sec_total": t_tot,
                     "lp_changes_plan_share": b.sk_lp_changed.mean(),
                     "lp_gain_per_cell": lp[0], "lp_lo": lp[1], "lp_hi": lp[2], "lp_pct": lpp[0], "lp_pct_lo": lpp[1], "lp_pct_hi": lpp[2],
                     "lp_pct_wk7_lo": lpw[1], "lp_pct_wk7_hi": lpw[2],
                     "lp_share_negative": float((b.g_lp < -TOL).mean()),
                     "pc_status": "; ".join(f"{k}:{v}" for k, v in b.sk_pc_status.value_counts().items()),
                     "pc_adopt_rate": b.sk_pc_adopt.mean(), "pc_adopted": len(ad),
                     "pc_gain_on_adopted_mean": ad.g_pc.mean() if len(ad) else np.nan,
                     "pc_adopted_share_negative": float((ad.g_pc < -TOL).mean()) if len(ad) else np.nan,
                     "pc_gain_per_cell": pc[0], "pc_lo": pc[1], "pc_hi": pc[2], "pc_pct": pcp[0], "pc_pct_lo": pcp[1], "pc_pct_hi": pcp[2],
                     "pc_pct_wk7_lo": pcw[1], "pc_pct_wk7_hi": pcw[2],
                     "graph_product_median": b.graph_product.median(), "graph_product_max": b.graph_product.max()})
    R1 = pd.DataFrame(rows)
    R1.to_csv(R5 / "r5b_b_skipped.csv", index=False)
    out.append("### B1. Skipped cells: LP proposal and paired sample certificate (per skipped base cell)\n")
    out.append(md(R1.drop(columns=[c for c in R1.columns if c.endswith(("_lo", "_hi"))])))
    out.append("\nCIs (day-cluster, seed 0, 10,000 resamples) for the pooled and per-city rows:\n")
    cirows = [{"city": r.city, "skipped": int(r.skipped_cells),
               "LP gain/cell": fc((r.lp_gain_per_cell, r.lp_lo, r.lp_hi)), "LP % prior [day]": fc((r.lp_pct, r.lp_pct_lo, r.lp_pct_hi)),
               "LP wk7": f"[{r.lp_pct_wk7_lo:.2f}, {r.lp_pct_wk7_hi:.2f}]",
               "pc gain/cell": fc((r.pc_gain_per_cell, r.pc_lo, r.pc_hi)), "pc % prior [day]": fc((r.pc_pct, r.pc_pct_lo, r.pc_pct_hi)),
               "pc wk7": f"[{r.pc_pct_wk7_lo:.2f}, {r.pc_pct_wk7_hi:.2f}]"} for _, r in R1.iterrows() if r.skipped_cells]
    out.append(md(pd.DataFrame(cirows)) + "\n")
    # B2: retained plans
    out.append("### B2. Retained-plan counts (sk_ps_*)\n")
    ps = s[s.sk_ps_plans.notna()] if "sk_ps_plans" in s else s.iloc[0:0]
    if not len(ps):
        out.append("`sk_ps_plans` / `sk_ps_status` are empty in every h20skm file: the chain ran without `--simultaneous` (the run_r5_chain.sh note says it is "
                   "opt-in), so the retained-plan count and the simultaneous paired search were NOT computed.  The only size information available is "
                   "`graph_product` (screen graph product, > 16384 = skipped); distribution below.  Rerun skm with `--simultaneous` for S1.\n")
    else:
        pr = []
        for lab, g in (("skipped", ps[ps.cat == "skipped"]), ("searched", ps[ps.cat == "searched"]), ("all", ps)):
            if len(g):
                pr.append({"group": lab, "cells": len(g), "plans_median": g.sk_ps_plans.median(), "plans_p90": g.sk_ps_plans.quantile(.9),
                           "plans_max": g.sk_ps_plans.max(), "share_too_many_plans": (g.sk_ps_status == "too_many_plans").mean(),
                           "status": "; ".join(f"{k}:{v}" for k, v in g.sk_ps_status.value_counts().items()),
                           "share_prior_certified_among_ok": g[g.sk_ps_status == "ok"].sk_ps_prior_certified.mean()})
        P = pd.DataFrame(pr)
        P.to_csv(R5 / "r5b_b_retained_plans.csv", index=False)
        out.append(md(P) + "\n")
    gp = pd.DataFrame([{"group": lab, "cells": len(g), "gp_median": g.graph_product.median(), "gp_p90": g.graph_product.quantile(.9),
                        "gp_max": g.graph_product.max()} for lab, g in (("skipped", sk), ("searched", se)) if len(g)])
    out.append(md(gp) + "\n")
    # B3: searched cells: LP / pc vs exact
    out.append("### B3. Searched cells: LP plan and paired-certificate adoption vs the exact search (per searched base cell)\n")
    rows = []
    for city in CITIES:
        b = sel(se, city)
        if not len(b):
            continue
        e = per_cell(b, "g_ex", T)
        l = per_cell(b, "g_lp", T)
        p = per_cell(b, "g_pc", T)
        ep = pct(b, "g_ex", T)
        lpp = pct(b, "g_lp", T)
        pcp = pct(b, "g_pc", T)
        cl = cell_contrast(b, "g_ex", "g_lp", T)
        cp = cell_contrast(b, "g_ex", "g_pc", T)
        pl = pct_contrast(b, "g_ex", "g_lp", "prior_cost", "prior_cost", T)
        pp = pct_contrast(b, "g_ex", "g_pc", "prior_cost", "prior_cost", T)
        ad = b[b.sk_pc_adopt == 1]
        rows.append({"city": city, "searched_cells": len(b), "exact_per_cell": e[0], "exact_lo": e[1], "exact_hi": e[2],
                     "lp_per_cell": l[0], "lp_lo": l[1], "lp_hi": l[2], "pc_per_cell": p[0], "pc_lo": p[1], "pc_hi": p[2],
                     "exact_pct": ep[0], "lp_pct": lpp[0], "pc_pct": pcp[0],
                     "lp_minus_exact": cl[0], "lpx_lo": cl[1], "lpx_hi": cl[2], "lpx_p": cl[3],
                     "pc_minus_exact": cp[0], "pcx_lo": cp[1], "pcx_hi": cp[2], "pcx_p": cp[3],
                     "lp_minus_exact_pp": pl[0], "lppp_lo": pl[1], "lppp_hi": pl[2], "pc_minus_exact_pp": pp[0], "pcpp_lo": pp[1], "pcpp_hi": pp[2],
                     "lp_share_of_exact": l[0] / e[0] if e[0] else np.nan, "pc_share_of_exact": p[0] / e[0] if e[0] else np.nan,
                     "pc_adopt_rate": b.sk_pc_adopt.mean(), "pc_adopted_share_negative": float((ad.g_pc < -TOL).mean()) if len(ad) else np.nan,
                     "exact_changed_share": float((b.g_ex != 0).mean()), "lp_changes_plan_share": b.sk_lp_changed.mean(),
                     "lp_status": "; ".join(f"{k}:{v}" for k, v in b.sk_lp_status.value_counts().items())})
    R3 = pd.DataFrame(rows)
    R3.to_csv(R5 / "r5b_b_searched_compare.csv", index=False)
    disp = [{"city": r.city, "searched": int(r.searched_cells), "exact gain/cell [CI]": fc((r.exact_per_cell, r.exact_lo, r.exact_hi)),
             "LP gain/cell [CI]": fc((r.lp_per_cell, r.lp_lo, r.lp_hi)), "pc gain/cell [CI]": fc((r.pc_per_cell, r.pc_lo, r.pc_hi)),
             "LP - exact [CI]": fc((r.lp_minus_exact, r.lpx_lo, r.lpx_hi)), "p": f(r.lpx_p, 4),
             "pc - exact [CI]": fc((r.pc_minus_exact, r.pcx_lo, r.pcx_hi)), "p ": f(r.pcx_p, 4),
             "LP/exact": f(r.lp_share_of_exact, 2), "pc/exact": f(r.pc_share_of_exact, 2),
             "pc adopt": f(r.pc_adopt_rate, 2), "adopted neg.": f(r.pc_adopted_share_negative, 2), "exact changes": f(r.exact_changed_share, 2),
             "LP changes": f(r.lp_changes_plan_share, 2)} for _, r in R3.iterrows()]
    out.append(md(pd.DataFrame(disp)) + "\n")
    out.append("pp contrasts (percentage points of prior cost, LP/pc minus exact, [day CI]): " +
               "; ".join(f"{r.city}: LP {r.lp_minus_exact_pp:.3f} [{r.lppp_lo:.3f}, {r.lppp_hi:.3f}], pc {r.pc_minus_exact_pp:.3f} [{r.pcpp_lo:.3f}, {r.pcpp_hi:.3f}]"
                         for _, r in R3.iterrows()) + "\n")
    # B4: augmented headline
    out.append("### B4. Headline if the skipped cells were handled by the LP plan / by the paired-certificate rule\n")
    A = D[D.base].merge(sk[KEY + ["g_lp", "g_pc"]], on=KEY, how="left")
    A["g_lp"] = A.g_lp.fillna(0.0) + A.g_searched   # skipped cells have g_searched = 0 in the default file
    A["g_pc"] = A.g_pc.fillna(0.0) + A.g_searched
    n_miss = int(((A.cat == "skipped")).sum() - A.merge(sk[KEY], on=KEY).shape[0])
    out.append(f"Default base cells: {len(A)}; skipped base cells in default: {int((A.cat == 'skipped').sum())}; of these without a skm row: {n_miss} "
               "(they contribute 0 under both alternatives).\n")
    rows = []
    for city in CITIES:
        b = sel(A, city)
        r = {"city": city, "base_cells": len(b), "skipped_cells": int((b.cat == "skipped").sum())}
        for lab, g in (("default", "g_searched"), ("with_LP", "g_lp"), ("with_pc", "g_pc")):
            a = per_cell(b, g, T)
            p = pct(b, g, T)
            w = pct(b, g, T, "wk7")
            r.update({f"{lab}_per_cell": a[0], f"{lab}_lo": a[1], f"{lab}_hi": a[2], f"{lab}_pct": p[0], f"{lab}_pct_lo": p[1],
                      f"{lab}_pct_hi": p[2], f"{lab}_pct_wk7_lo": w[1], f"{lab}_pct_wk7_hi": w[2]})
        for lab, g in (("LP", "g_lp"), ("pc", "g_pc")):
            c = cell_contrast(b, "g_searched", g, T)
            cp = pct_contrast(b, "g_searched", g, "prior_cost", "prior_cost", T)
            r.update({f"{lab}_minus_default": c[0], f"{lab}_md_lo": c[1], f"{lab}_md_hi": c[2], f"{lab}_md_p": c[3],
                      f"{lab}_minus_default_pp": cp[0], f"{lab}_pp_lo": cp[1], f"{lab}_pp_hi": cp[2]})
        rows.append(r)
    R4 = pd.DataFrame(rows)
    R4.to_csv(R5 / "r5b_b_augmented_headline.csv", index=False)
    disp = []
    for _, r in R4.iterrows():
        disp.append({"city": r.city, "base": int(r.base_cells), "skipped": int(r.skipped_cells),
                     "default gain/cell": fc((r.default_per_cell, r.default_lo, r.default_hi)),
                     "default % [wk7]": fc((r.default_pct, r.default_pct_lo, r.default_pct_hi), 2) + f" ({r.default_pct_wk7_lo:.2f}, {r.default_pct_wk7_hi:.2f})",
                     "+LP gain/cell": fc((r.with_LP_per_cell, r.with_LP_lo, r.with_LP_hi)),
                     "+LP % [wk7]": fc((r.with_LP_pct, r.with_LP_pct_lo, r.with_LP_pct_hi), 2) + f" ({r.with_LP_pct_wk7_lo:.2f}, {r.with_LP_pct_wk7_hi:.2f})",
                     "+pc gain/cell": fc((r.with_pc_per_cell, r.with_pc_lo, r.with_pc_hi)),
                     "+pc % [wk7]": fc((r.with_pc_pct, r.with_pc_pct_lo, r.with_pc_pct_hi), 2) + f" ({r.with_pc_pct_wk7_lo:.2f}, {r.with_pc_pct_wk7_hi:.2f})",
                     "LP-default [CI]": fc((r.LP_minus_default, r.LP_md_lo, r.LP_md_hi)), "pc-default [CI]": fc((r.pc_minus_default, r.pc_md_lo, r.pc_md_hi))})
    out.append(md(pd.DataFrame(disp)) + "\n")


# ------------------------------------------------------------------ section C
def sec_c(D, S, C, out):
    out.append("\n## C. Screen timing and certified cells\n")
    s = S.merge(D[KEY + ["cat", "base", "exact_seconds"]], on=KEY, how="left")
    s = s[s.cat.notna()]
    c = C.merge(D[KEY + ["cat", "base"]], on=KEY, how="left", suffixes=("", "_def"))
    c = c[c.cat_def.notna()] if "cat_def" in c else c
    rows = []
    for lab, g in (("certified (cert file)", C), ("searched (skm file)", s[s.cat == "searched"]), ("skipped (skm file)", s[s.cat == "skipped"]),
                   ("all screens", pd.concat([C[["screen_seconds"]], S[["screen_seconds"]]]))):
        m, p90, tot = qs(g.screen_seconds)
        rows.append({"status": lab, "cells": len(g), "screen_median_s": m, "screen_p90_s": p90, "screen_total_s": tot,
                     "screen_mean_s": g.screen_seconds.mean()})
    T1 = pd.DataFrame(rows)
    T1.to_csv(R5 / "r5b_c_screen_timing.csv", index=False)
    out.append("### C1. screen_seconds by status\n")
    out.append(md(T1, 4) + "\n")
    rows = []
    for city in CITIES:
        g = sel(C, city)
        gs = sel(S, city)
        ex = sel(D[D.cat == "searched"], city)
        rows.append({"city": city, "certified_cells": len(g), "screen_total_s_certified": g.screen_seconds.sum(),
                     "cert_exact_total_s": g.cert_exact_seconds.sum(),
                     "ratio_exact_to_screen": g.cert_exact_seconds.sum() / g.screen_seconds.sum() if len(g) else np.nan,
                     "screen_total_s_uncertified": gs.screen_seconds.sum(), "default_exact_search_total_s_searched": ex.exact_seconds.sum(),
                     "regret_max": g.cert_exact_regret.max() if len(g) else np.nan, "regret_min": g.cert_exact_regret.min() if len(g) else np.nan,
                     "regret_violations_gt_TOL": int((g.cert_exact_regret > TOL).sum()), "regret_nan": int(g.cert_exact_regret.isna().sum())})
    T2 = pd.DataFrame(rows)
    T2.to_csv(R5 / "r5b_c_certified_time.csv", index=False)
    out.append("### C2. Certified cells: exact search time avoided vs screen time; fitted-regret check (TOL = 1e-9)\n")
    out.append("`cert_exact_seconds` = wall time of the exact search that the screen made unnecessary (2 s budget per cell); screen time is the same cells' "
               "`screen_seconds`.  Last columns: screen time over uncertified (skm) cells and the exact-search time actually spent on searched cells in the default file.\n")
    out.append(md(T2, 4) + "\n")
    out.append(f"Violations of cert_exact_regret <= TOL on certified cells: {int((C.cert_exact_regret > TOL).sum())} of {len(C)} "
               f"(NaN: {int(C.cert_exact_regret.isna().sum())}; max {C.cert_exact_regret.max():.3e}; min {C.cert_exact_regret.min():.3e}).\n")
    rows = []
    for lab, g in (("certified", C), ("searched", s[s.cat == "searched"]), ("skipped", s[s.cat == "skipped"])):
        gp = g.graph_product
        rows.append({"status": lab, "cells": len(g), "gp_min": gp.min(), "gp_p25": gp.quantile(.25), "gp_median": gp.median(), "gp_p75": gp.quantile(.75),
                     "gp_p90": gp.quantile(.9), "gp_max": gp.max(), "share_gt_16384": (gp > 16384).mean(), "gp_le_100_share": (gp <= 100).mean()})
    T3 = pd.DataFrame(rows)
    T3.to_csv(R5 / "r5b_c_graph_product.csv", index=False)
    out.append("### C3. graph_product by status\n")
    out.append(md(T3, 3) + "\n")


# ------------------------------------------------------------------ sanity
def sec_sanity(D, S, C, out):
    out.append("\n## Sanity: skm / cert vs default file\n")
    cols = ["prior_cost", "multioption", "routes", "combined_bound", "components", "prior_plan", "capacity"]
    rows = []
    for lab, X, want in (("skm", S, {"searched", "skipped"}), ("cert", C, {"certified"})):
        m = X.merge(D[KEY + cols + ["cat"]], on=KEY, how="left", suffixes=("", "_d"), indicator=True)
        matched = m[m._merge == "both"]
        r = {"file": lab, "rows": len(X), "matched_to_default": len(matched), "unmatched": int((m._merge != "both").sum()),
             "default_status_not_expected": int((~matched.cat.isin(want)).sum())}
        for c in cols:
            if c == "plan_hour":
                continue
            a, b = matched[c], matched[c + "_d"]
            bad = ~np.isclose(a.astype(float), b.astype(float), rtol=1e-9, atol=1e-9, equal_nan=True) if c not in ("prior_plan",) else (a.astype(str) != b.astype(str))
            r[f"mismatch_{c}"] = int(bad.sum())
        rows.append(r)
    out.append(md(pd.DataFrame(rows), 3) + "\n")
    keys = lambda X: set(map(tuple, X[KEY].values))
    kd, ks, kc = keys(D), keys(S), keys(C)
    cov = pd.DataFrame([{"default_rows": len(D), "default_certified": int((D.cat == "certified").sum()),
                         "default_uncertified(searched+skipped)": int(D.cat.isin(["searched", "skipped"]).sum()),
                         "default_other": int((D.cat == "other").sum()), "skm_rows": len(S), "cert_rows": len(C),
                         "rows_in_both_skm_and_cert": len(ks & kc),
                         "default_certified_without_cert_row": int(len(set(map(tuple, D[D.cat == "certified"][KEY].values)) - kc)),
                         "default_uncertified_without_skm_row": int(len(set(map(tuple, D[D.cat.isin(["searched", "skipped"])][KEY].values)) - ks))}])
    out.append(md(cov, 3) + "\n")
    out.append("Row counts per city: " + "; ".join(f"{c}: default {int((D.city==c).sum())}, skm {int((S.city==c).sum())}, cert {int((C.city==c).sum())}" for c in NAMES.values()) + ".\n")
    cdup = {"skm": int(S.exact_status.eq('exact_not_run').sum() + S.exact_status.eq('skipped').sum()), "skm_other_status": int((~S.exact_status.isin(['exact_not_run', 'skipped'])).sum()),
            "cert_not_certified": int((C.exact_status != 'certified').sum())}
    out.append(f"Status columns inside the files: {cdup}.\n")


def main():
    R5.mkdir(parents=True, exist_ok=True)
    dfl = done_files(E3, "h20")
    D0 = load(dfl)
    dates = sorted(set(D0.date))
    dpos = {d: i for i, d in enumerate(dates)}
    T = len(dates)
    D = prep(D0, dpos)
    S = load(done_files(E5, "h20skm"))
    C = load(done_files(E5, "h20cert"))
    for X in (S, C):
        X["didx"] = X.date.map(dpos).astype(int)
    out = ["# R5b tables: sensitivity (M3), skipped cells (S1/S2), screen timing\n",
           f"Default run: {len(dfl)} files done, {len(D)} rows, {int(D.base.sum())} base cells, {T} days ({dates[0]}..{dates[-1]}).  "
           f"skm: {len(done_files(E5, 'h20skm'))} files, {len(S)} rows; cert: {len(done_files(E5, 'h20cert'))} files, {len(C)} rows.  "
           "Bootstrap: 10,000 resamples, seed 0, day-cluster unless 'wk7'.\n"]
    sec_sanity(D, S, C, out)
    sec_a(D, dpos, T, out)
    sec_b(D, S, dpos, T, out)
    sec_c(D, S, C, out)
    (R5 / "r5b_tables.md").write_text("\n".join(out))
    print("\n".join(out))


if __name__ == "__main__":
    main()
