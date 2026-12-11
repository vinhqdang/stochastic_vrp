"""R6 aggregation: items M1 (pipeline time budget), M2 (sensitivity to bays / emergency fee / km price, splits by design),
S2 (operating curve with uncertainty, split-sample test of the bound) of reviews/internal_review_round6_2026-12-11.md.

Reads only files with a .done marker:
  manuscript_results/r3/e4/h20_*                         default run (H = 20, p50, all days)
  manuscript_results/r5/e4/h20skm_*, h20cert_*           uncertified-cell LP / paired certificate / screen time; certified-cell timing
  manuscript_results/r5/e4/h20{feelo,feehi,spd15,spd40,resp4,resp15}_*   R5 sensitivity variants
  manuscript_results/r6/e4/h20{bayrnd,emghi,kmhi,emglo}_*                R6 sensitivity variants (random bays; emergency fee 80;
                                                                         km price 0.20; emergency fee 20)
A variant is used only when all city/part files of the default run have a .done marker in its folder.

Writes manuscript_results/r6/r6_tables.md and r6_*.csv.  Statistics as in run_r5b_stats: gain per base cell (never-change = 0),
ratio of sums as % of prior cost, day-cluster bootstrap over the 92 snapshot days (10,000 resamples, seed 0), wk7 = non-overlapping
7-day blocks.  Rerunnable.

  python run_r6_stats.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

import run_r5_stats as S5
import run_r5b_stats as B5
from run_r2_stats import KEY, NAMES, TOL, changed_mask, md
from run_r3_stats import boot_p, holm

HERE = Path(__file__).resolve().parent
R6 = HERE / "manuscript_results" / "r6"
E3, E5, E6 = B5.E3, B5.E5, R6 / "e4"
CITIES = list(NAMES.values()) + ["Pooled"]
VARS5 = ["feelo", "feehi", "spd15", "spd40", "resp4", "resp15"]
VARS6 = ["bayrnd", "emghi", "kmhi", "emglo"]
DESC = {**B5.DESC, "bayrnd": "bays at random places (default: next to first stops)", "emghi": "emergency callout fee 80 (default 40)",
        "kmhi": "price per km 0.20 (default 0.10)", "emglo": "emergency callout fee 20 (default 40)"}
MAX_PRODUCT = 16384
f, fc, sel = B5.f, B5.fc, B5.sel
NOTES = []


def boot(didx, T, cols, fn, method="day", subset=None):
    """fn of day-level sums of cols, resampling days (within subset if given); returns (point, lo, hi, p)."""
    sums = [np.bincount(didx, weights=np.asarray(c, float), minlength=T) for c in cols]
    W = S5.weights(method, T, subset=subset)
    with np.errstate(invalid="ignore", divide="ignore"):
        r = fn(*[W @ s for s in sums])
        pt = fn(*[s.sum() for s in sums])
    lo, hi = S5.ci(r)
    return float(pt), float(lo), float(hi), boot_p(r)


def per_cell(d, g, T, method="day", subset=None):
    return boot(d.didx.values, T, [d[g].values, np.ones(len(d))], lambda a, b: a / b, method, subset)


def pct(d, g, T, method="day", subset=None):
    return boot(d.didx.values, T, [d[g].values, d.prior_cost.values], lambda a, b: 100 * a / b, method, subset)


# =============================================================== A. sensitivity
def sec_a(D, dpos, T, out):
    out.append("\n## A. Sensitivity of the headline to assumed inputs (R5 and R6 variants)\n")
    done_default = set(B5.done_files(E3, "h20"))
    status, used = [], {}
    for v in VARS5 + VARS6:
        folder = E5 if v in VARS5 else E6
        fl = B5.done_files(folder, f"h20{v}")
        raw = len(list(folder.glob(f"h20{v}_*.csv"))) if folder.exists() else 0
        ok = set(fl) >= done_default and len(done_default) > 0
        status.append({"variant": v, "changed_input": DESC[v], "source": folder.parent.name, "csv_files": raw, "done": len(fl),
                       "needed": len(done_default), "used": "yes" if ok else "SKIPPED (incomplete)"})
        if ok:
            used[v] = B5.prep(B5.load({k: fl[k] for k in done_default}), dpos)
    St = pd.DataFrame(status)
    St.to_csv(R6 / "r6_a_variant_status.csv", index=False)
    out += [md(St), ""]
    skipped = [r["variant"] for r in status if r["used"] != "yes"]
    out.append(f"Variants used: {', '.join(used) or 'none'}; skipped as incomplete: {', '.join(skipped) or 'none'}.\n")
    B0 = D[D.base]
    rows, disp, pcm = [], [], []
    for name, d in {"default": D, **used}.items():
        Bv = d[d.base]
        for city in CITIES:
            b = sel(Bv, city)
            gp, gl, gh, _ = per_cell(b, "g_searched", T)
            pp, pl, ph, _ = pct(b, "g_searched", T)
            _, wl, wh, _ = pct(b, "g_searched", T, "wk7")
            r = {"variant": name, "city": city, "base_cells": len(b), "gain_per_cell": gp, "gpc_lo": gl, "gpc_hi": gh,
                 "pct_of_prior": pp, "pct_lo": pl, "pct_hi": ph, "pct_wk7_lo": wl, "pct_wk7_hi": wh,
                 "share_certified": (b.cat == "certified").mean(), "share_searched": (b.cat == "searched").mean(),
                 "share_skipped": (b.cat == "skipped").mean(), "share_other": (b.cat == "other").mean()}
            if name != "default":
                m = sel(B0.reset_index(drop=True), city).merge(b, on=KEY, suffixes=("_d", "_v"))
                m["didx"] = m.didx_d
                cg = B5.cell_contrast(m, "g_searched_d", "g_searched_v", T)
                cp = B5.pct_contrast(m, "g_searched_d", "g_searched_v", "prior_cost_d", "prior_cost_v", T)
                cw = B5.pct_contrast(m, "g_searched_d", "g_searched_v", "prior_cost_d", "prior_cost_v", T, "wk7")
                allc = sel(D, city).merge(sel(d, city), on=KEY, suffixes=("_d", "_v"))
                r.update(matched_base=len(m), only_default_base=len(sel(B0, city)) - len(m), only_variant_base=len(b) - len(m),
                         contrast_per_cell=cg[0], con_lo=cg[1], con_hi=cg[2], con_p=cg[3],
                         contrast_pp=cp[0], pp_lo=cp[1], pp_hi=cp[2], pp_p=cp[3], pp_wk7_lo=cw[1], pp_wk7_hi=cw[2],
                         cells_both=len(allc), status_changed=int((allc.cat_d != allc.cat_v).sum()),
                         status_changed_share=float((allc.cat_d != allc.cat_v).mean()) if len(allc) else np.nan,
                         prior_cost_mismatch_share=float((~np.isclose(allc.prior_cost_d, allc.prior_cost_v, rtol=1e-9)).mean()) if len(allc) else np.nan)
            rows.append(r)
    R = pd.DataFrame(rows)
    pooled = R[(R.city == "Pooled") & (R.variant != "default")]
    R["holm_pp_pooled"] = np.nan
    if len(pooled):
        R.loc[pooled.index, "holm_pp_pooled"] = holm(pooled.pp_p.values)
    R.to_csv(R6 / "r6_a_sensitivity.csv", index=False)
    for _, r in R.iterrows():
        d = {"variant": r.variant, "city": r.city, "base cells": int(r.base_cells), "gain/cell [CI]": fc((r.gain_per_cell, r.gpc_lo, r.gpc_hi)),
             "% prior [CI day]": fc((r.pct_of_prior, r.pct_lo, r.pct_hi)), "wk7 CI": f"[{r.pct_wk7_lo:.3f}, {r.pct_wk7_hi:.3f}]",
             "cert/searched/skipped %": f"{100*r.share_certified:.1f}/{100*r.share_searched:.1f}/{100*r.share_skipped:.1f}"}
        if r.variant != "default":
            d.update({"matched base": int(r.matched_base), "contrast gain/cell [CI]": fc((r.contrast_per_cell, r.con_lo, r.con_hi)),
                      "contrast pp [CI]": fc((r.contrast_pp, r.pp_lo, r.pp_hi)), "p": f(r.pp_p, 4),
                      "wk7 pp CI": f"[{r.pp_wk7_lo:.3f}, {r.pp_wk7_hi:.3f}]",
                      "status changed (n, %)": f"{int(r.status_changed)} ({100*r.status_changed_share:.1f}%)"})
            if r.city == "Pooled":
                d["Holm p (pooled)"] = f(r.holm_pp_pooled, 4)
        disp.append(d)
    out.append("Per variant and city: gain per base cell (cost units; never-change = 0) and % of prior cost, day-cluster CI (10,000 resamples, seed 0), "
               "wk7 = 7-day block CI of the % statistic.  Contrast = variant minus default on cells that are base in both (join on KEY), in cost units "
               "per matched cell and in percentage points of prior cost (each cell's own prior cost; cost-scale variants change prior cost by design); "
               "status changed = cells present in both files whose certified/searched/skipped status differs.\n")
    out.append(md(pd.DataFrame(disp).fillna("")) + "\n")
    # one combined pooled table
    P = R[R.city == "Pooled"]
    for _, r in P.iterrows():
        d = {"variant": r.variant, "changed input": "default" if r.variant == "default" else DESC[r.variant],
             "run": "r3" if r.variant == "default" else ("r5" if r.variant in VARS5 else "r6"), "base cells": int(r.base_cells),
             "gain/cell [day CI]": fc((r.gain_per_cell, r.gpc_lo, r.gpc_hi), 2),
             "% prior [day CI]": fc((r.pct_of_prior, r.pct_lo, r.pct_hi), 2), "wk7 CI": f"[{r.pct_wk7_lo:.2f}, {r.pct_wk7_hi:.2f}]"}
        if r.variant != "default":
            d.update({"contrast pp vs default [CI]": fc((r.contrast_pp, r.pp_lo, r.pp_hi), 2), "p": f(r.pp_p, 4), "Holm p": f(r.holm_pp_pooled, 4),
                      "status changed %": f"{100*r.status_changed_share:.1f}"})
        pcm.append(d)
    comb = pd.DataFrame(pcm)
    comb.to_csv(R6 / "r6_a_pooled_all_variants.csv", index=False)
    out.append("### A-pooled. All sensitivity variants, pooled over cities (one table)\n")
    out.append(md(comb.fillna("")) + "\n")
    if skipped:
        out.append(f"Not in the table because incomplete: {', '.join(skipped)}.\n")
    NOTES.append(("skipped R6 variants", [v for v in VARS6 if v in skipped]))
    NOTES.append(("skipped R5 variants", [v for v in VARS5 if v in skipped]))
    cmx = R[(R.variant != "default") & (R.city == "Pooled")][["variant", "prior_cost_mismatch_share"]]
    out.append("Share of matched cells whose prior cost differs from the default (expected 0 unless the variant changes cost inputs): " +
               "; ".join(f"{r.variant} {100*r.prior_cost_mismatch_share:.1f}%" for _, r in cmx.iterrows()) + ".\n")


# =============================================================== B. splits
def grp_stat(b, mk, g, T, method="day"):
    """per-cell and % statistics for rows of b with mask mk (array)."""
    s = b[mk]
    return per_cell(s, g, T, method), pct(s, g, T, method), pct(s, g, T, "wk7")


def contrast(b, ma, mb, T, method="day"):
    """level b minus level a: per cell and pp, joint day resampling."""
    cols = [b.g_searched.values * ma, ma * 1.0, b.prior_cost.values * ma, b.g_searched.values * mb, mb * 1.0, b.prior_cost.values * mb]
    cell = boot(b.didx.values, T, cols, lambda ga, ca, pa, gb, cb, pb: gb / cb - ga / ca, method)
    pp = boot(b.didx.values, T, cols, lambda ga, ca, pa, gb, cb, pb: 100 * (gb / pb - ga / pa), method)
    ppw = boot(b.didx.values, T, cols, lambda ga, ca, pa, gb, cb, pb: 100 * (gb / pb - ga / pa), "wk7")
    return cell, pp, ppw


def interaction(b, m00, m10, m01, m11, T, method="day"):
    """(effect of factor 2 at factor1=1) - (effect at factor1=0): cells m_{f1 f2}, per cell and pp."""
    ms = [m00, m10, m01, m11]
    cols = []
    for m in ms:
        cols += [b.g_searched.values * m, m * 1.0, b.prior_cost.values * m]
    def pc(*a):
        x = [a[3 * i] / a[3 * i + 1] for i in range(4)]
        return (x[3] - x[2]) - (x[1] - x[0])
    def pp(*a):
        x = [100 * a[3 * i] / a[3 * i + 2] for i in range(4)]
        return (x[3] - x[2]) - (x[1] - x[0])
    return boot(b.didx.values, T, cols, pc, method), boot(b.didx.values, T, cols, pp, method)


def sec_b(D, T, out):
    out.append("\n## B. Splits of the default headline by fleet size and window design (M2, no rerun)\n")
    out.append("Design columns of the cell files (run_r2_snapshots.py): `standbys` = number of standby vehicles in the fleet (2 or 4; the same snapshot appears "
               "once per value); `strict_open` = whether pickup opening windows are enforced: 0 = closing deadline only (a pickup can be served any time "
               "from planning: `opening = planning`), 1 = both opening and closing windows (`opening = job.opened`; menus are built with `strict_open` in "
               "`reorder_menu_idx`).  Statistics on base cells of the default run (H = 20, p50); contrasts use the same day resampling for both levels "
               "(no matching of cells is needed or used; level 2 minus level 1).\n")
    Bv = D[D.base].reset_index(drop=True)
    rows, disp, crow = [], [], []
    splits = {"standbys": [("2", Bv.standbys == 2), ("4", Bv.standbys == 4)],
              "strict_open": [("0 (closing only)", Bv.strict_open == 0), ("1 (opening+closing)", Bv.strict_open == 1)]}
    for s2 in (2, 4):
        for s1 in (0, 1):
            pass
    cells2x2 = [(f"standbys={s} x strict_open={o}", (Bv.standbys == s) & (Bv.strict_open == o)) for s in (2, 4) for o in (0, 1)]
    for fam, levels in list(splits.items()) + [("2x2", cells2x2)]:
        for city in CITIES:
            cm = (Bv.city == city).values if city != "Pooled" else np.ones(len(Bv), bool)
            for lab, mk in levels:
                mk = np.asarray(mk) & cm
                b = Bv[mk]
                if not len(b):
                    continue
                gp, pp, pw = per_cell(b, "g_searched", T), pct(b, "g_searched", T), pct(b, "g_searched", T, "wk7")
                rows.append({"split": fam, "level": lab, "city": city, "base_cells": len(b), "gain_per_cell": gp[0], "gpc_lo": gp[1], "gpc_hi": gp[2],
                             "pct_of_prior": pp[0], "pct_lo": pp[1], "pct_hi": pp[2], "pct_wk7_lo": pw[1], "pct_wk7_hi": pw[2],
                             "share_certified": (b.cat == "certified").mean(), "share_skipped": (b.cat == "skipped").mean()})
                disp.append({"split": fam, "level": lab, "city": city, "base cells": len(b), "gain/cell [CI]": fc(gp), "% prior [CI day]": fc(pp, 2),
                             "wk7 CI": f"[{pw[1]:.2f}, {pw[2]:.2f}]"})
            def one(famlab, la, lb, ma, mb):
                ma, mb = np.asarray(ma) & cm, np.asarray(mb) & cm
                if ma.sum() == 0 or mb.sum() == 0:
                    return
                c, p, w = contrast(Bv, ma, mb, T)
                crow.append({"split": famlab, "contrast": f"{lb} minus {la}", "city": city, "cells_a": int(ma.sum()), "cells_b": int(mb.sum()),
                             "per_cell": c[0], "pc_lo": c[1], "pc_hi": c[2], "pc_p": c[3], "pp": p[0], "pp_lo": p[1], "pp_hi": p[2], "pp_p": p[3],
                             "pp_wk7_lo": w[1], "pp_wk7_hi": w[2]})
            if fam != "standbys":
                continue
            one("standbys", "2", "4", Bv.standbys == 2, Bv.standbys == 4)
            one("strict_open", "0", "1", Bv.strict_open == 0, Bv.strict_open == 1)
            for o in (0, 1):
                one(f"standbys given strict_open={o}", "2", "4", (Bv.standbys == 2) & (Bv.strict_open == o), (Bv.standbys == 4) & (Bv.strict_open == o))
            for s in (2, 4):
                one(f"strict_open given standbys={s}", "0", "1", (Bv.standbys == s) & (Bv.strict_open == 0), (Bv.standbys == s) & (Bv.strict_open == 1))
            # interaction
            m = [np.asarray((Bv.standbys == s) & (Bv.strict_open == o)) & cm for s in (2, 4) for o in (0, 1)]
            # order: (s2,o0),(s2,o1),(s4,o0),(s4,o1); interaction = [(s4,o1)-(s4,o0)] - [(s2,o1)-(s2,o0)]
            if all(x.sum() for x in m):
                ic, ip = interaction(Bv, m[0], m[1], m[2], m[3], T)
                crow.append({"split": "interaction", "contrast": "(strict 1-0 at standbys 4) minus (strict 1-0 at standbys 2)", "city": city,
                             "cells_a": int(m[0].sum()), "cells_b": int(m[3].sum()), "per_cell": ic[0], "pc_lo": ic[1], "pc_hi": ic[2], "pc_p": ic[3],
                             "pp": ip[0], "pp_lo": ip[1], "pp_hi": ip[2], "pp_p": ip[3]})
    Rs, Rc = pd.DataFrame(rows), pd.DataFrame(crow)
    Rs.to_csv(R6 / "r6_b_splits.csv", index=False)
    Rc.to_csv(R6 / "r6_b_contrasts.csv", index=False)
    out.append("### B1. Gain by level (gain per base cell, % of prior cost; day-cluster CI, wk7 = 7-day-block CI of the %)\n")
    out.append(md(pd.DataFrame(disp)) + "\n")
    out.append("### B2. Contrasts between levels (level 2 minus level 1; per matched-free base cell in cost units and in pp of prior cost)\n")
    cd = [{"split": r.split, "contrast": r.contrast, "city": r.city, "cells a/b": f"{r.cells_a}/{r.cells_b}",
           "per cell [CI]": fc((r.per_cell, r.pc_lo, r.pc_hi)), "p": f(r.pc_p, 4), "pp [CI]": fc((r.pp, r.pp_lo, r.pp_hi)), "p ": f(r.pp_p, 4),
           "wk7 pp CI": "" if pd.isna(r.get("pp_wk7_lo", np.nan)) else f"[{r.pp_wk7_lo:.3f}, {r.pp_wk7_hi:.3f}]"} for _, r in Rc.iterrows()]
    out.append(md(pd.DataFrame(cd)) + "\n")
    pc = Rc[(Rc.city == "Pooled") & (Rc.split.isin(["standbys", "strict_open"]))]
    NOTES.append(("B pooled contrasts", [(r.split, r.pp_p) for _, r in pc.iterrows()]))


# =============================================================== C. operating curve
BINS = [("certified (bound 0)", None, None), ("(0, 1]", TOL, 1), ("(1, 2]", 1, 2), ("(2, 5]", 2, 5), ("(5, 10]", 5, 10), (">10", 10, 1e18)]


def bin_of(d):
    lab = np.full(len(d), "", dtype=object)
    cb = d.combined_bound.values
    cert = (d.exact_status == "certified").values
    lab[cert] = BINS[0][0]
    for name, lo, hi in BINS[1:]:
        lab[(~cert) & (cb > lo) & (cb <= hi)] = name
    lab[(~cert) & (lab == "")] = "uncertified, bound 0"
    return lab


def sec_c(D, T, dates, out):
    out.append("\n## C. Operating curve with uncertainty (S2)\n")
    N = D[D.base & (D.cat != "skipped")].copy()
    N["bin"] = bin_of(N)
    N["g"] = N.g_searched
    out.append(f"Non-skipped base cells (certified + searched, exact search ran): {len(N)} (skipped base cells excluded: {int((D.base & (D.cat=='skipped')).sum())}). "
               f"Bin of a searched cell = combined_bound; 'certified' = exact_status certified (bound 0). Cells with `uncertified, bound 0`: "
               f"{int((N.bin == 'uncertified, bound 0').sum())}.\n")
    order = [b[0] for b in BINS] + ["uncertified, bound 0"]
    # C1 pooled and per-city operating curve
    rows, disp = [], []
    for city in CITIES:
        s = sel(N, city)
        for lab in order:
            b = s[s.bin == lab]
            if not len(b):
                continue
            g = per_cell(b, "g", T)
            ch = changed_mask(b)
            rows.append({"city": city, "bin": lab, "cells": len(b), "mean_gain": g[0], "lo": g[1], "hi": g[2], "mean_bound": b.combined_bound.mean(),
                         "share_changed": float(ch.mean()), "share_changed_gain_negative": float((b.g[ch] < -TOL).mean()) if ch.any() else np.nan})
    OC = pd.DataFrame(rows)
    OC.to_csv(R6 / "r6_c_operating_curve.csv", index=False)
    disp = [{"city": r.city, "bin": r.bin, "cells": int(r.cells), "mean gain [day CI]": fc((r.mean_gain, r.lo, r.hi)), "mean bound": f(r.mean_bound, 2),
             "changed share": f(r.share_changed, 2), "changed with loss": f(r.share_changed_gain_negative, 2)} for _, r in OC.iterrows()]
    out.append("### C1. Realised gain per non-skipped base cell by combined-bound bin (unchanged = 0; day-cluster CI, 10,000 resamples)\n")
    out.append(md(pd.DataFrame(disp)) + "\n")
    # split sample
    first, last = np.arange(0, 55), np.arange(55, T)
    out.append(f"### C2. Split-sample: first {len(first)} days ({dates[0]}..{dates[54]}) vs last {T-55} days ({dates[55]}..{dates[-1]}), chronological; nothing fitted\n")
    rows = []
    for per, days in (("first 55", first), ("last 37", last)):
        s = N[N.didx.isin(days)]
        for lab in order:
            b = s[s.bin == lab]
            if not len(b):
                continue
            g = per_cell(b, "g", T, subset=days)
            rows.append({"period": per, "bin": lab, "cells": len(b), "mean_gain": g[0], "lo": g[1], "hi": g[2], "mean_bound": b.combined_bound.mean(),
                         "share_changed": float(changed_mask(b).mean())})
    SS = pd.DataFrame(rows)
    SS.to_csv(R6 / "r6_c_split_sample.csv", index=False)
    out.append(md(pd.DataFrame([{"period": r.period, "bin": r.bin, "cells": int(r.cells), "mean gain [CI within period]": fc((r.mean_gain, r.lo, r.hi)),
                                 "mean bound": f(r.mean_bound, 2), "changed share": f(r.share_changed, 2)} for _, r in SS.iterrows()])) + "\n")
    # Spearman on changed cells
    rng = np.random.default_rng(0)
    sp = []
    for per, days in (("first 55", first), ("last 37", last), ("all 92", np.arange(T))):
        s = N[N.didx.isin(days) & changed_mask(N)]
        x, y, di = s.combined_bound.values, s.g.values, s.didx.values
        rho = float(np.corrcoef(rankdata(x), rankdata(y))[0, 1]) if len(s) > 2 else np.nan
        byday = {d: np.where(di == d)[0] for d in days}
        reps = []
        for _ in range(2000):
            pick = rng.choice(days, len(days))
            ix = np.concatenate([byday[d] for d in pick])
            if len(ix) > 2 and np.ptp(x[ix]) > 0 and np.ptp(y[ix]) > 0:
                reps.append(np.corrcoef(rankdata(x[ix]), rankdata(y[ix]))[0, 1])
        lo, hi = np.percentile(reps, [2.5, 97.5])
        sp.append({"period": per, "changed_cells": len(s), "spearman": rho, "lo": lo, "hi": hi, "p": boot_p(np.array(reps))})
    SP = pd.DataFrame(sp)
    SP.to_csv(R6 / "r6_c_spearman.csv", index=False)
    out.append("Spearman correlation between combined_bound and realised gain on changed cells (changed_mask), day-cluster bootstrap (2,000 resamples, seed 0, within period):\n")
    out.append(md(SP.assign(**{"rho [CI]": SP.apply(lambda r: fc((r.spearman, r.lo, r.hi), 3), axis=1)})[["period", "changed_cells", "rho [CI]", "p"]]) + "\n")
    # rule
    out.append("### C3. Rule 'change only if bound > b' (b in {0, 1, 2, 5}) vs always-change (= b 0), chosen on the first 55 days\n")
    bs = [0, 1, 2, 5]
    def rule_gain(d, b):
        return np.where(d.combined_bound.values > b, d.g.values, 0.0)
    rows = []
    for b in bs:
        N[f"r{b}"] = rule_gain(N, b)
    for per, days in (("first 55", first), ("last 37", last)):
        s = N[N.didx.isin(days)]
        for b in bs:
            a = per_cell(s, f"r{b}", T, subset=days)
            row = {"period": per, "b": b, "cells": len(s), "mean_gain": a[0], "lo": a[1], "hi": a[2], "share_changed": float(((s[f"r{b}"] != 0)).mean())}
            if b != 0:
                c = boot(s.didx.values, T, [s[f"r{b}"].values - s["r0"].values, np.ones(len(s))], lambda x, n: x / n, "day", days)
                row.update({"minus_always": c[0], "con_lo": c[1], "con_hi": c[2], "con_p": c[3]})
            rows.append(row)
    RL = pd.DataFrame(rows)
    # choice on first 55
    f55 = RL[RL.period == "first 55"]
    bstar = int(f55.loc[f55.mean_gain.idxmax(), "b"])
    RL["chosen_on_first55"] = RL.b == bstar
    RL.to_csv(R6 / "r6_c_rule.csv", index=False)
    out.append(md(pd.DataFrame([{"period": r.period, "b": r.b, "cells": int(r.cells), "mean gain [CI within period]": fc((r.mean_gain, r.lo, r.hi)),
                                 "changed share": f(r.share_changed, 2),
                                 "rule minus always [CI]": "" if pd.isna(r.get("minus_always", np.nan)) else fc((r.minus_always, r.con_lo, r.con_hi)),
                                 "p": "" if pd.isna(r.get("con_p", np.nan)) else f(r.con_p, 4), "chosen on first 55": "yes" if r.chosen_on_first55 else ""}
                                for _, r in RL.iterrows()])) + "\n")
    l37 = RL[(RL.period == "last 37") & (RL.b == bstar)].iloc[0]
    if bstar == 0:
        out.append(f"b chosen on the first 55 days: **{bstar}** (always-change maximised the mean gain there), so the pre-specified rule equals always-change "
                   "and its out-of-sample contrast is identically 0; the b > 0 rows above are reported for transparency.\n")
    else:
        out.append(f"b chosen on the first 55 days: **{bstar}**.  Out of sample (last 37 days): rule minus always-change = {fc((l37.minus_always, l37.con_lo, l37.con_hi))} "
                   f"per non-skipped base cell, p = {l37.con_p:.4f}.\n")
    NOTES.append(("C chosen b", bstar))


# =============================================================== D. pipelines
def sec_d(D, S, C, T, out):
    out.append("\n## D. Time budget of pipelines (M1)\n")
    keys = KEY
    S2 = S[keys + ["screen_seconds", "sk_lp_seconds", "sk_lp_holdout_gain", "graph_product"]]
    C2 = C[keys + ["screen_seconds", "cert_exact_seconds", "graph_product"]]
    X = D[keys + ["cat", "base", "g_searched", "prior_cost", "exact_seconds", "didx", "exact_status"]].merge(
        pd.concat([S2, C2], ignore_index=True), on=keys, how="left", validate="one_to_one")
    miss = int(X.screen_seconds.isna().sum())
    nan_lp = int((X.cat.isin(["searched", "skipped"]) & X.sk_lp_holdout_gain.isna()).sum())
    out.append(f"Cells (all rows of the default run, base or not): {len(X)}; without a screen time (neither skm nor cert row): {miss} (cat 'other': {int((X.cat=='other').sum())}).  "
               f"Uncertified cells with missing LP gain: {nan_lp} (treated as 0).  Per-cell times are summed over all cells, as the paper's 34,608 s.  "
               "`graph_product` is assumed negligible to compute (not timed); `exact_seconds` is the default file's wall time of the exact search "
               "(searched cells), `cert_exact_seconds` the wall time of the exact search on certified cells (2 s budget).\n")
    unc = X.cat.isin(["searched", "skipped"])
    big = X.graph_product > MAX_PRODUCT
    out.append(f"Sanity: skipped cells with graph_product <= {MAX_PRODUCT}: {int(((X.cat=='skipped') & ~big).sum())}; searched/certified cells with graph_product > {MAX_PRODUCT}: "
               f"{int(((X.cat.isin(['searched','certified'])) & big).sum())}; certified cells with graph_product > {MAX_PRODUCT}: {int(((X.cat=='certified') & big).sum())}.\n")
    X["exact_t"] = np.where(X.cat == "searched", X.exact_seconds.fillna(0), 0.0)
    X["lp_t"] = X.sk_lp_seconds.fillna(0)
    med_lp = float(X.sk_lp_seconds.median())
    X["lp_all_t"] = np.where(unc, X.lp_t, med_lp)  # certified cells: not measured, imputed with the median LP time
    X["lp_g"] = X.sk_lp_holdout_gain.fillna(0.0)
    scr = X.screen_seconds.fillna(0.0)
    cert_ex = np.where(X.cat == "certified", X.cert_exact_seconds.fillna(0), 0.0)
    searchable = ~big
    P = {}
    P["(0) exact search wherever graph_product <= 16384, no screen"] = (np.where(searchable, np.where(X.cat == "certified", cert_ex, X.exact_t), 0.0), X.g_searched.values)
    P["(i) screen all, exact search where graph_product <= 16384 (paper)"] = (scr + X.exact_t, X.g_searched.values)
    P["(ii) tiered: LP direct if graph_product > 16384, else screen + exact"] = (
        np.where(big, X.lp_t, scr + X.exact_t), np.where(big, X.lp_g, X.g_searched.values))
    P["(v) exact search where graph_product <= 16384, LP where larger, no screen"] = (
        np.where(big, X.lp_t, np.where(X.cat == "certified", cert_ex, X.exact_t)), np.where(big, X.lp_g, X.g_searched.values))
    P["(iii) screen all, LP on every uncertified cell, no exact search"] = (scr + np.where(unc, X.lp_t, 0.0), np.where(unc, X.lp_g, 0.0))
    P["(iv) LP on all cells, no screen (certified cells: time imputed, gain assumed 0)"] = (X.lp_all_t.values, np.where(unc, X.lp_g, 0.0))
    rows = []
    for name, (t, g) in P.items():
        X["_t"], X["_g"] = np.asarray(t, float), np.asarray(g, float)
        b = X[X.base]
        gp, pp, pw = per_cell(b, "_g", T), pct(b, "_g", T), pct(b, "_g", T, "wk7")
        rows.append({"pipeline": name, "total_seconds": X._t.sum(), "median_s_per_cell": X._t.median(), "p90_s_per_cell": X._t.quantile(.9),
                     "gain_per_base_cell": gp[0], "gpc_lo": gp[1], "gpc_hi": gp[2], "pct_of_prior": pp[0], "pct_lo": pp[1], "pct_hi": pp[2],
                     "pct_wk7_lo": pw[1], "pct_wk7_hi": pw[2]})
    PD = pd.DataFrame(rows)
    PD.to_csv(R6 / "r6_d_pipelines.csv", index=False)
    out.append("### D1. Pipelines: time and realised pooled gain (gain: g_searched for exact-search cells, sk_lp_holdout_gain for LP cells, 0 for certified; per base cell, day-cluster CI)\n")
    out.append(md(pd.DataFrame([{"pipeline": r.pipeline, "total s": f"{r.total_seconds:.0f}", "median s/cell": f"{r.median_s_per_cell:.4f}", "p90 s/cell": f"{r.p90_s_per_cell:.3f}",
                                 "gain/base cell [CI]": fc((r.gain_per_base_cell, r.gpc_lo, r.gpc_hi)), "% prior [day CI]": fc((r.pct_of_prior, r.pct_lo, r.pct_hi), 2),
                                 "wk7 CI": f"[{r.pct_wk7_lo:.2f}, {r.pct_wk7_hi:.2f}]"} for _, r in PD.iterrows()])) + "\n")
    out.append(f"Components (seconds): screen on all cells {scr.sum():.0f} (certified {scr[X.cat=='certified'].sum():.0f}, searched {scr[X.cat=='searched'].sum():.0f}, "
               f"skipped {scr[X.cat=='skipped'].sum():.0f}); exact search on searched cells {X.exact_t.sum():.0f}; exact search that would have run on certified cells "
               f"{cert_ex.sum():.0f}; LP on uncertified cells {X.lp_t.sum():.0f} (median {med_lp:.4f} s per cell, used to impute certified cells in (iv): {(~unc).sum()*med_lp:.0f} s).\n")
    # deciles
    X["gp_dec"] = pd.qcut(X.graph_product.rank(method="first"), 10, labels=False) + 1
    rows = []
    for k, g in X.groupby("gp_dec"):
        rows.append({"decile": int(k), "gp_min": g.graph_product.min(), "gp_max": g.graph_product.max(), "cells": len(g),
                     "share_certified": float((g.cat == "certified").mean()), "share_skipped": float((g.cat == "skipped").mean()),
                     "screen_median_s": g.screen_seconds.median(), "screen_p90_s": g.screen_seconds.quantile(.9), "screen_total_s": g.screen_seconds.sum(),
                     "exact_total_s": g.exact_t.sum(), "lp_total_s": g.lp_t.sum()})
    DC = pd.DataFrame(rows)
    DC.to_csv(R6 / "r6_d_screen_by_decile.csv", index=False)
    out.append("### D2. screen_seconds by graph_product decile (deciles of rank, all cells)\n")
    out.append(md(DC, 4) + "\n")
    NOTES.append(("D", PD[["pipeline", "total_seconds"]].values.tolist()))


# =============================================================== sanity / main
def sec_sanity(D, S, C, out):
    cols = ["prior_cost", "multioption", "routes", "combined_bound", "components", "prior_plan", "capacity"]
    rows = []
    for lab, X, want in (("skm", S, {"searched", "skipped"}), ("cert", C, {"certified"})):
        m = X.merge(D[KEY + cols + ["cat"]], on=KEY, how="left", suffixes=("", "_d"), indicator=True)
        mt = m[m._merge == "both"]
        r = {"file": lab, "rows": len(X), "matched_to_default": len(mt), "unmatched": int((m._merge != "both").sum()),
             "dup_keys": int(X.duplicated(KEY).sum()), "default_status_not_expected": int((~mt.cat.isin(want)).sum())}
        for c in cols:
            a, b = mt[c], mt[c + "_d"]
            bad = (a.astype(str) != b.astype(str)) if c == "prior_plan" else ~np.isclose(a.astype(float), b.astype(float), rtol=1e-9, atol=1e-9, equal_nan=True)
            r[f"mismatch_{c}"] = int(bad.sum())
        rows.append(r)
    out.append("\n## Sanity: skm / cert rows vs default file (join on KEY)\n")
    out.append(md(pd.DataFrame(rows), 3) + "\n")
    both = len(set(map(tuple, S[KEY].values)) & set(map(tuple, C[KEY].values)))
    out.append(f"Default rows {len(D)} (duplicate KEYs: {int(D.duplicated(KEY).sum())}); rows in both skm and cert: {both}; "
               f"default uncertified without skm row: {int(len(set(map(tuple, D[D.cat.isin(['searched','skipped'])][KEY].values)) - set(map(tuple, S[KEY].values))))}; "
               f"default certified without cert row: {int(len(set(map(tuple, D[D.cat == 'certified'][KEY].values)) - set(map(tuple, C[KEY].values))))}.\n")


def main():
    R6.mkdir(parents=True, exist_ok=True)
    dfl = B5.done_files(E3, "h20")
    D0 = B5.load(dfl)
    dates = sorted(set(D0.date))
    dpos = {d: i for i, d in enumerate(dates)}
    T = len(dates)
    D = B5.prep(D0, dpos)
    S = B5.load(B5.done_files(E5, "h20skm"))
    C = B5.load(B5.done_files(E5, "h20cert"))
    for X in (S, C):
        X["didx"] = X.date.map(dpos).astype(int)
    out = ["# R6 tables: sensitivity (M2), splits by design (M2), operating curve (S2), pipeline time budget (M1)\n",
           f"Default run: {len(dfl)} files done, {len(D)} rows, {int(D.base.sum())} base cells, {T} days ({dates[0]}..{dates[-1]}).  "
           f"skm: {len(S)} rows; cert: {len(C)} rows.  Bootstrap: 10,000 resamples, seed 0, day-cluster unless stated.\n"]
    sec_sanity(D, S, C, out)
    sec_a(D, dpos, T, out)
    sec_b(D, T, out)
    sec_c(D, T, dates, out)
    sec_d(D, S, C, T, out)
    (R6 / "r6_tables.md").write_text("\n".join(out))
    print("\n".join(out))
    print("NOTES", NOTES)


if __name__ == "__main__":
    main()
