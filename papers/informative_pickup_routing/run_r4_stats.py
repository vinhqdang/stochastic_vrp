"""R4 aggregation: answers the round-4 internal review (reviews/internal_review_round4_2026-12-09.md, N1-N7).

Reads manuscript_results/r3/e4/<variant>_<city>_<i>.csv; writes manuscript_results/r4/r4_tables.md and r4*.csv.
Statistics are those of run_r3_stats / run_r2_stats (imported): day-cluster bootstrap over snapshot dates (2000 resamples,
seed 0), cell KEY, gain per base cell with never-change = 0, ratio of sums as % of prior cost, Holm.

Capacity family at H = 20: variants h20p30 / h20p40 / h20p75 / h20p90 / h20unc hold the even-index days (day step 2); the
odd-index days are in h20p30o / h20p40o / h20p75o / h20p90o / h20unco, written by a background run.  A file counts only when
its <file>.done marker exists, so the script can be re-run while that run is in progress (coverage is reported).  h20 (p50)
covers all days.

  python run_r4_stats.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import run_r2_stats as S2
import run_r3_stats as S3
from run_r2_stats import KEY, NAMES, TOL, attach, changed_mask, groups, md
from run_r3_stats import boot_p, boot_samples, boot_samples as _bs, ci, holm, level_row, paired, per_cell, restrict

HERE = Path(__file__).resolve().parent
R4 = HERE / "manuscript_results" / "r4"
E4 = S3.R3E4
LEVELS = ("p30", "p40", "p50", "p75", "p90", "uncap")
EVEN = {"p30": "h20p30", "p40": "h20p40", "p75": "h20p75", "p90": "h20p90", "uncap": "h20unc"}
ODD = {"p30": "h20p30o", "p40": "h20p40o", "p75": "h20p75o", "p90": "h20p90o", "uncap": "h20unco"}


# ------------------------------------------------------------------ loading
def load_done(prefix):
    """Like run_r2_stats.load but only files with a .done marker; returns (frame, n_files_done)."""
    parts, n = [], 0
    for c, name in NAMES.items():
        fs = [f for f in sorted(E4.glob(f"{prefix}_{c}_*.csv")) if f.stat().st_size > 0 and f.with_name(f.name + ".done").exists()]
        if not fs:
            continue
        n += len(fs)
        d = pd.concat([pd.read_csv(f, on_bad_lines="skip") for f in fs])
        d["city"] = name
        d["region"] = d["region"].astype(str)
        parts.append(d.drop_duplicates(KEY))
    return (pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()), n


def build():
    """Level -> (frame with gains attached, info dict).  p50 = h20 (all days); other levels = even + odd done files."""
    fr, info = {}, {}
    h20, n = load_done("h20")
    fr["p50"] = attach(h20)
    info["p50"] = {"even_files": n, "odd_files": 0}
    for lv in EVEN:
        e, ne = load_done(EVEN[lv])
        o, no = load_done(ODD[lv])
        d = pd.concat([x for x in (e, o) if len(x)], ignore_index=True)
        if len(d):
            d = d.drop_duplicates(KEY)
            d = attach(d)
        fr[lv] = d
        info[lv] = {"even_files": ne, "odd_files": no}
    return fr, info


def even_dates(fr):
    """Even-index days: dates of the even-day variants (all of them agree); fall back to parity of the p50 date list."""
    ds = sorted(set(fr["p50"].date))
    ev = set()
    for lv in EVEN:
        e, _ = load_done(EVEN[lv])
        if len(e):
            ev |= set(e.date)
    par = set(ds[0::2])
    return ev if ev else par, ev == par if ev else None


# ------------------------------------------------------------------ R4-a
def sec_a(fr, info, out):
    ev, parity_ok = even_dates(fr)
    out.append("\n## R4-a (N1): H = 20 capacity family on all days (even + odd files)\n")
    out.append(f"Even-index days from the even-day variant files: {len(ev)}; they coincide with positions 0,2,4,... of the sorted p50 date list: "
               f"{parity_ok}.\n")
    cov = []
    for lv in LEVELS:
        d = fr.get(lv)
        if lv == "uncap" and (d is None or not len(d)):
            pass
        if d is None or not len(d):
            cov.append({"level": lv, "even_files_done": info[lv]["even_files"], "odd_files_done": info[lv]["odd_files"], "days": 0,
                        "days_even": 0, "days_odd": 0, "base_cells": 0, "cities_odd": ""})
            continue
        dd = set(d.date)
        odd_cities = sorted(set(d[~d.date.isin(ev)].city))
        cov.append({"level": lv, "even_files_done": info[lv]["even_files"], "odd_files_done": info[lv]["odd_files"], "days": len(dd),
                    "days_even": len(dd & ev), "days_odd": len(dd - ev), "base_cells": int(d.base.sum()),
                    "cities_odd": ",".join(odd_cities) if lv != "p50" else "all (h20 covers all days)"})
    C = pd.DataFrame(cov)
    C.to_csv(R4 / "r4a_coverage.csv", index=False)
    out += ["Coverage per level (12 files per even/odd variant expected; only .done files count; p50 = h20 = all days):\n", md(C)]
    avail = {lv: d for lv, d in fr.items() if len(d) and lv in LEVELS}
    out.append(f"\nLevels present: {', '.join(l for l in LEVELS if l in avail)}; "
               f"missing: {', '.join(l for l in LEVELS if l not in avail) or 'none'}.\n")
    # --- p50 even vs odd (day split)
    h = fr["p50"]
    rows = []
    for lab, sel in (("even days", h.date.isin(ev)), ("odd days", ~h.date.isin(ev)), ("all days", h.date.notna())):
        pc = per_cell(h[sel])
        pc.insert(0, "days", lab)
        pc.insert(1, "n_days", int(h[sel].date.nunique()))
        rows.append(pc)
    Sp = pd.concat(rows)
    Sp.to_csv(R4 / "r4a_p50_day_split.csv", index=False)
    out += ["\n### p50 (h20) split by day parity: gain per base cell, each half with its own day-cluster CI (no pairing between halves)\n",
            md(Sp[["days", "n_days", "city", "base_cells", "gain_per_base_cell", "lo", "hi", "ratio_of_sums_%", "ros_lo", "ros_hi", "p_two_sided"]])]
    be, bo = h[h.base & h.date.isin(ev)], h[h.base & ~h.date.isin(ev)]
    if len(be) and len(bo):
        pe, re_ = boot_samples(be.date.values, be.g_searched.fillna(0).values, seed=0)
        po, ro = boot_samples(bo.date.values, bo.g_searched.fillna(0).values, seed=1)
        diff = re_ - ro
        lo, hi = ci(diff)
        out.append(f"\nPooled even minus odd (independent bootstraps of the two halves): {pe - po:.3f} [{lo:.3f}, {hi:.3f}] "
                   f"(even {pe:.3f}, odd {po:.3f}); two-sided bootstrap p = {boot_p(diff):.3f}.\n")
    if len(avail) < 2:
        out.append("\nFewer than two capacity levels present: no family tables.\n")
        return
    levels = [lv for lv in LEVELS if lv in avail]
    common = restrict([avail[lv] for lv in levels])
    avail = dict(zip(levels, common))
    out.append(f"\nCommon cells across present levels: {len(next(iter(avail.values())))} rows; days {next(iter(avail.values())).date.nunique()}.\n")
    L = pd.DataFrame([level_row(lv, avail[lv], {"days": int(avail[lv].date.nunique())}) for lv in levels])
    L.to_csv(R4 / "r4a_levels.csv", index=False)
    out += ["\n### per level, common cells (gain per base cell, pooled)\n", md(L)]
    # adjacent contrasts (pooled and per city), Holm across the adjacent pooled contrasts
    rows = []
    for a, b in zip(levels, levels[1:]):
        P = paired(avail[a], avail[b])
        P.insert(0, "contrast", f"{b} minus {a}")
        rows.append(P)
    if rows:
        Cc = pd.concat(rows)
        pool = Cc[Cc.city == "Pooled"].copy()
        pool["holm_p_across_adjacent"] = holm(pool.p.values)
        Cc.to_csv(R4 / "r4a_contrasts_all_cities.csv", index=False)
        pool.to_csv(R4 / "r4a_contrasts.csv", index=False)
        out += [f"\n### adjacent-level paired contrasts, pooled ({len(pool)} adjacent contrasts; unadjusted p and Holm across them)\n",
                md(pool.rename(columns={"p": "p_unadj"}))]
    # common searched
    ok = None
    for lv in levels:
        d = avail[lv]
        s = set(map(tuple, d.loc[d.base & (d.exact_status != "skipped"), KEY].values))
        ok = s if ok is None else ok & s
    rows = [level_row(lv, avail[lv][[tuple(k) in ok for k in avail[lv][KEY].values]], {"days": int(avail[lv].date.nunique())}) for lv in levels]
    Cm = pd.DataFrame(rows)
    Cm.to_csv(R4 / "r4a_common_searched.csv", index=False)
    out += [f"\n### common searched cells (not skipped at any present level; {len(ok)} cells)\n", md(Cm)]
    # per city x level, Holm across cities within a level
    rows = []
    for lv in levels:
        pc = per_cell(avail[lv])
        pc = pc[pc.city != "Pooled"].copy()
        pc["holm_p"] = holm(pc.p_two_sided.values)
        pc.insert(0, "level", lv)
        rows.append(pc)
    Ct = pd.concat(rows)
    Ct.to_csv(R4 / "r4a_city_level.csv", index=False)
    out += ["\n### per city x level (two-sided bootstrap p for gain != 0; Holm across the cities within a level)\n",
            md(Ct[["level", "city", "base_cells", "gain_per_base_cell", "lo", "hi", "ratio_of_sums_%", "p_two_sided", "holm_p"]])]


# ------------------------------------------------------------------ R4-b
def _top_share(v, frac):
    v = np.sort(np.asarray(v, float))[::-1]
    k = max(1, int(np.ceil(frac * len(v))))
    t = v.sum()
    return float(v[:k].sum() / t) if t != 0 else np.nan


def _trim_row(label, b, vals):
    """gain per base cell of `vals` (aligned to frame b) with CI; also % of prior cost."""
    pt, r = boot_samples(b.date.values, vals)
    rs, rr = boot_samples(b.date.values, vals, b.prior_cost.values)
    lo, hi = ci(r)
    rlo, rhi = ci(rr)
    return {"variant": label, "cells": len(b), "gain_per_base_cell": pt, "lo": lo, "hi": hi, "ratio_of_sums_%": 100 * rs,
            "ros_lo": 100 * rlo, "ros_hi": 100 * rhi}


def sec_b(fr, out):
    h = fr["p50"]
    out.append("\n## R4-b (N4): concentration of the H = 20 p50 headline (all days)\n")
    rows, trims = [], []
    for c, g in groups(h):
        ch = g[changed_mask(g)]
        v = ch.holdout_gain.values.astype(float)
        if not len(v):
            continue
        rows.append({"city": c, "changed_cells": len(v), "median": float(np.median(v)), "share_positive": float((v > TOL).mean()),
                     "share_negative": float((v < -TOL).mean()), "net_gain": float(v.sum()),
                     "top1%_share": _top_share(v, .01), "top5%_share": _top_share(v, .05), "top10%_share": _top_share(v, .10),
                     "bottom1%_share": _top_share(-v, .01) * -1 if v.sum() != 0 else np.nan,
                     "bottom5%_share": _top_share(-v, .05) * -1 if v.sum() != 0 else np.nan,
                     "bottom10%_share": _top_share(-v, .10) * -1 if v.sum() != 0 else np.nan})
        b = g[g.base]
        x = b.g_searched.fillna(0).values
        trims.append({"city": c, **_trim_row("full", b, x)})
        for lo_q, hi_q in ((1, 99), (5, 95)):
            lo_v, hi_v = np.percentile(x, [lo_q, hi_q])
            trims.append({"city": c, **_trim_row(f"winsorised {lo_q}/{hi_q} pct", b, np.clip(x, lo_v, hi_v))})
        order = np.argsort(-x, kind="stable")
        for k in (10, 50, 100):
            if len(b) > 2 * k:
                keep_top = np.ones(len(b), bool)
                keep_top[order[:k]] = False
                trims.append({"city": c, **_trim_row(f"drop {k} largest gains", b[keep_top], x[keep_top])})
                keep_bot = np.ones(len(b), bool)
                keep_bot[order[::-1][:k]] = False
                trims.append({"city": c, **_trim_row(f"drop {k} smallest gains (symmetry check)", b[keep_bot], x[keep_bot])})
                keep_both = keep_top & keep_bot
                trims.append({"city": c, **_trim_row(f"drop {k} largest and {k} smallest", b[keep_both], x[keep_both])})
    Cn, Tr = pd.DataFrame(rows), pd.DataFrame(trims)
    Cn.to_csv(R4 / "r4b_concentration.csv", index=False)
    Tr.to_csv(R4 / "r4b_trimmed.csv", index=False)
    out += ["Changed cells (changed_mask): distribution of realised gain; shares of the net gain carried by the top / bottom x% of changed cells "
            "(bottom shares are the (negative) share of net gain carried by the x% most negative cells; shares exceed 1 when the rest nets to a loss):\n",
            md(Cn), "\n### winsorised and trimmed gain per base cell (pooled first; winsorising thresholds from the full sample of per-cell gains, "
            "zeros for unchanged base cells included; day-cluster bootstrap CI)\n", md(Tr[Tr.city == "Pooled"]),
            "\n(per-city rows are in r4b_trimmed.csv)\n"]


# ------------------------------------------------------------------ R4-c
def sec_c(fr, out):
    h = fr["p50"]
    out.append("\n## R4-c (N3): city comparison on searched cells and informativeness\n")
    b = h[h.base]
    ns = b[b.exact_status != "skipped"]
    pc = per_cell(ns)
    pc["holm_p_across_cities"] = np.nan
    mask = pc.city != "Pooled"
    pc.loc[mask, "holm_p_across_cities"] = holm(pc.loc[mask, "p_two_sided"].values)
    pc.to_csv(R4 / "r4c_gain_nonskipped.csv", index=False)
    out += ["Gain per base cell on non-skipped base cells (certified or searched; unchanged = 0; denominator = non-skipped base cells), "
            "Holm across the five cities:\n", md(pc)]
    rows = []
    for c, g in groups(h):
        bb = g[g.base]
        att = bb[bb.exact_status.isin(["exact_complete", "exact_unfinished"])]
        ch = g[changed_mask(g)]
        pt, _ = boot_samples(bb.date.values, bb.g_searched.fillna(0).values)
        row = {"city": c, "base_cells": len(bb), "skip_share": float((bb.exact_status == "skipped").mean()),
               "certified_share": float((bb.exact_status == "certified").mean()),
               "searched_share": float(len(att) / len(bb)),
               "plan_change_share_of_base": len(ch) / len(bb),
               "plan_change_share_of_searched": len(ch) / max(1, len(att)),
               "mean_fitted_regret_changed": float(ch.exact_regret.mean()) if len(ch) else np.nan,
               "mean_fitted_regret_searched": float(att.exact_regret.mean()) if len(att) else np.nan,
               "realised_over_fitted_changed": float(ch.holdout_gain.mean() / ch.exact_regret.mean()) if len(ch) else np.nan,
               "mean_realised_gain_changed": float(ch.holdout_gain.mean()) if len(ch) else np.nan,
               "gain_per_base_cell_all": pt}
        nsg = bb[bb.exact_status != "skipped"]
        row["gain_per_base_cell_nonskipped"] = float(nsg.g_searched.fillna(0).mean()) if len(nsg) else np.nan
        rows.append(row)
    M = pd.DataFrame(rows)
    M.to_csv(R4 / "r4c_city_measures.csv", index=False)
    out += ["\n### per-city skip share and informativeness measures (searched = exact search attempted; changed = changed_mask)\n", md(M)]
    city = M[M.city != "Pooled"].set_index("city")
    rows = []
    for y in ("gain_per_base_cell_all", "gain_per_base_cell_nonskipped"):
        for x in ("skip_share", "mean_fitted_regret_changed", "mean_fitted_regret_searched", "realised_over_fitted_changed",
                  "plan_change_share_of_base", "plan_change_share_of_searched"):
            rows.append({"gain_measure": y, "measure": x, "spearman_rho": float(city[y].corr(city[x], method="spearman")), "n_cities": len(city)})
    R = pd.DataFrame(rows)
    R.to_csv(R4 / "r4c_spearman.csv", index=False)
    out += ["\n### Spearman rank correlation across the cities (descriptive; n = 5, rho can only take multiples of 0.1)\n", md(R)]


# ------------------------------------------------------------------ R4-d
def sec_d(fr, out):
    h = fr["p50"]
    out.append("\n## R4-d (N6): recorded-order comparator\n")
    b = h[h.base & h.rec_cost.notna()]
    rows = []
    for c, g in groups(b):
        kn, ms = g.rec_known.sum(), g.rec_missing.sum()
        strict = g[g.rec_missing == 0]
        rows.append({"city": c, "base_cells": len(g), "multi_option_routes": int(kn + ms), "recorded_first_pickup_in_menu": int(kn),
                     "recorded_missing": int(ms), "route_share_missing": float(ms / max(1, kn + ms)),
                     "cells_with_any_missing_share": float((g.rec_missing > 0).mean()),
                     "cells_all_known": len(strict), "cells_all_known_share": len(strict) / len(g),
                     "rec_differs_share_all": float((g.rec_differs == 1).mean()),
                     "rec_differs_share_strict": float((strict.rec_differs == 1).mean()) if len(strict) else np.nan})
    Sh = pd.DataFrame(rows)
    Sh.to_csv(R4 / "r4d_missing_shares.csv", index=False)
    out += ["Share of multi-option routes whose recorded first pickup is not in the menu (rec_missing; run_r2_snapshots.py: "
            "rec_known = multi-option routes with a recorded first pickup in the menu, rec_missing = the rest; a missing route "
            "is filled with the prior-mean choice in the comparator):\n", md(Sh)]
    # decomposition on all cells (filled) and on the strict subset
    dec = []
    for label, sub in (("filled (all base cells)", b), ("strict (recorded fully known)", b[b.rec_missing == 0])):
        for c, g in groups(sub):
            gs, gr = g.g_searched.fillna(0).values, g.g_recorded.fillna(0).values
            ge = np.where(g.edd_cost.notna(), g.prior_cost - g.edd_cost, 0.0)
            for step, x in (("recorded -> prior", -gr), ("prior -> searched", gs), ("recorded -> searched", gs - gr),
                            ("EDD -> prior", -ge), ("EDD -> searched", gs - ge)):
                pt, r = boot_samples(g.date.values, x)
                rs, rr = boot_samples(g.date.values, x, g.prior_cost.values)
                lo, hi = ci(r)
                rlo, rhi = ci(rr)
                dec.append({"subset": label, "city": c, "step": step, "base_cells": len(g), "saving_per_base_cell": pt, "lo": lo,
                            "hi": hi, "%_of_prior_cost": 100 * rs, "pct_lo": 100 * rlo, "pct_hi": 100 * rhi, "p_two_sided": boot_p(r)})
    D = pd.DataFrame(dec)
    D.to_csv(R4 / "r4d_decomposition.csv", index=False)
    out += ["\n### decomposition (saving per base cell of moving from the first plan to the second; steps compose), pooled\n",
            md(D[D.city == "Pooled"]), "\n(per-city rows in r4d_decomposition.csv; the strict subset keeps only base cells whose multi-option routes all have "
            "a recorded first pickup in the menu, so no route is filled with the prior choice)\n"]


# ------------------------------------------------------------------ R4-e
def sec_e(fr, out):
    h = fr["p50"]
    out.append("\n## R4-e (N7): certificate validation at H = 20, p50\n")
    b = h[h.base & h.joint_regret.notna()]
    out.append(f"Tolerance TOL = {TOL:g} (r1_lib.TOL, as in the H = 60 count 'certified and joint regret > TOL': 19 of 2,628, 16 of 2,609 on exact cells). "
               "Cells: base cells with a joint-law regret (cells with standbys).\n")
    rows = []
    for c, g in groups(b):
        cert = g[g.exact_status == "certified"]
        bad = cert[cert.joint_regret > TOL]
        ex = cert[cert.joint_exact.astype(bool)]
        exbad = ex[ex.joint_regret > TOL]
        rows.append({"city": c, "base_cells_with_joint": len(g), "certified": len(cert), "certified_share": len(cert) / max(1, len(g)),
                     "contradicted(joint_regret>TOL)": len(bad),
                     "share_of_certified": len(bad) / max(1, len(cert)),
                     "certified_with_joint_exact": len(ex), "contradicted_among_exact": len(exbad),
                     "share_among_exact": len(exbad) / max(1, len(ex)),
                     "share_contradicted_with_joint_exact": float(bad.joint_exact.astype(bool).mean()) if len(bad) else np.nan,
                     "mean_joint_regret_contradicted": float(bad.joint_regret.mean()) if len(bad) else np.nan,
                     "max_joint_regret_contradicted": float(bad.joint_regret.max()) if len(bad) else np.nan,
                     "mean_joint_regret_all_certified": float(cert.joint_regret.mean()) if len(cert) else np.nan})
    E = pd.DataFrame(rows)
    E.to_csv(R4 / "r4e_certificate_flips.csv", index=False)
    out += [md(E, 5)]
    # also: uncertified with zero joint regret (for context)
    unc = b[b.exact_status != "certified"]
    out.append(f"\nFor context: uncertified base cells with zero joint regret: {int((unc.joint_regret <= TOL).sum())} of {len(unc)}.\n")


# ------------------------------------------------------------------ main
def main():
    R4.mkdir(parents=True, exist_ok=True)
    fr, info = build()
    out = ["# R4 tables (round-4 internal review N1-N7)\n",
           "Inputs: manuscript_results/r3/e4 (only files with a .done marker). Day-cluster bootstrap 2000 resamples seed 0; gain per base cell with "
           "never-change = 0.\n"]
    if not len(fr["p50"]):
        sys.exit("no h20 cells")
    sec_a(fr, info, out)
    sec_b(fr, out)
    sec_c(fr, out)
    sec_d(fr, out)
    sec_e(fr, out)
    (R4 / "r4_tables.md").write_text("\n".join(out) + "\n")
    print("\n".join(out)[:20000])


if __name__ == "__main__":
    main()
