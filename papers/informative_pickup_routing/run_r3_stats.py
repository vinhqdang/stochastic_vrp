"""R3 aggregation: reads manuscript_results/r3/e4/<variant>_<city>_<i>.csv (run_r2_snapshots.py with --horizon) and, for the
H = 60 family, the R2 cells in manuscript_results/r2/e4; writes manuscript_results/r3/r3_tables.md and r3*.csv.

Variants (see run_r3_chain.sh): h20 (H=20, p50, all days), h20p75 / h20p90 / h20p30 / h20p40 / h20unc (H=20, every second
day), p30 / p40 (H=60, every second day); the H=60 p50 / p75 / p90 / uncap cells are the R2 files base / p75 / p90 / uncap.

Statistics are those of run_r2_stats.py (imported): day-cluster bootstrap over snapshot dates (2000 resamples, seed 0),
cell key = city, strict_open, standbys, date, region, plan_hour; gain = realised cost of the prior-mean plan minus the plan
considered; gain per base cell = sum of gains / number of base cells (0 for cells where the policy keeps the prior plan).

  python run_r3_stats.py            # R3 output (partial output allowed; missing variants are listed)
  python run_r3_stats.py --r2-test  # smoke test: R2 base/p75/p90/uncap stand in for the H=20 family (output in r3/test_r2)
"""
import argparse
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import run_r2_stats as S
from run_r2_stats import B, KEY, NAMES, TOL, attach, boot_ratio, changed_mask, groups, gstats, load, md

HERE = Path(__file__).resolve().parent
R2E4 = S.E4
R3 = HERE / "manuscript_results" / "r3"
R3E4 = R3 / "e4"
LEVELS = ("p30", "p40", "p50", "p75", "p90", "uncap")


# ------------------------------------------------------------------ bootstrap helpers
def _agg(days, *vals):
    uniq, inv = np.unique(np.asarray(days), return_inverse=True)
    return len(uniq), [np.bincount(inv, weights=np.asarray(v, float)) for v in vals]


def boot_samples(days, num, den=None, B=B, seed=0):
    """(point, replicate array) of sum(num)/sum(den) under the day-cluster bootstrap of run_r2_stats.boot_ratio."""
    num = np.asarray(num, float)
    den = np.ones(len(num)) if den is None else np.asarray(den, float)
    k, (n, m) = _agg(days, num, den)
    idx = np.random.default_rng(seed).integers(0, k, size=(B, k))
    with np.errstate(invalid="ignore", divide="ignore"):
        return n.sum() / m.sum(), n[idx].sum(1) / m[idx].sum(1)


def ci(r):
    return tuple(np.nanpercentile(r, [2.5, 97.5]))


def boot_p(r):
    """Two-sided bootstrap p-value of H0: statistic = 0 (percentile method, add-one)."""
    r = r[~np.isnan(r)]
    return float(min(1.0, 2 * (min((r <= 0).sum(), (r >= 0).sum()) + 1) / (len(r) + 1)))


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    out = np.empty(len(p))
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (len(p) - rank) * p[i])
        out[i] = min(1.0, run)
    return out


def paired(a, b, ga="g_searched", gb="g_searched"):
    """Pooled/per-city contrast gain_b - gain_a on matched base cells: cost units and percentage points of prior cost."""
    m = a[a.base].merge(b[b.base], on=KEY, suffixes=("_a", "_b"))
    rows = []
    for c in list(NAMES.values()) + ["Pooled"]:
        g = m if c == "Pooled" else m[m.city == c]
        if not len(g):
            continue
        xa, xb = g[ga + "_a"].fillna(0).values, g[gb + "_b"].fillna(0).values
        pt, r = boot_samples(g.date.values, xb - xa)
        k, (na, nb, da, db) = _agg(g.date.values, xa, xb, g.prior_cost_a, g.prior_cost_b)
        idx = np.random.default_rng(0).integers(0, k, size=(B, k))
        rp = nb[idx].sum(1) / db[idx].sum(1) - na[idx].sum(1) / da[idx].sum(1)
        pp = nb.sum() / db.sum() - na.sum() / da.sum()
        lo, hi = ci(r)
        plo, phi = ci(rp)
        rows.append({"city": c, "n_cells": len(g), "diff_cost": pt, "lo": lo, "hi": hi, "p": boot_p(r),
                     "diff_pct_points": 100 * pp, "pp_lo": 100 * plo, "pp_hi": 100 * phi})
    return pd.DataFrame(rows)


def per_cell(d, col="g_searched"):
    """Per-city and pooled gain per base cell (cost units, % of prior cost) with CI."""
    rows = []
    for c, g in groups(d):
        b = g[g.base]
        v = b[col].fillna(0).values
        pt, r = boot_samples(b.date.values, v)
        rs, rr = boot_samples(b.date.values, v, b.prior_cost.values)
        lo, hi = ci(r)
        rlo, rhi = ci(rr)
        rows.append({"city": c, "base_cells": len(b), "gain_per_base_cell": pt, "lo": lo, "hi": hi,
                     "ratio_of_sums_%": 100 * rs, "ros_lo": 100 * rlo, "ros_hi": 100 * rhi, "p_two_sided": boot_p(r),
                     "mean_prior_cost": float(b.prior_cost.mean())})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ loading
def sources(r2_test):
    """name -> (prefix, folder) for every variant the tables use."""
    if r2_test:
        h20 = {"h20": ("base", R2E4), "h20p75": ("p75", R2E4), "h20p90": ("p90", R2E4), "h20unc": ("uncap", R2E4)}
    else:
        h20 = {n: (n, R3E4) for n in ("h20", "h20p75", "h20p90", "h20p30", "h20p40", "h20unc")}
    h60 = {"b60": ("base", R2E4), "b60p75": ("p75", R2E4), "b60p90": ("p90", R2E4), "b60unc": ("uncap", R2E4),
           "p30": ("p30", R3E4), "p40": ("p40", R3E4)}
    if r2_test:
        h60 = {k: v for k, v in h60.items() if k not in ("p30", "p40")}
    return {**h20, **h60}


def get(name, src, cache={}):  # cache is keyed by name; one source map per process
    if name not in cache:
        if name not in src:
            cache[name] = pd.DataFrame()
        else:
            pre, folder = src[name]
            cache[name] = attach(load(pre, folder))
    return cache[name]


def file_status(src):
    rows = []
    for n, (pre, folder) in src.items():
        fs = [f for f in folder.glob(f"{pre}_*_*.csv") if f.stat().st_size > 0]
        done = [f for f in fs if f.with_name(f.name + ".done").exists()]
        rows.append({"variant": n, "files": len(fs), "done": len(done), "of": 12})
    return pd.DataFrame(rows)


def restrict(frames):
    """Keep the cells (full key) present in every frame; returns the restricted frames."""
    idx = None
    for f in frames:
        k = f.set_index(KEY).index
        idx = k if idx is None else idx.intersection(k)
    return [f[f.set_index(KEY).index.isin(idx)] for f in frames]


def level_row(level, d, extra=None):
    b = d[d.base]
    pt, r = boot_samples(b.date.values, b.g_searched.fillna(0).values)
    rs, rr = boot_samples(b.date.values, b.g_searched.fillna(0).values, b.prior_cost.values)
    lo, hi = ci(r)
    rlo, rhi = ci(rr)
    row = {"level": level, "base_cells": len(b), "overflow_freq": float(b.mean_overflow.mean()),
           "certified_share": float((b.exact_status == "certified").mean()),
           "skipped_share": float((b.exact_status == "skipped").mean()),
           "unfinished_share": float((b.exact_status == "exact_unfinished").mean()),
           "gain_per_base_cell": pt, "lo": lo, "hi": hi, "ratio_of_sums_%": 100 * rs, "ros_lo": 100 * rlo,
           "ros_hi": 100 * rhi, "mean_prior_cost": float(b.prior_cost.mean())}
    row.update(extra or {})
    return row


# ------------------------------------------------------------------ sections
def sec_a(src, out, files):
    h20 = get("h20", src)
    if not len(h20):
        out.append("\n## R3-a: no h20 cells yet\n")
        return None
    rows = []
    for c, g in groups(h20):
        mo = g[g.multioption > 0]
        ch = g[changed_mask(g)]
        att = mo[mo.exact_status.isin(["exact_complete", "exact_unfinished"])]
        row = {"city": c, "base_cells": len(mo), "cert_share": float((mo.exact_status == "certified").mean()),
               "skipped_share": float((mo.exact_status == "skipped").mean()),
               "unfinished_share": float((mo.exact_status == "exact_unfinished").mean()),
               "improvable_share_of_uncert": float((att.exact_regret > TOL).sum() / max(1, (mo.exact_status != "certified").sum())),
               "changed": len(ch), "changed_share_of_base": len(ch) / max(1, len(mo)),
               "overflow_freq": float(mo.mean_overflow.mean())}
        if len(ch):
            s = gstats(ch)
            s.pop("n")
            row.update(s)
            row["realised_over_fitted"] = float(ch.holdout_gain.mean() / ch.exact_regret.mean())
        pb = mo.g_searched.fillna(0).values
        pt, r = boot_samples(mo.date.values, pb)
        row["gain_per_base_cell"], (row["gpc_lo"], row["gpc_hi"]) = pt, ci(r)
        rows.append(row)
    A = pd.DataFrame(rows)
    A.to_csv(R3 / "r3a_summary.csv", index=False)
    out += ["\n## R3-a: H = 20 headline at p50 (all days; changed-cell gain distribution)\n", md(A)]
    # H20 minus H60 on common cells
    h60 = get("b60", src)
    if len(h60):
        a, b = restrict([h60, h20])
        P = paired(a, b)
        P.insert(0, "comparison", "H20 minus H60 (p50), common cells")
        P.to_csv(R3 / "r3a_h20_vs_h60.csv", index=False)
        s60 = pd.concat([per_cell(a).assign(horizon=60), per_cell(b).assign(horizon=20)])
        out += ["\n### paired H20 minus H60 at p50 on common cells (cost units per base cell; percentage points of prior cost)\n",
                md(P), "\n### gain per base cell of each horizon on those cells\n", md(s60)]
    return h20


def family(names, src, out, label, csvtag):
    """names: level -> variant name.  Tables of R3-b for one horizon."""
    avail = {lv: get(n, src) for lv, n in names.items()}
    missing = [f"{lv} ({names[lv]})" for lv, d in avail.items() if not len(d)]
    avail = {lv: d for lv, d in avail.items() if len(d)}
    out.append(f"\n## R3-b ({label}): capacity family\n\nLevels present: {', '.join(avail) or 'none'}; "
               f"missing: {', '.join(missing) or 'none'}.\n")
    if len(avail) < 1:
        return
    levels = [lv for lv in LEVELS if lv in avail]
    fr = restrict([avail[lv] for lv in levels])
    avail = dict(zip(levels, fr))
    ncells = len(next(iter(avail.values())))
    out.append(f"Common cells across present levels: {ncells} rows.\n")
    L = pd.DataFrame([level_row(lv, avail[lv]) for lv in levels])
    L.to_csv(R3 / f"r3b_{csvtag}_levels.csv", index=False)
    out += ["\n### per level (common cells)\n", md(L)]
    # adjacent contrasts
    rows = []
    for lo_, hi_ in zip(levels, levels[1:]):
        P = paired(avail[lo_], avail[hi_])
        P.insert(0, "contrast", f"{hi_} minus {lo_}")
        rows.append(P)
    if rows:
        C = pd.concat(rows)
        C.to_csv(R3 / f"r3b_{csvtag}_contrasts.csv", index=False)
        out += ["\n### adjacent-level paired contrasts (gain per base cell; cost units and % points of prior cost)\n",
                md(C[C.city == "Pooled"]), "\n(per-city contrasts are in the CSV)\n"]
    # common searched cells
    ok = None
    for lv in levels:
        d = avail[lv]
        s = set(map(tuple, d.loc[d.base & (d.exact_status != "skipped"), KEY].values))
        ok = s if ok is None else ok & s
    rows = []
    for lv in levels:
        d = avail[lv]
        d = d[[tuple(k) in ok for k in d[KEY].values]]
        rows.append(level_row(lv, d))
    Cm = pd.DataFrame(rows)
    Cm.to_csv(R3 / f"r3b_{csvtag}_common_searched.csv", index=False)
    out += [f"\n### common searched cells (not skipped at any level; {len(ok)} cells)\n", md(Cm)]
    # per-city with Holm
    rows = []
    for lv in levels:
        pc = per_cell(avail[lv])
        pc = pc[pc.city != "Pooled"].copy()
        pc["holm_p"] = holm(pc.p_two_sided.values)
        pc.insert(0, "level", lv)
        rows.append(pc)
    Ct = pd.concat(rows)
    Ct.to_csv(R3 / f"r3b_{csvtag}_city.csv", index=False)
    out += ["\n### per city and level (two-sided bootstrap p for gain != 0; Holm across the cities within a level)\n",
            md(Ct[["level", "city", "base_cells", "gain_per_base_cell", "lo", "hi", "ratio_of_sums_%", "p_two_sided", "holm_p"]])]
    peaks = Ct.loc[Ct.groupby("city").gain_per_base_cell.idxmax()][["city", "level", "gain_per_base_cell"]]
    out += ["\nLevel at which each city's gain per base cell peaks:\n", md(peaks)]


def sec_c(src, out):
    d = get("h20", src)
    if not len(d) or "edd_cost" not in d or d.edd_cost.notna().sum() == 0:
        out.append("\n## R3-c: no edd columns available in the headline cells (run with the R3 code)\n")
        return
    d = d.copy()
    d["g_edd"] = np.where(d.base & d.edd_cost.notna(), d.prior_cost - d.edd_cost, np.nan)
    rows, dec = [], []
    for c, g in groups(d):
        b = g[g.base]
        row = {"city": c, "base_cells": len(b), "edd_differs_cell_share": float((b.edd_differs == 1).mean())}
        pr = [p.split("-") for p in b.prior_plan.astype(str)]
        ep = [p.split("-") for p in b.edd_plan.astype(str)]
        tot = sum(len(x) for x in pr)
        row["edd_differs_route_share"] = sum(u != v for x, y in zip(pr, ep) for u, v in zip(x, y)) / max(1, tot)
        for name, col in (("searched", "g_searched"), ("recorded", "g_recorded"), ("edd", "g_edd")):
            v = b[col].fillna(0).values
            pt, r = boot_samples(b.date.values, v)
            rs, rr = boot_samples(b.date.values, v, b.prior_cost.values)
            lo, hi = ci(r)
            row[f"{name}_gain_vs_prior"], row[f"{name}_lo"], row[f"{name}_hi"] = pt, lo, hi
            row[f"{name}_%ofprior"] = 100 * rs
        rows.append(row)
        gs, gr, ge = (b[k].fillna(0).values for k in ("g_searched", "g_recorded", "g_edd"))
        for label, x in (("recorded -> prior", -gr), ("prior -> searched", gs), ("EDD -> prior", -ge),
                         ("EDD -> searched", gs - ge), ("recorded -> searched", gs - gr)):
            pt, r = boot_samples(b.date.values, x)
            rs, rr = boot_samples(b.date.values, x, b.prior_cost.values)
            lo, hi = ci(r)
            rlo, rhi = ci(rr)
            dec.append({"city": c, "step": label, "base_cells": len(b), "saving_per_base_cell": pt, "lo": lo, "hi": hi,
                        "%_of_prior_cost": 100 * rs, "pct_lo": 100 * rlo, "pct_hi": 100 * rhi})
    Cc, Dd = pd.DataFrame(rows), pd.DataFrame(dec)
    Cc.to_csv(R3 / "r3c_comparators.csv", index=False)
    Dd.to_csv(R3 / "r3c_decomposition.csv", index=False)
    out += ["\n## R3-c: comparators at H = 20, p50 (gain per base cell versus the prior-mean plan; searched = 0 where unchanged)\n",
            md(Cc), "\n### decomposition (saving of moving from the first plan to the second, per base cell; steps compose: "
            "recorded -> searched = recorded -> prior + prior -> searched)\n", md(Dd)]


def sec_d(src, out):
    d = get("h20", src)
    if not len(d):
        return
    S.R2 = R3
    out += S.d_section(d)
    for f in list(R3.glob("r2d_*.csv")):
        f.replace(R3 / ("r3d_" + f.name[4:]))


def main():
    global R3, R3E4
    ap = argparse.ArgumentParser()
    ap.add_argument("--r2-test", action="store_true")
    a = ap.parse_args()
    if a.r2_test:
        R3 = HERE / "manuscript_results" / "r3" / "test_r2"
    R3.mkdir(parents=True, exist_ok=True)
    src = sources(a.r2_test)
    out = ["# R3 tables" + (" (SMOKE TEST on R2 cells: h20 family = R2 base/p75/p90/uncap, H=60)" if a.r2_test else "") + "\n"]
    files = file_status(src)
    out += ["File status (csv files present / with .done, of 12 expected per variant):\n", md(files)]
    sec_a(src, out, files)
    fam20 = {"p30": "h20p30", "p40": "h20p40", "p50": "h20", "p75": "h20p75", "p90": "h20p90", "uncap": "h20unc"}
    fam60 = {"p30": "p30", "p40": "p40", "p50": "b60", "p75": "b60p75", "p90": "b60p90", "uncap": "b60unc"}
    family(fam20, src, out, "H = 20", "h20")
    family(fam60, src, out, "H = 60", "h60")
    sec_c(src, out)
    sec_d(src, out)
    (R3 / "r3_tables.md").write_text("\n".join(out) + "\n")
    print("\n".join(out)[:12000])


if __name__ == "__main__":
    main()
