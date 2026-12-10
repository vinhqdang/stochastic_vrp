"""R5 aggregation: answers items M1, M2, M5, M6, S1 of reviews/internal_review_round5_2026-12-10.md.

Reads manuscript_results/r3/e4/<variant>_<city>_<i>.csv (only files with a .done marker; h20_* = H = 20, p50, all days;
h20{p30,p40,p75,p90,unc} and the same with suffix o = capacity family, even + odd days) through run_r4_stats.build().
Writes manuscript_results/r5/r5_tables.md and r5*.csv.  Helpers are imported from run_r4_stats / run_r3_stats / run_r2_stats.

Bootstraps here work on day-level sums: the 92 snapshot days (08-01 .. 10-31, consecutive) are resampled either singly
(day-cluster, as in the paper), in non-overlapping blocks of 7 or 14 consecutive days ("wk7", "wk14"; the last block is
shorter), or in overlapping moving blocks of length 7 or 14 ("mov7", "mov14").  10,000 resamples, seed 0 (the paper's
day-cluster numbers use 2,000 resamples, so the last digit can differ).  Statistic = ratio of sums, as in run_r2_stats.

  python run_r5_stats.py
"""
import math
from pathlib import Path

import numpy as np
import pandas as pd

import run_r4_stats as S4
from run_r2_stats import KEY, NAMES, TOL, changed_mask, md
from run_r3_stats import boot_p, holm, restrict

HERE = Path(__file__).resolve().parent
R5 = HERE / "manuscript_results" / "r5"
B = 10000
LEVELS = S4.LEVELS
CITIES = list(NAMES.values())
METHODS = {"day": ("day", 1), "wk7": ("fixed", 7), "wk14": ("fixed", 14), "mov7": ("moving", 7), "mov14": ("moving", 14)}
_W = {}


def f3(x, k=2):
    return "" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{k}f}"


def fci(pt, lo, hi, k=2):
    return f"{pt:.{k}f} [{lo:.{k}f}, {hi:.{k}f}]"


# ------------------------------------------------------------------ resampling weights
def weights(method, T, B=B, seed=0, subset=None):
    """B x T matrix of resample multiplicities of the days (subset = array of day positions to resample within)."""
    key = (method, T, B, seed, None if subset is None else tuple(subset))
    if key in _W:
        return _W[key]
    kind, L = METHODS[method]
    rng = np.random.default_rng(seed)
    days = np.arange(T) if subset is None else np.asarray(subset)
    n = len(days)
    if kind == "fixed" or L == 1:
        edges = list(range(0, n, L))
        A = np.zeros((len(edges), T))
        for j, s in enumerate(edges):
            A[j, days[s:s + L]] = 1
        k = len(edges)
        C = rng.multinomial(k, np.full(k, 1.0 / k), size=B)
    else:
        starts = n - L + 1
        A = np.zeros((starts, T))
        for s in range(starts):
            A[s, days[s:s + L]] = 1
        k = math.ceil(n / L)
        C = rng.multinomial(k, np.full(starts, 1.0 / starts), size=B)
    _W[key] = C @ A
    return _W[key]


def ci(r):
    return tuple(np.nanpercentile(r, [2.5, 97.5]))


def ratio_boot(num, den, method="day", subset=None, B=B, seed=0):
    """num, den: length-T day-level sums.  Returns (point, lo, hi, p, replicates)."""
    W = weights(method, len(num), B, seed, subset)
    with np.errstate(invalid="ignore", divide="ignore"):
        r = (W @ num) / (W @ den)
    lo, hi = ci(r)
    sl = slice(None) if subset is None else np.asarray(subset)
    return num[sl].sum() / den[sl].sum(), lo, hi, boot_p(r), r


def daymat(didx, T, *vals):
    return np.column_stack([np.bincount(didx, weights=np.asarray(v, float), minlength=T) for v in vals])


# ------------------------------------------------------------------ data
class Data:
    """Base cells of the levels on the common cell set, as aligned arrays."""

    def __init__(self):
        self.fr, self.info = S4.build()
        avail = {lv: d for lv, d in self.fr.items() if len(d) and lv in LEVELS}
        self.levels = [lv for lv in LEVELS if lv in avail]
        common = restrict([avail[lv] for lv in self.levels])
        self.full = dict(zip(self.levels, common))
        p50b = self.full["p50"][self.full["p50"].base].set_index(KEY).sort_index()
        self.idx = p50b.index
        self.dates = sorted(set(self.full["p50"].date))
        self.T = len(self.dates)
        dpos = {d: i for i, d in enumerate(self.dates)}
        self.city = p50b.reset_index().city.values
        self.didx = np.array([dpos[d] for d in p50b.reset_index().date.values])
        self.X, self.PC, self.F = {}, {}, {}
        for lv in self.levels:
            b = self.full[lv][self.full[lv].base].set_index(KEY).sort_index()
            assert b.index.equals(self.idx)
            self.F[lv] = b
            self.X[lv] = b.g_searched.fillna(0).values
            self.PC[lv] = b.prior_cost.values

    def mask(self, city):
        return np.ones(len(self.city), bool) if city == "Pooled" else (self.city == city)

    def day(self, mask, *vals):
        return daymat(self.didx[mask], self.T, *[np.asarray(v)[mask] for v in vals])

    def est(self, lv, city, method="day", pct=False):
        m = self.mask(city)
        X, PC = self.X[lv], self.PC[lv]
        M = self.day(m, X, np.ones(len(X)), PC)
        num, cnt, pc = M[:, 0], M[:, 1], M[:, 2]
        pt, lo, hi, p, r = ratio_boot(num, pc if pct else cnt, method)
        s = 100 if pct else 1
        return s * pt, s * lo, s * hi, p, r

    def contrast(self, a, b, city, method="day", pct=False):
        m = self.mask(city)
        M = self.day(m, self.X[a], self.X[b], np.ones(len(m)), self.PC[a], self.PC[b])
        na, nb, cnt, pa, pb = M.T
        W = weights(method, self.T)
        with np.errstate(invalid="ignore", divide="ignore"):
            r = (W @ (nb - na)) / (W @ cnt) if not pct else 100 * ((W @ nb) / (W @ pb) - (W @ na) / (W @ pa))
        pt = (nb - na).sum() / cnt.sum() if not pct else 100 * (nb.sum() / pb.sum() - na.sum() / pa.sum())
        lo, hi = ci(r)
        return pt, lo, hi, boot_p(r)


# ------------------------------------------------------------------ R5-a
def acf(x, k):
    x = np.asarray(x, float) - np.mean(x)
    return float((x[:-k] * x[k:]).sum() / (x * x).sum())


def sec_a(D, out):
    out.append("\n## R5-a (M2): day-level analysis of the H = 20 p50 headline\n")
    T = D.T
    # sanity: consecutive calendar days
    days = pd.to_datetime(["2001-" + d for d in D.dates])
    consecutive = bool((np.diff(days.values).astype("timedelta64[D]").astype(int) == 1).all())
    out.append(f"{T} snapshot days, {D.dates[0]} to {D.dates[-1]}; consecutive calendar days: {consecutive} (so blocks of 7 / 14 are calendar weeks / fortnights). "
               "The source omits the year, so true weekdays are unknown (run_lade_replay.YEAR is a placeholder); 'phase' below is (day index mod 7), "
               "i.e. a day-of-week proxy relative to 08-01.\n")
    lv = "p50"
    X, PC = D.X[lv], D.PC[lv]
    M = D.day(D.mask("Pooled"), X, np.ones(len(X)), PC)
    num, cnt, pcs = M.T
    g = num / cnt
    rows = [{"date": D.dates[i], "day_index": i, "phase_mod7": i % 7, "parity": "even" if i % 2 == 0 else "odd", "base_cells": int(cnt[i]),
             "gain_sum": num[i], "gain_per_cell": g[i]} for i in range(T)]
    DS = pd.DataFrame(rows)
    for c in CITIES:
        mc = D.mask(c)
        Mc = D.day(mc, X, np.ones(len(X)))
        DS[c] = Mc[:, 0] / np.where(Mc[:, 1] > 0, Mc[:, 1], np.nan)
    DS.to_csv(R5 / "r5a_daily_series.csv", index=False)
    # distribution
    qs = [0, 5, 10, 25, 50, 75, 90, 95, 100]
    rows = []
    series = {"pooled day": g}
    for c in CITIES:
        series[f"{c} city-day"] = DS[c].dropna().values
    cd = np.concatenate([DS[c].dropna().values for c in CITIES])
    series["all city-days"] = cd
    for k, v in series.items():
        r = {"series": k, "n": len(v), "mean": float(np.mean(v)), "sd": float(np.std(v, ddof=1))}
        for q, val in zip(qs, np.percentile(v, qs)):
            r[f"q{q}"] = float(val)
        r["share_negative"] = float((v < 0).mean())
        r["n_negative"] = int((v < 0).sum())
        rows.append(r)
    Q = pd.DataFrame(rows)
    Q.to_csv(R5 / "r5a_daily_quantiles.csv", index=False)
    out += ["### distribution of the daily gain per base cell (pooled over cities, one value per day; and per city-day)\n", md(Q)]
    # histogram data
    edges = np.arange(math.floor(g.min() * 2) / 2, math.ceil(g.max() * 2) / 2 + 0.5, 0.5)
    h1, _ = np.histogram(g, edges)
    hc, _ = np.histogram(cd, np.arange(math.floor(cd.min()), math.ceil(cd.max()) + 2, 1.0))
    pd.DataFrame({"bin_lo": edges[:-1], "bin_hi": edges[1:], "pooled_days": h1}).to_csv(R5 / "r5a_hist_pooled_days.csv", index=False)
    ce = np.arange(math.floor(cd.min()), math.ceil(cd.max()) + 2, 1.0)
    pd.DataFrame({"bin_lo": ce[:-1], "bin_hi": ce[1:], "city_days": hc}).to_csv(R5 / "r5a_hist_city_days.csv", index=False)
    out.append("\nHistogram data: r5a_hist_pooled_days.csv (0.5-unit bins), r5a_hist_city_days.csv (1-unit bins).\n")
    # autocorrelation
    rng = np.random.default_rng(1)
    perm = np.array([rng.permutation(g) for _ in range(20000)])
    rows = []
    for k in range(1, 8):
        a = acf(g, k)
        null = np.array([acf(p, k) for p in perm[:5000]])
        rows.append({"series": "pooled day", "lag": k, "acf": a, "null_lo": float(np.percentile(null, 2.5)), "null_hi": float(np.percentile(null, 97.5)),
                     "perm_p": float((np.abs(null) >= abs(a)).mean())})
    for c in CITIES:
        v = DS[c].values
        rows.append({"series": c, "lag": 1, "acf": acf(v, 1), "null_lo": -1.96 / math.sqrt(T), "null_hi": 1.96 / math.sqrt(T), "perm_p": np.nan})
    A = pd.DataFrame(rows)
    A.to_csv(R5 / "r5a_acf.csv", index=False)
    out += ["\n### autocorrelation of the daily gain per cell (pooled: shuffle null from 5,000 permutations; cities: +-1.96/sqrt(T) band)\n", md(A)]
    # variance inflation of block means
    vi = []
    for L in (7, 14):
        nb = T // L
        bm = [num[i * L:(i + 1) * L].sum() / cnt[i * L:(i + 1) * L].sum() for i in range(nb)]
        vi.append({"block_days": L, "n_blocks": nb, "sd_block_means": float(np.std(bm, ddof=1)),
                   "sd_if_independent_days": float(np.std(g, ddof=1) / math.sqrt(L)), "ratio": float(np.std(bm, ddof=1) / (np.std(g, ddof=1) / math.sqrt(L)))})
    VI = pd.DataFrame(vi)
    out += ["\nSpread of block means against what independent days would give (ratio near 1: no dependence between days within a block):\n", md(VI)]
    # phase means
    rows = []
    ph = np.arange(T) % 7
    rngb = np.random.default_rng(2)
    for k in range(7):
        sel = ph == k
        pt = num[sel].sum() / cnt[sel].sum()
        idx = rngb.integers(0, sel.sum(), size=(2000, sel.sum()))
        r = num[sel][idx].sum(1) / cnt[sel][idx].sum(1)
        lo, hi = ci(r)
        rows.append({"phase_mod7": k, "n_days": int(sel.sum()), "gain_per_cell": pt, "lo": lo, "hi": hi, "mean_of_daily": float(g[sel].mean())})
    P = pd.DataFrame(rows)
    stat = lambda gg: float(np.var([gg[ph == k].mean() for k in range(7)], ddof=1))
    obs = stat(g)
    null = np.array([stat(rng.permutation(g)) for _ in range(20000)])
    out += [f"\n### means by day-of-week phase (index mod 7); permutation test of equal phase means: p = {float((null >= obs).mean()):.3f}\n", md(P)]
    P.to_csv(R5 / "r5a_phase_means.csv", index=False)
    # even/odd permutation tests
    ev = np.arange(T) % 2 == 0
    obs = num[ev].sum() / cnt[ev].sum() - num[~ev].sum() / cnt[~ev].sum()
    masks = rng.random((100000, T)).argsort(1)[:, :ev.sum()]
    mm = np.zeros((100000, T), bool)
    np.put_along_axis(mm, masks, True, 1)
    d1 = (mm @ num) / (mm @ cnt) - ((~mm) @ num) / ((~mm) @ cnt)
    p_perm = float((np.abs(d1) >= abs(obs)).mean())
    npair = T // 2
    sw = rng.random((100000, npair)) < 0.5
    # pair k = days 2k, 2k+1 ; swapping labels within pair
    ne, no = num[0::2][:npair], num[1::2][:npair]
    ce, co = cnt[0::2][:npair], cnt[1::2][:npair]
    e_num = np.where(sw, no, ne).sum(1)
    e_cnt = np.where(sw, co, ce).sum(1)
    o_num = np.where(sw, ne, no).sum(1)
    o_cnt = np.where(sw, ce, co).sum(1)
    d2 = e_num / e_cnt - o_num / o_cnt
    p_pair = float((np.abs(d2) >= abs(obs)).mean())
    # block permutation: shuffle days after block structure removed? use shuffling of weeks: assign even/odd as a mask on weekly blocks (nothing to shuffle) -> report week-pair swap
    out.append(f"\n### permutation tests of the even/odd split (observed even minus odd = {obs:.3f}; even {num[ev].sum()/cnt[ev].sum():.3f}, odd {num[~ev].sum()/cnt[~ev].sum():.3f})\n")
    PT = pd.DataFrame([{"test": "random 46/46 split of the 92 days (100,000 draws)", "p_two_sided": p_perm, "null_sd": float(d1.std())},
                       {"test": "swap labels within adjacent day pairs (2k,2k+1), 100,000 draws", "p_two_sided": p_pair, "null_sd": float(d2.std())}])
    PT.to_csv(R5 / "r5a_even_odd_permutation.csv", index=False)
    out.append(md(PT, 4))
    # status shares on even / odd days
    h = D.F["p50"]
    hd = D.didx
    evm = (hd % 2 == 0)
    chg = changed_mask(h).values
    gains = h.holdout_gain.values
    rows = []

    def share(name, ind, denom=None):
        n_ = np.bincount(hd, weights=ind.astype(float), minlength=T)
        m_ = np.bincount(hd, weights=(np.ones(len(ind)) if denom is None else denom.astype(float)), minlength=T)
        res = {}
        for lab, sub in (("even", np.arange(T)[::2]), ("odd", np.arange(T)[1::2])):
            pt, lo, hi, _, r = ratio_boot(n_, m_, "day", subset=sub, B=4000, seed=3)
            res[lab] = (pt, lo, hi, r)
        diff = res["even"][3] - res["odd"][3]
        lo, hi = ci(diff)
        rows.append({"measure": name, "even": res["even"][0], "even_lo": res["even"][1], "even_hi": res["even"][2], "odd": res["odd"][0], "odd_lo": res["odd"][1],
                     "odd_hi": res["odd"][2], "even_minus_odd": res["even"][0] - res["odd"][0], "diff_lo": lo, "diff_hi": hi, "p": boot_p(diff)})

    for st in ("skipped", "exact_unfinished", "exact_complete", "certified"):
        share(f"share {st}", (h.exact_status == st).values)
    share("share plan changed (of base cells)", chg)
    share("share of changed cells with gain>0", chg & (gains > TOL), chg)
    share("share of changed cells with gain<0", chg & (gains < -TOL), chg)
    share("changed with |gain|>10 (of base cells)", chg & (np.abs(np.nan_to_num(gains)) > 10))
    cm = np.where(chg, gains, 0.0)
    share("mean gain of changed cells", np.where(chg, gains, 0.0), chg)
    share("mean fitted regret of changed cells", np.where(chg, h.exact_regret.fillna(0).values, 0.0), chg)
    share("mean prior cost of base cells", h.prior_cost.values)
    S = pd.DataFrame(rows)
    # the last two are ratio of sums / base-cell count; correct: mean prior cost per base cell uses count denominator -> fine for 'share' fn with denom None
    S.to_csv(R5 / "r5a_even_odd_status.csv", index=False)
    out += ["\n### even versus odd days: search-status shares and changed-cell measures (independent day bootstraps of the halves, 4,000 resamples; "
            "'mean ...' rows are per changed cell, last row per base cell)\n", md(S)]
    # headline under bootstraps
    rows = []
    for method, desc in (("day", "day-cluster (existing)"), ("wk7", "weekly blocks, 7 days"), ("wk14", "blocks of 14 days"), ("mov7", "moving blocks, 7 days"),
                         ("mov14", "moving blocks, 14 days")):
        pt, lo, hi, p, _ = D.est("p50", "Pooled", method)
        ptp, lop, hip, pp, _ = D.est("p50", "Pooled", method, pct=True)
        rows.append({"bootstrap": desc, "gain_per_cell": pt, "lo": lo, "hi": hi, "excludes_zero": bool(lo > 0 or hi < 0), "p_two_sided": p,
                     "pct_of_cost": ptp, "pct_lo": lop, "pct_hi": hip, "ci_width": hi - lo})
    H = pd.DataFrame(rows)
    H.to_csv(R5 / "r5a_headline_ci.csv", index=False)
    out += ["\n### headline (pooled H = 20, p50, 13,506 cells) under different bootstraps (10,000 resamples)\n", md(H)]
    # headline by city under wk7
    rows = []
    for c in CITIES + ["Pooled"]:
        for method in ("day", "wk7", "mov7"):
            pt, lo, hi, p, _ = D.est("p50", c, method)
            rows.append({"city": c, "bootstrap": method, "gain_per_cell": pt, "lo": lo, "hi": hi, "p": p})
    HC = pd.DataFrame(rows)
    HC.to_csv(R5 / "r5a_headline_city_ci.csv", index=False)
    out += ["\n### headline by city under day-cluster, weekly-block and moving-block (7) bootstraps\n", md(HC)]
    # family and contrasts under weekly block
    rows = []
    for lv_ in D.levels:
        if lv_ == "uncap":
            continue
        for method in ("day", "wk7", "wk14", "mov7"):
            pt, lo, hi, p, _ = D.est(lv_, "Pooled", method)
            ptp, lop, hip, _, _ = D.est(lv_, "Pooled", method, pct=True)
            rows.append({"level": lv_, "bootstrap": method, "gain": pt, "lo": lo, "hi": hi, "excludes_zero": bool(lo > 0 or hi < 0), "pct": ptp, "pct_lo": lop, "pct_hi": hip})
    FL = pd.DataFrame(rows)
    FL.to_csv(R5 / "r5a_levels_block.csv", index=False)
    out += ["\n### capacity levels (pooled) under day-cluster and block bootstraps\n", md(FL)]
    pairs = [("p50", "p75", "p75 minus p50"), ("p75", "p90", "p90 minus p75"), ("p90", "uncap", "uncap minus p90"), ("p30", "p40", "p40 minus p30"),
             ("p40", "p50", "p50 minus p40")]
    rows = []
    for a, b, lab in pairs:
        for method in ("day", "wk7", "wk14", "mov7"):
            pt, lo, hi, p = D.contrast(a, b, "Pooled", method)
            ptp, lop, hip, _ = D.contrast(a, b, "Pooled", method, pct=True)
            rows.append({"contrast": lab, "bootstrap": method, "diff_cost": pt, "lo": lo, "hi": hi, "p": p, "excludes_zero": bool(lo > 0 or hi < 0),
                         "diff_pp": ptp, "pp_lo": lop, "pp_hi": hip})
    CB = pd.DataFrame(rows)
    CB.to_csv(R5 / "r5a_contrasts_block.csv", index=False)
    out += ["\n### main capacity contrasts (pooled, matched cells) under day-cluster and block bootstraps\n", md(CB)]
    return DS


# ------------------------------------------------------------------ R5-b
def sec_b(D, out):
    out.append("\n## R5-b (M1): the capacity family in both units; which cities fall from p75 to p90; Holm over all contrasts\n")
    lv = [l for l in D.levels]
    over = {l: float(D.F[l].mean_overflow.mean()) for l in lv}
    rows = []
    for c in CITIES + ["Pooled"]:
        for l in lv:
            if l == "uncap":
                continue
            pt, lo, hi, p, _ = D.est(l, c, "day")
            ptp, lop, hip, _, _ = D.est(l, c, "day", pct=True)
            _, wlo, whi, wp, _ = D.est(l, c, "wk7")
            m = D.mask(c)
            rows.append({"city": c, "level": l, "overflow_freq": float(D.F[l].mean_overflow.values[m].mean()), "cells": int(m.sum()), "gain": pt, "lo": lo, "hi": hi,
                         "p_day": p, "wk7_lo": wlo, "wk7_hi": whi, "p_wk7": wp, "pct": ptp, "pct_lo": lop, "pct_hi": hip,
                         "mean_prior_cost": float(D.PC[l][m].mean())})
    CL = pd.DataFrame(rows)
    CL.to_csv(R5 / "r5b_city_level.csv", index=False)
    out.append(f"Overflow frequency by level (pooled): " + ", ".join(f"{l} {over[l]:.3f}" for l in lv) + "\n")
    wide_c = CL.assign(cell=lambda d: [fci(a, b, c_) for a, b, c_ in zip(d.gain, d.lo, d.hi)]).pivot(index="city", columns="level", values="cell")
    wide_p = CL.assign(cell=lambda d: [fci(a, b, c_) for a, b, c_ in zip(d.pct, d.pct_lo, d.pct_hi)]).pivot(index="city", columns="level", values="cell")
    order = [c for c in CITIES + ["Pooled"]]
    cols = [l for l in lv if l != "uncap"]
    out += ["\n### gain per cell, cost units, day-cluster 95% CI (rows: city; uncap = 0 for all)\n",
            md(wide_c.loc[order, cols].reset_index()), "\n### same, % of prior-mean plan cost (ratio of sums)\n", md(wide_p.loc[order, cols].reset_index()),
            "\n### mean prior cost per base cell (the denominator of the percentage)\n",
            md(CL.pivot(index="city", columns="level", values="mean_prior_cost").loc[order, cols].reset_index(), 1)]
    # per-city adjacent contrasts, both units, day and wk7
    chain = list(zip(lv, lv[1:]))
    rows = []
    for c in CITIES + ["Pooled"]:
        for a, b in chain:
            r = {"city": c, "contrast": f"{b} minus {a}"}
            for method in ("day", "wk7"):
                pt, lo, hi, p = D.contrast(a, b, c, method)
                ptp, lop, hip, _ = D.contrast(a, b, c, method, pct=True)
                r.update({f"diff_{method}": pt, f"lo_{method}": lo, f"hi_{method}": hi, f"p_{method}": p,
                          f"pp_{method}": ptp, f"pp_lo_{method}": lop, f"pp_hi_{method}": hip})
            rows.append(r)
    CC = pd.DataFrame(rows)
    # Holm families
    fam = {}
    pooled = CC[CC.city == "Pooled"].index
    percity = CC[CC.city != "Pooled"].index
    L0 = CL[CL.level != "uncap"]
    for method in ("day", "wk7"):
        CC[f"holm_F1_{method}"] = np.nan
        sel = CC.index[(CC.city == "Pooled")]
        CC.loc[sel, f"holm_F1_{method}"] = holm(CC.loc[sel, f"p_{method}"].values)
        sel2 = CC.index[(CC.city == "Pooled") & (CC.contrast != "uncap minus p90")]
        CC[f"holm_F2_{method}"] = np.nan
        CC.loc[sel2, f"holm_F2_{method}"] = holm(CC.loc[sel2, f"p_{method}"].values)
        CC[f"holm_F4_{method}"] = holm(CC[f"p_{method}"].values)  # all 30 adjacent contrasts (pooled + per city)
        # F5: 30 adjacent contrasts + 30 level-vs-zero tests
        p_all = np.concatenate([CC[f"p_{method}"].values, L0[f"p_{'day' if method == 'day' else 'wk7'}"].values])
        h_all = holm(p_all)
        CC[f"holm_F5_{method}"] = h_all[:len(CC)]
        L0 = L0.copy()
        L0[f"holm_F5_{method}"] = h_all[len(CC):]
    CC.to_csv(R5 / "r5b_contrasts_city.csv", index=False)
    L0.to_csv(R5 / "r5b_level_vs_zero.csv", index=False)
    sub = CC[CC.contrast == "p90 minus p75"]
    out += ["\n### p90 minus p75: pooled and per city, both units, day-cluster and weekly-block 95% CIs (positive = gain higher at p90)\n"]
    rows = []
    for _, r in sub.iterrows():
        rows.append({"city": r.city, "diff_cost": fci(r.diff_day, r.lo_day, r.hi_day), "p_day": r.p_day, "wk7_CI": f"[{r.lo_wk7:.2f}, {r.hi_wk7:.2f}]", "p_wk7": r.p_wk7,
                     "diff_pp": fci(r.pp_day, r.pp_lo_day, r.pp_hi_day), "wk7_pp_CI": f"[{r.pp_lo_wk7:.2f}, {r.pp_hi_wk7:.2f}]",
                     "falls_in_cost": bool(r.hi_day < 0), "rises_in_cost": bool(r.lo_day > 0), "sign_cost": "down" if r.diff_day < 0 else "up",
                     "sign_pct": "down" if r.pp_day < 0 else "up"})
    out.append(md(pd.DataFrame(rows), 3))
    out.append("\n(falls_in_cost / rises_in_cost = day-cluster CI entirely below / above zero.)\n")
    # all adjacent contrasts per city
    out += ["\n### all adjacent contrasts per city (cost units, day-cluster CI, unadjusted p; Holm families below)\n"]
    show = CC[["city", "contrast"]].copy()
    show["diff_cost [CI]"] = [fci(a, b, c_) for a, b, c_ in zip(CC.diff_day, CC.lo_day, CC.hi_day)]
    show["p_day"] = CC.p_day
    show["wk7 CI"] = [f"[{a:.2f}, {b:.2f}]" for a, b in zip(CC.lo_wk7, CC.hi_wk7)]
    show["diff_pp [CI]"] = [fci(a, b, c_) for a, b, c_ in zip(CC.pp_day, CC.pp_lo_day, CC.pp_hi_day)]
    show["holm_F4_day"] = CC.holm_F4_day
    out.append(md(show, 3))
    # Holm summary
    r4 = pd.read_csv(S4.R4 / "r4a_contrasts.csv") if (S4.R4 / "r4a_contrasts.csv").exists() else None
    rows = []
    for method in ("day", "wk7"):
        for name, col, n in (("F1: 5 pooled adjacent contrasts (paper's Table 6)", "holm_F1", 5),
                             ("F2: 4 pooled adjacent contrasts, excluding the by-construction uncap-minus-p90", "holm_F2", 4),
                             ("F4: all 30 adjacent contrasts (pooled + 5 cities)", "holm_F4", 30),
                             ("F5: F4 plus 30 level-vs-zero tests (pooled + 5 cities x 5 levels)", "holm_F5", 60)):
            h_ = CC[f"{col}_{method}"].dropna()
            extra = CC[CC.city == "Pooled"].set_index("contrast")
            rows.append({"family": name, "bootstrap": method, "tests": n, "n_holm_sig_0.05": int((h_ < 0.05).sum()), "min_holm_p": float(h_.min()),
                         "holm_p90-p75_pooled": float(extra.loc["p90 minus p75", f"{col}_{method}"]),
                         "holm_uncap-p90_pooled": float(extra.loc["uncap minus p90", f"{col}_{method}"]) if not np.isnan(extra.loc["uncap minus p90", f"{col}_{method}"]) else np.nan,
                         "holm_p75-p50_pooled": float(extra.loc["p75 minus p50", f"{col}_{method}"])})
    HS = pd.DataFrame(rows)
    HS.to_csv(R5 / "r5b_holm_families.csv", index=False)
    out += ["\n### Holm over families of capacity contrasts (unadjusted p from 10,000-resample bootstraps, resolution about 2e-4)\n", md(HS, 4)]
    if r4 is not None:
        out.append("\nPaper's existing Table 6 Holm (2,000 resamples, day-cluster): " + "; ".join(f"{a}: {b:.3f}" for a, b in zip(r4.contrast, r4.holm_p_across_adjacent)) + "\n")
    sig = CC[(CC.holm_F4_day < 0.05)][["city", "contrast", "diff_day", "p_day", "holm_F4_day"]]
    out += ["\nAdjacent contrasts significant at Holm 0.05 over the 30 (day-cluster):\n", md(sig, 4) if len(sig) else "none\n"]
    sig2 = L0[L0.holm_F5_day < 0.05][["city", "level", "gain", "p_day", "holm_F5_day"]]
    out += ["\nLevel-vs-zero tests significant at Holm 0.05 within F5 (day-cluster):\n", md(sig2, 4) if len(sig2) else "none\n"]


# ------------------------------------------------------------------ R5-c
def sec_c(D, out):
    out.append("\n## R5-c (M5): tail anatomy of changed cells (H = 20, p50, all days)\n")
    h = D.F["p50"]
    chg = changed_mask(h).values
    v = h.holdout_gain.values[chg].astype(float)
    cities = h.reset_index().city.values[chg]
    x_all = D.X["p50"]
    n_changed = len(v)
    out.append(f"Changed cells: {n_changed} of {len(x_all)} base cells; net gain {v.sum():.1f}; mean per changed cell {v.mean():.3f}; mean per base cell {x_all.mean():.3f}.\n")
    rows = []
    for c in CITIES + ["Pooled"]:
        vc = v if c == "Pooled" else v[cities == c]
        for thr in (1, 10, 30):
            big = vc[np.abs(vc) > thr]
            w, l = big[big > 0], big[big < 0]
            rows.append({"city": c, "threshold": thr, "n_big": len(big), "n_wins": len(w), "n_losses": len(l), "win_share": len(w) / max(1, len(big)),
                         "mean_win": float(w.mean()) if len(w) else np.nan, "mean_loss": float(l.mean()) if len(l) else np.nan,
                         "sum_wins": float(w.sum()), "sum_losses": float(l.sum()), "net_of_big": float(big.sum()),
                         "net_of_rest(|g|<=thr)": float(vc[np.abs(vc) <= thr].sum()), "total_net": float(vc.sum()),
                         "big_net_share_of_total": float(big.sum() / vc.sum()) if vc.sum() != 0 else np.nan})
    TH = pd.DataFrame(rows)
    TH.to_csv(R5 / "r5c_thresholds.csv", index=False)
    out += ["### large wins versus large losses by threshold on |gain| (changed cells)\n", md(TH[TH.city == "Pooled"]), "\n(per city in r5c_thresholds.csv)\n"]
    # deciles of |g| among changed cells: wins, losses, net
    a = np.abs(v)
    order = np.argsort(a, kind="stable")
    dec = np.array_split(order, 10)
    rows = []
    tot = v.sum()
    for k, ix in enumerate(dec):
        vv = v[ix]
        rows.append({"decile_of_|g|": k + 1, "|g|_min": float(a[ix].min()), "|g|_max": float(a[ix].max()), "n": len(ix), "n_wins": int((vv > 0).sum()),
                     "n_losses": int((vv < 0).sum()), "sum_wins": float(vv[vv > 0].sum()), "sum_losses": float(vv[vv < 0].sum()), "net": float(vv.sum()),
                     "share_of_net_gain": float(vv.sum() / tot)})
    DE = pd.DataFrame(rows)
    DE.to_csv(R5 / "r5c_abs_deciles.csv", index=False)
    out += ["\n### deciles of the absolute change |g| (decile 10 = the largest 10% of changes): wins, losses, net, share of total net gain\n", md(DE)]
    order = np.argsort(v, kind="stable")
    dec = np.array_split(order, 10)
    rows = []
    for k, ix in enumerate(dec):
        vv = v[ix]
        rows.append({"decile_of_g(signed)": k + 1, "g_min": float(vv.min()), "g_max": float(vv.max()), "n": len(ix), "sum": float(vv.sum()), "share_of_net_gain": float(vv.sum() / tot)})
    DS_ = pd.DataFrame(rows)
    DS_.to_csv(R5 / "r5c_signed_deciles.csv", index=False)
    out += ["\n### deciles of the signed gain (decile 1 = most negative): sum and share of total net gain\n", md(DS_)]
    # quantiles of per-cell gains (all base cells, zeros included) and winsorisation artefact
    qs = [0, 1, 2.5, 5, 10, 25, 50, 75, 90, 95, 97.5, 99, 100]
    Qa = np.percentile(x_all, qs)
    Qc = np.percentile(v, qs)
    QD = pd.DataFrame({"q": qs, "all_base_cells_g": Qa, "changed_cells_g": Qc})
    QD.to_csv(R5 / "r5c_quantiles.csv", index=False)
    out += ["\n### quantiles of the per-cell gain (all base cells with unchanged = 0; and changed cells only)\n", md(QD)]
    lo5, hi5 = np.percentile(x_all, [5, 95])
    low_removed = float(np.clip(x_all, lo5, None).sum() - x_all.sum())  # added back on the loss side
    up_removed = float(x_all.sum() - np.clip(x_all, None, hi5).sum())
    nl = int((x_all < lo5).sum())
    nu = int((x_all > hi5).sum())
    out.append(f"\n5/95 winsorising thresholds: {lo5:.2f} and {hi5:.2f}. Cells below the lower threshold: {nl}, their mean {x_all[x_all < lo5].mean():.2f} (mass pushed up to the "
               f"threshold {low_removed:.1f}, i.e. +{low_removed / len(x_all):.3f} per cell); cells above the upper threshold: {nu}, their mean {x_all[x_all > hi5].mean():.2f} "
               f"(mass cut {up_removed:.1f}, i.e. -{up_removed / len(x_all):.3f} per cell). Net effect on the mean {(low_removed - up_removed) / len(x_all):+.3f} "
               f"(mean {x_all.mean():.3f} -> {np.clip(x_all, lo5, hi5).mean():.3f}). The 95th percentile ({hi5:.1f}) lies at the lower edge of the cluster of large wins "
               f"(changed-cell quantiles 90/95/99: {np.percentile(v, 90):.1f}/{np.percentile(v, 95):.1f}/{np.percentile(v, 99):.1f}), so the upper clip trims each win by about "
               f"{up_removed / max(1, nu):.1f} on average, whereas the 5th percentile ({lo5:.1f}) lies inside the loss mass (mean loss below it {x_all[x_all < lo5].mean():.1f}, min {x_all.min():.1f}), "
               f"so the lower clip lifts each large loss by about {low_removed / max(1, nl):.1f} on average. Clipping at equal tail probabilities is therefore asymmetric in mass "
               f"({low_removed:.0f} added back versus {up_removed:.0f} removed): an artefact of the clip, "
               f"not a sign that the typical cell gains 1.65.\n")
    # robust estimators
    T = D.T
    X = x_all
    day = D.didx
    ab = np.abs(X)
    rows = []

    def add(label, kept_num, kept_den, note=""):
        pt, lo, hi, p, _ = ratio_boot(kept_num, kept_den, "day")
        _, wlo, whi, wp, _ = ratio_boot(kept_num, kept_den, "wk7")
        rows.append({"estimator": label, "estimate": pt, "lo": lo, "hi": hi, "wk7_lo": wlo, "wk7_hi": whi, "p_day": p, "note": note})

    ones = np.ones(len(X))
    add("mean (all base cells)", daymat(day, T, X)[:, 0], daymat(day, T, ones)[:, 0])
    for q in (99, 95, 90):
        c = float(np.percentile(ab, q))
        keep = ab <= c
        add(f"symmetric trim: drop base cells with |g| > q{q} of |g| (= {c:.2f})", daymat(day, T, X * keep)[:, 0], daymat(day, T, keep.astype(float))[:, 0],
            f"{int((~keep).sum())} cells dropped; threshold fixed")
    cch = np.abs(v)
    for q in (99, 95, 90):
        c = float(np.percentile(cch, q))
        keep = ab <= c
        add(f"symmetric trim: drop |g| > q{q} of |g| among changed cells (= {c:.2f})", daymat(day, T, X * keep)[:, 0], daymat(day, T, keep.astype(float))[:, 0],
            f"{int((~keep).sum())} cells dropped")
    for c in (1, 5, 10, 30, 50, 100):
        add(f"symmetric winsorising: clip g to [-{c}, {c}]", daymat(day, T, np.clip(X, -c, c))[:, 0], daymat(day, T, ones)[:, 0],
            f"{int((ab > c).sum())} cells clipped; estimates the mean of the clipped variable")
    for p_ in (0.01, 0.02, 0.05):
        lo_q, hi_q = np.percentile(X, [100 * p_, 100 * (1 - p_)])
        keep = (X >= lo_q) & (X <= hi_q)
        add(f"rank-symmetric trimming {int(p_ * 100)}% each tail of per-cell g ({lo_q:.1f}, {hi_q:.1f})", daymat(day, T, X * keep)[:, 0], daymat(day, T, keep.astype(float))[:, 0],
            f"{int((~keep).sum())} dropped")
    TR = pd.DataFrame(rows)
    # Huber M-estimates with day-cluster / week-block bootstrap
    nz = X != 0
    Xn, dn = X[nz], day[nz]
    zero_by_day = np.bincount(day[~nz], minlength=T).astype(float)
    sigma = float(np.median(np.abs(v - np.median(v))) / 0.6745)
    out.append(f"\nScale of changed cells: MAD-based sigma = {sigma:.2f}; 1.345 sigma = {1.345 * sigma:.2f}; median changed g = {np.median(v):.3f}.\n")

    def huber(c, Wd, iters=25):
        wn = Wd[:, dn]  # B x n_nonzero multiplicities
        wz = Wd @ zero_by_day  # B total weight of zero cells
        tot = wn.sum(1) + wz
        mu = (wn * Xn).sum(1) / tot
        for _ in range(iters):
            r = Xn[None, :] - mu[:, None]
            psi = np.where(np.abs(r) <= c, 1.0, c / np.maximum(np.abs(r), 1e-12))
            rz = -mu
            pz = np.where(np.abs(rz) <= c, 1.0, c / np.maximum(np.abs(rz), 1e-12))
            num = (wn * psi * Xn).sum(1) + wz * pz * 0.0
            den = (wn * psi).sum(1) + wz * pz
            mu = num / den
        return mu

    hub = []
    for c in (1, 5, 10, 1.345 * sigma, 30):
        pt = huber(c, np.ones((1, T)))[0]
        res = {}
        for method in ("day", "wk7"):
            Wd = weights(method, T, 800, 5)
            r = huber(c, Wd)
            res[method] = ci(r) + (boot_p(r),)
        hub.append({"estimator": f"Huber M-estimate of the per-cell location, c = {c:.2f}", "estimate": float(pt), "lo": res["day"][0], "hi": res["day"][1],
                    "wk7_lo": res["wk7"][0], "wk7_hi": res["wk7"][1], "p_day": res["day"][2], "note": "800 resamples; location, not mean (distribution is skewed)"})
    TR = pd.concat([TR, pd.DataFrame(hub)], ignore_index=True)
    TR.to_csv(R5 / "r5c_robust_estimators.csv", index=False)
    out += ["\n### symmetric robust estimators of the per-cell gain (day-cluster 95% CI; wk7 = weekly-block CI)\n", md(TR)]


# ------------------------------------------------------------------ R5-d
def sec_d(D, out):
    out.append("\n## R5-d (M6): city contributions and leave-one-city-out (H = 20, p50, all days)\n")
    X = D.X["p50"]
    T = D.T
    tot = X.sum()
    rows = []
    allcnt = len(X)
    for c in CITIES:
        m = D.mask(c)
        Mc = D.day(m, X, np.ones(len(X)))
        Mp = D.day(D.mask("Pooled"), X, np.ones(len(X)))
        W = weights("day", T)
        with np.errstate(invalid="ignore", divide="ignore"):
            r = (W @ Mc[:, 0]) / (W @ Mp[:, 0])
        wk = weights("wk7", T)
        with np.errstate(invalid="ignore", divide="ignore"):
            rw = (wk @ Mc[:, 0]) / (wk @ Mp[:, 0])
        rows.append({"city": c, "cells": int(m.sum()), "cell_share": m.sum() / allcnt, "net_gain": float(X[m].sum()), "share_of_pooled_net": float(X[m].sum() / tot),
                     "share_lo": ci(r)[0], "share_hi": ci(r)[1], "share_wk7_lo": ci(rw)[0], "share_wk7_hi": ci(rw)[1], "gain_per_cell": float(X[m].mean())})
    CS = pd.DataFrame(rows)
    CS.to_csv(R5 / "r5d_city_shares.csv", index=False)
    out += [f"Pooled net gain {tot:.1f} over {allcnt} base cells.\n", "### city shares of the pooled net gain (day-cluster CI of the share)\n", md(CS)]
    sets = [("all five", []), ("excluding Yantai", ["Yantai"]), ("excluding Jilin", ["Jilin"]), ("excluding Yantai and Jilin", ["Yantai", "Jilin"])]
    sets += [(f"excluding {c}", [c]) for c in CITIES if c not in ("Yantai", "Jilin")]
    sets += [("Yantai only", None), ("Jilin only", None)]
    rows = []
    for lab, ex in sets:
        if ex is None:
            m = D.mask("Yantai" if "Yantai" in lab else "Jilin")
        else:
            m = ~np.isin(D.city, ex)
        M = D.day(m, X, np.ones(len(X)), D.PC["p50"])
        r = {"subset": lab, "cities": int(len(set(D.city[m]))), "cells": int(m.sum())}
        for method in ("day", "wk7"):
            pt, lo, hi, p, _ = ratio_boot(M[:, 0], M[:, 1], method)
            r.update({f"gain_{method}": pt, f"lo_{method}": lo, f"hi_{method}": hi, f"p_{method}": p})
        ptp, lop, hip, _, _ = ratio_boot(M[:, 0], M[:, 2], "day")
        r.update({"pct": 100 * ptp, "pct_lo": 100 * lop, "pct_hi": 100 * hip})
        rows.append(r)
    LO = pd.DataFrame(rows)
    LO.to_csv(R5 / "r5d_leave_one_city_out.csv", index=False)
    out += ["\n### pooled gain per cell without cities (leave-one-city-out), day-cluster and weekly-block CIs\n", md(LO)]
    # H=20 p75 as well (capacity robust)
    rows = []
    for lvl in ("p75", "p90"):
        if lvl not in D.X:
            continue
        Xl = D.X[lvl]
        for lab, ex in sets[:4]:
            m = ~np.isin(D.city, ex)
            M = D.day(m, Xl, np.ones(len(Xl)))
            pt, lo, hi, p, _ = ratio_boot(M[:, 0], M[:, 1], "day")
            rows.append({"level": lvl, "subset": lab, "cells": int(m.sum()), "gain": pt, "lo": lo, "hi": hi, "p": p})
    out += ["\n### the same four subsets at p75 and p90\n", md(pd.DataFrame(rows))]


# ------------------------------------------------------------------ R5-e
def sec_e(D, out):
    out.append("\n## R5-e (S1): performance of the screen (H = 20, p50, all days)\n")
    h = D.F["p50"].reset_index()
    out.append("Columns inspected: row_bound, box_bound, combined_bound, exact_regret, exact_status, exact_seconds (no column holds the screen's own computation time). "
               "Statuses: " + ", ".join(f"{k} {v}" for k, v in h.exact_status.value_counts().items()) + ".\n")
    cert, skip = h[h.exact_status == "certified"], h[h.exact_status == "skipped"]
    srch = h[h.exact_status.isin(["exact_complete", "exact_unfinished"])]
    out.append(f"exact_seconds recorded: certified cells {int(cert.exact_seconds.notna().sum())} of {len(cert)}, skipped cells {int(skip.exact_seconds.notna().sum())} of {len(skip)}, "
               f"searched cells {int(srch.exact_seconds.notna().sum())} of {len(srch)}. The wall-clock time of the screen (row/box/combined bounds, certification test) "
               f"is NOT recorded in the cell files, so screen time against exact-search time cannot be reported from existing data; certified cells have no time at all.\n")
    out.append(f"Certified combined_bound values: max {cert.combined_bound.max():.3g} (certified means the combined bound is at most TOL = {TOL:g}): "
               f"{int((cert.combined_bound <= TOL).sum())} of {len(cert)} certified cells have combined_bound <= TOL.\n")
    rows = []
    for c in CITIES + ["Pooled"]:
        g = h if c == "Pooled" else h[h.city == c]
        rows.append({"city": c, "base_cells": len(g), "certified_share": float((g.exact_status == "certified").mean()),
                     "skipped_share": float((g.exact_status == "skipped").mean()), "unfinished_share": float((g.exact_status == "exact_unfinished").mean()),
                     "exact_complete_share": float((g.exact_status == "exact_complete").mean()),
                     "of_nonskipped_certified": float((g.exact_status == "certified").sum() / max(1, (g.exact_status != "skipped").sum()))})
    SH = pd.DataFrame(rows)
    SH.to_csv(R5 / "r5e_status_shares.csv", index=False)
    out += ["### certified / skipped / searched shares\n", md(SH)]
    # certified share with CI
    m_ = (h.exact_status == "certified").values
    dpos = {d: i for i, d in enumerate(D.dates)}
    di = h.date.map(dpos).values
    pt, lo, hi, _, _ = ratio_boot(np.bincount(di, weights=m_.astype(float), minlength=D.T), np.bincount(di, minlength=D.T).astype(float))
    out.append(f"\nPooled certified share {pt:.3f} [{lo:.3f}, {hi:.3f}] (day-cluster).\n")
    # tightness: exactly solved cells
    ex = h[(h.exact_status == "exact_complete") & h.exact_regret.notna()].copy()
    out.append(f"\nExactly solved cells (exact_complete): {len(ex)}; of these exact_regret > TOL: {int((ex.exact_regret > TOL).sum())}, "
               f"exact_regret <= TOL (fitted plan already optimal although the bound did not certify): {int((ex.exact_regret <= TOL).sum())}.\n")
    viol = int((ex.combined_bound < ex.exact_regret - 1e-7).sum())
    out.append(f"Bound validity check (combined_bound >= exact_regret on exactly solved cells): violations {viol}.\n")
    pos = ex[ex.exact_regret > TOL].copy()
    pos["ratio"] = pos.combined_bound / pos.exact_regret
    pos["gap"] = pos.combined_bound - pos.exact_regret
    qs = [5, 10, 25, 50, 75, 90, 95, 99]
    rows = []
    for c in CITIES + ["Pooled"]:
        g = pos if c == "Pooled" else pos[pos.city == c]
        r = {"city": c, "n": len(g), "geo_mean_ratio": float(np.exp(np.log(g.ratio).mean())), "mean_ratio": float(g.ratio.mean())}
        for q in qs:
            r[f"q{q}"] = float(np.percentile(g.ratio, q))
        r["within_10%"] = float((g.ratio <= 1.1).mean())
        r["within_50%"] = float((g.ratio <= 1.5).mean())
        r["within_2x"] = float((g.ratio <= 2).mean())
        r["within_5x"] = float((g.ratio <= 5).mean())
        r["exact(ratio<=1+1e-9)"] = float((g.ratio <= 1 + 1e-9).mean())
        rows.append(r)
    TI = pd.DataFrame(rows)
    TI.to_csv(R5 / "r5e_tightness.csv", index=False)
    out += ["\n### tightness: ratio combined_bound / exact_regret on exactly solved cells with positive regret (ratio >= 1)\n", md(TI)]
    # also on all exactly solved incl zero regret: bound > 0 while regret 0
    z = ex[ex.exact_regret <= TOL]
    out.append(f"\nExactly solved cells with zero regret but a positive bound: {int((z.combined_bound > TOL).sum())} of {len(z)} (ratio undefined); "
               f"their mean combined_bound {z.combined_bound.mean():.3f} (versus mean {pos.combined_bound.mean():.3f} on positive-regret cells).\n")
    # which bound component is binding
    comp = pd.DataFrame({"combined_is_min(row,box)": [float(np.isclose(ex.combined_bound, np.minimum(ex.row_bound, ex.box_bound)).mean())],
                         "median_row/regret(pos)": [float((pos.row_bound / pos.exact_regret).median())],
                         "median_box/regret(pos)": [float((pos.box_bound / pos.exact_regret).median())],
                         "median_combined/regret(pos)": [float(pos.ratio.median())]})
    out += ["\n### which bound is tight (exactly solved cells)\n", md(comp)]
    # bound size relative to prior cost
    pos["bound_pct_cost"] = 100 * pos.combined_bound / pos.prior_cost
    pos["regret_pct_cost"] = 100 * pos.exact_regret / pos.prior_cost
    out.append(f"\nMedian bound as % of prior cost {pos.bound_pct_cost.median():.2f}, median fitted regret {pos.regret_pct_cost.median():.2f}.\n")
    # operating curve: mean realised gain by bound bin among non-skipped cells
    nsk = h[h.exact_status != "skipped"].copy()
    nsk["g"] = D.F["p50"].reset_index().g_searched.fillna(0).values[(h.exact_status != "skipped").values]
    bins = [-1, TOL, 0.1, 0.5, 1, 2, 5, 10, 1e9]
    nsk["bin"] = pd.cut(nsk.combined_bound, bins)
    OC = nsk.groupby("bin", observed=True).agg(cells=("g", "size"), mean_gain=("g", "mean"), mean_bound=("combined_bound", "mean"),
                                                   share_searched=("exact_status", lambda s: float(s.isin(["exact_complete", "exact_unfinished"]).mean()))).reset_index()
    OC["bin"] = OC["bin"].astype(str)
    OC.to_csv(R5 / "r5e_operating_curve.csv", index=False)
    out += ["\n### realised gain per non-skipped cell by combined-bound bin (unchanged = 0; descriptive, no CI)\n", md(OC)]
    # time
    out.append("\n### exact search time (exact_seconds, recorded for searched cells only)\n")
    s = srch.copy()
    rows = []
    for c in CITIES + ["Pooled"]:
        g = s if c == "Pooled" else s[s.city == c]
        r = {"city": c, "searched_cells": len(g), "total_seconds": float(g.exact_seconds.sum()), "mean_s": float(g.exact_seconds.mean()),
             "median_s": float(g.exact_seconds.median()), "p90_s": float(np.percentile(g.exact_seconds, 90)), "max_s": float(g.exact_seconds.max()),
             "unfinished": int((g.exact_status == "exact_unfinished").sum()), "unfinished_mean_s": float(g[g.exact_status == "exact_unfinished"].exact_seconds.mean())}
        rows.append(r)
    TT = pd.DataFrame(rows)
    TT.to_csv(R5 / "r5e_search_time.csv", index=False)
    out.append(md(TT, 4))
    # estimated cost of certified cells: stratify by (city, multioption), fallback multioption, then global
    s["mo"] = s.multioption.clip(upper=8)
    key_cm = s.groupby(["city", "mo"]).exact_seconds.agg(["mean", "size"])
    key_m = s.groupby("mo").exact_seconds.mean()
    glob = s.exact_seconds.mean()
    c2 = cert.copy()
    c2["mo"] = c2.multioption.clip(upper=8)

    def est_row(r):
        k = (r.city, r.mo)
        if k in key_cm.index and key_cm.loc[k, "size"] >= 10:
            return key_cm.loc[k, "mean"]
        return key_m.get(r.mo, glob)

    c2["est_s"] = c2.apply(est_row, axis=1)
    # variant 2: regress log seconds on log (menu product proxy: components, multioption) -> simple strata on multioption only
    c2["est_s_global_by_mo"] = c2.mo.map(key_m).fillna(glob)
    # variant 3: lower-bound style: certified cells searched at the lowest-regret (unfinished excluded) -> median
    c2["est_s_median"] = c2.mo.map(s.groupby("mo").exact_seconds.median()).fillna(s.exact_seconds.median())
    rows = []
    for c in CITIES + ["Pooled"]:
        g = c2 if c == "Pooled" else c2[c2.city == c]
        sg = s if c == "Pooled" else s[s.city == c]
        tot_s = float(sg.exact_seconds.sum())
        r = {"city": c, "certified_cells": len(g), "mean_multioption_certified": float(g.multioption.mean()), "mean_multioption_searched": float(sg.multioption.mean()),
             "searched_seconds_actual": tot_s, "est_seconds_certified_city_x_mo": float(g.est_s.sum()),
             "est_seconds_certified_mo_only": float(g.est_s_global_by_mo.sum()), "est_seconds_certified_median_by_mo": float(g.est_s_median.sum()),
             "est_share_saved(city x mo)": float(g.est_s.sum() / (g.est_s.sum() + tot_s)),
             "est_share_saved(mo only)": float(g.est_s_global_by_mo.sum() / (g.est_s_global_by_mo.sum() + tot_s))}
        rows.append(r)
    ES = pd.DataFrame(rows)
    ES.to_csv(R5 / "r5e_time_saved_estimate.csv", index=False)
    out += ["\n### estimated exact-search time that certification avoided (certified cells priced at the mean exact_seconds of searched cells in the same (city, multioption) stratum, "
            "multioption capped at 8; fallback multioption-only; `mo only` and `median` columns are sensitivity)\n", md(ES, 3),
            f"\nSkipped cells ({len(skip)}, {len(skip) / len(h):.1%} of base cells) are skipped because the menu product exceeds 16,384; their search time is unknown and larger than that of searched cells, "
            "so the saving attributable to the size skip is not estimable from these files.\n"]
    out.append(f"Per-cell exact search maximum {s.exact_seconds.max():.3f} s (time limit appears to be 2 s: unfinished cells stop there). Total searched seconds pooled {s.exact_seconds.sum():.1f}; "
               f"mean {s.exact_seconds.mean():.4f} s per searched cell, median {s.exact_seconds.median():.4f} s: the exact search is already cheap at H = 20, "
               "so the compute saved by the screen is small in absolute terms here (the saving is in the long tail of the larger menus).\n")


# ------------------------------------------------------------------ main
def main():
    R5.mkdir(parents=True, exist_ok=True)
    D = Data()
    out = ["# R5 tables (round-5 internal review M1, M2, M5, M6, S1)\n",
           "Inputs: manuscript_results/r3/e4 (only files with a .done marker; H = 20). Bootstrap: 10,000 resamples of the 92 days (day-cluster) or of blocks of "
           "consecutive days (wk7/wk14 = non-overlapping 7/14-day blocks, mov7/mov14 = overlapping moving blocks), seed 0; statistic = ratio of sums; "
           f"gain per base cell with never-change = 0. Levels present: {', '.join(D.levels)}; common cells {len(D.idx)}; days {D.T}.\n"]
    sec_a(D, out)
    sec_b(D, out)
    sec_c(D, out)
    sec_d(D, out)
    sec_e(D, out)
    (R5 / "r5_tables.md").write_text("\n".join(out) + "\n")
    print("wrote", R5 / "r5_tables.md", len("\n".join(out)), "chars")


if __name__ == "__main__":
    main()
