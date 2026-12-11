"""Generate the LaTeX tables, the figure and the number list of the round-5 revision (tab_r5_*.tex, fig_r5_daily.pdf,
r5_numbers.txt in this directory) from the CSV files in ../manuscript_results/r5 (written by ../run_r5_stats.py and
../run_r5b_stats.py). Run after make_orsp_r3_tables.py and make_orsp_r4_tables.py, whose tables the article still uses
for the headline by city, the capacity family, the recorded-courier comparison, the out-of-sample rule and the
certificate check at H = 20. Nothing is typed by hand: every number comes from a CSV file.

Resampling: the tables of this script use the 10,000-resample bootstraps of the r5 files (seed 0), so a day-cluster
interval can differ in the last digit from the 2,000-resample interval of the r4 tables. One exception, marked in
r5_numbers.txt: the leave-two-cities-out gains at p75 and p90 exist only in r5_tables.md (no CSV); they are parsed from
that file."""
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

HERE = Path(__file__).resolve().parent
R5 = HERE.parent / "manuscript_results" / "r5"
OUT = HERE
CITIES = ["Jilin", "Yantai", "Shanghai", "Hangzhou", "Chongqing"]
M = "$-$"
NUM = []


def sg(x, nd=2):
    return f"{x:.{nd}f}".replace("-", M)


def pc(x, nd=0):
    return f"{100 * x:.{nd}f}\\%"


def ci(m, lo, hi, nd=2):
    return f"{sg(m, nd)} [{sg(lo, nd)}, {sg(hi, nd)}]"


def pv(p):
    return "$<$0.01" if p < 0.005 else (f"{p:.3f}" if 0.01 <= p < 0.1 else f"{p:.2f}")


def tabular(rows, spec, header, pre=""):
    out = [r"\begin{tabular}{" + spec + "}", r"\toprule", pre + header + r"\\", r"\midrule"]
    for r in rows:
        out.append(r if isinstance(r, str) else " & ".join(r) + r"\\")
    out += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(out) + "\n"


def write(name, body):
    (OUT / name).write_text(body)


def note(key, value):
    NUM.append(f"{key}: {value}")


def rd(name):
    return pd.read_csv(R5 / name)


# ------------------------------------------------------------------------------------------------ inputs
hci = rd("r5a_headline_ci.csv").set_index("bootstrap")
lvb = rd("r5a_levels_block.csv")
dq = rd("r5a_daily_quantiles.csv").set_index("series")
acf = rd("r5a_acf.csv")
eoperm = rd("r5a_even_odd_permutation.csv")
eostat = rd("r5a_even_odd_status.csv").set_index("measure")
hist = rd("r5a_hist_pooled_days.csv")
sens = rd("r5b_a_sensitivity.csv")
svar = rd("r5b_a_variant_status.csv").set_index("variant")
skip = rd("r5b_b_skipped.csv").set_index("city")
srch = rd("r5b_b_searched_compare.csv").set_index("city")
aug = rd("r5b_b_augmented_headline.csv").set_index("city")
ctime = rd("r5b_c_certified_time.csv").set_index("city")
gprod = rd("r5b_c_graph_product.csv").set_index("status")
stim = rd("r5b_c_screen_timing.csv").set_index("status")
cl = rd("r5b_city_level.csv")
cc = rd("r5b_contrasts_city.csv")
holm = rd("r5b_holm_families.csv")
thr = rd("r5c_thresholds.csv")
adec = rd("r5c_abs_deciles.csv")
rob = rd("r5c_robust_estimators.csv").set_index("estimator")
qnt = rd("r5c_quantiles.csv")
share = rd("r5d_city_shares.csv").set_index("city")
loo = rd("r5d_leave_one_city_out.csv").set_index("subset")
curve = rd("r5e_operating_curve.csv")
sstat = rd("r5e_status_shares.csv").set_index("city")
tight = rd("r5e_tightness.csv").set_index("city")
stime = rd("r5e_search_time.csv").set_index("city")
saved = rd("r5e_time_saved_estimate.csv").set_index("city")

VARS = [("default", "Default (charge 5, 25 km/h, 8 min)"), ("feelo", "Transfer charge 2.5"), ("feehi", "Transfer charge 10"),
        ("spd15", "Speed 15 km/h"), ("spd40", "Speed 40 km/h"), ("resp4", "Response allowance 4 min"),
        ("resp15", "Response allowance 15 min")]
SHORT = {"default": "Default", "feelo": "Charge 2.5", "feehi": "Charge 10", "spd15": "15 km/h", "spd40": "40 km/h", "resp4": "4 min",
         "resp15": "15 min"}

# ================================================================================================ main text
# ---- sensitivity to the assumed operational inputs (pooled)
rows = []
for v, lab in VARS:
    x = sens[(sens.variant == v) & (sens.city == "Pooled")].iloc[0]
    if v == "default":
        rows.append([lab, ci(x.gain_per_cell, x.gpc_lo, x.gpc_hi), ci(x.pct_of_prior, x.pct_lo, x.pct_hi), "", ""])
    else:
        rows.append([lab + (f" ({int(x.base_cells):,} cells)" if int(x.base_cells) != 13506 else ""), ci(x.gain_per_cell, x.gpc_lo, x.gpc_hi), ci(x.pct_of_prior, x.pct_lo, x.pct_hi),
                     f"{ci(x.contrast_per_cell, x.con_lo, x.con_hi)} ({pv(x.con_p)})", pc(x.status_changed_share, 1)])
    note(f"sensitivity {v}", f"cells {int(x.base_cells)} gain {x.gain_per_cell:.3f} [{x.gpc_lo:.3f},{x.gpc_hi:.3f}] pct {x.pct_of_prior:.3f} "
         f"[{x.pct_lo:.3f},{x.pct_hi:.3f}] contrast {x.contrast_per_cell:.3f} [{x.con_lo:.3f},{x.con_hi:.3f}] p {x.con_p:.4f} "
         f"status changed {x.status_changed_share:.4f}")
rows.insert(1, r"\midrule")
write("tab_r5_sens.tex", tabular(rows, "lrrrr",
      r"Variant & \shortstack{Gain per cell\\{[}95\% CI{]}} & \shortstack{\% of route cost\\{[}95\% CI{]}} & "
      r"\shortstack{Minus default per cell\\{[}95\% CI{]} ($p$)} & \shortstack{Status\\changed}"))
note("sensitivity min lower bound over variants", f"{sens[(sens.city == 'Pooled')].gpc_lo.min():.3f}")
for v in ("feelo", "feehi"):
    xs = sens[(sens.variant == v)].set_index("city")
    note(f"sensitivity {v} significant (CI excludes 0) cities",
         ", ".join(c for c in CITIES if xs.loc[c].gpc_lo > 0) or "none")
xs = sens[(sens.variant == "default")].set_index("city")
note("sensitivity default significant (CI excludes 0, 10,000 resamples) cities", ", ".join(c for c in CITIES if xs.loc[c].gpc_lo > 0))

# ---- leave-cities-out
rows = []
LOO = [("all five", "All five cities"), ("excluding Yantai", "Without Yantai"), ("excluding Jilin", "Without Jilin"),
       ("excluding Yantai and Jilin", "Without Yantai and Jilin")]
for k, lab in LOO:
    x = loo.loc[k]
    rows.append([lab, f"{int(x.cells):,}", ci(x.gain_day, x.lo_day, x.hi_day), ci(x.pct, x.pct_lo, x.pct_hi), pv(x.p_day)])
    note(f"leave out {k}", f"cells {int(x.cells)} gain {x.gain_day:.3f} [{x.lo_day:.3f},{x.hi_day:.3f}] p {x.p_day:.4f} "
         f"pct {x.pct:.3f} [{x.pct_lo:.3f},{x.pct_hi:.3f}]; weekly blocks [{x.lo_wk7:.3f},{x.hi_wk7:.3f}]")
write("tab_r5_loo.tex", tabular(rows, "lrrrr", r"Cities included & Cells & \shortstack{Gain per cell\\{[}95\% CI{]}} & "
                                r"\shortstack{\% of route cost\\{[}95\% CI{]}} & $p$"))
for c in CITIES:
    s = share.loc[c]
    note(f"city share of net gain {c}", f"{s.share_of_pooled_net:.3f} (net {s.net_gain:.1f}, cells {int(s.cells)})")

# p75 and p90 without Yantai and Jilin: only in r5_tables.md
md = (R5 / "r5_tables.md").read_text()
blk = md.split("### the same four subsets at p75 and p90")[1].split("## R5-e")[0]
for line in blk.splitlines():
    f = [t.strip() for t in line.strip("|").split("|")]
    if len(f) == 6 and f[0] in ("p75", "p90") and f[1] in ("excluding Yantai and Jilin", "all five"):
        note(f"leave out {f[1]} at {f[0]} [parsed from r5_tables.md, no CSV]", f"gain {float(f[3]):.3f} [{float(f[4]):.3f},{float(f[5]):.3f}] p {float(f[6]) if len(f) > 6 else float('nan')}"
             if len(f) > 6 else f"gain {float(f[2]):.3f} cells {f[2]}")
LOO75 = {}
for line in blk.splitlines():
    f = [t.strip() for t in line.strip("|").split("|")]
    if len(f) == 7 and f[0] in ("p75", "p90") and f[1] == "excluding Yantai and Jilin":
        LOO75[f[0]] = (float(f[3]), float(f[4]), float(f[5]))
        note(f"without Yantai and Jilin at {f[0]} [r5_tables.md]", f"{float(f[3]):.3f} [{float(f[4]):.3f}, {float(f[5]):.3f}] cells {f[2]}")

# ---- adjacent capacity contrasts: four contrasts (the by-construction step to 'no limit' is dropped), Holm over four
CON = [("p40 minus p30", "p40 vs p30"), ("p50 minus p40", "p50 vs p40"), ("p75 minus p50", "p75 vs p50"), ("p90 minus p75", "p90 vs p75")]
rows = []
for k, lab in CON:
    x = cc[(cc.city == "Pooled") & (cc.contrast == k)].iloc[0]
    rows.append([lab, ci(x.diff_day, x.lo_day, x.hi_day), f"{pv(x.p_day)} ({pv(x.holm_F2_day)})", ci(x.diff_wk7, x.lo_wk7, x.hi_wk7),
                 ci(x.pp_day, x.pp_lo_day, x.pp_hi_day)])
    note(f"contrast {k}", f"{x.diff_day:.3f} [{x.lo_day:.3f},{x.hi_day:.3f}] p {x.p_day:.4f} holm4 {x.holm_F2_day:.4f} weekly [{x.lo_wk7:.3f},{x.hi_wk7:.3f}] "
         f"p_wk7 {x.p_wk7:.4f} pp {x.pp_day:.3f} [{x.pp_lo_day:.3f},{x.pp_hi_day:.3f}]")
write("tab_r5_contrast.tex", tabular(rows, "lrrrr",
      r"Contrast (later minus earlier) & \shortstack{Cost units per cell\\{[}95\% CI{]}} & \shortstack{$p$ (Holm $p$,\\4 contrasts)} & "
      r"\shortstack{Weekly blocks\\{[}95\% CI{]}} & \shortstack{Pct. points\\{[}95\% CI{]}}"))
x = cc[(cc.city == "Pooled") & (cc.contrast == "uncap minus p90")].iloc[0]
note("contrast uncap minus p90 (by construction; not in the table)", f"{x.diff_day:.3f} [{x.lo_day:.3f},{x.hi_day:.3f}] p {x.p_day:.4f}")
for _, h in holm.iterrows():
    note(f"holm family {h.family} [{h.bootstrap}]", f"tests {int(h.tests)} min holm {h.min_holm_p:.4f} p90-p75 {h['holm_p90-p75_pooled']:.4f}")

# ---- Section 6 methods on the recorded cells
S, R, A_ = skip.loc["Pooled"], srch.loc["Pooled"], aug.loc["Pooled"]
nsk, nse = int(S.skipped_cells), int(R.searched_cells)
rows = [r"\multicolumn{4}{l}{\emph{Cells beyond exact search (graph product above 16,384): " + f"{nsk:,}" + r" cells}}\\",
        ["LP proposal", ci(S.lp_gain_per_cell, S.lp_lo, S.lp_hi), ci(S.lp_pct, S.lp_pct_lo, S.lp_pct_hi), ""],
        ["Paired sample certificate", ci(S.pc_gain_per_cell, S.pc_lo, S.pc_hi), ci(S.pc_pct, S.pc_pct_lo, S.pc_pct_hi), ""],
        r"\midrule",
        r"\multicolumn{4}{l}{\emph{Cells in which exact search runs: " + f"{nse:,}" + r" cells}}\\",
        ["Exact search", ci(R.exact_per_cell, R.exact_lo, R.exact_hi), sg(R.exact_pct), ""],
        ["LP proposal", ci(R.lp_per_cell, R.lp_lo, R.lp_hi), sg(R.lp_pct), f"{ci(R.lp_minus_exact, R.lpx_lo, R.lpx_hi)} ({pv(R.lpx_p)})"],
        ["Paired sample certificate", ci(R.pc_per_cell, R.pc_lo, R.pc_hi), sg(R.pc_pct), f"{ci(R.pc_minus_exact, R.pcx_lo, R.pcx_hi)} ({pv(R.pcx_p)})"],
        r"\midrule",
        r"\multicolumn{4}{l}{\emph{All " + f"{int(A_.base_cells):,}" + r" cells, skipped cells handled by the rule named}}\\",
        ["Prior-mean plan (headline)", ci(A_.default_per_cell, A_.default_lo, A_.default_hi), ci(A_.default_pct, A_.default_pct_lo, A_.default_pct_hi), ""],
        ["LP proposal", ci(A_.with_LP_per_cell, A_.with_LP_lo, A_.with_LP_hi), ci(A_.with_LP_pct, A_.with_LP_pct_lo, A_.with_LP_pct_hi),
         f"{ci(A_.LP_minus_default, A_.LP_md_lo, A_.LP_md_hi)} ({pv(A_.LP_md_p)})"],
        ["Paired sample certificate", ci(A_.with_pc_per_cell, A_.with_pc_lo, A_.with_pc_hi), ci(A_.with_pc_pct, A_.with_pc_pct_lo, A_.with_pc_pct_hi),
         f"{ci(A_.pc_minus_default, A_.pc_md_lo, A_.pc_md_hi)} ({pv(A_.pc_md_p)})"]]
write("tab_r5_methods.tex", tabular(rows, "lrrr",
      r"Rule & \shortstack{Gain per cell\\{[}95\% CI{]}} & \shortstack{\% of route cost\\{[}95\% CI{]}} & "
      r"\shortstack{Difference per cell\\{[}95\% CI{]} ($p$)}"))
note("skipped cells", f"{nsk} of {int(A_.base_cells)} = {nsk / A_.base_cells:.4f}; LP median seconds {S.lp_sec_median:.4f} total {S.lp_sec_total:.1f}; "
     f"LP changes plan {S.lp_changes_plan_share:.4f}")
note("skipped LP", f"{S.lp_gain_per_cell:.3f} [{S.lp_lo:.3f},{S.lp_hi:.3f}] pct {S.lp_pct:.3f} [{S.lp_pct_lo:.3f},{S.lp_pct_hi:.3f}] share of LP changes losing {S.lp_share_negative:.3f}")
note("skipped paired certificate", f"{S.pc_gain_per_cell:.3f} [{S.pc_lo:.3f},{S.pc_hi:.3f}] pct {S.pc_pct:.3f} [{S.pc_pct_lo:.3f},{S.pc_pct_hi:.3f}] adopt {S.pc_adopt_rate:.3f} "
     f"adopted share negative {S.pc_adopted_share_negative:.3f}")
note("searched cells", f"{nse}; exact {R.exact_per_cell:.3f} LP {R.lp_per_cell:.3f} pc {R.pc_per_cell:.3f}; LP/exact {R.lp_share_of_exact:.3f}; LP minus exact "
     f"{R.lp_minus_exact:.3f} [{R.lpx_lo:.3f},{R.lpx_hi:.3f}] p {R.lpx_p:.4f}; pc minus exact {R.pc_minus_exact:.3f} [{R.pcx_lo:.3f},{R.pcx_hi:.3f}] p {R.pcx_p:.4f}; "
     f"pc adopt {R.pc_adopt_rate:.3f}; exact changes {R.exact_changed_share:.3f} LP changes {R.lp_changes_plan_share:.3f}")
note("augmented headline LP", f"{A_.with_LP_per_cell:.3f} [{A_.with_LP_lo:.3f},{A_.with_LP_hi:.3f}] pct {A_.with_LP_pct:.3f} [{A_.with_LP_pct_lo:.3f},{A_.with_LP_pct_hi:.3f}] "
     f"change {A_.LP_minus_default:.3f} [{A_.LP_md_lo:.3f},{A_.LP_md_hi:.3f}]")
note("augmented headline pc", f"{A_.with_pc_per_cell:.3f} [{A_.with_pc_lo:.3f},{A_.with_pc_hi:.3f}] pct {A_.with_pc_pct:.3f}")
for c in CITIES:
    note(f"skipped {c}", f"cells {int(skip.loc[c].skipped_cells)} LP {skip.loc[c].lp_gain_per_cell:.3f} [{skip.loc[c].lp_lo:.3f},{skip.loc[c].lp_hi:.3f}] pct {skip.loc[c].lp_pct:.3f}; "
         f"augmented change {aug.loc[c].LP_minus_default:.3f} [{aug.loc[c].LP_md_lo:.3f},{aug.loc[c].LP_md_hi:.3f}]")

# ---- screen: operating curve
LABB = {"(-1.0, 1e-09]": "Certified (bound 0)", "(1e-09, 0.1]": "0 to 0.1", "(0.1, 0.5]": "0.1 to 0.5", "(0.5, 1.0]": "0.5 to 1",
        "(1.0, 2.0]": "1 to 2", "(2.0, 5.0]": "2 to 5", "(5.0, 10.0]": "5 to 10", "(10.0, 1000000000.0]": "Above 10"}
rows = []
for _, r in curve.iterrows():
    rows.append([LABB[r.bin], f"{int(r.cells):,}", sg(r.mean_bound, 2), sg(r.mean_gain, 2)])
    note(f"operating curve {r.bin}", f"cells {int(r.cells)} mean gain {r.mean_gain:.3f} mean bound {r.mean_bound:.3f}")
write("tab_r5_curve.tex", tabular(rows, "lrrr", r"Combined bound & Cells & Mean bound & \shortstack{Mean realised\\gain per cell}"))
n_ns = int(curve.cells.sum())
note("operating curve cells total (non-skipped)", n_ns)
cv = curve.set_index("bin")
lo_bins = curve.iloc[1:5]
note("mean gain over bins with bound in (0,2]", f"{(lo_bins.mean_gain * lo_bins.cells).sum() / lo_bins.cells.sum():.3f} on {int(lo_bins.cells.sum())} cells")
hi_bins = curve.iloc[6:]
note("mean gain over bins with bound above 5", f"{(hi_bins.mean_gain * hi_bins.cells).sum() / hi_bins.cells.sum():.3f} on {int(hi_bins.cells.sum())} cells")

# ---- screen: validity, tightness, status (numbers)
tp = tight.loc["Pooled"]
note("tightness pooled", f"n {int(tp.n)} median ratio {tp.q50:.3f} within10 {tp['within_10%']:.3f} within50 {tp['within_50%']:.3f} within2x {tp.within_2x:.3f} within5x {tp.within_5x:.3f} "
     f"exact {tp['exact(ratio<=1+1e-9)']:.3f}")
for c in ("Hangzhou", "Chongqing", "Jilin", "Yantai", "Shanghai"):
    note(f"tightness median {c}", f"{tight.loc[c].q50:.3f}")
mt = md.split("Bound validity check")[1].split("###")[0]
note("bound validity [parsed from r5_tables.md]", mt.strip().splitlines()[0])
ct = ctime.loc["Pooled"]
note("certified cells", f"{int(ct.certified_cells)} (cert file); screen seconds {ct.screen_total_s_certified:.1f}; exact search the screen avoided {ct.cert_exact_total_s:.1f}; "
     f"fitted regret violations {int(ct.regret_violations_gt_TOL)} of {int(ct.certified_cells)}; max regret {ct.regret_max:.2e}")
note("screen seconds all cells", f"{stim.loc['all screens'].screen_total_s:.0f}; skipped {stim.loc['skipped (skm file)'].screen_total_s:.0f}; searched {stim.loc['searched (skm file)'].screen_total_s:.0f}; "
     f"certified {stim.loc['certified (cert file)'].screen_total_s:.1f}")
note("exact search seconds on searched cells", f"{stime.loc['Pooled'].total_seconds:.0f}; mean {stime.loc['Pooled'].mean_s:.3f}; median {stime.loc['Pooled'].median_s:.4f}")
note("LP seconds on skipped cells", f"{S.lp_sec_total:.1f}")
note("graph product median certified / searched / skipped", f"{gprod.loc['certified'].gp_median:.0f} / {gprod.loc['searched'].gp_median:.0f} / {gprod.loc['skipped'].gp_median:.0f}")
note("certified share", f"{sstat.loc['Pooled'].certified_share:.4f}; non-skipped {sstat.loc['Pooled'].of_nonskipped_certified:.3f}")
for c in CITIES:
    note(f"status {c}", f"cert {sstat.loc[c].certified_share:.3f} skipped {sstat.loc[c].skipped_share:.3f}")

# ================================================================================================ ESM tables
# ---- headline under five bootstraps
rows = []
for k, lab in [("day-cluster (existing)", "Resampled days (2,000 resamples in the article; 10,000 here)"), ("weekly blocks, 7 days", "Calendar weeks (7-day blocks)"),
               ("blocks of 14 days", "Fortnights (14-day blocks)"), ("moving blocks, 7 days", "Moving 7-day blocks"), ("moving blocks, 14 days", "Moving 14-day blocks")]:
    x = hci.loc[k]
    rows.append([lab, ci(x.gain_per_cell, x.lo, x.hi), ci(x.pct_of_cost, x.pct_lo, x.pct_hi)])
    note(f"headline bootstrap {k}", f"{x.gain_per_cell:.3f} [{x.lo:.3f},{x.hi:.3f}] pct {x.pct_of_cost:.3f} [{x.pct_lo:.3f},{x.pct_hi:.3f}]")
write("tab_r5_boot.tex", tabular(rows, "lrr", r"Bootstrap & \shortstack{Gain per cell\\{[}95\% CI{]}} & \shortstack{\% of route cost\\{[}95\% CI{]}}"))

# ---- capacity family under day and weekly blocks
LEV = ["p30", "p40", "p50", "p75", "p90"]
rows = []
for v in LEV:
    d = lvb[(lvb.level == v) & (lvb.bootstrap == "day")].iloc[0]
    w = lvb[(lvb.level == v) & (lvb.bootstrap == "wk7")].iloc[0]
    w14 = lvb[(lvb.level == v) & (lvb.bootstrap == "wk14")].iloc[0]
    rows.append([v, ci(d.gain, d.lo, d.hi), ci(w.gain, w.lo, w.hi), ci(w14.gain, w14.lo, w14.hi)])
    note(f"capacity {v} bootstraps", f"day [{d.lo:.3f},{d.hi:.3f}] wk7 [{w.lo:.3f},{w.hi:.3f}] wk14 [{w14.lo:.3f},{w14.hi:.3f}] gain {d.gain:.3f}")
write("tab_r5_levels.tex", tabular(rows, "lrrr", r"Capacity & \shortstack{Resampled days\\{[}95\% CI{]}} & \shortstack{Calendar weeks\\{[}95\% CI{]}} & \shortstack{Fortnights\\{[}95\% CI{]}}"))

# ---- daily gain distribution
LABS = {"pooled day": "Five cities pooled", "Jilin city-day": "Jilin", "Yantai city-day": "Yantai", "Shanghai city-day": "Shanghai",
        "Hangzhou city-day": "Hangzhou", "Chongqing city-day": "Chongqing", "all city-days": "All city-days (460)"}
rows = []
for k, lab in LABS.items():
    x = dq.loc[k]
    rows.append([lab, sg(x["mean"]), sg(x.sd), sg(x.q0, 1), sg(x.q25), sg(x.q50), sg(x.q75), sg(x.q100, 1), pc(x.share_negative)])
    if k == "pooled day":
        note("daily gain pooled", f"n {int(x.n)} mean {x['mean']:.3f} sd {x.sd:.3f} min {x.q0:.3f} q25 {x.q25:.3f} median {x.q50:.3f} q75 {x.q75:.3f} max {x.q100:.3f} "
             f"negative days {int(x.n_negative)} ({x.share_negative:.3f})")
rows.insert(1, r"\midrule")
write("tab_r5_daily.tex", tabular(rows, "lrrrrrrrr", r"Series & Mean & SD & Min & Q1 & Median & Q3 & Max & \shortstack{Share of\\negative days}"))
a1 = acf[(acf.series == "pooled day") & (acf.lag == 1)].iloc[0]
note("lag-1 autocorrelation of the pooled daily gain", f"{a1.acf:.3f} (permutation p {a1.perm_p:.3f}; 95% band [{a1.null_lo:.3f},{a1.null_hi:.3f}])")

fig, ax = plt.subplots(figsize=(5.6, 2.6))
ax.bar((hist.bin_lo + hist.bin_hi) / 2, hist.pooled_days, width=0.45, color="0.55", edgecolor="black", hatch="//", linewidth=0.5)
ax.axvline(0, color="black", linewidth=0.8)
ax.set_xlabel("Gain per cell on the day (cost units)")
ax.set_ylabel("Days")
fig.tight_layout()
fig.savefig(OUT / "fig_r5_daily.pdf")
plt.close(fig)

# ---- even/odd split
rows = []
for k, lab in [("share skipped", "Share of cells skipped on size"), ("share exact_unfinished", "Share stopped at two seconds"),
               ("share certified", "Share certified"), ("share plan changed (of base cells)", "Share of cells with a changed plan"),
               ("share of changed cells with gain>0", "Changed cells that gain"), ("share of changed cells with gain<0", "Changed cells that lose"),
               ("mean gain of changed cells", "Mean gain of a changed cell"), ("mean fitted regret of changed cells", "Mean fitted regret of a changed cell"),
               ("mean prior cost of base cells", "Mean prior cost per cell")]:
    x = eostat.loc[k]
    f = (lambda v: pc(v, 1)) if k.startswith("share") else (lambda v: sg(v, 2) if "cost" not in k else sg(v, 1))
    rows.append([lab, f(x.even), f(x.odd), f"{sg(x.even_minus_odd, 3 if k.startswith('share') else 2)} ({pv(x.p)})"])
write("tab_r5_evenodd.tex", tabular(rows, "lrrr", r"Measure & Even-index days & Odd-index days & \shortstack{Even minus odd\\($p$)}"))
for _, r in eoperm.iterrows():
    note(f"even/odd permutation: {r.test}", f"p {r.p_two_sided:.4f} (null sd {r.null_sd:.3f})")

# ---- tails
rows = []
tp_ = thr[thr.city == "Pooled"].set_index("threshold")
for t_ in (1, 10, 30):
    x = tp_.loc[t_]
    rows.append([f"{t_}", f"{int(x.n_big):,}", f"{int(x.n_wins):,}", f"{int(x.n_losses):,}", pc(x.win_share), sg(x.mean_win, 1), sg(x.mean_loss, 1)])
    note(f"large changes |gain| > {t_}", f"n {int(x.n_big)} wins {int(x.n_wins)} losses {int(x.n_losses)} win share {x.win_share:.3f} mean win {x.mean_win:.2f} mean loss {x.mean_loss:.2f}")
write("tab_r5_tails.tex", tabular(rows, "rrrrrrr", r"$|$gain$|>$ & Changed cells & Wins & Losses & Win share & Mean win & Mean loss"))

rows = []
for _, r in adec.iterrows():
    k = int(r["decile_of_|g|"])
    rows.append([f"{k}", f"{sg(r['|g|_min'], 2)} to {sg(r['|g|_max'], 2)}", f"{int(r.n_wins)}", f"{int(r.n_losses)}", sg(r.net, 0), pc(r.share_of_net_gain)])
note("top decile of |g|", f"share of net gain {adec.iloc[-1].share_of_net_gain:.3f}; deciles 8-10 {adec.iloc[7:].share_of_net_gain.sum():.3f}")
write("tab_r5_deciles.tex", tabular(rows, "rlrrrr", r"Decile & $|$gain$|$ range & Wins & Losses & Net gain & \shortstack{Share of\\net gain}"))

ROB = [("mean (all base cells)", "Mean over all cells"),
       ("rank-symmetric trimming 1% each tail of per-cell g (-51.6, 51.7)", "Trim 1\\% of the cells in each tail"),
       ("rank-symmetric trimming 2% each tail of per-cell g (-40.1, 51.3)", "Trim 2\\% in each tail"),
       ("rank-symmetric trimming 5% each tail of per-cell g (-13.2, 38.3)", "Trim 5\\% in each tail"),
       ("symmetric winsorising: clip g to [-100, 100]", "Clip the gain to $[-100,100]$"),
       ("symmetric winsorising: clip g to [-50, 50]", "Clip to $[-50,50]$"), ("symmetric winsorising: clip g to [-30, 30]", "Clip to $[-30,30]$"),
       ("symmetric winsorising: clip g to [-10, 10]", "Clip to $[-10,10]$"), ("symmetric winsorising: clip g to [-1, 1]", "Clip to $[-1,1]$")]
rows = []
for k, lab in ROB:
    x = rob.loc[k]
    rows.append([lab, ci(x.estimate, x.lo, x.hi)])
    note(f"robust {k}", f"{x.estimate:.3f} [{x.lo:.3f},{x.hi:.3f}]")
rows.insert(1, r"\midrule")
write("tab_r5_robust.tex", tabular(rows, "lr", r"Estimator & \shortstack{Gain per cell\\{[}95\% CI{]}}"))
q = qnt.set_index("q")
note("winsorising thresholds 5/95", f"{q.loc[5.0].all_base_cells_g:.2f} and {q.loc[95.0].all_base_cells_g:.2f}")
mm = re.search(r"5/95 winsorising thresholds: ([-\d.]+) and ([-\d.]+)\. Cells below the lower threshold: (\d+), their mean ([-\d.]+) \(mass pushed up to the threshold ([\d.]+).*?"
               r"cells above the upper threshold: (\d+), their mean ([\d.]+) \(mass cut ([\d.]+)", md, re.S)
note("5/95 winsorising mass [parsed from r5_tables.md]", ", ".join(mm.groups()) if mm else "not found")
note("quantiles of the per-cell gain, changed cells (median / q25 / q75)", f"{q.loc[50.0].changed_cells_g:.3f} / {q.loc[25.0].changed_cells_g:.3f} / {q.loc[75.0].changed_cells_g:.3f}")

# ---- city shares and leave-out (p50), plus per-city p90 minus p75
rows = []
for c in CITIES:
    s = share.loc[c]
    rows.append([c, f"{int(s.cells):,}", sg(s.net_gain, 0), pc(s.share_of_pooled_net), f"{sg(s.share_lo * 100, 0)} to {sg(s.share_hi * 100, 0)}\\%"])
write("tab_r5_cityshare.tex", tabular(rows, "lrrrr", r"City & Cells & Net gain & \shortstack{Share of\\pooled net gain} & \shortstack{95\% CI of\\the share}"))

rows = []
for c in CITIES + ["Pooled"]:
    x = cc[(cc.city == c) & (cc.contrast == "p90 minus p75")].iloc[0]
    rows.append([c if c != "Pooled" else r"\emph{Pooled}", ci(x.diff_day, x.lo_day, x.hi_day), pv(x.p_day), ci(x.pp_day, x.pp_lo_day, x.pp_hi_day)])
    note(f"p90 minus p75 {c}", f"{x.diff_day:.3f} [{x.lo_day:.3f},{x.hi_day:.3f}] p {x.p_day:.4f}; pp {x.pp_day:.3f} [{x.pp_lo_day:.3f},{x.pp_hi_day:.3f}]")
rows.insert(-1, r"\midrule")
write("tab_r5_p90p75.tex", tabular(rows, "lrrr", r"City & \shortstack{Cost units per cell\\{[}95\% CI{]}} & $p$ & \shortstack{Percentage points\\{[}95\% CI{]}}"))

# ---- Holm families
rows = []
for _, h in holm.iterrows():
    rows.append([h.family.replace("%", r"\%").replace("paper's Table 6", "Table 6 of the article"), h.bootstrap.replace("wk7", "weekly blocks").replace("day", "resampled days"),
                 f"{int(h.tests)}", pv(h["holm_p90-p75_pooled"])])
write("tab_r5_holm.tex", tabular(rows, "lllr", r"Family of tests & Bootstrap & Tests & \shortstack{Holm $p$ of\\p90 vs p75}"))

# ---- sensitivity by city
rows = []
for c in CITIES + ["Pooled"]:
    row = [c if c != "Pooled" else r"\emph{Pooled}"]
    for v, _ in VARS:
        x = sens[(sens.variant == v) & (sens.city == c)].iloc[0]
        row.append(sg(x.gain_per_cell) + ("$^{*}$" if x.gpc_lo > 0 else ""))
    rows.append(row)
rows.insert(-1, r"\midrule")
write("tab_r5_sens_city.tex", tabular(rows, "lrrrrrrr", "City & " + " & ".join(SHORT[v] for v, _ in VARS)))

# ---- cells beyond exact search, by city
rows = []
for c in CITIES + ["Pooled"]:
    x = skip.loc[c]
    rows.append([c if c != "Pooled" else r"\emph{Pooled}", f"{int(x.skipped_cells):,}", ci(x.lp_gain_per_cell, x.lp_lo, x.lp_hi, 2), pc(x.lp_share_negative),
                 ci(x.pc_gain_per_cell, x.pc_lo, x.pc_hi, 2), pc(x.pc_adopt_rate)])
rows.insert(-1, r"\midrule")
write("tab_r5_skipcity.tex", tabular(rows, "lrrrrr",
      r"City & \shortstack{Skipped\\cells} & \shortstack{LP proposal\\{[}95\% CI{]}} & \shortstack{LP changes\\that lose} & \shortstack{Paired certificate\\{[}95\% CI{]}} & "
      r"\shortstack{Certificate\\adopts}"))
rows = []
for c in CITIES + ["Pooled"]:
    x = srch.loc[c]
    rows.append([c if c != "Pooled" else r"\emph{Pooled}", f"{int(x.searched_cells):,}", ci(x.exact_per_cell, x.exact_lo, x.exact_hi), sg(x.lp_per_cell),
                 ci(x.lp_minus_exact, x.lpx_lo, x.lpx_hi), sg(x.pc_per_cell), ci(x.pc_minus_exact, x.pcx_lo, x.pcx_hi)])
rows.insert(-1, r"\midrule")
write("tab_r5_searchcity.tex", tabular(rows, "lrrrrrr",
      r"City & \shortstack{Searched\\cells} & \shortstack{Exact search\\{[}95\% CI{]}} & LP & \shortstack{LP minus exact\\{[}95\% CI{]}} & \shortstack{Paired\\certificate} & "
      r"\shortstack{Certificate minus\\exact {[}95\% CI{]}}"))

# ---- screen: tightness and compute by city
rows = []
for c in CITIES + ["Pooled"]:
    x, s_, t_ = tight.loc[c], sstat.loc[c], ctime.loc[c]
    rows.append([c if c != "Pooled" else r"\emph{Pooled}", f"{int(x.n):,}", sg(x.q50), pc(x["within_10%"]), pc(x.within_2x),
                 f"{t_.screen_total_s_certified:.0f}", f"{t_.cert_exact_total_s:.0f}", f"{stime.loc[c].total_seconds:.0f}"])
rows.insert(-1, r"\midrule")
write("tab_r5_tight.tex", tabular(rows, "lrrrrrrr",
      r"City & \shortstack{Solved cells,\\positive regret} & \shortstack{Median bound\\/ regret} & \shortstack{Within\\10\%} & \shortstack{Within\\factor 2} & "
      r"\shortstack{Screen,\\certified (s)} & \shortstack{Exact search\\avoided (s)} & \shortstack{Exact search,\\searched cells (s)}"))

(OUT / "r5_numbers.txt").write_text("\n".join(NUM) + "\n")
print("\n".join(NUM))
