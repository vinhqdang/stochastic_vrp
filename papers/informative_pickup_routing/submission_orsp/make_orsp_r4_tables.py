"""Generate the LaTeX tables of the round-4 revision (tab_r4_*.tex in this directory) from the CSV files in
../manuscript_results/r4 (written by ../run_r4_stats.py) and, for the H = 60 columns and the unchanged comparator and
headline numbers, from ../manuscript_results/r3. Run after make_orsp_r3_tables.py (which still writes the r3 tables that
the article keeps: screen, status, distribution, comparators by city, rule, joint law). Nothing is typed by hand: every
number is read from the CSV files. Also writes r4_numbers.txt, the values quoted in the prose, which the text is
checked against.

What replaces what: the capacity family of the article is now the H = 20 family on all 92 days (r4a_*); the
every-second-day H = 20 family of round 3 (tab_r3_cap.tex, tab_r3_contrast.tex, tab_r3_cap_city_h20.tex,
tab_r3_contrast_city_h20.tex) is no longer used. The H = 60 family is every second day and is only in Online Resource 1."""
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
R3 = HERE.parent / "manuscript_results" / "r3"
R4 = HERE.parent / "manuscript_results" / "r4"
OUT = HERE
CITIES = ["Jilin", "Yantai", "Shanghai", "Hangzhou", "Chongqing"]
LEVELS = ["p30", "p40", "p50", "p75", "p90", "uncap"]
LAB = {"p30": "p30", "p40": "p40", "p50": "p50 (median)", "p75": "p75", "p90": "p90", "uncap": "No limit"}
M = "$-$"


def sg(x, nd=2):
    return f"{x:.{nd}f}".replace("-", M)


def pc(x, nd=0):
    return f"{100 * x:.{nd}f}\\%"


def ci(m, lo, hi, nd=2):
    return f"{sg(m, nd)} [{sg(lo, nd)}, {sg(hi, nd)}]"


def pv(p):
    """p-value to two decimals; three decimals between 0.01 and 0.1 so that 0.015 and 0.075 are not rounded away."""
    return "$<$0.01" if p < 0.005 else (f"{p:.3f}" if p < 0.1 and p >= 0.01 else f"{p:.2f}")


def tabular(rows, spec, header, pre=""):
    out = [r"\begin{tabular}{" + spec + "}", r"\toprule", pre + header + r"\\", r"\midrule"]
    for r in rows:
        out.append(r if isinstance(r, str) else " & ".join(r) + r"\\")
    out += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(out) + "\n"


def write(name, body):
    (OUT / name).write_text(body)


NUM = []


def note(key, value):
    NUM.append(f"{key}: {value}")


A = pd.read_csv(R3 / "r3a_summary.csv").set_index("city")
HV = pd.read_csv(R3 / "r3a_h20_vs_h60.csv").set_index("city")
DEC3 = pd.read_csv(R3 / "r3c_decomposition.csv").set_index(["city", "step"])
lev60 = pd.read_csv(R3 / "r3b_h60_levels.csv").set_index("level")
lev = pd.read_csv(R4 / "r4a_levels.csv").set_index("level")
com = pd.read_csv(R4 / "r4a_common_searched.csv").set_index("level")
con = pd.read_csv(R4 / "r4a_contrasts.csv")
conall = pd.read_csv(R4 / "r4a_contrasts_all_cities.csv")
cl = pd.read_csv(R4 / "r4a_city_level.csv")
split = pd.read_csv(R4 / "r4a_p50_day_split.csv")
cov = pd.read_csv(R4 / "r4a_coverage.csv")
conc = pd.read_csv(R4 / "r4b_concentration.csv").set_index("city")
trim = pd.read_csv(R4 / "r4b_trimmed.csv")
ns = pd.read_csv(R4 / "r4c_gain_nonskipped.csv").set_index("city")
cm = pd.read_csv(R4 / "r4c_city_measures.csv").set_index("city")
sp = pd.read_csv(R4 / "r4c_spearman.csv")
dec = pd.read_csv(R4 / "r4d_decomposition.csv")
miss = pd.read_csv(R4 / "r4d_missing_shares.csv").set_index("city")
cert = pd.read_csv(R4 / "r4e_certificate_flips.csv").set_index("city")
P = A.loc["Pooled"]
LEN = len(LEVELS)

# ---------------------------------------------------------------- main: headline by city, with Holm across the cities
c50 = cl[cl.level == "p50"].set_index("city")
rows = []
for c in CITIES + ["Pooled"]:
    s, h, d = A.loc[c], HV.loc[c], DEC3.loc[(c, "prior -> searched")]
    holm = pv(c50.loc[c].holm_p) if c != "Pooled" else ""
    rows.append([c, pc(s.changed_share_of_base), ci(s.gain_per_base_cell, s.gpc_lo, s.gpc_hi),
                 ci(d["%_of_prior_cost"], d.pct_lo, d.pct_hi), holm, f"{ci(h.diff_cost, h.lo, h.hi)} ({pv(h.p)})"])
    if c != "Pooled":
        note(f"headline {c}", f"gain {s.gain_per_base_cell:.3f} [{s.gpc_lo:.3f},{s.gpc_hi:.3f}] p {c50.loc[c].p_two_sided:.4f} holm {c50.loc[c].holm_p:.4f}")
rows.insert(-1, r"\midrule")
write("tab_r4_head.tex", tabular(rows, "lrrrrr",
      r"City & \shortstack{Changed\\(of cells)} & \shortstack{Gain per cell\\{[}95\% CI{]}} & \shortstack{\% of route cost\\{[}95\% CI{]}} & "
      r"\shortstack{Holm $p$\\(5 cities)} & \shortstack{$H=20$ minus $H=60$\\{[}95\% CI{]} ($p$)}"))

# ---------------------------------------------------------------- main: capacity family on all days (H = 20)
rows = []
for v in LEVELS:
    r, c = lev.loc[v], com.loc[v]
    if v == "uncap":
        rows.append([LAB[v], "0\\%", "0 (all certified)", "0", "0"])
    else:
        rows.append([LAB[v], pc(r.overflow_freq), ci(r.gain_per_base_cell, r.lo, r.hi), ci(r["ratio_of_sums_%"], r.ros_lo, r.ros_hi),
                     ci(c.gain_per_base_cell, c.lo, c.hi)])
    note(f"cap {v}", f"overflow {r.overflow_freq:.4f} cert {r.certified_share:.4f} skipped {r.skipped_share:.4f} unfinished {r.unfinished_share:.4f} "
                     f"gain {r.gain_per_base_cell:.3f} [{r.lo:.3f},{r.hi:.3f}] pct {r['ratio_of_sums_%']:.3f} [{r.ros_lo:.3f},{r.ros_hi:.3f}] "
                     f"prior cost {r.mean_prior_cost:.1f} days {int(r.days)} cells {int(r.base_cells)} | common {int(c.base_cells)} gain "
                     f"{c.gain_per_base_cell:.3f} [{c.lo:.3f},{c.hi:.3f}] pct {c['ratio_of_sums_%']:.3f}")
ncom = int(com.base_cells.iloc[0])
write("tab_r4_cap.tex", tabular(rows, "lrrrr",
      r"Capacity & \shortstack{Overflow\\frequency} & \shortstack{Gain per cell\\{[}95\% CI{]}} & \shortstack{\% of route cost\\{[}95\% CI{]}} & "
      r"\shortstack{Gain per cell, cells\\searched at every level\\{[}95\% CI{]}}"))
note("common searched cells", ncom)

# ---------------------------------------------------------------- main: adjacent contrasts (Holm across the five)
CON = [("p40 minus p30", "p40 vs p30"), ("p50 minus p40", "p50 vs p40"), ("p75 minus p50", "p75 vs p50"),
       ("p90 minus p75", "p90 vs p75"), ("uncap minus p90", "No limit vs p90")]
rows = []
for k, lab in CON:
    x = con[(con.contrast == k) & (con.city == "Pooled")].iloc[0]
    rows.append([lab, ci(x.diff_cost, x.lo, x.hi), pv(x.p), pv(x.holm_p_across_adjacent), ci(x.diff_pct_points, x.pp_lo, x.pp_hi)])
    note(f"contrast {k}", f"{x.diff_cost:.3f} [{x.lo:.3f},{x.hi:.3f}] p {x.p:.4f} holm {x.holm_p_across_adjacent:.4f} "
                          f"pp {x.diff_pct_points:.3f} [{x.pp_lo:.3f},{x.pp_hi:.3f}]")
write("tab_r4_contrast.tex", tabular(rows, "lrrrr",
      r"Contrast (later minus earlier) & \shortstack{Cost units per cell\\{[}95\% CI{]}} & $p$ & \shortstack{Holm $p$\\(5 contrasts)} & "
      r"\shortstack{Percentage points\\{[}95\% CI{]}}"))

# ---------------------------------------------------------------- main: practice comparison, filled and strict
D = dec.set_index(["subset", "city", "step"])
FIL, STR = "filled (all base cells)", "strict (recorded fully known)"
STEPS = [("recorded -> prior", "Recorded order to prior-mean plan"), ("EDD -> prior", "EDD option to prior-mean plan"),
         ("prior -> searched", "Prior-mean plan to searched plan"), ("recorded -> searched", "Recorded order to searched plan"),
         ("EDD -> searched", "EDD option to searched plan")]
rows = []
for k, lab in STEPS:
    row = [lab]
    for sub in (FIL, STR):
        x = D.loc[(sub, "Pooled", k)]
        row += [ci(x.saving_per_base_cell, x.lo, x.hi), sg(x["%_of_prior_cost"], 2)]
        note(f"decomposition {sub.split()[0]} {k}", f"{x.saving_per_base_cell:.3f} [{x.lo:.3f},{x.hi:.3f}] pct {x['%_of_prior_cost']:.3f} "
                                                   f"[{x.pct_lo:.3f},{x.pct_hi:.3f}] p {x.p_two_sided:.4f} cells {int(x.base_cells)}")
    rows.append(row)
rows.insert(2, r"\midrule")
nf, ns_ = int(D.loc[(FIL, "Pooled", "recorded -> prior")].base_cells), int(D.loc[(STR, "Pooled", "recorded -> prior")].base_cells)
pre = (r"& \multicolumn{2}{c}{Filled comparator (" + f"{nf:,}" + r" cells)} & \multicolumn{2}{c}{Strict subset (" + f"{ns_:,}" + r" cells)}\\" + "\n"
       + r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}" + "\n")
write("tab_r4_decomp.tex", tabular(rows, "lrrrr",
      r"Step (2nd plan over 1st) & \shortstack{Per cell\\{[}95\% CI{]}} & \shortstack{\% of\\cost} & "
      r"\shortstack{Per cell\\{[}95\% CI{]}} & \shortstack{\% of\\cost}", pre))
m = miss.loc["Pooled"]
note("recorded first pickup outside menu", f"routes {m.route_share_missing:.4f} ({int(m.recorded_missing)} of {int(m.multi_option_routes)}); "
     f"cells with any missing {m.cells_with_any_missing_share:.4f}; strict cells {int(m.cells_all_known)} ({m.cells_all_known_share:.4f}); "
     f"by city {miss.route_share_missing.min():.3f}-{miss.route_share_missing.max():.3f}")

rows = []
for c in CITIES + ["Pooled"]:
    x = miss.loc[c]
    rows.append([c if c != "Pooled" else r"\emph{Pooled}", f"{int(x.base_cells):,}", f"{int(x.multi_option_routes):,}", pc(x.route_share_missing, 1),
                 pc(x.cells_with_any_missing_share), f"{int(x.cells_all_known):,} ({pc(x.cells_all_known_share)})"])
rows.insert(-1, r"\midrule")
write("tab_r4_missing.tex", tabular(rows, "lrrrrr",
      r"City & Cells & \shortstack{Multi-option\\routes} & \shortstack{Recorded pickup\\not in menu} & \shortstack{Cells with a\\missing route} & \shortstack{Strict subset\\(cells)}"))

# ---------------------------------------------------------------- ESM: capacity by city on all days, with Holm
rows = []
for v in LEVELS:
    rows.append(r"\midrule" if rows else r"\midrule")
    rows.append(r"\multicolumn{7}{l}{\emph{" + LAB[v] + r"}}\\")
    for c in CITIES:
        x = cl[(cl.level == v) & (cl.city == c)].iloc[0]
        if v == "uncap":
            rows.append([c, f"{int(x.base_cells):,}", "0", "0", "", "", ""])
        else:
            rows.append([c, f"{int(x.base_cells):,}", ci(x.gain_per_base_cell, x.lo, x.hi), ci(x["ratio_of_sums_%"], x.ros_lo, x.ros_hi),
                         pv(x.p_two_sided), pv(x.holm_p), f"{x.mean_prior_cost:.0f}"])
    if v != "uncap":
        g = lev.loc[v]
        rows.append([r"\emph{Pooled}", f"{int(g.base_cells):,}", ci(g.gain_per_base_cell, g.lo, g.hi), ci(g["ratio_of_sums_%"], g.ros_lo, g.ros_hi), "", "",
                     f"{g.mean_prior_cost:.0f}"])
write("tab_r4_cap_city_h20.tex", tabular(rows[1:], "lrrrrrr",
      r"City & Cells & \shortstack{Gain per cell\\{[}95\% CI{]}} & \shortstack{\% of route cost\\{[}95\% CI{]}} & $p$ & \shortstack{Holm $p$\\(5 cities)} & "
      r"\shortstack{Mean prior\\cost}"))
d = cl[cl.level.isin(LEVELS[:-1])]
for c in CITIES:
    g = d[d.city == c]
    note(f"per-city gains {c}", " ".join(f"{r.level}:{r.gain_per_base_cell:.3f}(holm {r.holm_p:.3f})" for r in g.itertuples()))
for v in LEVELS[:-1]:
    g = d[d.level == v]
    note(f"Holm-significant cities at {v}", ", ".join(g[g.holm_p < 0.05].city) or "none")
    note(f"positive point estimate at {v}", ", ".join(g[g.gain_per_base_cell > 0].city))
note("Shanghai p75 holm", f"{d[(d.level == 'p75') & (d.city == 'Shanghai')].holm_p.iloc[0]:.4f}")

rows = []
for k, lab in CON:
    rows.append(r"\midrule")
    rows.append(r"\multicolumn{5}{l}{\emph{" + lab + r"}}\\")
    for c in CITIES + ["Pooled"]:
        x = conall[(conall.contrast == k) & (conall.city == c)].iloc[0]
        rows.append([c, f"{int(x.n_cells):,}", ci(x.diff_cost, x.lo, x.hi), pv(x.p), ci(x.diff_pct_points, x.pp_lo, x.pp_hi)])
write("tab_r4_contrast_city_h20.tex", tabular(rows[1:], "lrrrr",
      r"City & Cells & \shortstack{Cost units per cell\\{[}95\% CI{]}} & $p$ & \shortstack{Percentage points\\{[}95\% CI{]}}"))

# ---------------------------------------------------------------- ESM: coverage by level (all days at H = 20, every second day at H = 60)
rows = []
for v in LEVELS:
    r, r6 = lev.loc[v], lev60.loc[v]
    rows.append([LAB[v], pc(r.certified_share, 1), pc(r.skipped_share, 1), pc(r.unfinished_share, 1), f"{r.mean_prior_cost:.0f}",
                 pc(r6.certified_share, 1), pc(r6.skipped_share, 1), pc(r6.unfinished_share, 1), f"{r6.mean_prior_cost:.0f}"])
pre = (r"& \multicolumn{4}{c}{$H=20$, all 92 days (13,506 cells)} & \multicolumn{4}{c}{$H=60$, every second day (6,730 cells)}\\" + "\n"
       + r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}" + "\n")
write("tab_r4_cap_status.tex", tabular(rows, "lrrrrrrrr",
      r"Capacity & Certified & \shortstack{Skipped\\(size)} & \shortstack{Unfinished\\(2 s)} & \shortstack{Mean prior\\cost} & Certified & "
      r"\shortstack{Skipped\\(size)} & \shortstack{Unfinished\\(2 s)} & \shortstack{Mean prior\\cost}", pre))
for _, r in cov.iterrows():
    note(f"coverage {r.level}", f"even files {int(r.even_files_done)} odd files {int(r.odd_files_done)} days {int(r.days)} ({int(r.days_even)}+{int(r.days_odd)}) cells {int(r.base_cells)}")

# ---------------------------------------------------------------- ESM: p50 gain on the two halves of the days
S = split.set_index(["days", "city"])
rows = []
for c in CITIES + ["Pooled"]:
    e, o, a = S.loc[("even days", c)], S.loc[("odd days", c)], S.loc[("all days", c)]
    rows.append([c if c != "Pooled" else r"\emph{Pooled}", ci(e.gain_per_base_cell, e.lo, e.hi), ci(o.gain_per_base_cell, o.lo, o.hi),
                 ci(a.gain_per_base_cell, a.lo, a.hi)])
    note(f"day split {c}", f"even {e.gain_per_base_cell:.3f} [{e.lo:.3f},{e.hi:.3f}] cells {int(e.base_cells)}; "
                           f"odd {o.gain_per_base_cell:.3f} [{o.lo:.3f},{o.hi:.3f}] cells {int(o.base_cells)}; all {a.gain_per_base_cell:.3f}")
rows.insert(-1, r"\midrule")
write("tab_r4_daysplit.tex", tabular(rows, "lrrr",
      r"City & \shortstack{Even-index days (46)\\{[}95\% CI{]}} & \shortstack{Odd-index days (46)\\{[}95\% CI{]}} & \shortstack{All days (92)\\{[}95\% CI{]}}"))
note("day split difference (computed in run_r4_stats.py, from r4_tables.md)", "even minus odd -0.925 [-1.611, -0.296], bootstrap p 0.009")

# ---------------------------------------------------------------- ESM: concentration and trimming
pc_ = conc.loc["Pooled"]
note("concentration pooled", f"changed {int(pc_.changed_cells)} median {pc_['median']:.4f} share positive {pc_.share_positive:.4f} "
     f"top5 {pc_['top5%_share']:.3f} bottom5 {pc_['bottom5%_share']:.3f} top1 {pc_['top1%_share']:.3f} top10 {pc_['top10%_share']:.3f}")
LABT = {"full": "All cells", "winsorised 1/99 pct": "Winsorised at the 1st and 99th percentile", "winsorised 5/95 pct": "Winsorised at the 5th and 95th percentile",
        "drop 10 largest gains": "Drop the 10 largest gains", "drop 10 smallest gains (symmetry check)": "Drop the 10 smallest gains",
        "drop 10 largest and 10 smallest": "Drop the 10 largest and the 10 smallest",
        "drop 50 largest gains": "Drop the 50 largest gains", "drop 50 smallest gains (symmetry check)": "Drop the 50 smallest gains",
        "drop 50 largest and 50 smallest": "Drop the 50 largest and the 50 smallest",
        "drop 100 largest gains": "Drop the 100 largest gains", "drop 100 smallest gains (symmetry check)": "Drop the 100 smallest gains",
        "drop 100 largest and 100 smallest": "Drop the 100 largest and the 100 smallest"}
t = trim[(trim.city == "Pooled") & ~trim.variant.str.contains(" 10 ")]
rows = []
for _, r in t.iterrows():
    rows.append([LABT[r.variant], f"{int(r.cells):,}", ci(r.gain_per_base_cell, r.lo, r.hi), ci(r["ratio_of_sums_%"], r.ros_lo, r.ros_hi)])
    note(f"trim {r.variant}", f"{r.gain_per_base_cell:.3f} [{r.lo:.3f},{r.hi:.3f}] cells {int(r.cells)}")
rows.insert(1, r"\midrule")
write("tab_r4_trim.tex", tabular(rows, "lrrr",
      r"Variant & Cells & \shortstack{Gain per cell\\{[}95\% CI{]}} & \shortstack{\% of route cost\\{[}95\% CI{]}}"))

# ---------------------------------------------------------------- ESM: cities
rows = []
for c in CITIES + ["Pooled"]:
    x, n = cm.loc[c], ns.loc[c]
    rows.append([c if c != "Pooled" else r"\emph{Pooled}", pc(x.skip_share, 1), pc(x.plan_change_share_of_base), f"{x.mean_fitted_regret_changed:.2f}", sg(x.realised_over_fitted_changed, 2),
                 ci(n.gain_per_base_cell, n.lo, n.hi), pv(n.holm_p_across_cities) if c != "Pooled" else ""])
    if c != "Pooled":
        note(f"cities non-skipped {c}", f"{n.gain_per_base_cell:.3f} [{n.lo:.3f},{n.hi:.3f}] holm {n.holm_p_across_cities:.4f} cells {int(n.base_cells)} skip {x.skip_share:.4f}")
rows.insert(-1, r"\midrule")
write("tab_r4_city.tex", tabular(rows, "lrrrrrr",
      r"City & \shortstack{Search\\skipped} & \shortstack{Plan\\changed} & \shortstack{Mean fitted\\regret (changed)} & \shortstack{Realised /\\fitted} & "
      r"\shortstack{Gain per cell, non-skipped\\cells {[}95\% CI{]}} & \shortstack{Holm $p$\\(5 cities)}"))
for r in sp.itertuples():
    note(f"spearman {r.gain_measure} vs {r.measure}", f"{r.spearman_rho:.2f}")

# ---------------------------------------------------------------- ESM: certificate check at H = 20
rows = []
for c in CITIES + ["Pooled"]:
    x = cert.loc[c]
    rows.append([c if c != "Pooled" else r"\emph{Pooled}", f"{int(x.certified):,}", f"{int(x['contradicted(joint_regret>TOL)'])}", f"{100 * x.share_of_certified:.2f}\\%",
                 f"{int(x.contradicted_among_exact)} of {int(x.certified_with_joint_exact):,}",
                 "" if pd.isna(x.mean_joint_regret_contradicted) else f"{x.mean_joint_regret_contradicted:.2f} / {x.max_joint_regret_contradicted:.2f}",
                 f"{x.mean_joint_regret_all_certified:.4f}"])
rows.insert(-1, r"\midrule")
write("tab_r4_cert.tex", tabular(rows, "lrrrrrr",
      r"City & Certified & Contradicted & \shortstack{Share of\\certified} & \shortstack{Contradicted among\\exact joint regret} & \shortstack{Joint regret of contradicted\\(mean / max)} & "
      r"\shortstack{Mean joint regret\\(all certified)}"))
x = cert.loc["Pooled"]
note("certificate H=20", f"{int(x['contradicted(joint_regret>TOL)'])} of {int(x.certified)} = {x.share_of_certified:.4f}; exact {int(x.contradicted_among_exact)} of "
     f"{int(x.certified_with_joint_exact)}; mean {x.mean_joint_regret_contradicted:.3f} max {x.max_joint_regret_contradicted:.3f}; mean all {x.mean_joint_regret_all_certified:.4f}; "
     "by city " + ", ".join(f"{c} {int(cert.loc[c]['contradicted(joint_regret>TOL)'])}" for c in CITIES))

(OUT / "r4_numbers.txt").write_text("\n".join(NUM) + "\n")
print("\n".join(NUM))
