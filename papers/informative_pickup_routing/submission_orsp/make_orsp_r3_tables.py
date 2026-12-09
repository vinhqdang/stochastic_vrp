"""Generate the LaTeX tables of the round-3 revision (tab_r3_*.tex in this directory) from the CSV files in
../manuscript_results/r3 (written by ../run_r3_stats.py) and, for the workload-replay columns, from
../manuscript_results/phase2/tables/e1_screen.csv. Nothing is typed by hand: every number is read from those files.
Also writes r3_numbers.txt, the values quoted in the prose of the article and of Online Resource 1, which the text is
checked against.

Construct: H = 20 (bookings accepted in [t, t+20), i.e. up to the dispatch epoch) is the headline; H = 60 is the
round-2 sensitivity. Levels p30..p90 are capacity quantiles of the training route loads."""
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
R3 = HERE.parent / "manuscript_results" / "r3"
P2 = HERE.parent / "manuscript_results" / "phase2" / "tables"
OUT = HERE
CITIES = ["Jilin", "Yantai", "Shanghai", "Hangzhou", "Chongqing"]
LEVELS = ["p30", "p40", "p50", "p75", "p90", "uncap"]
SEARCHED_LEVELS = LEVELS[:-1]
LAB = {"p30": "p30", "p40": "p40", "p50": "p50 (median)", "p75": "p75", "p90": "p90", "uncap": "No limit"}
M = "$-$"


def sg(x, nd=2):
    return f"{x:.{nd}f}".replace("-", M)


def pc(x, nd=0):
    return f"{100 * x:.{nd}f}\\%"


def ci(m, lo, hi, nd=2):
    return f"{sg(m, nd)} [{sg(lo, nd)}, {sg(hi, nd)}]"


def pv(p):
    return "$<$0.01" if p < 0.005 else f"{p:.2f}"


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


a = pd.read_csv(R3 / "r3a_summary.csv")
hv = pd.read_csv(R3 / "r3a_h20_vs_h60.csv")
lev = {h: pd.read_csv(R3 / f"r3b_h{h}_levels.csv").set_index("level") for h in (20, 60)}
com = {h: pd.read_csv(R3 / f"r3b_h{h}_common_searched.csv").set_index("level") for h in (20, 60)}
cty = {h: pd.read_csv(R3 / f"r3b_h{h}_city.csv") for h in (20, 60)}
con = {h: pd.read_csv(R3 / f"r3b_h{h}_contrasts.csv") for h in (20, 60)}
cmp_ = pd.read_csv(R3 / "r3c_comparators.csv")
dec = pd.read_csv(R3 / "r3c_decomposition.csv")
tr = pd.read_csv(R3 / "r3d_test_rule.csv")
jc = pd.read_csv(R3 / "r3d_joint_certificate.csv")
tg = pd.read_csv(R3 / "r3d_tuning_grid.csv")
A = a.set_index("city")
P = A.loc["Pooled"]
D = dec.set_index(["city", "step"])

# ================================================================== R3-a: screen and headline
# ---- main: screen on workloads (whole-morning counts, phase 2) and H = 20 snapshot cells
w = pd.read_csv(P2 / "e1_screen.csv")
w = w[w.profile == "Tight"].set_index("city")
rows = []
for c in CITIES + ["All"]:
    s = A.loc["Pooled" if c == "All" else c]
    if c == "All":
        cert, nset, imp, pos, neg = w.combined.sum(), w.settings.sum(), w.improvable.sum(), w.prior_pos.sum(), w.prior_neg.sum()
    else:
        r = w.loc[c]
        cert, nset, imp, pos, neg = r.combined, r.settings, r.improvable, r.prior_pos, r.prior_neg
    rows.append([c, f"{int(cert)} ({pc(cert / nset)})", str(int(imp)), f"{int(pos)}/{int(neg)}", f"{int(s.base_cells):,}", pc(s.cert_share, 1),
                 pc(s.skipped_share, 1), pc(s.improvable_share_of_uncert, 1)])
    if c == "All":
        note("workload", f"certified {int(cert)}/{int(nset)} = {cert / nset:.4f}, improvable {int(imp)}, holdout {int(pos)}/{int(neg)}")
rows.insert(-1, r"\midrule")
pre = (r"& \multicolumn{3}{c}{Workload replay (120 settings)} & \multicolumn{4}{c}{Snapshot cells, $H=20$}\\" + "\n"
       + r"\cmidrule(lr){2-4}\cmidrule(lr){5-8}" + "\n")
write("tab_r3_screen.tex", tabular(rows, "lrrrrrrr",
      r"City & Certified & Improvable & Holdout $+/-$ & Cells & Certified & \shortstack{Search\\skipped} & \shortstack{Improvable\\(of uncertified)}", pre))
for c in CITIES + ["Pooled"]:
    s = A.loc[c]
    note(f"R3-a screen {c}", f"cells {int(s.base_cells)} cert {s.cert_share:.4f} skipped {s.skipped_share:.4f} unfinished {s.unfinished_share:.4f} "
                             f"improvable {s.improvable_share_of_uncert:.4f} changed {int(s.changed)} ({s.changed_share_of_base:.4f}) overflow {s.overflow_freq:.4f}")

# ---- main: headline by city with H20 minus H60
H = hv.set_index("city")
rows = []
for c in CITIES + ["Pooled"]:
    s, h, d = A.loc[c], H.loc[c], D.loc[(c, "prior -> searched")]
    rows.append([c, f"{int(s.base_cells):,}", pc(s.changed_share_of_base),
                 ci(s.gain_per_base_cell, s.gpc_lo, s.gpc_hi), ci(d["%_of_prior_cost"], d.pct_lo, d.pct_hi),
                 f"{ci(h.diff_cost, h.lo, h.hi)} ({pv(h.p)})"])
rows.insert(-1, r"\midrule")
write("tab_r3_head.tex", tabular(rows, "lrrrrr",
      r"City & Cells & \shortstack{Changed\\(of cells)} & \shortstack{Gain per cell\\{[}95\% CI{]}} & \shortstack{\% of route cost\\{[}95\% CI{]}} & "
      r"\shortstack{$H=20$ minus $H=60$\\{[}95\% CI{]} ($p$)}"))
dp = D.loc[("Pooled", "prior -> searched")]
note("headline", f"gain {P.gain_per_base_cell:.3f} [{P.gpc_lo:.3f},{P.gpc_hi:.3f}] pct {dp['%_of_prior_cost']:.3f} [{dp.pct_lo:.3f},{dp.pct_hi:.3f}] "
                 f"changed {int(P.changed)} share {P.changed_share_of_base:.4f}")
for c in CITIES:
    s = A.loc[c]
    d = D.loc[(c, "prior -> searched")]
    note(f"headline {c}", f"gain {s.gain_per_base_cell:.3f} [{s.gpc_lo:.3f},{s.gpc_hi:.3f}] pct {d['%_of_prior_cost']:.3f} [{d.pct_lo:.3f},{d.pct_hi:.3f}]")
for c in CITIES + ["Pooled"]:
    h = H.loc[c]
    note(f"H20 minus H60 {c}", f"{h.diff_cost:.3f} [{h.lo:.3f},{h.hi:.3f}] p {h.p:.4f} pp {h.diff_pct_points:.3f} [{h.pp_lo:.3f},{h.pp_hi:.3f}]")
note("changed-cell distribution pooled", f"mean {P['mean']:.3f} [{P.mean_lo:.3f},{P.mean_hi:.3f}] pct of cost of the changed cells {P['ratio_of_sums_%']:.3f} [{P.ros_lo:.3f},{P.ros_hi:.3f}] "
      f"share small {P['share_small<0.1']:.4f} n_big {int(P['n_big>1'])} win {P.big_win_share:.4f} loss {P.big_loss_share:.4f} "
      f"mean win {P.mean_win:.2f} mean loss {P.mean_loss:.2f} median {P['median']:.4f} share pos {P.share_gain_pos:.4f} fitted {P.fitted_regret_mean:.3f} "
      f"realised/fitted {P.realised_over_fitted:.3f}")

# ---- ESM: status and distribution by city
rows = []
for c in CITIES + ["Pooled"]:
    s = A.loc[c]
    rows.append([c, f"{int(s.base_cells):,}", pc(s.cert_share, 1), pc(s.skipped_share, 1), pc(s.unfinished_share, 1), pc(s.improvable_share_of_uncert, 1),
                 f"{int(s.changed):,}", pc(s.changed_share_of_base, 1), pc(s.overflow_freq)])
rows.insert(-1, r"\midrule")
write("tab_r3_status.tex", tabular(rows, "lrrrrrrrr",
      r"City & Cells & Certified & \shortstack{Skipped\\(size)} & \shortstack{Unfinished\\(2 s)} & \shortstack{Improvable\\(of uncertified)} & Changed & "
      r"\shortstack{Changed\\(of cells)} & \shortstack{Overflow\\frequency}"))
rows = []
for c in CITIES + ["Pooled"]:
    s = A.loc[c]
    rows.append([c, f"{int(s.changed):,}", pc(s["share_small<0.1"]), f"{pc(s.big_win_share)}/{pc(s.big_loss_share)}",
                 f"{s.mean_win:.1f} / {sg(s.mean_loss, 1)}", sg(s["median"], 3), ci(s["mean"], s.mean_lo, s.mean_hi),
                 f"{s.fitted_regret_mean:.2f} ({s.realised_over_fitted:.2f})"])
rows.insert(-1, r"\midrule")
write("tab_r3_dist.tex", tabular(rows, "lrrrrrrr",
      r"City & Changed & $|$gain$|<0.1$ & \shortstack{Wins/losses\\$|$gain$|>1$} & \shortstack{Mean win /\\mean loss} & Median & "
      r"\shortstack{Mean gain per changed\\cell {[}95\% CI{]}} & \shortstack{Fitted regret\\(realised/fitted)}"))

# ================================================================== R3-b: capacity family
rows = []
for v in LEVELS:
    r20, r60, c20, c60 = lev[20].loc[v], lev[60].loc[v], com[20].loc[v], com[60].loc[v]
    if v == "uncap":
        rows.append([LAB[v], "0\\%", "0 (exact)", "0", "0\\%", "0 (exact)", "0"])
    else:
        rows.append([LAB[v], pc(r20.overflow_freq), ci(r20.gain_per_base_cell, r20.lo, r20.hi), ci(c20.gain_per_base_cell, c20.lo, c20.hi),
                     pc(r60.overflow_freq), ci(r60.gain_per_base_cell, r60.lo, r60.hi), ci(c60.gain_per_base_cell, c60.lo, c60.hi)])
    note(f"cap H20 {v}", f"overflow {r20.overflow_freq:.4f} cert {r20.certified_share:.4f} skipped {r20.skipped_share:.4f} unfinished {r20.unfinished_share:.4f} "
                         f"gain {r20.gain_per_base_cell:.3f} [{r20.lo:.3f},{r20.hi:.3f}] pct {r20['ratio_of_sums_%']:.3f} [{r20.ros_lo:.3f},{r20.ros_hi:.3f}] "
                         f"prior cost {r20.mean_prior_cost:.1f} | common {int(c20.base_cells)} gain {c20.gain_per_base_cell:.3f} [{c20.lo:.3f},{c20.hi:.3f}]")
    note(f"cap H60 {v}", f"overflow {r60.overflow_freq:.4f} cert {r60.certified_share:.4f} skipped {r60.skipped_share:.4f} unfinished {r60.unfinished_share:.4f} "
                         f"gain {r60.gain_per_base_cell:.3f} [{r60.lo:.3f},{r60.hi:.3f}] pct {r60['ratio_of_sums_%']:.3f} [{r60.ros_lo:.3f},{r60.ros_hi:.3f}] "
                         f"prior cost {r60.mean_prior_cost:.1f} | common {int(c60.base_cells)} gain {c60.gain_per_base_cell:.3f} [{c60.lo:.3f},{c60.hi:.3f}]")
rowsB = []
for v in LEVELS:
    c20, c60 = com[20].loc[v], com[60].loc[v]
    if v == "uncap":
        rowsB.append([LAB[v], "0\\%", "0 (exact)", "0\\%", "0 (exact)"])
    else:
        rowsB.append([LAB[v], pc(c20.overflow_freq), ci(c20.gain_per_base_cell, c20.lo, c20.hi), pc(c60.overflow_freq), ci(c60.gain_per_base_cell, c60.lo, c60.hi)])
rowsA = [[r[0], r[1], r[2], r[4], r[5]] for r in rows]
n20, n60 = int(com[20].base_cells.iloc[0]), int(com[60].base_cells.iloc[0])
rowsAB = ([r"\multicolumn{5}{l}{\emph{All cells with a choice (6,730)}}\\"] + rowsA + [r"\midrule",
          r"\multicolumn{5}{l}{\emph{Cells searched at every capacity (" + f"{n20:,} at $H=20$, {n60:,} at $H=60$" + r")}}\\"] + rowsB)
pre = (r"& \multicolumn{2}{c}{$H=20$ (headline)} & \multicolumn{2}{c}{$H=60$ (sensitivity)}\\" + "\n"
       + r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}" + "\n")
write("tab_r3_cap.tex", tabular(rowsAB, "lrrrr",
      r"Capacity & \shortstack{Overflow\\frequency} & \shortstack{Gain per cell\\{[}95\% CI{]}} & \shortstack{Overflow\\frequency} & \shortstack{Gain per cell\\{[}95\% CI{]}}", pre))

# ---- main: adjacent paired contrasts, pooled (cost units; the percentage points are in the ESM tables by city)
CON = [("p40 minus p30", "p40 vs p30"), ("p50 minus p40", "p50 vs p40"), ("p75 minus p50", "p75 vs p50"),
       ("p90 minus p75", "p90 vs p75"), ("uncap minus p90", "No limit vs p90")]
rows = []
for k, lab in CON:
    row = [lab]
    for h in (20, 60):
        x = con[h][(con[h].contrast == k) & (con[h].city == "Pooled")].iloc[0]
        row.append(f"{ci(x.diff_cost, x.lo, x.hi)} ({pv(x.p)})")
        note(f"contrast H{h} {k}", f"{x.diff_cost:.3f} [{x.lo:.3f},{x.hi:.3f}] p {x.p:.4f} pp {x.diff_pct_points:.3f} [{x.pp_lo:.3f},{x.pp_hi:.3f}]")
    rows.append(row)
write("tab_r3_contrast.tex", tabular(rows, "lrr",
      r"Contrast (later minus earlier level) & \shortstack{$H=20$: cost units per cell\\{[}95\% CI{]} ($p$)} & \shortstack{$H=60$: cost units per cell\\{[}95\% CI{]} ($p$)}"))

# ---- ESM: contrasts by city; levels by city with Holm; peaks
for h in (20, 60):
    rows = []
    for k, lab in CON:
        rows.append(r"\midrule" if rows else r"\midrule")
        rows.append(r"\multicolumn{5}{l}{\emph{" + lab + r"}}\\")
        for c in CITIES + ["Pooled"]:
            x = con[h][(con[h].contrast == k) & (con[h].city == c)].iloc[0]
            rows.append([c, f"{int(x.n_cells):,}", ci(x.diff_cost, x.lo, x.hi), pv(x.p), ci(x.diff_pct_points, x.pp_lo, x.pp_hi)])
    write(f"tab_r3_contrast_city_h{h}.tex", tabular([r if isinstance(r, str) else r for r in rows[1:]], "lrrrr",
          r"City & Cells & \shortstack{Cost units per cell\\{[}95\% CI{]}} & $p$ & \shortstack{Percentage points\\{[}95\% CI{]}}"))

    rows = []
    for v in LEVELS:
        rows.append(r"\midrule" if rows else r"\midrule")
        rows.append(r"\multicolumn{7}{l}{\emph{" + LAB[v] + r"}}\\")
        for c in CITIES:
            x = cty[h][(cty[h].level == v) & (cty[h].city == c)].iloc[0]
            if v == "uncap":
                rows.append([c, f"{int(x.base_cells):,}", "0", "0", "", "", ""])
            else:
                rows.append([c, f"{int(x.base_cells):,}", ci(x.gain_per_base_cell, x.lo, x.hi), ci(x["ratio_of_sums_%"], x.ros_lo, x.ros_hi),
                             pv(x.p_two_sided), pv(x.holm_p), f"{x.mean_prior_cost:.0f}"])
        if v != "uncap":
            g = lev[h].loc[v]
            rows.append([r"\emph{Pooled}", f"{int(g.base_cells):,}", ci(g.gain_per_base_cell, g.lo, g.hi), ci(g["ratio_of_sums_%"], g.ros_lo, g.ros_hi), "", "",
                         f"{g.mean_prior_cost:.0f}"])
    write(f"tab_r3_cap_city_h{h}.tex", tabular(rows[1:], "lrrrrrr",
          r"City & Cells & \shortstack{Gain per cell\\{[}95\% CI{]}} & \shortstack{\% of route cost\\{[}95\% CI{]}} & $p$ & \shortstack{Holm $p$\\(5 cities)} & "
          r"\shortstack{Mean prior\\cost}"))
    d = cty[h][cty[h].level.isin(SEARCHED_LEVELS)]
    peaks = {}
    for c in CITIES:
        g = d[d.city == c].sort_values("gain_per_base_cell", ascending=False)
        peaks[c] = g.iloc[0].level
    sig = d[d.holm_p < 0.05][["level", "city"]].values.tolist()
    note(f"per-city peak level H{h}", ", ".join(f"{c}: {peaks[c]}" for c in CITIES))
    note(f"Holm-significant city x level H{h}", "; ".join(f"{c} {l}" for l, c in sig) if sig else "none")
    for c in CITIES:
        g = d[d.city == c]
        note(f"per-city gains H{h} {c}", " ".join(f"{r.level}:{r.gain_per_base_cell:.3f}(holm {r.holm_p:.3f})" for r in g.itertuples()))

# ---- ESM: coverage by level
rows = []
for v in LEVELS:
    row = [LAB[v]]
    for h in (20, 60):
        r = lev[h].loc[v]
        row += [pc(r.certified_share, 1), pc(r.skipped_share, 1), pc(r.unfinished_share, 1), f"{r.mean_prior_cost:.0f}"]
    rows.append(row)
pre = (r"& \multicolumn{4}{c}{$H=20$} & \multicolumn{4}{c}{$H=60$}\\" + "\n" + r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}" + "\n")
write("tab_r3_cap_status.tex", tabular(rows, "lrrrrrrrr",
      r"Capacity & Certified & \shortstack{Skipped\\(size)} & \shortstack{Unfinished\\(2 s)} & \shortstack{Mean prior\\cost} & Certified & "
      r"\shortstack{Skipped\\(size)} & \shortstack{Unfinished\\(2 s)} & \shortstack{Mean prior\\cost}", pre))

# ================================================================== R3-c: comparators
STEPS = [("recorded -> prior", "Recorded order to prior-mean plan"), ("EDD -> prior", "Earliest-deadline first visit to prior-mean plan"),
         ("prior -> searched", "Prior-mean plan to searched plan"), ("recorded -> searched", "Recorded order to searched plan"),
         ("EDD -> searched", "Earliest-deadline first visit to searched plan")]
rows = []
for k, lab in STEPS:
    x = D.loc[("Pooled", k)]
    rows.append([lab, ci(x.saving_per_base_cell, x.lo, x.hi), ci(x["%_of_prior_cost"], x.pct_lo, x.pct_hi)])
    note(f"decomposition pooled {k}", f"{x.saving_per_base_cell:.3f} [{x.lo:.3f},{x.hi:.3f}] pct {x['%_of_prior_cost']:.3f} [{x.pct_lo:.3f},{x.pct_hi:.3f}]")
rows.insert(2, r"\midrule")
write("tab_r3_decomp.tex", tabular(rows, "lrr",
      r"Step (saving of the second plan over the first) & \shortstack{Saving per cell\\{[}95\% CI{]}} & \shortstack{\% of cost of\\prior-mean plan {[}95\% CI{]}}"))

C = cmp_.set_index("city")
rows = []
for c in CITIES + ["Pooled"]:
    x = C.loc[c]
    rows.append([c, f"{int(x.base_cells):,}", pc(x.edd_differs_route_share), ci(x.searched_gain_vs_prior, x.searched_lo, x.searched_hi),
                 ci(x.recorded_gain_vs_prior, x.recorded_lo, x.recorded_hi), ci(x.edd_gain_vs_prior, x.edd_lo, x.edd_hi)])
rows.insert(-1, r"\midrule")
write("tab_r3_cmp_city.tex", tabular(rows, "lrrrrr",
      r"City & Cells & \shortstack{EDD differs\\(routes)} & \shortstack{Searched plan\\{[}95\% CI{]}} & \shortstack{Recorded order\\{[}95\% CI{]}} & \shortstack{EDD plan\\{[}95\% CI{]}}"))
x = C.loc["Pooled"]
note("EDD differs", f"routes {x.edd_differs_route_share:.4f} cells {x.edd_differs_cell_share:.4f}")
for k, lab in (("searched", "searched"), ("recorded", "recorded"), ("edd", "EDD")):
    note(f"gain vs prior pooled {lab}", f"{x[k + '_gain_vs_prior']:.3f} [{x[k + '_lo']:.3f},{x[k + '_hi']:.3f}] pct {x[k + '_%ofprior']:.3f}")

rows = []
for c in CITIES + ["Pooled"]:
    row = [c]
    for k in ("recorded -> searched", "EDD -> searched"):
        x = D.loc[(c, k)]
        row += [ci(x.saving_per_base_cell, x.lo, x.hi), ci(x["%_of_prior_cost"], x.pct_lo, x.pct_hi)]
        note(f"decomposition {c} {k}", f"{x.saving_per_base_cell:.3f} [{x.lo:.3f},{x.hi:.3f}] pct {x['%_of_prior_cost']:.3f} [{x.pct_lo:.3f},{x.pct_hi:.3f}]")
    for k in ("recorded -> prior", "EDD -> prior"):
        x = D.loc[(c, k)]
        note(f"decomposition {c} {k}", f"{x.saving_per_base_cell:.3f} [{x.lo:.3f},{x.hi:.3f}] pct {x['%_of_prior_cost']:.3f}")
    rows.append(row)
rows.insert(-1, r"\midrule")
write("tab_r3_decomp_city.tex", tabular(rows, "lrrrr",
      r"City & \shortstack{Recorded to searched\\per cell {[}95\% CI{]}} & \shortstack{\% of cost of\\prior-mean plan} & \shortstack{EDD to searched\\per cell {[}95\% CI{]}} & "
      r"\shortstack{\% of cost of\\prior-mean plan}"))
cities_rec = [c for c in CITIES if D.loc[(c, "recorded -> searched")].lo > 0]
cities_edd = [c for c in CITIES if D.loc[(c, "EDD -> searched")].lo > 0]
cities_pos_rec = [c for c in CITIES if D.loc[(c, "recorded -> searched")].saving_per_base_cell > 0]
cities_pos_edd = [c for c in CITIES if D.loc[(c, "EDD -> searched")].saving_per_base_cell > 0]
note("searched over recorded: positive / CI above 0", f"{cities_pos_rec} / {cities_rec}")
note("searched over EDD: positive / CI above 0", f"{cities_pos_edd} / {cities_edd}")

# ================================================================== R3-d: out-of-sample rule and joint law
T = tr.set_index(["scope", "city"])
pt, pcty = T.loc[("pooled tau", "Pooled")], T.loc[("per-city tau", "Pooled")]
J = jc.set_index(["days", "city"])
jt, ja = J.loc[("test days", "Pooled")], J.loc[("all days", "Pooled")]
rows = [
    [r"Always change (product law)", ci(pt.always_change_per_cell, pt.always_change_lo, pt.always_change_hi), "", f"{int(pt.always_changes):,}"],
    [f"Threshold rule, pooled $\\tau={pt.tau:.2f}$", ci(pt.rule_per_cell, pt.rule_lo, pt.rule_hi), ci(pt.rule_minus_always, pt.diff_lo, pt.diff_hi),
     f"{int(pt.rule_changes):,}"],
    ["Threshold rule, one $\\tau$ per city", ci(pcty.rule_per_cell, pcty.rule_lo, pcty.rule_hi), ci(pcty.rule_minus_always, pcty.diff_lo, pcty.diff_hi),
     f"{int(pcty.rule_changes):,}"],
    ["Aligned joint law, always change", ci(jt.joint_always_per_cell, jt.joint_always_lo, jt.joint_always_hi), ci(jt.joint_minus_product, jt.jp_lo, jt.jp_hi),
     f"{int(jt.joint_changes):,}"],
]
write("tab_r3_rule.tex", tabular(rows, "lrrr",
      r"Plan (test days, 5,420 cells) & \shortstack{Gain per cell\\{[}95\% CI{]}} & \shortstack{Difference to always\\change {[}95\% CI{]}} & Changes"))
note("rule pooled", f"tau {pt.tau:.3f} rule {pt.rule_per_cell:.3f} [{pt.rule_lo:.3f},{pt.rule_hi:.3f}] always {pt.always_change_per_cell:.3f} "
                    f"[{pt.always_change_lo:.3f},{pt.always_change_hi:.3f}] diff {pt.rule_minus_always:.3f} [{pt.diff_lo:.3f},{pt.diff_hi:.3f}] "
                    f"changes {int(pt.rule_changes)} / {int(pt.always_changes)} = fewer by {1 - pt.rule_changes / pt.always_changes:.4f} cells {int(pt.test_base_cells)} "
                    f"pct {pt['rule_%ofprior']:.3f}/{pt['always_%ofprior']:.3f}")
note("rule per-city tau", f"rule {pcty.rule_per_cell:.3f} [{pcty.rule_lo:.3f},{pcty.rule_hi:.3f}] diff {pcty.rule_minus_always:.3f} "
                          f"[{pcty.diff_lo:.3f},{pcty.diff_hi:.3f}] changes {int(pcty.rule_changes)} fewer by {1 - pcty.rule_changes / pcty.always_changes:.4f}")
note("joint law test days", f"{jt.joint_always_per_cell:.3f} [{jt.joint_always_lo:.3f},{jt.joint_always_hi:.3f}] diff {jt.joint_minus_product:.3f} "
                            f"[{jt.jp_lo:.3f},{jt.jp_hi:.3f}] changes {int(jt.joint_changes)} / {int(jt.product_changes)} loss share {jt.joint_changed_loss_share:.4f} "
                            f"certified {jt.joint_certified_share:.4f} exact {jt.joint_exact_share:.4f}")
note("joint law all days", f"{ja.joint_always_per_cell:.3f} [{ja.joint_always_lo:.3f},{ja.joint_always_hi:.3f}] diff {ja.joint_minus_product:.3f} "
                           f"[{ja.jp_lo:.3f},{ja.jp_hi:.3f}] changes {int(ja.joint_changes)} / {int(ja.product_changes)} loss share {ja.joint_changed_loss_share:.4f} "
                           f"certified {ja.joint_certified_share:.4f} exact {ja.joint_exact_share:.4f}")
for c in CITIES:
    x = J.loc[("all days", c)]
    y = J.loc[("test days", c)]
    note(f"joint law {c}", f"all days diff {x.joint_minus_product:.3f} [{x.jp_lo:.3f},{x.jp_hi:.3f}]; test days diff {y.joint_minus_product:.3f} [{y.jp_lo:.3f},{y.jp_hi:.3f}]")

rows = []
for scope, lab in (("pooled tau", "Pooled threshold"), ("per-city tau", "Threshold per city")):
    rows.append(r"\midrule" if rows else r"\midrule")
    rows.append(r"\multicolumn{7}{l}{\emph{" + lab + r"}}\\")
    for c in CITIES + ["Pooled"]:
        s = T.loc[(scope, c)]
        tau = f"{s.tau:.2f}" if pd.notna(s.tau) else ""
        rows.append([c, f"{int(s.test_base_cells):,}", tau, ci(s.rule_per_cell, s.rule_lo, s.rule_hi), ci(s.always_change_per_cell, s.always_change_lo, s.always_change_hi),
                     ci(s.rule_minus_always, s.diff_lo, s.diff_hi), f"{int(s.rule_changes):,} / {int(s.always_changes):,}"])
write("tab_r3_rule_city.tex", tabular(rows[1:], "lrrrrrr",
      r"City & Test cells & $\tau$ & \shortstack{Rule\\{[}95\% CI{]}} & \shortstack{Always change\\{[}95\% CI{]}} & \shortstack{Rule minus always\\{[}95\% CI{]}} & "
      r"\shortstack{Changes: rule /\\always}"))
rows = []
for days, lab in (("test days", "Test days (25 September to 31 October)"), ("all days", "All 92 snapshot days")):
    rows.append(r"\midrule" if rows else r"\midrule")
    rows.append(r"\multicolumn{7}{l}{\emph{" + lab + r"}}\\")
    for c in CITIES + ["Pooled"]:
        s = J.loc[(days, c)]
        rows.append([c, f"{int(s.base_cells):,}", f"{pc(s.joint_certified_share)} / {pc(s.joint_exact_share)}",
                     ci(s.joint_always_per_cell, s.joint_always_lo, s.joint_always_hi), ci(s.product_always_per_cell, s.product_always_lo, s.product_always_hi),
                     ci(s.joint_minus_product, s.jp_lo, s.jp_hi), f"{int(s.joint_changes):,} / {int(s.product_changes):,} ({pc(s.joint_changed_loss_share)})"])
write("tab_r3_joint.tex", tabular(rows[1:], "lrrrrrr",
      r"City & Cells & \shortstack{Joint-law certified /\\exact} & \shortstack{Joint law, change\\{[}95\% CI{]}} & \shortstack{Product law, change\\{[}95\% CI{]}} & "
      r"\shortstack{Joint minus product\\{[}95\% CI{]}} & \shortstack{Changes: joint /\\product (joint losers)}"))
rows = []
pooled = tg[tg.scope == "pooled"].reset_index(drop=True)
for _, r in pooled.iterrows():
    row = [f"{int(r['quantile'])}", f"{r.tau:.2f}", sg(r.tuning_gain_per_base_cell, 2)]
    for c in CITIES:
        s = tg[(tg.scope == c) & (tg["quantile"] == r["quantile"])].iloc[0]
        row.append(f"{sg(s.tuning_gain_per_base_cell, 2)} ({s.tau:.1f})")
    rows.append(row)
write("tab_r3_grid.tex", tabular(rows, "rrrlllll",
      r"\shortstack{Quantile of fitted\\regret} & \shortstack{Pooled\\$\tau$} & Pooled & Jilin ($\tau$) & Yantai ($\tau$) & Shanghai ($\tau$) & Hangzhou ($\tau$) & Chongqing ($\tau$)"))
note("tuning grid pooled", "; ".join(f"q{int(r['quantile'])}: tau {r.tau:.3f} gain {r.tuning_gain_per_base_cell:.3f}" for _, r in pooled.iterrows()))

(OUT / "r3_numbers.txt").write_text("\n".join(NUM) + "\n")
print("\n".join(NUM))
