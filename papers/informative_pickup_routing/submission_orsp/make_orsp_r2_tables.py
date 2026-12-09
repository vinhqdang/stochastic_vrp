"""Generate the LaTeX tables of the round-2 revision (tab_r2_*.tex in this directory) from the CSV files in
../manuscript_results/r2 (written by ../run_r2_stats.py) and, for the flip check of Section S11, from the raw per-cell
files ../manuscript_results/r2/e4/base_*.csv. Nothing is typed by hand: every number is read from those files.
Also writes r2_numbers.txt, the values quoted in the prose of the article (used to cross-check the text)."""
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
R2 = HERE.parent / "manuscript_results" / "r2"
E4 = R2 / "e4"
OUT = HERE
CITIES = ["Jilin", "Yantai", "Shanghai", "Hangzhou", "Chongqing"]
CODES = {"jl": "Jilin", "yt": "Yantai", "sh": "Shanghai", "hz": "Hangzhou", "cq": "Chongqing"}
TOL = 1e-9
M = "$-$"


def sg(x, nd=2):
    return f"{x:.{nd}f}".replace("-", M)


def pc(x, nd=0):
    return f"{100 * x:.{nd}f}\\%"


def ci(m, lo, hi, nd=2):
    return f"{sg(m, nd)} [{sg(lo, nd)}, {sg(hi, nd)}]"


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


a = pd.read_csv(R2 / "r2a_summary.csv")
sw = pd.read_csv(R2 / "r2b_capacity_sweep.csv")
swg = pd.read_csv(R2 / "r2b_capacity_gain_per_cell.csv")
c3 = pd.read_csv(R2 / "r2c_three_way.csv")
cd = pd.read_csv(R2 / "r2c_recorded_distribution.csv")
dg = pd.read_csv(R2 / "r2d_tuning_grid.csv")
dt = pd.read_csv(R2 / "r2d_test_rule.csv")
dj = pd.read_csv(R2 / "r2d_joint_certificate.csv")
ef = pd.read_csv(R2 / "r2e_refit_summary.csv")
eg = pd.read_csv(R2 / "r2e_refit_gain_per_cell.csv")
ep = pd.read_csv(R2 / "r2e_refit_paired.csv")

R2A, R1A = "R2-a", "R1-a (dedup, area whole-morning count)"
CAPLAB = {"p50": "Median (p50)", "p75": "75th percentile (p75)", "p90": "90th percentile (p90)", "uncap": "Uncapacitated"}

# ------------------------------------------------------------------ main text: capacity sweep
rows = []
for v in ("p50", "p75", "p90", "uncap"):
    s = sw[(sw.variant == v) & (sw.city == "Pooled")].iloc[0]
    g = swg[(swg.variant == v) & (swg.city == "Pooled")].iloc[0]
    pcity = swg[(swg.variant == v) & (swg.city != "Pooled")]
    npos = int((pcity.gain_per_base_cell > 0).sum())
    nsig = int((pcity.lo > 0).sum())
    cities = "none" if v == "uncap" else f"{npos} ({nsig})"
    if v == "uncap":
        gain, rel = "0 (exact)", "0"
    else:
        gain, rel = ci(g.gain_per_base_cell, g.lo, g.hi), ci(g["ratio_of_sums_%"], g.ros_lo, g.ros_hi)
    rows.append([CAPLAB[v], pc(s.mean_overflow_freq), pc(s.cert_share), f"{int(s.multioption_cells):,}", gain, rel, cities])
    note(f"sweep {v}", f"overflow {s.mean_overflow_freq:.4f} cert {s.cert_share:.4f} gain {g.gain_per_base_cell:.3f} "
                      f"[{g.lo:.3f},{g.hi:.3f}] pct {g['ratio_of_sums_%']:.3f} [{g.ros_lo:.3f},{g.ros_hi:.3f}] cities pos {npos} sig {nsig}")
write("tab_r2_sweep.tex", tabular(
    rows, "lrrrrrr",
    r"Capacity & \shortstack{Overflow\\frequency} & Certified & Cells & \shortstack{Gain per cell\\{[}95\% CI{]}} & "
    r"\shortstack{\% of route cost\\{[}95\% CI{]}} & \shortstack{Cities with gain\\$>0$ (CI above 0)}"))


# ------------------------------------------------------------------ main text: screen on workloads (whole-morning counts) and R2-a snapshots
P2 = HERE.parent / "manuscript_results" / "phase2" / "tables"
w = pd.read_csv(P2 / "e1_screen.csv")
w = w[w.profile == "Tight"].set_index("city")
rows = []
for c in CITIES + ["All"]:
    s = a[(a.variant == R2A) & (a.city == ("Pooled" if c == "All" else c))].iloc[0]
    if c == "All":
        cert, nset, imp, pos, neg = w.combined.sum(), w.settings.sum(), w.improvable.sum(), w.prior_pos.sum(), w.prior_neg.sum()
    else:
        r = w.loc[c]
        cert, nset, imp, pos, neg = r.combined, r.settings, r.improvable, r.prior_pos, r.prior_neg
    rows.append([c, f"{int(cert)} ({pc(cert / nset)})", str(int(imp)), f"{int(pos)}/{int(neg)}", f"{int(s.multioption_cells):,}", pc(s.cert_share, 1),
                 pc(s.improvable_share_of_uncert, 1)])
    if c == "All":
        note("workload", f"certified {cert}/{nset}, improvable {imp}, holdout {pos}/{neg}")
rows.insert(-1, r"\midrule")
pre = (r"& \multicolumn{3}{c}{Workload replay (120 settings)} & \multicolumn{3}{c}{Snapshot cells, R2-a}\\" + "\n"
       + r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}" + "\n")
write("tab_r2_screen.tex", tabular(rows, "lrrrrrr",
      r"City & Certified & Improvable & Holdout $+/-$ & Cells & Certified & \shortstack{Improvable\\(of uncertified)}", pre))
for c in CITIES + ["Pooled"]:
    s = a[(a.variant == R2A) & (a.city == c)].iloc[0]
    note(f"R2-a screen {c}", f"cells {int(s.multioption_cells)} cert {s.cert_share:.4f} improvable {s.improvable_share_of_uncert:.4f} skipped/unfinished {s.skipped_unfinished_share:.4f}")

# ------------------------------------------------------------------ main text: searched vs recorded courier
p = c3[c3.city == "Pooled"].iloc[0]
ncell = int(p.base_cells)
nstrict = int(round(p.cells_all_known_share * ncell))
rows = [
    [f"All cells ({ncell:,})", "", ""],
    ["Searched plan", ci(p.filled_searched_per_cell, p.filled_searched_lo, p.filled_searched_hi), sg(p["filled_searched_%ofprior"])],
    ["Recorded courier", ci(p.filled_recorded_per_cell, p.filled_recorded_lo, p.filled_recorded_hi), sg(p["filled_recorded_%ofprior"])],
    ["Searched minus recorded", ci(p.filled_searched_minus_recorded, p.filled_diff_lo, p.filled_diff_hi), ""],
    r"\midrule",
    [f"Cells in which every recorded first pickup is in its menu ({nstrict:,})", "", ""],
    ["Searched plan", ci(p.strict_searched_per_cell, p.strict_searched_lo, p.strict_searched_hi), sg(p["strict_searched_%ofprior"])],
    ["Recorded courier", ci(p.strict_recorded_per_cell, p.strict_recorded_lo, p.strict_recorded_hi), sg(p["strict_recorded_%ofprior"])],
    ["Searched minus recorded", ci(p.strict_searched_minus_recorded, p.strict_diff_lo, p.strict_diff_hi), ""],
]
write("tab_r2_cmp.tex", tabular(rows, "lrr", r"Plan & \shortstack{Gain over prior-mean plan\\per cell {[}95\% CI{]}} & \shortstack{\% of cost of\\prior-mean plan}"))
note("recorded in menu share", f"{p.recorded_in_menu_route_share:.4f}")
note("all-known cells", f"{nstrict} of {ncell} = {p.cells_all_known_share:.4f}")
note("recorded equals prior share (filled)", f"{p['rec_equals_prior_share(filled)']:.4f}")
note("recorded beats prior share of differing", f"{p.recorded_beats_prior_share_of_differing:.4f}")
note("searched", f"{p.filled_searched_per_cell:.3f} [{p.filled_searched_lo:.3f},{p.filled_searched_hi:.3f}] {p['filled_searched_%ofprior']:.3f}%")
note("recorded", f"{p.filled_recorded_per_cell:.3f} [{p.filled_recorded_lo:.3f},{p.filled_recorded_hi:.3f}] {p['filled_recorded_%ofprior']:.3f}%")
note("diff", f"{p.filled_searched_minus_recorded:.3f} [{p.filled_diff_lo:.3f},{p.filled_diff_hi:.3f}]")
note("strict searched", f"{p.strict_searched_per_cell:.3f} [{p.strict_searched_lo:.3f},{p.strict_searched_hi:.3f}]")
note("strict recorded", f"{p.strict_recorded_per_cell:.3f} [{p.strict_recorded_lo:.3f},{p.strict_recorded_hi:.3f}]")
note("strict diff", f"{p.strict_searched_minus_recorded:.3f} [{p.strict_diff_lo:.3f},{p.strict_diff_hi:.3f}]")
q = cd[cd.city == "Pooled"].iloc[0]
note("recorded differing cells", f"n {int(q.n)} mean {q['mean']:.3f} loss share big {q.big_loss_share:.3f} gain pos {q.share_gain_pos:.3f}")

# ------------------------------------------------------------------ R2-a: numbers for prose
for var in (R1A, R2A):
    r = a[(a.variant == var) & (a.city == "Pooled")].iloc[0]
    note(f"{var} pooled", " ".join(f"{k}={r[k]:.4g}" for k in a.columns[2:] if pd.notna(r[k])))
r = a[(a.variant == R2A) & (a.city == "Pooled")].iloc[0]
note("R2-a realised/fitted", f"{r['mean'] / r.fitted_regret_mean:.3f}")
note("R2-a changed share of base", f"{r.changed_share_of_base:.3f}")

# ------------------------------------------------------------------ ESM: R2-a by city
rows = []
for var, lab in ((R1A, "R1-a (whole-morning count; superseded)"), (R2A, "R2-a (known load plus next-hour bookings)")):
    rows.append(r"\midrule" if rows else r"\midrule")
    rows.append(r"\multicolumn{7}{l}{\emph{" + lab + r"}}\\")
    for c in CITIES + ["Pooled"]:
        s = a[(a.variant == var) & (a.city == c)].iloc[0]
        rows.append([c, f"{int(s.multioption_cells):,}", pc(s.cert_share, 1), pc(s.skipped_unfinished_share, 1), pc(s.improvable_share_of_uncert, 1),
                     f"{int(s.changed):,}", pc(s.changed_share_of_base, 1)])
write("tab_r2_a_status.tex", tabular(rows[1:], "lrrrrrr",
      r"City & Cells & Certified & \shortstack{Search skipped or\\unfinished (of cells)} & \shortstack{Improvable\\(of uncertified)} & Changed & \shortstack{Changed\\(of cells)}"))

rows = []
for var, lab in ((R1A, "R1-a (whole-morning count; superseded)"), (R2A, "R2-a (known load plus next-hour bookings)")):
    rows.append(r"\midrule" if rows else r"\midrule")
    rows.append(r"\multicolumn{9}{l}{\emph{" + lab + r"}}\\")
    for c in CITIES + ["Pooled"]:
        s = a[(a.variant == var) & (a.city == c)].iloc[0]
        rows.append([c, f"{int(s.changed):,}", pc(s["share_small<0.1"]), f"{pc(s.big_win_share)}/{pc(s.big_loss_share)}",
                     f"{s.mean_win:.1f} / {sg(s.mean_loss, 1)}", sg(s["median"], 3), ci(s["mean"], s.mean_lo, s.mean_hi),
                     ci(s["ratio_of_sums_%"], s.ros_lo, s.ros_hi),
                     f"{s.fitted_regret_mean:.2f} ({s['mean'] / s.fitted_regret_mean:.2f})"])
write("tab_r2_a_dist.tex", tabular(rows[1:], "lrrrrrrrr",
      r"City & Changed & \shortstack{$|$gain$|<0.1$} & \shortstack{Wins/losses\\$|$gain$|>1$} & \shortstack{Mean win /\\mean loss} & Median & "
      r"\shortstack{Mean gain\\{[}95\% CI{]}} & \shortstack{\% of route cost\\{[}95\% CI{]}} & \shortstack{Fitted regret\\(realised/fitted)}"))

# ------------------------------------------------------------------ ESM: capacity sweep by city
rows = []
for v in ("p50", "p75", "p90", "uncap"):
    rows.append(r"\midrule" if rows else r"\midrule")
    rows.append(r"\multicolumn{7}{l}{\emph{" + CAPLAB[v] + r"}}\\")
    for c in CITIES + ["Pooled"]:
        s = sw[(sw.variant == v) & (sw.city == c)].iloc[0]
        g = swg[(swg.variant == v) & (swg.city == c)].iloc[0]
        gain = "0" if v == "uncap" else ci(g.gain_per_base_cell, g.lo, g.hi)
        rel = "0" if v == "uncap" else ci(g["ratio_of_sums_%"], g.ros_lo, g.ros_hi)
        rows.append([c, f"{int(s.multioption_cells):,}", pc(s.mean_overflow_freq), pc(s.cert_share), pc(s.changed_share_of_base), gain, rel])
write("tab_r2_sweep_city.tex", tabular(rows[1:], "lrrrrrr",
      r"City & Cells & \shortstack{Overflow\\frequency} & Certified & \shortstack{Changed\\(of cells)} & \shortstack{Gain per cell\\{[}95\% CI{]}} & \shortstack{\% of route cost\\{[}95\% CI{]}}"))

# ------------------------------------------------------------------ ESM: R2-c by city
rows = []
for blk, lab in (("filled", "All cells (a recorded first pickup outside its menu keeps the prior-mean option)"),
                 ("strict", "Cells in which every recorded first pickup is in its menu")):
    rows.append(r"\midrule" if rows else r"\midrule")
    rows.append(r"\multicolumn{6}{l}{\emph{" + lab + r"}}\\")
    for c in CITIES + ["Pooled"]:
        s = c3[c3.city == c].iloc[0]
        rows.append([c, pc(s.recorded_in_menu_route_share, 1), pc(s.cells_all_known_share, 1),
                     ci(s[f"{blk}_searched_per_cell"], s[f"{blk}_searched_lo"], s[f"{blk}_searched_hi"]),
                     ci(s[f"{blk}_recorded_per_cell"], s[f"{blk}_recorded_lo"], s[f"{blk}_recorded_hi"]),
                     ci(s[f"{blk}_searched_minus_recorded"], s[f"{blk}_diff_lo" if blk == "filled" else "strict_diff_lo"],
                        s[f"{blk}_diff_hi" if blk == "filled" else "strict_diff_hi"])])
write("tab_r2_c_city.tex", tabular(rows[1:], "lrrrrr",
      r"City & \shortstack{Recorded pickup\\in menu (routes)} & \shortstack{All routes\\in menu (cells)} & \shortstack{Searched plan\\{[}95\% CI{]}} & "
      r"\shortstack{Recorded courier\\{[}95\% CI{]}} & \shortstack{Searched minus\\recorded {[}95\% CI{]}}"))

rows = []
for c in CITIES + ["Pooled"]:
    s = cd[cd.city == c].iloc[0]
    rows.append([c, f"{int(s.n):,}", pc(s["share_small<0.1"]), f"{pc(s.big_win_share)}/{pc(s.big_loss_share)}", f"{s.mean_win:.1f} / {sg(s.mean_loss, 1)}",
                 sg(s["median"], 3), ci(s["mean"], s.mean_lo, s.mean_hi), pc(s.share_gain_pos)])
write("tab_r2_c_dist.tex", tabular(rows, "lrrrrrrr",
      r"City & Cells & $|$gain$|<0.1$ & \shortstack{Wins/losses\\$|$gain$|>1$} & \shortstack{Mean win /\\mean loss} & Median & \shortstack{Mean gain\\{[}95\% CI{]}} & Gain $>0$"))

# ------------------------------------------------------------------ ESM: R2-d tuning grid and test
rows = []
pooled = dg[dg.scope == "pooled"].reset_index(drop=True)
for i, r in pooled.iterrows():
    row = [f"{int(r['quantile'])}", f"{r.tau:.2f}", sg(r.tuning_gain_per_base_cell, 2)]
    for c in CITIES:
        s = dg[(dg.scope == c) & (dg["quantile"] == r["quantile"])].iloc[0]
        row.append(f"{sg(s.tuning_gain_per_base_cell, 2)} ({s.tau:.1f})")
    rows.append(row)
write("tab_r2_d_grid.tex", tabular(rows, "rrrlllll",
      r"\shortstack{Quantile of fitted\\regret} & \shortstack{Pooled\\$\tau$} & Pooled & Jilin ($\tau$) & Yantai ($\tau$) & Shanghai ($\tau$) & Hangzhou ($\tau$) & Chongqing ($\tau$)"))
note("tuning grid pooled", "; ".join(f"q{int(r['quantile'])}: tau {r.tau:.3f} gain {r.tuning_gain_per_base_cell:.3f}" for _, r in pooled.iterrows()))

rows = []
for scope, lab in (("pooled tau", "Pooled threshold"), ("per-city tau", "Threshold per city")):
    rows.append(r"\midrule" if rows else r"\midrule")
    rows.append(r"\multicolumn{7}{l}{\emph{" + lab + r"}}\\")
    for c in CITIES + ["Pooled"]:
        s = dt[(dt.scope == scope) & (dt.city == c)].iloc[0]
        tau = f"{s.tau:.2f}" if pd.notna(s.tau) else ""
        rows.append([c, f"{int(s.test_base_cells):,}", tau, ci(s.rule_per_cell, s.rule_lo, s.rule_hi), ci(s.always_change_per_cell, s.always_change_lo, s.always_change_hi),
                     ci(s.rule_minus_always, s.diff_lo, s.diff_hi), f"{int(s.rule_changes):,} / {int(s.always_changes):,}"])
write("tab_r2_d_test.tex", tabular(rows[1:], "lrrrrrr",
      r"City & Test cells & $\tau$ & \shortstack{Rule\\{[}95\% CI{]}} & \shortstack{Always change\\{[}95\% CI{]}} & \shortstack{Rule minus always\\{[}95\% CI{]}} & \shortstack{Changes: rule /\\always}"))
for scope in ("pooled tau", "per-city tau"):
    s = dt[(dt.scope == scope) & (dt.city == "Pooled")].iloc[0]
    note(f"test {scope}", f"rule {s.rule_per_cell:.3f} [{s.rule_lo:.3f},{s.rule_hi:.3f}] always {s.always_change_per_cell:.3f} "
                          f"[{s.always_change_lo:.3f},{s.always_change_hi:.3f}] diff {s.rule_minus_always:.3f} [{s.diff_lo:.3f},{s.diff_hi:.3f}] "
                          f"% {s['rule_%ofprior']:.3f}/{s['always_%ofprior']:.3f} cells {int(s.test_base_cells)}")

rows = []
for days, lab in (("test days", "Test days (25 September to 31 October)"), ("all days", "All 92 snapshot days")):
    rows.append(r"\midrule" if rows else r"\midrule")
    rows.append(r"\multicolumn{7}{l}{\emph{" + lab + r"}}\\")
    for c in CITIES + ["Pooled"]:
        s = dj[(dj.days == days) & (dj.city == c)].iloc[0]
        rows.append([c, f"{int(s.base_cells):,}", f"{pc(s.joint_certified_share)} / {pc(s.joint_exact_share)}",
                     ci(s.joint_always_per_cell, s.joint_always_lo, s.joint_always_hi), ci(s.product_always_per_cell, s.product_always_lo, s.product_always_hi),
                     ci(s.joint_minus_product, s.jp_lo, s.jp_hi), f"{int(s.joint_changes):,} / {int(s.product_changes):,}"])
write("tab_r2_d_joint.tex", tabular(rows[1:], "lrrrrrr",
      r"City & Cells & \shortstack{Joint-law certified /\\exact} & \shortstack{Joint law, change\\{[}95\% CI{]}} & \shortstack{Product law, change\\{[}95\% CI{]}} & "
      r"\shortstack{Joint minus product\\{[}95\% CI{]}} & \shortstack{Changes: joint /\\product}"))
s = dj[(dj.days == "test days") & (dj.city == "Pooled")].iloc[0]
note("joint law test", f"{s.joint_always_per_cell:.3f} [{s.joint_always_lo:.3f},{s.joint_always_hi:.3f}] diff {s.joint_minus_product:.3f} [{s.jp_lo:.3f},{s.jp_hi:.3f}] "
                       f"joint certified {s.joint_certified_share:.3f} exact {s.joint_exact_share:.3f}")
s = dj[(dj.days == "all days") & (dj.city == "Pooled")].iloc[0]
note("joint law all days", f"{s.joint_always_per_cell:.3f} diff {s.joint_minus_product:.3f} [{s.jp_lo:.3f},{s.jp_hi:.3f}] certified {s.joint_certified_share:.3f} exact {s.joint_exact_share:.3f}")

# ------------------------------------------------------------------ ESM: R2-e refit
LAB_E = {"fixed 92d": "Fixed 1 May to 31 July", "roll92": "Rolling previous 92 days", "win28": "Previous 28 days"}
rows = []
for c in CITIES + ["Pooled"]:
    for v in ("fixed 92d", "roll92", "win28"):
        s = ef[(ef.variant == v) & (ef.city == c)].iloc[0]
        g = eg[(eg.variant == v) & (eg.city == c)].iloc[0]
        if v == "fixed 92d":
            d = ""
        else:
            pr = ep[(ep.comparison == f"{v} minus fixed") & (ep.city == c)].iloc[0]
            d = ci(pr.mean_diff, pr.lo, pr.hi)
        rows.append([c if v == "fixed 92d" else "", LAB_E[v], pc(s.cert_share, 1), pc(s.mean_overflow_freq), ci(g.gain_per_base_cell, g.lo, g.hi),
                     ci(g["ratio_of_sums_%"], g.ros_lo, g.ros_hi), d])
    rows.append(r"\midrule")
write("tab_r2_e.tex", tabular(rows[:-1], "llrrrrr",
      r"City & Law & Certified & \shortstack{Overflow\\frequency} & \shortstack{Gain per cell\\{[}95\% CI{]}} & \shortstack{\% of route cost\\{[}95\% CI{]}} & \shortstack{Paired difference\\to fixed law {[}95\% CI{]}}"))
for v in ("fixed 92d", "roll92", "win28"):
    g = eg[(eg.variant == v) & (eg.city == "Pooled")].iloc[0]
    s = ef[(ef.variant == v) & (ef.city == "Pooled")].iloc[0]
    d = "" if v == "fixed 92d" else (lambda pr: f" diff {pr.mean_diff:.3f} [{pr.lo:.3f},{pr.hi:.3f}]")(ep[(ep.comparison == f"{v} minus fixed") & (ep.city == "Pooled")].iloc[0])
    note(f"refit {v}", f"gain {g.gain_per_base_cell:.3f} [{g.lo:.3f},{g.hi:.3f}] overflow {s.mean_overflow_freq:.3f} cert {s.cert_share:.3f}{d}")

# ------------------------------------------------------------------ ESM: flips under the aligned joint law (R2-a construct, raw cells)
KEY = ["city", "strict_open", "standbys", "date", "region", "plan_hour"]
parts = []
for code, name in CODES.items():
    fs = [f for f in sorted(E4.glob(f"base_{code}_*.csv")) if f.stat().st_size > 0]
    d = pd.concat([pd.read_csv(f, on_bad_lines="skip") for f in fs])
    d["city"] = name
    d["region"] = d["region"].astype(str)
    parts.append(d.drop_duplicates(KEY))
raw = pd.concat(parts, ignore_index=True)
base = raw[raw.multioption > 0].copy()
base["cert"] = base.combined_bound <= TOL
base["jexact"] = base.joint_exact.astype(bool)
rows = []


def flip_row(label, g):
    c = g[g.cert]
    u = g[~g.cert]
    fl = c[c.joint_regret > TOL]
    ex = c[c.jexact]
    return [label, f"{len(g):,}", f"{len(c):,} ({pc(len(c) / len(g), 1)})", f"{len(fl)}", f"{(ex.joint_regret > TOL).sum()} of {len(ex):,}",
            f"{fl.joint_regret.max():.2f}" if len(fl) else "0", f"{c.joint_regret.mean():.5f}", f"{fl.joint_regret.mean():.3f}" if len(fl) else "0",
            pc(g.jexact.mean()), f"{int((u.joint_regret <= TOL).sum())} ({int(((u.joint_regret <= TOL) & u.jexact).sum())})",
            f"{int((u.joint_regret > u.combined_bound + TOL).sum())}"]


for c in CITIES:
    rows.append(flip_row(c, base[base.city == c]))
rows.append(r"\midrule")
rows.append(flip_row("Pooled", base))
write("tab_r2_flips.tex", tabular(rows, "lrrrrrrrrrr",
      r"City & Cells & \shortstack{Certified,\\product law} & \shortstack{Positive\\joint regret} & \shortstack{Positive, exact\\joint cells} & \shortstack{Max\\regret} & "
      r"\shortstack{Mean regret,\\certified} & \shortstack{Mean regret,\\flips} & \shortstack{Exact\\joint} & \shortstack{Uncertified, zero\\joint regret (exact)} & \shortstack{Joint regret\\above bound}"))
c = base[base.cert]
fl = c[c.joint_regret > TOL]
note("flips R2", f"cells {len(base)} certified {len(c)} flips {len(fl)} max {fl.joint_regret.max():.3f} mean certified {c.joint_regret.mean():.5f} mean flips {fl.joint_regret.mean():.3f} "
                 f"exact share {base.jexact.mean():.4f} flips among exact {(c[c.jexact].joint_regret > TOL).sum()} of {c.jexact.sum()}")
u = base[~base.cert]
note("reverse R2", f"uncertified {len(u)} joint zero {(u.joint_regret <= TOL).sum()} of which exact {((u.joint_regret <= TOL) & u.jexact).sum()} joint above bound {(u.joint_regret > u.combined_bound + TOL).sum()}")
note("mean regret product / joint R2 (all cells)", f"{base.exact_regret.mean():.3f} / {base.joint_regret.mean():.3f}")
for cty in CITIES:
    g = base[base.city == cty]
    note(f"joint exact share {cty}", f"{g.jexact.mean():.4f}")

(OUT / "r2_numbers.txt").write_text("\n".join(NUM) + "\n")
print("\n".join(NUM))
