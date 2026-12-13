"""Generate the LaTeX tables and the number list of the sixth revision (tab_r6_*.tex, r6_numbers.txt in this directory)
from the CSV files in ../manuscript_results/r6 (written by ../run_r6_stats.py) and, where noted, from r3, r4 and r5.
Nothing is typed by hand: every number comes from a CSV file; the only text typed here are row labels.

Resampling: all intervals of the tables of this script are day-cluster bootstraps with 10,000 resamples (seed 0), and
"weekly" intervals are 7-day block bootstraps, as in the CSV files. Two exceptions, marked in r6_numbers.txt: the Spearman
intervals (2,000 resamples) and the two columns of the capacity table that come from r4 (cells searched at every level,
2,000 resamples), which are quoted in the text as point estimates only.

Tables written:
  main text   tab_r6_sens, tab_r6_split, tab_r6_curve, tab_r6_pipes, tab_r6_head, tab_r6_cap
  ESM         tab_r6_sens_city, tab_r6_sens_con_city, tab_r6_split_city, tab_r6_curve_city, tab_r6_rule, tab_r6_deciles,
              tab_r6_capstatus
"""
import re
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
RES = HERE.parent / "manuscript_results"
R3, R4, R5, R6 = (RES / k for k in ("r3", "r4", "r5", "r6"))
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
    return f"{p:.4f}".rstrip("0") if p < 0.001 else (f"{p:.3f}" if p < 0.1 else f"{p:.2f}")


def mm(s):
    """Minus signs of a preformatted 'x [lo, hi]' string of a CSV file."""
    return str(s).replace("-", M) if isinstance(s, str) else ""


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


def holm(ps):
    """Holm step-down adjusted p-values (monotone), in the order of the input."""
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj, run = [0.0] * len(ps), 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - rank) * ps[i]))
        adj[i] = run
    return adj


pool = pd.read_csv(R6 / "r6_a_pooled_all_variants.csv")
sens = pd.read_csv(R6 / "r6_a_sensitivity.csv")
vstat = pd.read_csv(R6 / "r6_a_variant_status.csv").set_index("variant")
spl = pd.read_csv(R6 / "r6_b_splits.csv")
con = pd.read_csv(R6 / "r6_b_contrasts.csv")
oc = pd.read_csv(R6 / "r6_c_operating_curve.csv")
rule = pd.read_csv(R6 / "r6_c_rule.csv")
spear = pd.read_csv(R6 / "r6_c_spearman.csv").set_index("period")
splitsample = pd.read_csv(R6 / "r6_c_split_sample.csv")
pipe = pd.read_csv(R6 / "r6_d_pipelines.csv")
dec = pd.read_csv(R6 / "r6_d_screen_by_decile.csv")
hci = pd.read_csv(R5 / "r5a_headline_city_ci.csv")
r5lev = pd.read_csv(R5 / "r5b_city_level.csv")
r3s = pd.read_csv(R3 / "r3a_summary.csv").set_index("city")
r4lev = pd.read_csv(R4 / "r4a_levels.csv").set_index("level")
r4com = pd.read_csv(R4 / "r4a_common_searched.csv").set_index("level")
shares = pd.read_csv(R5 / "r5d_city_shares.csv").set_index("city")
thr = pd.read_csv(R5 / "r5c_thresholds.csv")
skip = pd.read_csv(R5 / "r5b_b_skipped.csv").set_index("city")
srch = pd.read_csv(R5 / "r5b_b_searched_compare.csv").set_index("city")
aug = pd.read_csv(R5 / "r5b_b_augmented_headline.csv").set_index("city")
cert = pd.read_csv(R5 / "r5b_c_certified_time.csv").set_index("city")
stim = pd.read_csv(R5 / "r5b_c_screen_timing.csv").set_index("status")
sstat = pd.read_csv(R5 / "r5e_status_shares.csv").set_index("city")

NAME = {"default": "Default", "feelo": "Transfer 2.5", "feehi": "Transfer 10", "spd15": "Speed 15",
        "spd40": "Speed 40", "resp4": "Response 4 min", "resp15": "Response 15 min",
        "bayrnd": "Random bays", "emglo": "Emerg. fee 20", "emghi": "Emerg. fee 80",
        "kmhi": "Per km 0.20"}
def sstk(a, b):
    return r"\shortstack[r]{" + a + r"\\\relax " + b + "}"


ORDER = ["default", "feelo", "feehi", "spd15", "spd40", "resp4", "resp15", "bayrnd", "emglo", "emghi", "kmhi"]

# ================================================================================================ main text
# ---- Table: all ten sensitivity variants, pooled
p = pool.set_index("variant")
rows = []
for v in ORDER:
    x = p.loc[v]
    s = sens[(sens.variant == v) & (sens.city == "Pooled")].iloc[0]
    lab = NAME[v] + (f" ({int(x['base cells']):,})" if int(x["base cells"]) != 13506 else "")
    if v == "default":
        rows.append([lab, mm(x["gain/cell [day CI]"]), mm(x["% prior [day CI]"]), "", "", ""])
    else:
        rows.append([lab, mm(x["gain/cell [day CI]"]), mm(x["% prior [day CI]"]),
                     mm(x["contrast pp vs default [CI]"]), f"{pv(x.p)} ({pv(x['Holm p'])})", f"{x['status changed %']:.1f}\\%"])
    note(f"sensitivity {v}", f"cells {int(x['base cells'])} gain {x['gain/cell [day CI]']} pct {x['% prior [day CI]']} wk7 {x['wk7 CI']} "
         f"contrast pp {x['contrast pp vs default [CI]']} p {x.p:.4f} holm {x['Holm p']:.4f} status changed {x['status changed %']}%"
         f" (unrounded gain {s.gain_per_cell:.3f}, pct {s.pct_of_prior:.3f})")
rows.insert(1, r"\midrule")
rows.insert(8, r"\midrule")
wkrows = [[(NAME[v] + (f" ({int(p.loc[v]['base cells']):,})" if int(p.loc[v]["base cells"]) != 13506 else "")), mm(p.loc[v]["% prior [day CI]"]), mm(p.loc[v]["wk7 CI"])] for v in ORDER]
write("tab_r6_sens_wk.tex", tabular(wkrows, "lrr", r"Variant & \shortstack{\% of cost, days\\{[}95\% CI{]}} & \shortstack{\% of cost, weekly\\blocks {[}95\% CI{]}}"))
write("tab_r6_sens.tex", tabular(rows, "lrrrrr",
      r"Variant & \shortstack{Gain per cell\\{[}95\% CI{]}} & \shortstack{\% of cost\\{[}95\% CI{]}} & "
      r"\shortstack{Minus default, pp\\{[}95\% CI{]}} & \shortstack{$p$\\(Holm $p$)} & \shortstack{Status\\changed}"))
pp = pool[pool.variant != "default"]
pcts = [float(re.match(r"-?[\d.]+", s).group()) for s in pool["% prior [day CI]"]]
gl = [float(re.match(r"-?[\d.]+", s).group()) for s in pool["gain/cell [day CI]"]]
note("pooled % of route cost, range over the ten variants", f"{min(pcts):.2f} to {max(pcts):.2f}; ratio max/min {max(pcts) / min(pcts):.2f}")
note("pooled gain per cell, range over the ten variants", f"{min(gl):.2f} to {max(gl):.2f}")
lows = [float(re.search(r"\[(-?[\d.]+),", s).group(1)) for s in pool["% prior [day CI]"]]
lows7 = [float(re.search(r"\[(-?[\d.]+),", s).group(1)) for s in pool["wk7 CI"]]
note("lowest lower limit of the pooled % interval, day / weekly blocks", f"{min(lows):.2f} / {min(lows7):.2f}")
note("variants, count and Holm-significant", f"{len(pp)} variants; Holm p < 0.05: " + ", ".join(pp[pp['Holm p'] < 0.05].variant))

# ---- Table: standbys by window design
B = spl[spl.city == "Pooled"].set_index(["split", "level"])
rows = []
LV = [("standbys", "2", "Two standbys"), ("standbys", "4", "Four standbys"), ("strict_open", "0 (closing only)", "Closing times only"),
      ("strict_open", "1 (opening+closing)", "Opening and closing times")]
for sp_, lv, lab in LV:
    x = B.loc[(sp_, lv)]
    rows.append([lab, f"{int(x.base_cells):,}", ci(x.gain_per_cell, x.gpc_lo, x.gpc_hi), ci(x.pct_of_prior, x.pct_lo, x.pct_hi),
                 ci(x.pct_of_prior, x.pct_wk7_lo, x.pct_wk7_hi).split(" ", 1)[1]])
    note(f"split {sp_} {lv}", f"cells {int(x.base_cells)} gain {x.gain_per_cell:.3f} [{x.gpc_lo:.3f},{x.gpc_hi:.3f}] pct {x.pct_of_prior:.3f} "
         f"[{x.pct_lo:.3f},{x.pct_hi:.3f}] wk7 [{x.pct_wk7_lo:.3f},{x.pct_wk7_hi:.3f}]")
rows.append(r"\midrule")
for lv, lab in [("standbys=2 x strict_open=0", "Two standbys, closing only"), ("standbys=2 x strict_open=1", "Two standbys, opening and closing"),
                ("standbys=4 x strict_open=0", "Four standbys, closing only"), ("standbys=4 x strict_open=1", "Four standbys, opening and closing")]:
    x = B.loc[("2x2", lv)]
    rows.append([lab, f"{int(x.base_cells):,}", ci(x.gain_per_cell, x.gpc_lo, x.gpc_hi), ci(x.pct_of_prior, x.pct_lo, x.pct_hi),
                 ci(x.pct_of_prior, x.pct_wk7_lo, x.pct_wk7_hi).split(" ", 1)[1]])
    note(f"split 2x2 {lv}", f"cells {int(x.base_cells)} gain {x.gain_per_cell:.3f} [{x.gpc_lo:.3f},{x.gpc_hi:.3f}] pct {x.pct_of_prior:.3f} "
         f"[{x.pct_lo:.3f},{x.pct_hi:.3f}] wk7 [{x.pct_wk7_lo:.3f},{x.pct_wk7_hi:.3f}]")
body = tabular(rows, "lrrrr", r"Group (pooled) & Cells & \shortstack{Gain per cell\\{[}95\% CI{]}} & \shortstack{\% of route cost\\{[}95\% CI{]}} & \shortstack{\% of cost,\\weekly blocks}")
INTER = "(strict 1-0 at standbys 4) minus (strict 1-0 at standbys 2)"
rows = []
for sp_, key, lab in [("standbys", "4 minus 2", "Four minus two standbys"), ("strict_open", "1 minus 0", "Opening and closing minus closing only"),
                      ("interaction", INTER, "Interaction")]:
    x = con[(con.city == "Pooled") & (con.split == sp_) & (con.contrast == key)].iloc[0]
    rows.append([lab, ci(x.per_cell, x.pc_lo, x.pc_hi), ci(x.pp, x.pp_lo, x.pp_hi), pv(x.pp_p)])
    note(f"split contrast {sp_} {key}", f"per cell {x.per_cell:.3f} [{x.pc_lo:.3f},{x.pc_hi:.3f}] p {x.pc_p:.4f}; pp {x.pp:.3f} [{x.pp_lo:.3f},{x.pp_hi:.3f}] p {x.pp_p:.4f}")
body += "\\\\[1.2ex]\n" + tabular(rows, "lrrr", r"Contrast & \shortstack{Per cell\\{[}95\% CI{]}} & \shortstack{Percentage points\\{[}95\% CI{]}} & $p$")
write("tab_r6_split.tex", body.replace("\\end{tabular}\n\\\\[1.2ex]\n", "\\end{tabular}\n\n\\medskip\n"))

# ---- Table: operating curve with intervals (pooled)
LABB = {"certified (bound 0)": "Certified (bound 0)", "(0, 1]": "0 to 1", "(1, 2]": "1 to 2", "(2, 5]": "2 to 5", "(5, 10]": "5 to 10", ">10": "Above 10"}
rows = []
for _, r in oc[oc.city == "Pooled"].iterrows():
    cert_row = r.bin.startswith("certified")
    rows.append([LABB[r.bin], f"{int(r.cells):,}", sg(r.mean_bound), ci(r.mean_gain, r.lo, r.hi) if not cert_row else "0",
                 "0\\%" if cert_row else pc(r.share_changed), "" if cert_row else pc(r.share_changed_gain_negative)])
    note(f"operating curve {r.bin}", f"cells {int(r.cells)} mean bound {r.mean_bound:.3f} gain {r.mean_gain:.3f} [{r.lo:.3f},{r.hi:.3f}] "
         f"changed {r.share_changed:.3f} loss among changed {r.share_changed_gain_negative if r.share_changed_gain_negative == r.share_changed_gain_negative else float('nan'):.3f}")
write("tab_r6_curve.tex", tabular(rows, "lrrrrr", r"Combined bound & Cells & Mean bound & \shortstack{Mean realised gain\\per cell {[}95\% CI{]}} & \shortstack{Plan\\changed} & \shortstack{Changed cells\\that lose}"))
note("operating curve cells total (non-skipped)", int(oc[oc.city == "Pooled"].cells.sum()))
for per in ("first 55", "last 37", "all 92"):
    s = spear.loc[per]
    note(f"Spearman bound vs realised gain on changed cells, {per} [2,000 resamples]", f"{s.spearman:.3f} [{s.lo:.3f}, {s.hi:.3f}] n {int(s.changed_cells)} p {s.p:.4f}")
rr = rule[(rule.period == "last 37")].set_index("b")
r0, r2 = rr.loc[2], rr.loc[0]
note("rule 'change only if bound > 2' (b chosen on the first 55 days), last 37 days",
     f"rule gain {r0.mean_gain:.3f} [{r0.lo:.3f},{r0.hi:.3f}] vs always {r2.mean_gain:.3f} [{r2.lo:.3f},{r2.hi:.3f}]; difference {r0.minus_always:.3f} "
     f"[{r0.con_lo:.3f},{r0.con_hi:.3f}] p {r0.con_p:.4f}; cells changed {r0.share_changed:.3f} vs {r2.share_changed:.3f}; cells {int(r0.cells)}")
fb = rule[(rule.period == "first 55") & (rule.chosen_on_first55)].iloc[0]
note("threshold chosen on the first 55 days", f"b = {int(fb.b)}")
lo2 = oc[(oc.city == "Pooled") & oc.bin.isin(["(0, 1]", "(1, 2]"])]
note("bins with bound up to 2: mean gain (cells-weighted)", f"{(lo2.mean_gain * lo2.cells).sum() / lo2.cells.sum():.3f} on {int(lo2.cells.sum())} cells; "
     f"upper limits {', '.join(f'{x:.2f}' for x in lo2.hi)}")

# ---- Table: pipelines and time budget
PL = {"(0)": "(0) Exact search on small cells only", "(i)": "(i) Bound on all cells, exact on small cells",
      "(v)": "(v) Exact on small, LP on large cells, no bound", "(ii)": "(ii) Bound on all, exact on small, LP on large",
      "(iii)": "(iii) Bound on all cells, LP on uncertified cells", "(iv)": "(iv) LP on all cells, no bound"}
pipe["key"] = pipe.pipeline.str.extract(r"^(\([iv0]+\))")[0]
pi = pipe.set_index("key")
rows = []
for k in ["(0)", "(i)", "(v)", "(ii)", "(iii)", "(iv)"]:
    x = pi.loc[k]
    rows.append([PL[k], f"{x.total_seconds:,.0f}", ci(x.gain_per_base_cell, x.gpc_lo, x.gpc_hi), ci(x.pct_of_prior, x.pct_lo, x.pct_hi),
                 f"[{sg(x.pct_wk7_lo)}, {sg(x.pct_wk7_hi)}]"])
    note(f"pipeline {k}", f"total {x.total_seconds:.0f} s, median {x.median_s_per_cell:.4f} s/cell, p90 {x.p90_s_per_cell:.3f}; gain {x.gain_per_base_cell:.3f} "
         f"[{x.gpc_lo:.3f},{x.gpc_hi:.3f}] pct {x.pct_of_prior:.3f} [{x.pct_lo:.3f},{x.pct_hi:.3f}] wk7 [{x.pct_wk7_lo:.3f},{x.pct_wk7_hi:.3f}]")
rows.insert(4, r"\midrule")
write("tab_r6_pipes.tex", tabular(rows, "lrrrr", r"Pipeline & \shortstack{Total\\time (s)} & \shortstack{Gain per cell\\{[}95\% CI{]}} & \shortstack{\% of route cost\\{[}95\% CI{]}} & \shortstack{\% of cost,\\weekly blocks}"))
note("ratio of total time pipeline (i) to (0)", f"{pi.loc['(i)'].total_seconds / pi.loc['(0)'].total_seconds:.1f}")
note("time of pipeline (0) as a share of (i)", f"{pi.loc['(0)'].total_seconds / pi.loc['(i)'].total_seconds:.3f}")
note("ratio of total time pipeline (v) to (iv)", f"{pi.loc['(v)'].total_seconds / pi.loc['(iv)'].total_seconds:.1f}")
note("(iv) minus (v) in % of cost", f"{float(pi.loc['(iv)'].pct_of_prior - pi.loc['(v)'].pct_of_prior):.3f} pp; per cell {float(pi.loc['(iv)'].gain_per_base_cell - pi.loc['(v)'].gain_per_base_cell):.3f}")
note("screen seconds all / certified / searched / skipped", f"{stim.loc['all screens'].screen_total_s:.0f} / {stim.loc['certified (cert file)'].screen_total_s:.0f} / "
     f"{stim.loc['searched (skm file)'].screen_total_s:.0f} / {stim.loc['skipped (skm file)'].screen_total_s:.0f}")
ct = cert.loc["Pooled"]
note("exact search the bound avoided on certified cells (s); certified cells; violations", f"{ct.cert_exact_total_s:.1f}; {int(ct.certified_cells)}; {int(ct.regret_violations_gt_TOL)}")
note("certified base cells / certified rows", f"{int(round(sstat.loc['Pooled'].certified_share * 13506))} base cells (share {sstat.loc['Pooled'].certified_share:.4f}); "
     f"{int(ct.certified_cells)} certified rows incl. non-base rows")

# ---- Table 4 (headline by city), day-cluster intervals with 10,000 resamples
hd = hci[hci.bootstrap == "day"].set_index("city")
hw = hci[hci.bootstrap == "wk7"].set_index("city")
r5p50 = r5lev[r5lev.level == "p50"].set_index("city")
hp = holm([float(hd.loc[c].p) for c in CITIES])
rows = []
for i, c in enumerate(CITIES + ["Pooled"]):
    x, pr = hd.loc[c], r5p50.loc[c]
    pcs = pr.pct
    rows.append([c if c != "Pooled" else r"\emph{Pooled}", pc(r3s.loc[c].changed_share_of_base), ci(x.gain_per_cell, x.lo, x.hi),
                 ci(pr.pct, pr.pct_lo, pr.pct_hi), pv(hp[i]) if c != "Pooled" else ""])
    note(f"headline {c}", f"changed {r3s.loc[c].changed_share_of_base:.3f}; gain {x.gain_per_cell:.3f} [{x.lo:.3f},{x.hi:.3f}] p {x.p:.4f}; weekly blocks, gain per cell [{hw.loc[c].lo:.3f},{hw.loc[c].hi:.3f}]; "
         f"pct {pr.pct:.3f} [{pr.pct_lo:.3f},{pr.pct_hi:.3f}]" + (f"; Holm over five cities {hp[i]:.4f}" if c != "Pooled" else ""))
rows.insert(-1, r"\midrule")
write("tab_r6_head.tex", tabular(rows, "lrrrr", r"City & \shortstack{Changed\\(of cells)} & \shortstack{Gain per cell\\{[}95\% CI{]}} & \shortstack{\% of route cost\\{[}95\% CI{]}} & \shortstack{Holm $p$\\(5 cities)}"))
x = r5p50.loc["Pooled"]
note("headline pooled weekly-block interval of the gain per cell", f"[{x.wk7_lo:.3f}, {x.wk7_hi:.3f}]")
q0 = pi.loc["(0)"]
note("headline pooled weekly-block interval of the percentage of route cost", f"{q0.pct_of_prior:.3f} [{q0.pct_wk7_lo:.3f}, {q0.pct_wk7_hi:.3f}]; day-cluster [{q0.pct_lo:.3f}, {q0.pct_hi:.3f}]")
note("changed cells pooled", f"{int(r3s.loc['Pooled'].changed)} of {int(r3s.loc['Pooled'].base_cells)} = {r3s.loc['Pooled'].changed_share_of_base:.4f}")
for c in CITIES:
    note(f"city share of pooled net gain {c}", f"{shares.loc[c].share_of_pooled_net:.4f}")
note("Yantai plus Jilin share of pooled net gain", f"{shares.loc['Yantai'].share_of_pooled_net + shares.loc['Jilin'].share_of_pooled_net:.4f}")
tp = thr[(thr.city == "Pooled") & (thr.threshold == 1)].iloc[0]
note("changed cells with |gain| > 1", f"{int(tp.n_big)} wins {int(tp.n_wins)} losses {int(tp.n_losses)} win share {tp.win_share:.3f}")

# ---- Table 6 (capacity), pooled, 10,000 resamples, with weekly blocks
LAB = {"p30": "p30", "p40": "p40", "p50": "p50 (median)", "p75": "p75", "p90": "p90"}
rows = []
for lv in ["p30", "p40", "p50", "p75", "p90"]:
    x = r5lev[(r5lev.city == "Pooled") & (r5lev.level == lv)].iloc[0]
    rows.append([LAB[lv], pc(x.overflow_freq), f"{x.mean_prior_cost:.0f}", ci(x.gain, x.lo, x.hi), ci(x.pct, x.pct_lo, x.pct_hi), f"[{sg(x.wk7_lo)}, {sg(x.wk7_hi)}]"])
    note(f"capacity {lv}", f"overflow {x.overflow_freq:.3f} prior cost {x.mean_prior_cost:.1f} gain {x.gain:.3f} [{x.lo:.3f},{x.hi:.3f}] pct {x.pct:.3f} [{x.pct_lo:.3f},{x.pct_hi:.3f}] "
         f"weekly [{x.wk7_lo:.3f},{x.wk7_hi:.3f}]; on the cells searched at every level (r4, 2,000 resamples): {r4com.loc[lv].gain_per_base_cell:.3f}")
u = r4lev.loc["uncap"]
rows.append(["No limit", "0\\%", f"{u.mean_prior_cost:.0f}", f"{sg(u.gain_per_base_cell)} (all certified)", sg(u["ratio_of_sums_%"]), ""])
write("tab_r6_cap.tex", tabular(rows, "lrrrrr", r"Capacity & \shortstack{Overflow\\frequency} & \shortstack{Mean\\prior cost} & \shortstack{Gain per cell\\{[}95\% CI{]}} & \shortstack{\% of route cost\\{[}95\% CI{]}} & \shortstack{Gain per cell,\\weekly blocks}"))
note("cells searched at every level", int(r4com.loc["p50"].base_cells))

# ================================================================================================ ESM tables
# ---- sensitivity by city: gain per cell, star if the day interval excludes zero
rows = []
for v in ORDER:
    row = [NAME[v]]
    for c in CITIES + ["Pooled"]:
        s = sens[(sens.variant == v) & (sens.city == c)].iloc[0]
        row.append(sg(s.gain_per_cell) + ("$^{*}$" if s.gpc_lo > 0 or s.gpc_hi < 0 else ""))
    rows.append(row)
rows.insert(1, r"\midrule")
write("tab_r6_sens_city.tex", tabular(rows, "lrrrrrr", "Variant & " + " & ".join(CITIES) + r" & \emph{Pooled}"))
# contrasts in pp by city
rows = []
for v in ORDER[1:]:
    row = [NAME[v]]
    for c in CITIES + ["Pooled"]:
        s = sens[(sens.variant == v) & (sens.city == c)].iloc[0]
        row.append(sg(s.contrast_pp) + ("$^{*}$" if s.pp_lo > 0 or s.pp_hi < 0 else ""))
    rows.append(row)
    for c in CITIES:
        s = sens[(sens.variant == v) & (sens.city == c)].iloc[0]
        if s.pp_lo > 0 or s.pp_hi < 0:
            note(f"city contrast vs default, pp, interval excludes 0: {v} {c}", f"{s.contrast_pp:.3f} [{s.pp_lo:.3f},{s.pp_hi:.3f}] p {s.pp_p:.4f}")
write("tab_r6_sens_con_city.tex", tabular(rows, "lrrrrrr", "Variant & " + " & ".join(CITIES) + r" & \emph{Pooled}"))
b = sens[(sens.variant == "bayrnd") & (sens.city == "Pooled")].iloc[0]
d0 = sens[(sens.variant == "default") & (sens.city == "Pooled")].iloc[0]
note("random bays: certified / searched / skipped shares, pooled (default in brackets)", f"{b.share_certified:.3f} / {b.share_searched:.3f} / {b.share_skipped:.3f} ({d0.share_certified:.3f} / {d0.share_searched:.3f} / {d0.share_skipped:.3f})")
for c in CITIES:
    s_ = sens[(sens.variant == "bayrnd") & (sens.city == c)].iloc[0]
    note(f"random bays contrast vs default, pp, {c}", f"{s_.contrast_pp:.3f} [{s_.pp_lo:.3f},{s_.pp_hi:.3f}] p {s_.pp_p:.4f}")
e = sens[(sens.variant == "emglo") & (sens.city == "Pooled")].iloc[0]
note("emergency fee 20: contrast per cell, prior cost changed share", f"{e.contrast_per_cell:.3f} [{e.con_lo:.3f},{e.con_hi:.3f}] p {e.con_p:.4f}; prior cost differs in {e.prior_cost_mismatch_share:.3f} of matched cells")
note("sensitivity csv columns", ", ".join(sens.columns))

# ---- standbys by design, by city: contrasts in pp
rows = []
for c in CITIES + ["Pooled"]:
    row = [c if c != "Pooled" else r"\emph{Pooled}"]
    for sp_, key in [("standbys", "4 minus 2"), ("strict_open", "1 minus 0"), ("interaction", "(strict 1-0 at standbys 4) minus (strict 1-0 at standbys 2)")]:
        x = con[(con.city == c) & (con.split == sp_) & (con.contrast == key)].iloc[0]
        row.append(ci(x.pp, x.pp_lo, x.pp_hi) + f" ({pv(x.pp_p)})")
    rows.append(row)
rows.insert(-1, r"\midrule")
write("tab_r6_split_city.tex", tabular(rows, "lrrr", r"City & \shortstack{Four minus two\\standbys, pp ($p$)} & \shortstack{Opening and closing minus\\closing only, pp ($p$)} & \shortstack{Interaction,\\pp ($p$)}"))
# by city levels
rows = []
for c in CITIES:
    row = [c]
    for sp_, lv in [("standbys", "2"), ("standbys", "4"), ("strict_open", "0 (closing only)"), ("strict_open", "1 (opening+closing)")]:
        x = spl[(spl.city == c) & (spl.split == sp_) & (spl.level == lv)].iloc[0]
        row.append(sg(x.gain_per_cell) + ("$^{*}$" if x.gpc_lo > 0 or x.gpc_hi < 0 else ""))
    rows.append(row)
write("tab_r6_split_city_levels.tex", tabular(rows, "lrrrr", r"City & Two standbys & Four standbys & Closing only & Opening and closing"))

# ---- operating curve by city
rows = []
for c in CITIES:
    for _, r in oc[(oc.city == c) & ~oc.bin.str.startswith("certified")].iterrows():
        rows.append([c if r.bin == "(0, 1]" else "", LABB[r.bin], f"{int(r.cells):,}", ci(r.mean_gain, r.lo, r.hi), pc(r.share_changed), pc(r.share_changed_gain_negative)])
    rows.append(r"\midrule") if c != CITIES[-1] else None
write("tab_r6_curve_city.tex", tabular(rows, "llrrrr", r"City & Combined bound & Cells & \shortstack{Mean realised gain\\per cell {[}95\% CI{]}} & \shortstack{Plan\\changed} & \shortstack{Changed cells\\that lose}"))

# ---- split-sample rule
rows = []
for per in ("first 55", "last 37"):
    for _, r in rule[rule.period == per].iterrows():
        lab = f"Change only if bound $>{int(r.b)}$" if r.b > 0 else "Always change (bound $>0$)"
        rows.append([("First 55 days (1 August to 24 September)" if per == "first 55" else "Last 37 days (25 September to 31 October)") if r.b == 0 else "",
                     lab + (" (chosen)" if r.chosen_on_first55 else ""), f"{int(r.cells):,}", ci(r.mean_gain, r.lo, r.hi), pc(r.share_changed),
                     "" if r.b == 0 else f"{ci(r.minus_always, r.con_lo, r.con_hi)} ({pv(r.con_p)})"])
    rows.append(r"\midrule") if per == "first 55" else None
write("tab_r6_rule.tex", tabular(rows, "llrrrr", r"Period & Rule & Cells & \shortstack{Mean gain per cell\\{[}95\% CI{]}} & \shortstack{Plan\\changed} & \shortstack{Minus always change\\{[}95\% CI{]} ($p$)}"))

# ---- screen time by graph-product decile
rows = []
for _, r in dec.iterrows():
    rows.append([f"{int(r.decile)}", f"{int(r.gp_min):,} to {int(r.gp_max):,}", pc(r.share_certified), pc(r.share_skipped), sg(r.screen_median_s, 3), f"{r.screen_total_s:,.0f}", f"{r.exact_total_s:,.0f}", f"{r.lp_total_s:,.0f}"])
write("tab_r6_deciles.tex", tabular(rows, "rrrrrrrr", r"Decile & Menu product & Certified & \shortstack{Skipped\\(size)} & \shortstack{Bound, median\\per cell (s)} & \shortstack{Bound,\\total (s)} & \shortstack{Exact search,\\total (s)} & \shortstack{LP,\\total (s)}"))
note("bound seconds in the top three deciles of the menu product", f"{dec.iloc[-3:].screen_total_s.sum():.0f} of {dec.screen_total_s.sum():.0f}")
note("share of cells certified in deciles 1 and 2", f"{dec.iloc[0].share_certified:.3f}, {dec.iloc[1].share_certified:.3f}")

# ---- coverage of exact search by capacity level, H = 20 only (from r4)
cov = pd.read_csv(R4 / "r4a_levels.csv").set_index("level")
rows = []
for lv in ["p30", "p40", "p50", "p75", "p90", "uncap"]:
    x = cov.loc[lv]
    rows.append([{"uncap": "No limit"}.get(lv, LAB.get(lv)), pc(x.certified_share, 1), pc(x.skipped_share, 1), pc(x.unfinished_share, 1), f"{x.mean_prior_cost:.0f}"])
write("tab_r6_capstatus.tex", tabular(rows, "lrrrr", r"Capacity & Certified & \shortstack{Skipped\\(size)} & \shortstack{Unfinished\\(2 s)} & \shortstack{Mean prior\\cost}"))

(OUT / "r6_numbers.txt").write_text("\n".join(NUM) + "\n")
print("\n".join(NUM))

# ---- extra numbers quoted in the text (appended; the files above are already written)
R_ = srch.loc["Pooled"]
S_ = skip.loc["Pooled"]
A_ = aug.loc["Pooled"]
EXTRA = [("LP minus exact on searched cells, relative to the exact gain", f"{R_.lp_minus_exact:.3f} [{R_.lpx_lo:.3f},{R_.lpx_hi:.3f}] on {R_.exact_per_cell:.3f}: {R_.lpx_lo / R_.exact_per_cell:.3f} to {R_.lpx_hi / R_.exact_per_cell:.3f}"),
         ("LP / exact on searched cells", f"{R_.lp_per_cell:.3f} / {R_.exact_per_cell:.3f} = {R_.lp_share_of_exact:.3f}"),
         ("skipped cells: LP gain, certificate gain", f"{S_.lp_gain_per_cell:.3f} [{S_.lp_lo:.3f},{S_.lp_hi:.3f}], {S_.pc_gain_per_cell:.4f} [{S_.pc_lo:.3f},{S_.pc_hi:.3f}] (text 1.80 = rounded {S_.pc_gain_per_cell:.4f})"),
         ("LP and certificate share losing on skipped cells", f"{S_.lp_share_negative:.3f}; certificate-adopted {S_.pc_adopted_share_negative:.3f}"),
         ("augmented headline LP, increment", f"{A_.with_LP_per_cell:.3f} [{A_.with_LP_lo:.3f},{A_.with_LP_hi:.3f}] pct {A_.with_LP_pct:.3f} [{A_.with_LP_pct_lo:.3f},{A_.with_LP_pct_hi:.3f}]; increment {A_.LP_minus_default:.3f} [{A_.LP_md_lo:.3f},{A_.LP_md_hi:.3f}]"),
         ("augmented, Yantai increment", f"{aug.loc['Yantai'].LP_minus_default:.3f} [{aug.loc['Yantai'].LP_md_lo:.3f},{aug.loc['Yantai'].LP_md_hi:.3f}]"),
         ("augmented, increment by city excluding Yantai (CI includes 0?)", ", ".join(f"{c}: {aug.loc[c].LP_minus_default:.2f} [{aug.loc[c].LP_md_lo:.2f},{aug.loc[c].LP_md_hi:.2f}]" for c in CITIES if c != "Yantai")),
         ("skipped cells in Jilin", int(S_.skipped_cells) if False else int(skip.loc['Jilin'].skipped_cells))]
for k_, v_ in EXTRA:
    note(k_, v_)
(OUT / "r6_numbers.txt").write_text("\n".join(NUM) + "\n")
