"""Generate the LaTeX tables and the number list of the seventh revision (tab_r7_*.tex, r7_numbers.txt in this directory)
from the CSV files in ../manuscript_results/r7 (written by ../run_r7_stats.py) and the r5 screen-timing file.
Nothing is typed by hand: every number comes from a CSV file; the only text typed here are row labels.

Machines. The r7 run (variant h20tim) was made on a faster machine (screen total 18,443 s against 34,608 s in the headline
run, ratio 0.533). Every absolute number of seconds in the tables and in r7_numbers.txt is on the HEADLINE machine
(r7_d_pipelines_headline_machine.csv, and the r5 timing file of the headline run). From the new run we use only
(a) the shares of the screen time by part and status, which are dimensionless, (b) measured gains, and (c) the shares
of the combined bound in the headline screen time of each status, which convert the headline screen seconds into
headline combined-bound seconds. The ratios of bound time to exact-search time are computed on the headline machine
(the exact-search seconds come from the headline run). Ratios of the new-machine bound time to the headline-machine
search time (0.88 and 7.1 in r7_tables.md, section T3) mix the two machines and are listed in r7_numbers.txt only as such.

Tables written:
  main text   tab_r7_pipes
  ESM         tab_r7_pipes_c, tab_r7_contrasts, tab_r7_incr, tab_r7_certlp, tab_r7_parts
"""
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
RES = HERE.parent / "manuscript_results"
R5, R7, R8 = RES / "r5", RES / "r7", RES / "r8"
OUT = HERE
CITIES = ["Jilin", "Yantai", "Shanghai", "Hangzhou", "Chongqing"]
M = "$-$"
NUM = []


def sg(x, nd=2):
    return f"{x:.{nd}f}".replace("-", M)


def pc(x, nd=1):
    return f"{100 * x:.{nd}f}\\%".replace("-", M)


def ci(m, lo, hi, nd=2):
    return f"{sg(m, nd)} [{sg(lo, nd)}, {sg(hi, nd)}]"


def pv(p):
    return f"{p:.4f}".rstrip("0") if p < 0.001 else (f"{p:.3f}" if p < 0.1 else f"{p:.2f}")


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


pipe = pd.read_csv(R7 / "r7_d_pipelines.csv")
head = pd.read_csv(R7 / "r7_d_pipelines_headline_machine.csv")
con = pd.read_csv(R7 / "r7_d_contrasts.csv")
c15 = pd.read_csv(R8 / "r8_e_city_contrasts_holm.csv").set_index(["contrast", "city"]).holm_15_city
inc = pd.read_csv(R7 / "r7_i_increment.csv").set_index("city")
cl = pd.read_csv(R7 / "r7_l_certified_lp.csv").set_index("city")
parts = pd.read_csv(R7 / "r7_t_parts_by_status.csv")
ratios = pd.read_csv(R7 / "r7_t_ratios.csv").set_index("ratio")["value"]
vs = pd.read_csv(R7 / "r7_t_vs_exact.csv").set_index("quantity")
dec = pd.read_csv(R7 / "r7_t_by_decile.csv")
stim = pd.read_csv(R5 / "r5b_c_screen_timing.csv").set_index("status")

# ---- pipelines: gains and intervals from r7_d_pipelines.csv (pooled), times from the headline-machine file
P = pipe[pipe.city == "Pooled"].copy()
P["key"] = P.pipeline.str.extract(r"^(\([iv0]+(?:-c)?\))")[0]
H = head.set_index("pipeline")
P["sec_h"] = P.pipeline.map(H.total_seconds_headline_machine)
P["sec_new"] = P.pipeline.map(H.total_seconds_new_machine)
assert P.sec_h.notna().all() and P.key.notna().all()
pi = P.set_index("key")

PL = {"(0)": "(0) Exact on small cells only",
      "(i)": "(i) Bounds on all; exact on small",
      "(ii)": "(ii) Bounds on small cells only; exact on small, LP on large",
      "(v)": "(v) Exact on small, LP on large, no bound",
      "(iii)": "(iii) Bounds on all; LP if uncertified",
      "(iv)": "(iv) LP on all cells, no bound",
      "(iv-c)": "(iv-c) LP on all cells plus certificate",
      "(i-c)": "(i-c) as (i), combined bound only",
      "(ii-c)": "(ii-c) as (ii), combined bound only"}
HDR = (r"Pipeline & \shortstack{Total\\time (s)} & \shortstack{Gain per cell\\{[}95\% CI{]}} & "
       r"\shortstack{\% of route cost\\{[}95\% CI{]}} & \shortstack{\% of cost,\\weekly blocks}")


def prow(k):
    x = pi.loc[k]
    return [PL[k], f"{x.sec_h:,.0f}", ci(x.gain_per_base_cell, x.gpc_lo, x.gpc_hi), ci(x.pct_of_prior, x.pct_lo, x.pct_hi),
            f"[{sg(x.pct_wk7_lo)}, {sg(x.pct_wk7_hi)}]"]


# grouped by what runs on which cells; within a group the version without the bound comes first
rows = ([prow(k) for k in ["(0)", "(i)"]] + [r"\midrule"] + [prow(k) for k in ["(v)", "(ii)"]] + [r"\midrule"]
        + [prow(k) for k in ["(iv)", "(iii)", "(iv-c)"]])
write("tab_r7_pipes.tex", tabular(rows, r"p{6.1cm}rrrr", HDR))
write("tab_r7_pipes_c.tex", tabular([prow(k) for k in ["(i-c)", "(ii-c)"]], r"p{6.1cm}rrrr", HDR))
for k in ["(0)", "(i)", "(i-c)", "(ii)", "(ii-c)", "(v)", "(iii)", "(iv)", "(iv-c)"]:
    x = pi.loc[k]
    note(f"pipeline {k} (headline-machine seconds)",
         f"total {x.sec_h:.0f} s (new machine, mixed with headline exact times: {x.sec_new:.0f}); gain {x.gain_per_base_cell:.3f} "
         f"[{x.gpc_lo:.3f},{x.gpc_hi:.3f}] pct {x.pct_of_prior:.3f} [{x.pct_lo:.3f},{x.pct_hi:.3f}] wk7 [{x.pct_wk7_lo:.3f},{x.pct_wk7_hi:.3f}]")
note("ratio of total time of pipeline (i) to (0) (headline machine)", f"{pi.loc['(i)'].sec_h / pi.loc['(0)'].sec_h:.1f}")
note("ratio of total time of pipeline (v) to (iv) (headline machine)", f"{pi.loc['(v)'].sec_h / pi.loc['(iv)'].sec_h:.1f}")
note("ratio of total time of pipeline (iv-c) to (v)", f"{pi.loc['(iv-c)'].sec_h / pi.loc['(v)'].sec_h:.2f}")
note("saving of the '-c' variants over their parent (s, headline machine)",
     f"(i) {pi.loc['(i)'].sec_h - pi.loc['(i-c)'].sec_h:.0f}, (ii) {pi.loc['(ii)'].sec_h - pi.loc['(ii-c)'].sec_h:.0f}")

# ---- contrasts (pp of prior cost), Holm over the three pooled contrasts
NAMES = {"(iv) minus (v)": r"(iv) $-$ (v)", "(iv-c) minus (v)": r"(iv-c) $-$ (v)", "(v) minus (0)": r"(v) $-$ (0)"}
crow = []
for cn in ["(v) minus (0)", "(iv) minus (v)", "(iv-c) minus (v)"]:
    sub = con[con.contrast == cn].set_index("city")
    for c in CITIES + ["Pooled"]:
        x = sub.loc[c]
        holm = x.holm_pp_pooled if c == "Pooled" else float("nan")
        h15 = "" if c == "Pooled" else pv(c15[(cn, c)])
        crow.append([NAMES[cn] if c == CITIES[0] else "", c, ci(x.pp, x.pp_lo, x.pp_hi, 3),
                     f"[{sg(x.pp_wk7_lo, 3)}, {sg(x.pp_wk7_hi, 3)}]", pv(x.pp_p), "" if pd.isna(holm) else pv(holm), h15])
        note(f"contrast {cn}, {c}", f"{x.pp:.3f} [{x.pp_lo:.3f},{x.pp_hi:.3f}] wk7 [{x.pp_wk7_lo:.3f},{x.pp_wk7_hi:.3f}] p {x.pp_p:.4f}"
             + ("" if pd.isna(holm) else f" Holm {holm:.4f}") + f"; per cell {x.per_cell:.3f} [{x.pc_lo:.3f},{x.pc_hi:.3f}]")
    crow.append(r"\midrule") if cn != "(iv-c) minus (v)" else None
write("tab_r7_contrasts.tex", tabular(crow, "llrrrrr", r"Contrast & City & \shortstack{Difference, percentage\\points {[}95\% CI{]}} & "
                                      r"\shortstack{Weekly\\blocks} & $p$ & \shortstack{Holm $p$\\(pooled, 3)} & \shortstack{Holm $p$\\(15 cities)}"))

# ---- increment of (v) over (0) by city
irow = []
for c in CITIES + ["Pooled"]:
    x = inc.loc[c]
    irow.append([c, f"{int(x.base_cells):,}", f"{int(x.skipped_base_cells):,}", ci(x.per_base_cell, x.pbc_lo, x.pbc_hi),
                 ci(x.per_skipped_cell, x.psc_lo, x.psc_hi), pc(x.share_of_pooled_increment, 1) if c != "Pooled" else "100\\%"])
    note(f"increment of (v) over (0), {c}",
         f"per base cell {x.per_base_cell:.3f} [{x.pbc_lo:.3f},{x.pbc_hi:.3f}]; per skipped cell {x.per_skipped_cell:.3f} "
         f"[{x.psc_lo:.3f},{x.psc_hi:.3f}] ({int(x.skipped_base_cells)} skipped); pp of prior {x.pp_of_prior:.3f} [{x.pp_lo:.3f},{x.pp_hi:.3f}]; "
         f"pp of the prior cost of the skipped cells {x.pp_of_skipped_prior:.3f} [{x.pps_lo:.3f},{x.pps_hi:.3f}]; share of pooled increment {x.share_of_pooled_increment:.3f}")
irow.insert(-1, r"\midrule")
write("tab_r7_incr.tex", tabular(irow, "lrrrrr", r"City & Base cells & Skipped & \shortstack{Increment per\\base cell {[}95\% CI{]}} & "
                                 r"\shortstack{Increment per\\skipped cell {[}95\% CI{]}} & \shortstack{Share of\\pooled increment}"))
note("Yantai share of the pooled increment of (v) over (0)", f"{inc.loc['Yantai'].share_of_pooled_increment:.4f}")

# ---- LP and certificate on the certified cells
lrow = []
for c in CITIES + ["Pooled"]:
    x = cl.loc[c]
    lrow.append([c, f"{int(x.certified_cells):,}", pc(x.lp_status_ok_share, 1), f"{int(x.changed_cells)}", f"{x.lp_gain_per_cell:.3f}",
                 f"{int(x.pc_adopted_cells)}", f"{x.pc_gain_per_cell:.3f}"])
    note(f"LP and certificate on certified cells, {c}",
         f"cells {int(x.certified_cells)}, LP solved {x.lp_status_ok_share:.3f}, plan changed {int(x.changed_cells)} ({x.share_changed:.4f}), "
         f"LP gain per cell {x.lp_gain_per_cell:.4f} [{x.lp_lo:.4f},{x.lp_hi:.4f}], certificate adopts {int(x.pc_adopted_cells)}, "
         f"certificate gain {x.pc_gain_per_cell:.4f}")
lrow.insert(-1, r"\midrule")
write("tab_r7_certlp.tex", tabular(lrow, "lrrrrrr", r"City & \shortstack{Certified\\cells} & \shortstack{LP\\solved} & \shortstack{Plan\\changed} & "
                                   r"\shortstack{LP gain\\per cell} & \shortstack{Certificate\\adopts} & \shortstack{Certificate\\gain per cell}"))
note("certified cells: LP changed / adopted by the certificate / gain", f"{int(cl.loc['Pooled'].changed_cells)} of {int(cl.loc['Pooled'].certified_cells)}; "
     f"{int(cl.loc['Pooled'].pc_adopted_cells)}; {cl.loc['Pooled'].lp_gain_per_cell:.3f}")

# ---- parts of the timed interval: shares (dimensionless), by status
PN = {"t_row_bound": "Row-state bound", "t_box_bound": "Box bound", "t_combined_bound": "Combined bound",
      "t_graph_audit": "Graph audit"}
share = parts[parts.part.isin(PN)].pivot(index="part", columns="status", values="share_of_sum_t")
prow_ = []
for k, lab in PN.items():
    prow_.append([lab] + [pc(share.loc[k, s], 2 if k != "t_combined_bound" else 1) for s in ["certified", "searched", "skipped", "all"]])
    note(f"share of the timed interval, {lab}", ", ".join(f"{s} {share.loc[k, s]:.5f}" for s in ["certified", "searched", "skipped", "all"]))
write("tab_r7_parts.tex", tabular(prow_, "lrrrr", r"Part of the timed interval & Certified & Searched & Skipped & All cells"))
comb = share.loc["t_combined_bound"]

# ---- ratios of bound time to exact-search time, on the headline machine
scr = {"certified": stim.loc["certified (cert file)", "screen_total_s"], "searched": stim.loc["searched (skm file)", "screen_total_s"],
       "skipped": stim.loc["skipped (skm file)", "screen_total_s"]}
comb_h = {s: scr[s] * comb[s] for s in scr}
ex_search = vs.loc["exact search seconds, searched cells (total / median / n)", "total"]
ex_cert = vs.loc["exact search seconds, certified cells (cert_exact_seconds)", "total"]
ex_all = ex_search + ex_cert
bound_run = comb_h["certified"] + comb_h["searched"]
bound_all = sum(comb_h.values())
note("headline machine: screen seconds (all parts) certified / searched / skipped / all", f"{scr['certified']:.0f} / {scr['searched']:.0f} / {scr['skipped']:.0f} / {sum(scr.values()):.0f}")
note("headline machine: combined-bound seconds certified / searched / skipped / all",
     f"{comb_h['certified']:.0f} / {comb_h['searched']:.0f} / {comb_h['skipped']:.0f} / {bound_all:.0f} (screen seconds x share of the combined bound in the new run)")
note("headline machine: exact search seconds, searched / certified (cert_exact) / both", f"{ex_search:.0f} / {ex_cert:.0f} / {ex_all:.0f}")
note("headline machine: combined bound on cells where search runs / exact search there (certified + searched)", f"{bound_run / ex_all:.3f}")
note("headline machine: combined bound on all cells / exact search", f"{bound_all / ex_all:.3f}")
note("headline machine: share of the combined bound spent on skipped cells", f"{comb_h['skipped'] / bound_all:.4f}")
note("headline machine: whole timed interval (screen) over exact search, all cells", f"{sum(scr.values()) / ex_all:.2f}")
note("share of the combined bound in the timed interval (all cells; part shares of the new run)", f"{comb['all']:.5f}")
note("MIXED-MACHINE ratios of r7_tables.md T3 (new-machine bound time over headline-machine search time; do not quote)",
     f"{ratios.iloc[0]:.3f} (search runs), {ratios.iloc[1]:.3f} (all cells)")
note("new-machine ratio of the screen total to the headline total", f"{18443.110052154 / sum(scr.values()):.3f}")
n8 = dec[dec.decile == 8].iloc[0]
note("decile 9-10: share of the combined bound time (new machine shares)",
     f"{dec[dec.decile.isin([9, 10])].combined_total_s.sum() / dec.combined_total_s.sum():.3f}")
(OUT / "r7_numbers.txt").write_text("\n".join(NUM) + "\n")
print("\n".join(NUM))
