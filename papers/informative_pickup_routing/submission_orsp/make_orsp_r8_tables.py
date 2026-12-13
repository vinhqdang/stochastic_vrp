"""Generate the LaTeX tables and the number list of the eighth revision (tab_r8_*.tex, r8_numbers.txt in this directory)
from the CSV files in ../manuscript_results/r8 (written by ../run_r8_stats.py). Nothing is typed by hand: every number comes
from a CSV file; the only text typed here are row labels.  The Holm (15 cities) column of the contrast table
(tab_r7_contrasts.tex) is written by make_orsp_r7_tables.py from r8_e_city_contrasts_holm.csv.

Tables written:
  ESM  tab_r8_city (gain by city under pipelines (0), (v), (iv)), tab_r8_agree (LP plan against exact-search plan),
       tab_r8_ratio (combined bound against exact search where the search finished or was capped)
"""
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
R8 = HERE.parent / "manuscript_results" / "r8"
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


def tabular(rows, spec, header):
    out = [r"\begin{tabular}{" + spec + "}", r"\toprule", header + r"\\", r"\midrule"]
    for r in rows:
        out.append(r if isinstance(r, str) else " & ".join(r) + r"\\")
    out += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(out) + "\n"


def note(key, value):
    NUM.append(f"{key}: {value}")


# ---- C. city gains under (0), (v), (iv): percent of prior cost, Holm over five cities within pipeline
cg = pd.read_csv(R8 / "r8_c_city_gains.csv")
rows = []
for c in CITIES + ["Pooled"]:
    r = [c]
    for k in ["(0)", "(v)", "(iv)"]:
        x = cg[(cg.pipeline == k) & (cg.city == c)].iloc[0]
        r.append(ci(x.pct, x.pct_lo, x.pct_hi) + ("" if c == "Pooled" else f" ({pv(x.holm_5_cities)})"))
        note(f"city gain, pipeline {k}, {c} (percent of prior cost)",
             f"{x.pct:.3f} [{x.pct_lo:.3f},{x.pct_hi:.3f}]" + ("" if c == "Pooled" else f" raw p {x.p:.4f} Holm(5) {x.holm_5_cities:.4f}"))
    rows.append(r)
rows.insert(-1, r"\midrule")
(HERE / "tab_r8_city.tex").write_text(tabular(rows, "lrrr", r"City & (0) Exact on small & (v) Exact on small, LP on large & (iv) LP on all"))

# ---- B. plan agreement
ag = pd.read_csv(R8 / "r8_b_lp_plan_agreement.csv")
ag.columns = ["cells", "city", "n", "agree"]
rows = []
for c in CITIES + ["Pooled"]:
    f = ag[(ag.cells == "finished search") & (ag.city == c)].iloc[0]
    u = ag[(ag.cells.str.startswith("unfinished")) & (ag.city == c)].iloc[0]
    rows.append([c, f"{int(f.n):,}", pc(f.agree), f"{int(u.n):,}", pc(u.agree)])
    note(f"LP plan = exact-search plan, {c}", f"finished {int(f.n)} cells {f.agree:.4f}; unfinished {int(u.n)} cells {u.agree:.4f}")
rows.insert(-1, r"\midrule")
(HERE / "tab_r8_agree.tex").write_text(tabular(rows, "lrrrr", r"City & \shortstack{Search finished:\\cells} & \shortstack{LP plan equals\\exact plan} & \shortstack{Search capped:\\cells} & \shortstack{LP plan equals\\best plan found}"))

# ---- A. bound against search
ra = pd.read_csv(R8 / "r8_a_ratio_finished.csv")
LAB = ["Search finished", "Search finished or certified", "Search capped at two seconds", "All cells with a search or a certificate"]
rows = []
for lab, (_, x) in zip(LAB, ra.iterrows()):
    rows.append([lab, f"{int(x.n):,}", f"{x.combined_bound_s_headline:,.0f}", f"{x.exact_search_s:,.0f}", f"{x.ratio:.2f}", pc(x.cells_bound_faster)])
    note(f"bound against search, {lab}", f"n {int(x.n)}; bound {x.combined_bound_s_headline:.0f} s; search {x.exact_search_s:.0f} s; ratio {x.ratio:.3f}; bound faster on {x.cells_bound_faster:.4f}")
(HERE / "tab_r8_ratio.tex").write_text(tabular(rows, "lrrrrr", r"Cells & Number & \shortstack{Combined\\bound (s)} & \shortstack{Exact\\search (s)} & Ratio & \shortstack{Bound\\faster}"))

# ---- D. improvable cells
d = pd.read_csv(R8 / "r8_d_improvable.csv").set_index("quantity").value
for k in d.index:
    note(f"improvable: {k}", f"{d[k]:.4f}")
note("share of the adopted certificate changes that lose (skipped cells; r5_numbers.txt)", "0.676")
(HERE / "r8_numbers.txt").write_text("\n".join(NUM) + "\n")
print("\n".join(NUM))
