"""Generate the LaTeX table and the number list of the ninth revision (tab_r9_lpexact.tex, r9_numbers.txt in this
directory) from ../manuscript_results/r9/r9_lp_vs_exact.csv. Nothing is typed by hand: every number comes from the CSV
file or is computed from it; the only text typed here are row labels.

Table written (ESM): tab_r9_lpexact (proposal minus exact search, by city, on cells where the search finished, where it
was capped at two seconds, and on all cells in which search ran).
"""
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
R9 = HERE.parent / "manuscript_results" / "r9"
CITIES = ["Jilin", "Yantai", "Shanghai", "Hangzhou", "Chongqing", "Pooled"]
GROUPS = [("finished", "Search finished"), ("capped (unfinished)", "Search capped at two seconds"),
          ("all searched", "All cells in which search ran")]
M = "$-$"
NUM = []


def sg(x, nd=2):
    return f"{x:.{nd}f}".replace("-", M)


def ci(m, lo, hi, nd=2):
    return f"{sg(m, nd)} [{sg(lo, nd)}, {sg(hi, nd)}]"


def pv(p):
    return f"{p:.3f}" if p < 0.1 else f"{p:.2f}"


d = pd.read_csv(R9 / "r9_lp_vs_exact.csv")
out = [r"\begin{tabular}{llrrrrrr}", r"\toprule",
       r"Cells & City & Number & \shortstack{Exact\\per cell} & \shortstack{Proposal\\per cell} & "
       r"\shortstack{Proposal $-$ exact\\{[}95\% CI{]}} & $p$ & \shortstack{\% of exact gain\\{[}95\% CI{]}}\\"]
for g, lab in GROUPS:
    out.append(r"\midrule")
    for c in CITIES:
        x = d[(d.cells == g) & (d.city == c)].iloc[0]
        out.append(" & ".join([lab if c == "Jilin" else "", c if c != "Pooled" else r"\emph{Pooled}", f"{int(x.n):,}", sg(x.exact_per_cell),
                               sg(x.lp_per_cell), ci(x["diff"], x.diff_lo, x.diff_hi), pv(x.p),
                               ci(x.diff_pct_of_exact, x.rel_lo, x.rel_hi, 1)]) + r"\\")
        NUM.append(f"{g}, {c}: n {int(x.n)}; exact {x.exact_per_cell:.3f}; proposal {x.lp_per_cell:.3f}; difference {x['diff']:.3f} "
                   f"[{x.diff_lo:.3f},{x.diff_hi:.3f}] p {x.p:.4f}; percent of exact gain {x.diff_pct_of_exact:.1f} [{x.rel_lo:.1f},{x.rel_hi:.1f}]")
out += [r"\bottomrule", r"\end{tabular}"]
(HERE / "tab_r9_lpexact.tex").write_text("\n".join(out) + "\n")

p = {g: d[(d.cells == g) & (d.city == "Pooled")].iloc[0] for g, _ in GROUPS}
nf, nc, na = int(p["finished"].n), int(p["capped (unfinished)"].n), int(p["all searched"].n)
assert nf + nc == na
NUM.append(f"share of searched cells in which search finished: {nf}/{na} = {nf / na:.4f}")
cert = 2261  # certified base cells (13,506 - 3,788 skipped - 7,457 searched); r5_numbers.txt / r8_d_improvable.csv
NUM.append(f"share of cells not skipped on size (searched {na} + certified {cert}) with a finished search or a certificate: "
           f"({nf}+{cert})/({na}+{cert}) = {(nf + cert) / (na + cert):.4f}")
(HERE / "r9_numbers.txt").write_text("\n".join(NUM) + "\n")
print("\n".join(NUM))
