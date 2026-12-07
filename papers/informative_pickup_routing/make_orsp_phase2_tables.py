"""Generate the phase 2 LaTeX tables of the OR Spectrum submission (submission_orsp/tab_*.tex) from the CSVs in
manuscript_results/phase2 (tables/, e4/). Nothing is typed by hand: every number is read from those files.
Run run_phase2_e4_ci.py first (it writes e4/e4_holdout_ci*.csv)."""
import re
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
P2 = HERE / "manuscript_results" / "phase2"
T, E4 = P2 / "tables", P2 / "e4"
OUT = HERE / "submission_orsp"
CITIES = ["Jilin", "Yantai", "Shanghai", "Hangzhou", "Chongqing"]
SRC = (P2 / "phase2_tables.tex").read_text()


def tabular(rows, spec, header, pre=""):
    lines = [r"\begin{tabular}{" + spec + "}", r"\toprule", pre + header + r"\\", r"\midrule"]
    for r in rows:
        lines.append(r if isinstance(r, str) else " & ".join(r) + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def write(name, body):
    (OUT / name).write_text(body)


def extract(label):
    """tabular block of the table with the given label in phase2_tables.tex."""
    m = re.search(r"\\label\{" + re.escape(label) + r"\}\n(\\begin\{tabular\}.*?\\end\{tabular\})", SRC, re.S)
    return m.group(1) + "\n"


def sg(x, nd=2):
    return f"{x:.{nd}f}".replace("-", "$-$")


def pct(a, b):
    return f"{100 * a / b:.0f}\\%"


# ---- main: audit in five cities
a = pd.read_csv(T / "e1_audit.csv").set_index("city")
rows = []
for c in CITIES:
    r = a.loc[c]
    for d, lab in (("CO", "Closing only"), ("BE", "Both ends")):
        rows.append([c if d == "CO" else "", lab, f"{int(r['flex_' + d]):,}"] +
                    [f"{int(r[f'new_{d}_{k}'])}/{int(r[f'joint_{d}_{k}'])}" for k in ("8_2", "8_4", "15_2", "15_4")])
    if c != CITIES[-1]:
        rows[-1][-1] += ""
write("tab_audit.tex", tabular(rows, "llrrrrr", r"City & Screen & Flexible & 8 min, 2 & 8 min, 4 & 15 min, 2 & 15 min, 4"))

# ---- main: screen on LaDe menus (workload replay, tight profile; snapshot screen pooled over 2 and 4 standbys)
s = pd.read_csv(T / "e1_screen.csv")
s = s[s.profile == "Tight"].set_index("city")
e = pd.read_csv(T / "e4_snapshots.csv")


def snap(g):
    return (g.combined_cert.sum(), g.with_multioption.sum(), g.improvable.sum(), g.uncertified.sum())


rows = []
for c in CITIES + ["All"]:
    if c == "All":
        w = (s.combined.sum(), s.settings.sum(), s.improvable.sum(), s.prior_pos.sum(), s.prior_neg.sum())
        g = e
    else:
        r = s.loc[c]
        w = (r.combined, r.settings, r.improvable, r.prior_pos, r.prior_neg)
        g = e[e.city == c]
    cells = [c, f"{int(w[0])} ({pct(w[0], w[1])})", str(int(w[2])), f"{int(w[3])}/{int(w[4])}"]
    for d in ("Closing only", "Both ends"):
        ce, mu, im, un = snap(g[g.design == d])
        cells += [pct(ce, mu), pct(im, un)]
    rows.append(cells)
rows.insert(-1, r"\midrule")
pre = (r"& \multicolumn{3}{c}{Workload replay (120 settings)} & \multicolumn{2}{c}{Snapshots, closing only} & "
       r"\multicolumn{2}{c}{Snapshots, both ends}\\" + "\n" + r"\cmidrule(lr){2-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}" + "\n")
write("tab_screen.tex", tabular(rows, "lrrrrrrr",
      r"City & Certified & Improvable & Holdout $+/-$ & Certified & Improvable & Certified & Improvable", pre))

# ---- main: compact sensitivity (rows of the pooled table; columns: workload tight, new-edge settings, audit joint, tours)
sens = extract("tab:phase2-sensitivity")
keep = [("Base", "Base"), ("Standby speed 15", "Speed 15 km/h"), ("Standby speed 40", "Speed 40 km/h"),
        (r"Transfer charge $\times 0.5$", r"Charge $\times 0.5$"), (r"Transfer charge $\times 2$", r"Charge $\times 2$"),
        ("Placement: depot", "Bays at depot"), ("Placement: random, seed 0", "Random bays, seed 0"),
        ("One standby", "One standby"), ("Eight standbys", "Eight standbys")]
rows = []
for key, lab in keep:
    ln = next(l for l in sens.split("\n") if l.startswith(key))
    c = [x.strip().rstrip("\\") for x in ln.split("&")]
    # c: variant, tight, shifted, new-edge, audit new/joint, tours
    joint = c[4].split("/")[1] if c[4] != "--" else "--"
    rows.append([lab, c[1], c[3], joint, c[5]])
pass  # compact table dropped for page budget
_unused = ("tab_sens_main.tex", tabular(rows, "lrrrr", r"Variant & Workload, tight & New-edge settings & Audit joint events & Published tours"))
write("tab_sens_full.tex", sens)
write("tab_esm_screen.tex", extract("tab:phase2-screen"))
write("tab_esm_calib.tex", extract("tab:phase2-calibration"))

# ---- ESM: E4 holdout CI, by city and by design cell; snapshot detail
ci = pd.read_csv(E4 / "e4_holdout_ci.csv")
rows = [[r.city, f"{int(r.changed):,}", pct(r.share_pos, 1), sg(r.median_gain), sg(r.mean_gain),
         f"[{sg(r.ci_lo)}, {sg(r.ci_hi)}]"] for r in ci.itertuples()]
rows.insert(-1, r"\midrule")
write("tab_esm_ci.tex", tabular(rows, "lrrrrr", r"City & Changed & Gain $>0$ & Median gain & Mean gain & 95\% CI of the mean"))

cells = pd.read_csv(E4 / "e4_holdout_ci_cells.csv")
rows = []
for r in e.itertuples():
    c = cells[(cells.city == r.city) & (cells.design == r.design) & (cells.standbys == r.standbys)].iloc[0]
    rows.append([r.city, r.design, str(r.standbys), f"{r.with_multioption:,}",
                 f"{r.combined_cert} ({pct(r.combined_cert, r.with_multioption)})", str(r.improvable),
                 str(r.exact_skipped + r.exact_unfinished), f"{r.mean_fitted_regret:.2f}",
                 f"{r.holdout_pos}/{r.holdout_neg}", f"{sg(c.mean_gain)} [{sg(c.ci_lo)}, {sg(c.ci_hi)}]"])
write("tab_esm_snap.tex", tabular(rows, "llrrrrrrrr",
      r"City & Screen & Standbys & Snapshots & Certified & Improvable & Not finished & Mean regret & Holdout $+/-$ & Mean gain [95\% CI]"))

d = pd.read_csv(T / "e1_dispatch.csv")
rows = [[r.city, str(r.top_region), str(r.settings), str(r.aligned_pos), str(r.aligned_neg), str(r.aligned_zero),
         str(r.access_pos)] for r in d.itertuples()]
write("tab_esm_dispatch.tex", tabular(rows, "lrrrrrr", r"City & Region & Settings & Better & Worse & Same & Access gain $>0$"))
print("written", sorted(p.name for p in OUT.glob("tab_*.tex")))
