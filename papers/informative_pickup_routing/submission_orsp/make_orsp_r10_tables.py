"""LaTeX tables of the maps / when-and-why analysis (ESM), generated from ../manuscript_results/r10 (written by
make_orsp_maps.py).  Nothing is typed by hand.  Writes tab_r10_why.tex, tab_r10_contrasts.tex, tab_r10_regions.tex,
tab_r10_cases.tex in this directory.   python submission_orsp/make_orsp_r10_tables.py"""
import json
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
R10 = HERE.parent / "manuscript_results" / "r10"
M = "$-$"


def f(x, nd=2):
    if pd.isna(x):
        return ""
    # half-up on the value rounded to 3 decimals, so that 3.185 prints as 3.19 as in r10_tables.md
    s = str(Decimal(f"{abs(x):.3f}").quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))
    return (M if x < 0 and float(s) != 0 else "") + s


def ci(m, lo, hi, nd=2):
    return f"{f(m, nd)} [{f(lo, nd)}, {f(hi, nd)}]"


def esc(s):
    return str(s).replace("_", r"\_").replace("%", r"\%").replace("<=", r"$\leq$").replace(">", r"$>$").replace("<", r"$<$") \
        .replace("-10", "$-10$").replace("|gain| $\\leq$ 1", r"$|\mathrm{gain}|\leq 1$")


def write(name, lines):
    (HERE / name).write_text("\n".join(lines) + "\n")


def why():
    A = pd.read_csv(R10 / "r10_why.csv")
    L = [r"\begin{tabular}{llrrrr}", r"\toprule",
         r"Group & Level & Cells & \shortstack{Gain per cell\\{[}95\% CI{]}} & \shortstack{Share\\changed} & \shortstack{Share of changed\\cells that gain}\\", r"\midrule"]

    def block(title, rows):
        L.append(rf"\multicolumn{{6}}{{l}}{{\emph{{{title}}}}}\\")
        for r in rows.itertuples():
            lv = esc(r.level)
            if r.panel == "a" and "|" in str(r.level):
                t, s = [x.strip() for x in str(r.level).split("|")]
                lv = f"{t}, " + ("more routes than standbys" if s.startswith("more") else "routes $\\leq$ standbys")
            L.append(f"& {lv} & {int(r.n_cells):,} & {ci(r.mean_gain, r.lo, r.hi)} & {f(r.share_changed)} & {f(r.share_pos_changed)}\\\\")
    block("All base cells", A[A.panel == "all"])
    block("Overflow tercile (all base cells)", A[(A.panel == "a") & (A.factor == "overflow tercile")])
    block("Overflow tercile and routes with a reachable standby (all base cells)", A[(A.panel == "a") & (A.factor == "overflow tercile x routes vs standbys")])
    block("Standby reach of the changed routes (changed cells)", A[A.panel == "b"])
    block("Quartile of the rise in dispatch value (changed cells)", A[A.panel == "c"])
    block("Quartile of the change in expected primary cost (changed cells)", A[A.panel == "c_primary"])
    block("Realised outcome of the changed cells (contribution per base cell)", A[A.panel == "d_mix"])
    L += [r"\bottomrule", r"\end{tabular}"]
    write("tab_r10_why.tex", L)


def contrasts():
    C = pd.read_csv(R10 / "r10_why_contrasts.csv")
    L = [r"\begin{tabular}{p{8.2cm}rr}", r"\toprule", r"Contrast & \shortstack{Difference\\{[}95\% CI{]}} & $p$\\", r"\midrule"]
    for r in C.itertuples():
        L.append(f"{esc(r.contrast)} & {ci(r.diff, r.lo, r.hi)} & {f(r.p_two_sided, 3)}\\\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    write("tab_r10_contrasts.tex", L)


def regions():
    R = pd.read_csv(R10 / "r10_regions.csv")
    R["region"] = R.region.astype(str)
    L = [r"\begin{tabular}{llrrr}", r"\toprule", r"City & Region & Base cells & \shortstack{Gain per base cell\\{[}95\% CI{]}} & \shortstack{Share\\changed}\\", r"\midrule"]
    prev = None
    for r in R.itertuples():
        if prev is not None and r.city != prev:
            L.append(r"\midrule")
        L.append(f"{r.city if r.city != prev else ''} & {r.region} & {int(r.n_base)} & {ci(r.gain, r.lo, r.hi)} & {f(r.share_changed)}\\\\")
        prev = r.city
    L += [r"\bottomrule", r"\end{tabular}"]
    write("tab_r10_regions.tex", L)


def cases():
    d = json.loads((R10 / "r10_cells.json").read_text())["cells"]
    L = [r"\begin{tabular}{lrr}", r"\toprule", r" & Win cell & Loss cell\\", r"\midrule"]
    w, l = d["win"], d["loss"]

    def line(lab, fn):
        L.append(f"{lab} & {fn(w)} & {fn(l)}\\\\")
    line("Snapshot day (month-day)", lambda c: c["date"])
    line("Region", lambda c: c["region"])
    line("Snapshot hour", lambda c: f"{c['plan_hour']:02d}:00")
    line("Standbys", lambda c: c["standbys"])
    line("Routes (changed)", lambda c: f"{c['routes']} ({c['n_changed_routes']})")
    line("Prior-mean plan (option per route)", lambda c: c["prior_plan"])
    line("Searched plan (option per route)", lambda c: c["exact_plan"])
    line("Mean overflow probability", lambda c: f(c["mean_overflow"], 3))
    line("Realised cost, prior-mean plan", lambda c: f(c["prior_cost"], 1))
    line("Realised cost, searched plan", lambda c: f(c["exact_cost"], 1))
    line("Gain on the held-out day", lambda c: f(c["holdout_gain"], 1))
    line("Standbys sent, prior-mean plan", lambda c: len(c["sent_prior"]))
    line("Standbys sent, searched plan", lambda c: len(c["sent_exact"]))
    L += [r"\bottomrule", r"\end{tabular}"]
    write("tab_r10_cases.tex", L)


if __name__ == "__main__":
    why(); contrasts(); regions(); cases()
