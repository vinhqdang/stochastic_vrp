"""LaTeX summary of the in-model check of TEMPO Theorem 1.

Usage (from svrpspd_wdro/):
    python scripts/tempo_r1_theory_table.py

Reads results/tempo_pool/theory_check.csv (scripts/tempo_r1_theory.py) and
writes papers/tempo/tables/theory_check.tex: per family, the number of
instances and route-factor rows, medians of ell, f_hat, the bound, the
estimated regret and J(pi_a), the number of rows whose regret interval lies
above zero, the number of rows where the bound is at least the upper end of
the regret interval, and the minimum and median of bound / regret over the
rows whose regret interval lies above zero. Routes without decision stops
(ell = 0, f_hat undefined) are counted but excluded from the medians.
"""
from pathlib import Path

import numpy as np
import pandas as pd

_W = Path(__file__).resolve().parent.parent
SRC = _W / "results" / "tempo_pool" / "theory_check.csv"
OUT = _W.parent / "papers" / "tempo" / "tables" / "theory_check.tex"
FAMS = [("Dethloff", "Dethloff"), ("SalhiNagy", "Salhi--Nagy"), ("City", "City")]


def g(x):
    if not np.isfinite(x):
        return "--"
    if abs(x) >= 1000:
        return f"{x:,.0f}".replace(",", "\\,")
    if abs(x) >= 10:
        return f"{x:.0f}"
    if abs(x) >= 1:
        return f"{x:.1f}"
    return f"{x:.2f}" if abs(x) >= 0.005 else "0.00"


def row(name, d):
    ok = d[d.f_hat.notna() & (d.ell > 0)]
    pos = ok[ok.regret_lo > 0]
    ratio = pos.bound / pos.regret
    cover = int((ok.bound >= ok.regret_hi).sum())
    return " & ".join([
        name, str(d.instance.nunique()), str(len(d)),
        g(ok.ell.median()), g(ok.f_hat.median()), g(ok.bound.median()),
        g(ok.regret.median()), g(ok.J_pi.median()),
        str(len(pos)), f"{cover}/{len(ok)}",
        g(ratio.min()) if len(pos) else "--",
        g(ratio.median()) if len(pos) else "--"]) + " \\\\"


def main():
    d = pd.read_csv(SRC)
    lines = [
        "\\begin{tabular}{lrrrrrrrrrrr}",
        "\\toprule",
        "Family & Inst. & Rows & $\\ell$ & $\\hat f$ & Bound & Regret & "
        "$J(\\pi_a)$ & Regret $>0$ & Bound $\\ge$ upper & "
        "\\multicolumn{2}{c}{Bound / regret} \\\\",
        "\\cmidrule(lr){11-12}",
        " & & & \\multicolumn{5}{c}{median} & & & min & median \\\\",
        "\\midrule",
    ]
    for key, name in FAMS:
        lines.append(row(name, d[d.family == key]))
    lines += ["\\midrule", row("All", d), "\\bottomrule", "\\end{tabular}"]
    OUT.write_text("\n".join(lines) + "\n")
    print(f"wrote {OUT}")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
