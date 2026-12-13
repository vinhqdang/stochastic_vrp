"""R9 statistics (internal review round 9, S3): realised gain of the LP proposal against exact search,
split by whether the exact search finished (exact_complete) or hit the two-second cap (exact_unfinished).
Base cells, day-cluster bootstrap (10,000 resamples, seed 0). Writes manuscript_results/r9/r9_lp_vs_exact.csv and r9_tables.md.
Run from the paper directory: python3 run_r9_stats.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

import run_r5b_stats as B5
import run_r7_stats as R7S
from run_r2_stats import md

HERE = Path(__file__).resolve().parent
R9 = HERE / "manuscript_results" / "r9"


def main():
    R9.mkdir(parents=True, exist_ok=True)
    D, N, S, C = R7S.build(B5.done_files(R7S.E7, "h20tim"))
    X, present = R7S.cell_table(D, N, S, C, None)
    T = len(present)
    rows = []
    for lab, st in [("finished", ["exact_complete"]), ("capped (unfinished)", ["exact_unfinished"]),
                    ("all searched", ["exact_complete", "exact_unfinished"])]:
        for city in R7S.CITIES:
            s = R7S.sel(X, city)
            b = s[s.base & s.exact_status.isin(st)]
            if not len(b):
                continue
            d = (b.lp_g - b.g_searched).values
            pc = R7S.boot(b.didx.values, T, [d, np.ones(len(b))], lambda x, n: x / n)
            ex = R7S.boot(b.didx.values, T, [b.g_searched.values, np.ones(len(b))], lambda x, n: x / n)
            lp = R7S.boot(b.didx.values, T, [b.lp_g.values, np.ones(len(b))], lambda x, n: x / n)
            rel = R7S.boot(b.didx.values, T, [d, b.g_searched.values], lambda x, g: 100 * x / g)
            rows.append({"cells": lab, "city": city, "n": len(b), "exact_per_cell": ex[0], "lp_per_cell": lp[0],
                         "diff": pc[0], "diff_lo": pc[1], "diff_hi": pc[2], "p": pc[3],
                         "diff_pct_of_exact": rel[0], "rel_lo": rel[1], "rel_hi": rel[2]})
    R = pd.DataFrame(rows)
    R.to_csv(R9 / "r9_lp_vs_exact.csv", index=False)
    txt = ["# R9: LP proposal against exact search, by whether the search finished (base cells, day-cluster CI)\n",
           md(pd.DataFrame([{"cells": r.cells, "city": r.city, "n": r.n, "exact/cell": f"{r.exact_per_cell:.3f}", "LP/cell": f"{r.lp_per_cell:.3f}",
                             "LP - exact [CI]": R7S.fc((r["diff"], r.diff_lo, r.diff_hi)), "p": f"{r.p:.4f}",
                             "% of exact gain [CI]": R7S.fc((r.diff_pct_of_exact, r.rel_lo, r.rel_hi), 1)} for _, r in R.iterrows()]))]
    (R9 / "r9_tables.md").write_text("\n".join(txt) + "\n")
    print("\n".join(txt))


if __name__ == "__main__":
    main()
