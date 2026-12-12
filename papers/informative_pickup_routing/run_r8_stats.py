"""R8 statistics: answers to internal review round 8 (no new runs).

A. bound/search time ratio on cells whose exact search finished (M3), headline-machine seconds.
B. in-model (fitted) regret of the LP proposal where exact search finished: why (v) rather than (iv) (S1).
C. city gains under pipelines (0), (v), (iv), with Holm over the five cities (S2).
D. share of improvable cells with the denominator stated (S3).
E. Holm over the 15 city-level contrasts of R7 (S4).
Writes manuscript_results/r8/r8_tables.md and r8_*.csv. Run from the paper directory: python3 run_r8_stats.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

import run_r5b_stats as B5
import run_r7_stats as R7S
from run_r2_stats import KEY, md
from run_r3_stats import holm

HERE = Path(__file__).resolve().parent
R8 = HERE / "manuscript_results" / "r8"
CITIES = R7S.CITIES
fc, sel, boot = R7S.fc, R7S.sel, R7S.boot


def save(df, name):
    df.to_csv(R8 / f"r8_{name}.csv", index=False)


def main():
    R8.mkdir(parents=True, exist_ok=True)
    files7 = B5.done_files(R7S.E7, "h20tim")
    assert len(files7) == 12
    D, N, S, C = R7S.build(files7)
    X, present = R7S.cell_table(D, N, S, C, None)
    T = len(present)
    extra = D[KEY + ["exact_cost", "exact_regret", "plan_changed"]]
    X = X.merge(extra, on=KEY, how="left", validate="one_to_one")
    X = X.merge(S[KEY + ["sk_lp_rounded_cost"]], on=KEY, how="left", validate="one_to_one")
    out = ["# R8 tables (internal review round 8)\n",
           f"Cells {len(X)} (base {int(X.base.sum())}), {T} days. Bootstrap 10,000 resamples, seed 0, day-cluster.\n"]

    # ---------------------------------------------------------------- A
    fin = X.exact_status == "exact_complete"
    unf = X.exact_status == "exact_unfinished"
    cer = X.cat == "certified"
    rows = []
    for lab, m in [("finished search (exact_complete)", fin), ("finished + certified", fin | cer),
                   ("unfinished search (capped at 2 s)", unf), ("all searched + certified", fin | unf | cer)]:
        b = X.loc[m, "tb_comb_h"].sum()
        e = X.loc[m, "exact_t"].sum() + X.loc[m, "cert_ex_t"].sum()
        rows.append({"cells": lab, "n": int(m.sum()), "combined_bound_s_headline": b, "exact_search_s": e,
                     "ratio": b / e if e else np.nan,
                     "cells_bound_faster": float((X.loc[m, "tb_comb_h"] < X.loc[m, "exact_t"] + X.loc[m, "cert_ex_t"]).mean())})
    A = pd.DataFrame(rows)
    save(A, "a_ratio_finished")
    out.append("## A. Combined bound against exact search, headline-machine seconds\n")
    out.append("Bound seconds: each cell's headline screen seconds times its combined-bound share in the R7 rerun.\n")
    out.append(md(A, 3) + "\n")

    # ---------------------------------------------------------------- B
    # sk_lp_rounded_cost is the LP's own policy cost (different evaluation from exact_cost), so compare plans, not costs.
    pl = D[KEY + ["exact_plan"]].merge(S[KEY + ["sk_lp_plan"]], on=KEY, how="inner", validate="one_to_one")
    X = X.merge(pl, on=KEY, how="left", validate="one_to_one")
    X["lp_is_exact"] = X.exact_plan.astype(str) == X.sk_lp_plan.astype(str)
    rows = []
    for lab, m in [("finished search", fin), ("unfinished search (exact plan = best found in 2 s)", unf)]:
        for city in CITIES:
            s_ = sel(X[m & X.base], city)
            rows.append({"cells": lab, "city": city, "n": len(s_), "LP plan = exact-search plan": float(s_.lp_is_exact.mean())})
    Bdf = pd.DataFrame(rows)
    save(Bdf, "b_lp_plan_agreement")
    out.append("## B. Does the LP proposal pick the exact-search (fitted-optimal) plan? (base cells, why (v) rather than (iv))\n")
    out.append(md(Bdf, 4) + "\n")

    # ---------------------------------------------------------------- C
    P = R7S.pipelines(X)
    names = list(P)
    pick = {"(0)": names[0], "(v)": names[5], "(iv)": names[7]}
    rows = []
    for short, name in pick.items():
        X["_g"] = np.asarray(P[name][1], float)
        for city in CITIES:
            s = sel(X, city)
            b = s[s.base]
            pp = boot(b.didx.values, T, [b._g.values, b.prior_cost.values], lambda x, p: 100 * x / p)
            pc = boot(b.didx.values, T, [b._g.values, np.ones(len(b))], lambda x, n: x / n)
            rows.append({"pipeline": short, "city": city, "base": len(b), "per_cell": pc[0], "pc_lo": pc[1], "pc_hi": pc[2],
                         "pct": pp[0], "pct_lo": pp[1], "pct_hi": pp[2], "p": pp[3]})
    Cdf = pd.DataFrame(rows)
    for short in pick:
        mm = (Cdf.pipeline == short) & (Cdf.city != "Pooled")
        Cdf.loc[mm, "holm_5_cities"] = holm(Cdf.loc[mm, "p"].values)
    save(Cdf, "c_city_gains")
    out.append("## C. City gains under (0), (v), (iv) (% of prior cost; Holm over five cities within pipeline)\n")
    out.append(md(pd.DataFrame([{"pipeline": r.pipeline, "city": r.city, "per cell [CI]": fc((r.per_cell, r.pc_lo, r.pc_hi)),
                                 "% prior [CI]": fc((r.pct, r.pct_lo, r.pct_hi), 2), "p": f"{r.p:.4f}",
                                 "Holm (5 cities)": "" if pd.isna(r.holm_5_cities) else f"{r.holm_5_cities:.4f}"}
                                for _, r in Cdf.iterrows()])) + "\n")

    # ---------------------------------------------------------------- D
    bX = X[X.base]
    ch = bX.plan_changed.astype(bool)
    unc = bX.cat.isin(["searched", "skipped"])
    srch = bX.cat == "searched"
    rows = [{"quantity": "changed base cells", "value": int(ch.sum())},
            {"quantity": "uncertified base cells", "value": int(unc.sum())},
            {"quantity": "changed / uncertified base cells", "value": float(ch.sum() / unc.sum())},
            {"quantity": "searched (uncertified, search run) base cells", "value": int(srch.sum())},
            {"quantity": "changed among searched base cells", "value": int((ch & srch).sum())},
            {"quantity": "changed / searched base cells", "value": float((ch & srch).sum() / srch.sum())},
            {"quantity": "changed among skipped/certified base cells (should be 0)", "value": int((ch & ~srch).sum())}]
    for city in CITIES:
        s = sel(bX, city)
        sr = s.cat == "searched"
        rows.append({"quantity": f"{city}: changed / searched base cells", "value": float((s.plan_changed.astype(bool) & sr).sum() / sr.sum())})
        rows.append({"quantity": f"{city}: changed / uncertified base cells",
                     "value": float(s.plan_changed.astype(bool).sum() / s.cat.isin(["searched", "skipped"]).sum())})
    Ddf = pd.DataFrame(rows)
    save(Ddf, "d_improvable")
    out.append("## D. Improvable cells, denominators stated\n")
    out.append(md(Ddf, 4) + "\n")

    # ---------------------------------------------------------------- E
    K = pd.read_csv(HERE / "manuscript_results" / "r7" / "r7_d_contrasts.csv")
    k = K[K.city != "Pooled"].copy()
    k["holm_15_city"] = holm(k.pp_p.values)
    save(k, "e_city_contrasts_holm")
    out.append("## E. City-level contrasts of R7 with Holm over all 15 (3 contrasts x 5 cities)\n")
    out.append(md(pd.DataFrame([{"contrast": r.contrast, "city": r.city, "pp [CI]": fc((r.pp, r.pp_lo, r.pp_hi), 3), "p": f"{r.pp_p:.4f}",
                                 "Holm (15)": f"{r.holm_15_city:.4f}"} for _, r in k.iterrows()])) + "\n")

    (R8 / "r8_tables.md").write_text("\n".join(out))
    print("\n".join(out))


if __name__ == "__main__":
    main()
