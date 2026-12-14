"""LaTeX tables for the courier-data experiment of TEMPO (results/tempo_real/).

Reads the summaries written by ev/real_r1.py and ev/real_r2.py and writes
papers/tempo/tables/courier_est.tex (estimation layer) and
papers/tempo/tables/courier_cost.tex (decision layer).

Estimation: RMSE on the log-factor scale, mean over days and checkpoints;
RD1 = RMSE(own) - RMSE(pooled) with a day-bootstrap CI95, Holm over the two
confirmatory datasets (Meituan leave-one-day-out, Ele.me days 15-28).
Cost: EB - route as a percentage of the fixed policy's mean cost per
instance (= -RD2), two-way bootstrap CI95 over instances and days, Holm over
the six dataset-family cells; gap shares (fixed - rule) / (fixed - known).

Usage (from svrpspd_wdro/): python scripts/tempo_courier_tables.py
"""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

_W = Path(__file__).resolve().parent.parent
RES = _W / "results" / "tempo_real"
OUT = _W.parent / "papers" / "tempo" / "tables"
FAM = {"Dethloff": "Dethloff", "SalhiNagy": "Salhi--Nagy", "City": "City"}


def holm(p):
    order = sorted(range(len(p)), key=lambda i: p[i])
    adj, run = [0.0] * len(p), 0.0
    for k, i in enumerate(order):
        run = max(run, min(1.0, (len(p) - k) * p[i]))
        adj[i] = run
    return adj


def sgn(x, d=2):
    s = f"{abs(x):.{d}f}"
    if float(s) == 0:
        return f"{0:.{d}f}"
    return ("$+$" if x > 0 else "$-$") + s


def gs(x):
    return ("$-$" if x < -0.005 else "") + f"{abs(x):.2f}"


def mean_rmse(name):
    txt = (RES / f"{name}.md").read_text(encoding="utf-8")
    m = re.search(r"Mean RMSE: own ([\d.]+), own_marginal [\d.]+, pooled ([\d.]+), prior ([\d.]+)\. Days: (\d+)", txt)
    own, pooled, prior, days = float(m[1]), float(m[2]), float(m[3]), int(m[4])
    return own, pooled, prior, days


def est_table():
    rows = [("Meituan", "8 days, leave one out", "r1_meituan"),
            ("Ele.me", "days 15--28", "r1_eleme_eval")]
    rd = [pd.read_csv(RES / f"{n}_rd1.csv").set_index("estimand").loc["own_minus_pooled"] for _, _, n in rows]
    hp = holm([float(r["p_two_sided"]) for r in rd])
    lines = [r"\begin{tabular}{llrrrll}", r"\toprule",
             r"Data & Days & Prior & Own & Pooled & Own $-$ pooled & Holm $p$ \\", r"\midrule"]
    for (ds, days, n), r, h in zip(rows, rd, hp):
        own, pooled, prior, _ = mean_rmse(n)
        ci = f"{sgn(r['estimate'], 4)} [{sgn(r['ci_lo'], 4)}, {sgn(r['ci_hi'], 4)}]"
        if r["ci_lo"] > 0 or r["ci_hi"] < 0:
            ci = r"\textbf{" + ci + "}"
        lines.append(f"{ds} & {days} & {prior:.3f} & {own:.3f} & {pooled:.3f} & {ci} & {h:.4f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def cost_table():
    parts = []
    for ds, n in (("Meituan", "r2_meituan"), ("Ele.me", "r2_eleme_eval")):
        d = pd.read_csv(RES / f"{n}_rd2.csv")
        d.insert(0, "dataset", ds)
        parts.append(d)
    df = pd.concat(parts, ignore_index=True)
    df["holm6"] = holm(df["p_two_sided"].tolist())
    lines = [r"\begin{tabular}{llrrrrrrl}", r"\toprule",
             r"Data & Family & Fixed & Route & EB & Known & Gap route & Gap EB & EB $-$ route \\", r"\midrule"]
    prev = None
    for _, r in df.iterrows():
        if prev is not None and r["dataset"] != prev:
            lines.append(r"\midrule")
        prev = r["dataset"]
        # EB - route = -RD2; its interval is the negated, swapped RD2 interval.
        est, lo, hi = -r["rd2_saving_pct"], -r["ci_hi"], -r["ci_lo"]
        ci = f"{sgn(est, 1)} [{sgn(lo, 1)}, {sgn(hi, 1)}]"
        if lo > 0 or hi < 0:
            ci = r"\textbf{" + ci + "}"
        gr = gs(r["gap_closed_route"])
        lines.append(f"{r['dataset']} & {FAM[r['family']]} & {r['fixed_mean']:.1f} & {r['route_mean']:.1f} & "
                     f"{r['hier_eb_mean']:.1f} & {r['known_mean']:.1f} & {gr} & {gs(r['gap_closed_hier_eb'])} & {ci} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n", df


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "courier_est.tex").write_text(est_table(), encoding="utf-8")
    txt, df = cost_table()
    (OUT / "courier_cost.tex").write_text(txt, encoding="utf-8")
    print((OUT / "courier_est.tex").read_text())
    print(txt)
    print("min Holm-6 p:", df["holm6"].min())


if __name__ == "__main__":
    main()
