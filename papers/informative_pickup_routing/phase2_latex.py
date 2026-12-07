"""Phase 2: LaTeX tables (manuscript_results/phase2/phase2_tables.tex) and pooled sensitivity table from tables/*.csv."""

from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
P2 = HERE / "manuscript_results" / "phase2"
T = P2 / "tables"
TOL = 1e-9


def tex(frame, spec, header):
    lines = [r"\begin{tabular}{" + spec + "}", r"\toprule", header + r"\\", r"\midrule"]
    for row in frame:
        lines.append(" & ".join(row) + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


def table_audit():
    a = pd.read_csv(T / "e1_audit.csv")
    rows = []
    for _, r in a.iterrows():
        cells = [r.city, f"{int(r.snapshots):,}", str(int(r.flex_CO))]
        cells += [f"{int(r[f'new_CO_{k}'])}/{int(r[f'joint_CO_{k}'])}" for k in ("8_2", "8_4", "15_2", "15_4")]
        cells += [str(int(r.flex_BE))]
        cells += [f"{int(r[f'new_BE_{k}'])}/{int(r[f'joint_BE_{k}'])}" for k in ("8_2", "8_4", "15_2", "15_4")]
        rows.append(cells)
    header = (r"City & Snapshots & Flex. & 8/2 & 8/4 & 15/2 & 15/4 & Flex. & 8/2 & 8/4 & 15/2 & 15/4")
    body = tex(rows, "lrrrrrrrrrrr", header)
    top = (r"& & \multicolumn{5}{c}{Closing only} & \multicolumn{5}{c}{Both ends}\\" + "\n"
           r"\cmidrule(lr){3-7}\cmidrule(lr){8-12}" + "\n")
    return body.replace(r"\midrule", r"\midrule", 1).replace(r"\toprule" + "\n", r"\toprule" + "\n" + top, 1)


def table_screen():
    s = pd.read_csv(T / "e1_screen.csv")
    g = pd.read_csv(T / "e1_operational_gains.csv")
    rows = []
    for _, r in s.iterrows():
        if r.profile == "Earlier opening":
            continue
        o = g[(g.city == r.city) & (g.profile == r.profile)].iloc[0]
        rows.append([r.city, r.profile, str(int(r.settings)), f"{int(r.combined)} ({100 * r.cert_share:.0f}\\%)",
                     str(int(r.improvable)), f"{int(r.prior_pos)}/{int(r.prior_neg)}",
                     f"{int(r.has_new_edge)} ({int(r.edge_used)})", f"{int(o.wins)}/{int(o.losses)}"])
    return tex(rows, "llrrrrrr", r"City & Profile & Settings & Certified & Improvable & Holdout $+/-$ & New edge (used) & Staging $+/-$")


def pooled_operational(profile):
    frames = [pd.read_csv(P2 / "e2" / f"oper_sens_{c}_{profile}.csv") for c in ("jl", "yt", "sh", "hz", "cq")]
    d = pd.concat(frames)
    d["value"] = d.value.astype(str)
    out = {}
    for (axis, value), g in d.groupby(["axis", "value"], sort=False):
        out[axis, value] = (len(g), int((g.combined_bound <= TOL).sum()), int((g.exact_regret > TOL).sum()),
                            int((g.has_new_edge > 0).sum()))
    return out


def pooled_audit():
    d = pd.concat([pd.read_csv(f) for f in sorted((P2 / "e2").glob("audit_sens_*.csv"))])
    d["value"] = d.value.astype(str)
    return {k: (int(g.new_edge.sum()), int(g.joint.sum())) for k, g in d.groupby(["axis", "value"], sort=False)}


def pooled_panel():
    d = pd.concat([pd.read_csv(f) for f in sorted((P2 / "e2").glob("panel_sens_*.csv"))])
    d["value"] = d.value.astype(str)
    return {k: (len(g), int((g.combined_bound <= TOL).sum()), int((g.exact_regret > TOL).sum()))
            for k, g in d.groupby(["axis", "value"], sort=False)}


LABEL = {("base", "-"): "Base", ("speed", "15"): "Standby speed 15 km/h", ("speed", "20"): "Standby speed 20 km/h",
         ("speed", "30"): "Standby speed 30 km/h", ("speed", "40"): "Standby speed 40 km/h",
         ("fee", "0.5"): "Transfer charge $\\times 0.5$", ("fee", "2"): "Transfer charge $\\times 2$",
         ("placement", "depot"): "Placement: depot", ("placement", "kmeans"): "Placement: $k$-means",
         ("placement", "random0"): "Placement: random, seed 0", ("placement", "random1"): "Placement: random, seed 1",
         ("placement", "random2"): "Placement: random, seed 2", ("count", "1"): "One standby", ("count", "8"): "Eight standbys"}


def table_sensitivity():
    ot, ob, pa, pn = pooled_operational("tight"), pooled_operational("buffered"), pooled_audit(), pooled_panel()
    rows = []
    for key, label in LABEL.items():
        axis, value = key
        cells = [label]
        if axis == "count":
            cells += ["--"] * 3
            ak = ("fleet", value)
        else:
            for src in (ot, ob):
                n, c, imp, edge = src[key]
                cells.append(f"{100 * c / n:.0f}\\% / {imp}")
            cells.append(str(ot[key][3]))
            ak = {"base": ("placement", "current"), "speed": ("speed", value), "placement": ("placement", value),
                  "fee": None}[axis] if axis != "fee" else None
        if axis == "base":
            ak = ("speed", "25")
        if ak is None or ak not in pa:
            cells.append("--")
        else:
            cells.append(f"{pa[ak][0]}/{pa[ak][1]}")
        if key in pn:
            n, c, imp = pn[key]
            cells.append(f"{100 * c / n:.0f}\\% / {imp}")
        else:
            cells.append("--")
        rows.append(cells)
    header = r"Variant & LaDe tight & LaDe shifted & New-edge settings & Audit new/joint & Published tours"
    return tex(rows, "lrrrrr", header)


def table_calibration():
    c = pd.read_csv(T / "e3_calibration.csv")
    rows = []
    for _, r in c.iterrows():
        rows.append([r.city, r.unit, str(int(r.series)), f"{100 * r.coverage80:.1f} ({100 * r.insample80:.1f})",
                     f"{100 * r.coverage90:.1f} ({100 * r.insample90:.1f})", f"{r.level_ratio:.2f}",
                     f"{100 * r.pit_outer_20pct:.1f}"])
    return tex(rows, "llrrrrr", r"City & Unit & Series & 80\% coverage & 90\% coverage & Level ratio & Outer PIT deciles (\%)")


def table_snapshots():
    e = pd.read_csv(T / "e4_snapshots.csv")
    rows = []
    for _, r in e.iterrows():
        rows.append([r.city, r.design, str(int(r.standbys)), f"{int(r.with_multioption):,}",
                     f"{int(r.combined_cert)} ({100 * r.cert_share:.0f}\\%)", str(int(r.improvable)),
                     f"{r.mean_fitted_regret:.2f}", f"{int(r.holdout_pos)}/{int(r.holdout_neg)}",
                     f"{r.holdout_mean_gain:.2f}"])
    return tex(rows, "llrrrrrrr", r"City & Design & Standbys & Snapshots & Certified & Improvable & Mean regret & Holdout $+/-$ & Mean gain")


CAPTIONS = {
    "audit": "LaDe appointment audit in five cities, 1,104 snapshots per design in each. Cells give snapshots with a newly opened edge / snapshots with the joint event (new edge, at least two original neighbourhoods, positive matching shortage), by response allowance (minutes) and number of standbys. Flex.\\ counts snapshots with multiple feasible visits. Jilin repeats the archived run.",
    "screen": "Screen on the fitted dispatch models of the LaDe workload replay (ten regions with at least 36 areas, two chronological splits, two capacity factors, three response deadlines; 120 settings per row, two standbys). Certified: the combined price-envelope bound certifies the prior-mean plan. Improvable: exact search finds a strictly better fitted plan. Holdout $+/-$: settings where the fitted plan beats/loses to the prior-mean plan on holdout days. New edge (used): settings with a positive newly reachable edge (settings where it is dispatched). Staging $+/-$: settings where fitted staging beats/loses to distance-based staging.",
    "sensitivity": "Sensitivity to assumed quantities, one change at a time. LaDe columns pool five cities (600 settings): certified share of the prior-mean plan and count of improvable settings. Audit: newly opened edge / joint event, summed over five cities and the eight design cells (fleet rows: four cells at that fleet size). Published tours: 768 settings (384 for the fleet-size rows). Transfer charge scales fee and per-kilometre cost. A dash marks a variant the pipeline does not use (the audit has no costs; the LaDe evaluator has two standbys).",
    "calibration": "Out-of-sample calibration of the fitted pickup-count law (empirical training distribution, no covariates). Coverage of the central 80\\% and 90\\% predictive intervals on the holdout, with the in-sample coverage of the same intervals in parentheses (the discrete benchmark). Level ratio: holdout mean over training mean. Outer PIT deciles: share of randomised PIT values in the lowest and highest decile (20\\% if calibrated).",
    "snapshots": "Screen on visit menus built from LaDe appointment snapshots (response 8 minutes). Snapshots with at least one route having more than one feasible first visit; Certified: combined price-envelope bound certifies the prior-mean plan; Improvable: exact search (2 s) finds a strictly better fitted plan; Mean regret: mean fitted improvement among improvable; Holdout: the realised morning counts of the snapshot day, snapshots where the exact plan beats/loses to the prior-mean plan, and its mean gain.",
}


def main():
    parts = []
    for key, fn in (("audit", table_audit), ("screen", table_screen), ("sensitivity", table_sensitivity),
                    ("calibration", table_calibration), ("snapshots", table_snapshots)):
        parts.append(f"% ---- {key} ----\n\\begin{{table}}[htbp]\n\\centering\n\\small\n"
                     f"\\caption{{{CAPTIONS[key]}}}\n\\label{{tab:phase2-{key}}}\n{fn()}\n\\end{{table}}\n")
    generated = "\n".join(parts)
    (T / "phase2_tables_generated.tex").write_text(generated)
    (P2 / "phase2_tables.tex").write_text((P2 / "phase2_text.tex").read_text() + generated)
    print("ok")


if __name__ == "__main__":
    main()
