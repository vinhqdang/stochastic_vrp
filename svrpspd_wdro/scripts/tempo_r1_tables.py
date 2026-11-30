"""LaTeX tables for the TEMPO revision experiments (results/tempo_pool/r1_*.csv).

Every difference is a mean daily cost difference as a percentage of the
fixed policy's mean cost in the cell, with a 95% instance-clustered
bootstrap interval (B = 2000, seed SEED); bold marks intervals that exclude
zero (unadjusted). For the replay (Divvy rows), where all instances share the
same calendar days, days are resampled in moving blocks of BLOCK = 7 common
to all instances, to respect the day-to-day dependence. Gap shares are (fixed - rule) / (fixed - known) of mean costs.

Usage (from svrpspd_wdro/): python scripts/tempo_r1_tables.py
Writes papers/tempo/tables/r1_{divvy,orient,async,ext,base}.tex and
results/tempo_pool/r1_tables.md.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

_W = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_W / "scripts"))
from tempo_pool_tables import SEED, _matrix, boot_ci  # noqa: E402

RES = _W / "results" / "tempo_pool"
OUT = _W.parent / "papers" / "tempo" / "tables"
FAMS = [("Dethloff", "Dethloff"), ("SalhiNagy", "Salhi--Nagy"), ("City", "City")]
SCN_TEX = {"city": "city", "mixed": "mixed", "zone": "zone", "drift": "drift",
           "delfactor": "delivery", "heavytail": "heavy tail", "cvmis": "noise",
           "wrongzone": "wrong zones", "histvar": "history variance",
           "histmean": "history mean", "gp": "spatial field",
           "pdcorr": "correlated delivery", "divvy": "Divvy"}
MD = []
BLOCK = 7  # days per block in the replay bootstrap


def load(fam, tag):
    p = RES / f"r1_{fam}{tag}.csv"
    return pd.read_csv(p, keep_default_na=False, na_values=[""]) if p.exists() else None


def share(sub, pol):
    f, k = sub.cost_fixed.mean(), sub.cost_known.mean()
    return (f - sub[f"cost_{pol}"].mean()) / (f - k)


def boot_block(M, rng, B=2000, L=BLOCK):
    """Bootstrap for the replay, where all instances share the same calendar
    days: resample instances, and resample days in moving blocks of L
    consecutive days common to all instances (keeps day-to-day dependence)."""
    n_i, n_d = M.shape
    point = float(M.mean())
    nb = -(-n_d // L)
    stats = np.empty(B)
    for k in range(B):
        sel = rng.integers(0, n_i, n_i)
        starts = rng.integers(0, n_d - L + 1, nb)
        days = (starts[:, None] + np.arange(L)).ravel()[:n_d]
        stats[k] = M[sel][:, days].mean()
    lo, hi = np.percentile(stats, [2.5, 97.5])
    return point, float(lo), float(hi)


def diff_cell(sub, a, b, rng, block=False):
    M = _matrix(sub, f"cost_{a}") - _matrix(sub, f"cost_{b}")
    pt, lo, hi = (boot_block if block else boot_ci)(M, rng)
    s = 100.0 / sub.cost_fixed.mean()
    pt, lo, hi = pt * s, lo * s, hi * s
    t = f"{pt:+.1f} [{lo:+.1f}, {hi:+.1f}]".replace("-", "$-$").replace("+", "$+$")
    return (f"\\textbf{{{t}}}" if (hi < 0 or lo > 0) else t), (pt, lo, hi)


def table(name, groups, share_pols, share_lab, diffs, diff_lab, first_lab, block=lambda lab: False):
    """groups: list of (label_cells, sub) rows; label_cells: list of str."""
    rng = np.random.default_rng(SEED)
    ncol_lab = len(groups[0][0]) if groups else 1
    head = first_lab + share_lab + [f"EB $-$ {d}" for d in diff_lab]
    lines = [r"\begin{tabular}{" + "l" * ncol_lab + "r" * len(share_pols) + "l" * len(diffs) + "}",
             r"\toprule", " & ".join(head) + r" \\", r"\midrule"]
    MD.append(f"\n## {name}\n\n| " + " | ".join(h.replace('$-$', '-') for h in head) + " |\n|"
              + "---|" * len(head))
    prev = None
    for lab, sub in groups:
        if sub is None or len(sub) == 0:
            continue
        cells = [f"{share(sub, p):.2f}" for p in share_pols]
        dcs = [diff_cell(sub, "hier_eb", d, rng, block(lab))[0] for d in diffs]
        shown = [l if (prev is None or i > 0 or l != prev[0]) else "" for i, l in enumerate(lab)]
        if prev is not None and lab[0] != prev[0]:
            lines.append(r"\midrule")
        prev = lab
        lines.append(" & ".join(shown + cells + dcs) + r" \\")
        MD.append("| " + " | ".join(lab + cells + [c.replace("$", "").replace("\\textbf{", "**").replace("}", "**") for c in dcs]) + " |")
    lines += [r"\bottomrule", r"\end{tabular}", ""]
    (OUT / f"r1_{name}.tex").write_text("\n".join(lines))


def main():
    # 1. Divvy replay
    g = []
    for fam, ft in FAMS:
        d = load(fam, "_divvy")
        g.append(([ft], d))
    table("divvy", g,
          ["route", "full", "zone", "hier_eb", "hier_ml", "hier_eb_bayes", "fixed_cal"],
          ["Route", "Full", "Zone", "EB", "ML", "Bayes", "Fixed (cal.)"],
          ["route", "zone", "hier_ml", "hier_eb_bayes"], ["route", "zone", "ML", "Bayes"], ["Family"],
          block=lambda lab: True)
    # 1b. replay under other orientations of the station map
    g = []
    for fam, ft in FAMS:
        for tag, tl in [("_divvy", "original"), ("_divvy_o1", "rotated $90^\\circ$"),
                        ("_divvy_o2", "rotated $180^\\circ$"), ("_divvy_o4", "mirrored")]:
            g.append(([ft, tl], load(fam, tag)))
    table("orient", g, ["route", "full", "zone", "hier_eb"], ["Route", "Full", "Zone", "EB"],
          ["route", "zone"], ["route", "zone"], ["Family", "Station map"],
          block=lambda lab: True)
    # 2. asynchronous information
    g = []
    for src, tags in [("simulated", [("_async0", "0"), ("_async0.1", "0.1"), ("_async0.25", "0.25"),
                                     ("_async0.1_rah", "0.1, report")]),
                      ("Divvy", [("_divvy_async0", "0"), ("_divvy_async0.1", "0.1"),
                                 ("_divvy_async0.25", "0.25")])]:
        for fam, ft in FAMS:
            for tag, tl in tags:
                g.append(([f"{src}, {ft}", tl], load(fam, tag)))
    table("async", g, ["route", "full", "zone", "hier_eb"], ["Route", "Full", "Zone", "EB"],
          ["route", "zone"], ["route", "zone"], ["Days, family", "Latency"],
          block=lambda lab: lab[0].startswith("Divvy"))
    # 3. new scenarios
    g = []
    for fam, ft in FAMS:
        d = load(fam, "_ext")
        if d is None:
            continue
        for s in ["histvar", "histmean", "gp", "pdcorr"]:
            g.append(([ft, SCN_TEX[s]], d[d.scenario == s]))
    table("ext", g, ["route", "full", "zone", "hier_eb", "hier_ml", "hier_eb_bayes"],
          ["Route", "Full", "Zone", "EB", "ML", "Bayes"],
          ["route", "zone", "hier_ml", "hier_eb_bayes"], ["route", "zone", "ML", "Bayes"],
          ["Family", "Scenario"])
    # 4. new baselines on the main scenarios
    g = []
    for fam, ft in FAMS:
        d = load(fam, "_base")
        if d is None:
            continue
        for s in ["city", "mixed", "zone", "drift", "delfactor", "heavytail", "cvmis", "wrongzone"]:
            g.append(([ft, SCN_TEX[s]], d[d.scenario == s]))
    table("base", g, ["route_eb", "full_eb", "zone_eb", "hier_eb", "hier_ml", "hier_eb_bayes", "hier_eb_ts"],
          ["Route (EB)", "Full (EB)", "Zone (EB)", "EB", "ML", "Bayes", "Thompson"],
          ["route_eb", "zone_eb", "hier_ml", "hier_eb_bayes"], ["route (EB)", "zone (EB)", "ML", "Bayes"],
          ["Family", "Scenario"])
    (RES / "r1_tables.md").write_text("# TEMPO revision tables\n" + "\n".join(MD) + "\n")
    print("wrote r1 tables")


if __name__ == "__main__":
    main()
