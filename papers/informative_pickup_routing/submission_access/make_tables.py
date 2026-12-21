"""Tables, figures and in-text numbers of the IEEE Access manuscript, from the result CSVs of manuscript_results/seq/.

Run from this directory with the project venv:  python make_tables.py
Outputs: tables/*.tex, numbers.tex, fig_gaps.pdf, fig_contrast.pdf.  Never edit those files by hand.

All shares are pooled ratios sum(numerator) / sum(V_DP) over the solved instances of a setting, in percent.
Intervals: day-cluster bootstrap (10,000 resamples of LaDe calendar dates pooled over cities, seed 0), the same
estimator as the study runners (run_seq_s1.bootstrap_shares).
"""
from __future__ import annotations

import csv
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from run_seq_s1 import bootstrap_shares  # noqa: E402

RES = HERE.parent / "manuscript_results" / "seq"
TAB = HERE / "tables"
TAB.mkdir(exist_ok=True)
NUMS = []
VALUES = ("V_PI", "V_DP", "V_FIX", "V_FV", "V_EDD", "V_OL", "P2", "P3", "P4", "P5", "P5o", "P4e")
CITY = {"jl": "Jilin", "yt": "Yantai", "sh": "Shanghai", "hz": "Hangzhou", "cq": "Chongqing"}


def load(name):
    with open(RES / name, newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k in VALUES:
            if k in r and r[k] != "":
                r[k] = float(r[k])
    return rows


def ikey(r):
    return (r["city"], r["region"], r["day"], str(r["hour"]), r["courier"])


def pct(res, d=2):
    lo, hi, p, _ = res
    return f"{100 * p:.{d}f}", f"{100 * lo:.{d}f}", f"{100 * hi:.{d}f}"


def cell(res, d=2, ci=True):
    p, lo, hi = pct(res, d)
    return f"{p} [{lo}, {hi}]" if ci else p


def num(name, value):
    NUMS.append(f"\\newcommand{{\\{name}}}{{{value}}}")


def shares(rows, spec):
    den = lambda r: r["V_DP"]
    return bootstrap_shares(rows, {k: ((lambda a, b: (lambda r: r[a] - r[b]))(a, b), den) for k, (a, b) in spec.items()})


def write(name, text):
    (TAB / name).write_text(text + "\\bottomrule\n")


# ---------------------------------------------------------------- G2 (LaDe, exact DP)
g2 = load("g2_instances.csv")
for _k in (1, 2, 3):
    num("GTwoAreas" + "ABC"[_k - 1], str(sum(int(r["n_areas"]) == _k for r in g2)))
spec_g2 = {"fix": ("V_FIX", "V_DP"), "pi": ("V_DP", "V_PI"), "fv": ("V_FV", "V_DP"), "edd": ("V_EDD", "V_DP")}
lines = []
for c in ("jl", "yt", "sh", "hz", "cq", None):
    rows = [r for r in g2 if c is None or r["city"] == c]
    s = shares(rows, spec_g2)
    name = CITY[c] if c else "\\textbf{Pooled}"
    lines.append(f"{name} & {len(rows)} & {np.mean([r['V_DP'] for r in rows]):.3f} & "
                 + " & ".join(cell(s[k]) for k in ("fix", "pi", "fv", "edd")) + r" \\")
    if c is None:
        num("GTwoN", f"{len(rows):,}".replace(",", "{,}"))
        num("GTwoMeanDP", f"{np.mean([r['V_DP'] for r in rows]):.3f}")
        for k, m in (("fix", "GTwoFix"), ("pi", "GTwoPI"), ("fv", "GTwoFV"), ("edd", "GTwoEDD")):
            p, lo, hi = pct(s[k], 2)
            num(m, p); num(m + "Lo", lo); num(m + "Hi", hi)
write("tab_g2.tex", "\n".join(lines) + "\n")

# ---------------------------------------------------------------- S1 (LaDe, fee x stretch)
s1 = load("s1_instances.csv")
for r in s1:
    r["first_handoff"] = float(r["first_handoff"]) if r["first_handoff"] not in ("", "None") else 0.0
lines = []
s1_ol, s1_fix = [], []
for fee in ("8.0", "1.0", "0.25"):
    for lam in ("1.0", "4.0", "16.0"):
        rows = [r for r in s1 if r["fee"] == fee and r["lam"] == lam]
        s = shares(rows, {"ol": ("V_OL", "V_DP"), "fix": ("V_FIX", "V_DP"), "pi": ("V_DP", "V_PI")})
        ho = 100 * np.mean([r["first_handoff"] for r in rows])
        lines.append(f"{float(fee):g} & {float(lam):g} & {len(rows)} & " + " & ".join(cell(s[k]) for k in ("ol", "fix", "pi"))
                     + f" & {ho:.1f}" + r" \\")
        s1_ol.append(s["ol"][2]); s1_fix.append(s["fix"][2])
        if fee == "8.0" and lam == "1.0":
            p, lo, hi = pct(s["ol"]); num("SOneOL", p); num("SOneOLLo", lo); num("SOneOLHi", hi)
            p, lo, hi = pct(s["pi"]); num("SOnePI", p)
        if fee == "0.25" and lam == "16.0":
            p, lo, hi = pct(s["ol"]); num("SOneOLmax", p); num("SOneOLmaxLo", lo); num("SOneOLmaxHi", hi)
            p, lo, hi = pct(s["pi"]); num("SOnePImax", p)
            num("SOneHOmax", f"{ho:.1f}")
num("SOneFixMax", f"{100 * max(s1_fix):.2f}")
write("tab_s1.tex", "\n".join(lines) + "\n")
# ---------------------------------------------------------------- S2 / S2b (semi-synthetic, policies)
b_rows = load("s2b_instances.csv")
with open(RES / "s2b_skipped.csv", newline="") as f:
    b_skip = list(csv.DictReader(f))
sample = {ikey(r) for r in b_rows} | {ikey(r) for r in b_skip}
s2 = [r for r in load("s2_instances.csv") if ikey(r) in sample]
with open(RES / "s2_skipped.csv", newline="") as f:
    s2_skip = [r for r in csv.DictReader(f) if ikey(r) in sample]
num("STwoSample", str(len(sample)))
num("STwoSolved", f"{len(s2):,}".replace(",", "{,}"))
num("STwoSkipped", str(len(s2_skip)))
num("STwoBSolved", f"{len(b_rows):,}".replace(",", "{,}"))
num("STwoBSkipped", str(len(b_skip)))

SPEC = {"ol": ("V_OL", "V_DP"), "pi": ("V_DP", "V_PI"), "fix": ("V_FIX", "V_DP"),
        "p2": ("P2", "V_DP"), "p3": ("P3", "V_DP"), "p4": ("P4", "V_DP"), "p5": ("P5", "V_DP"), "fv": ("V_FV", "V_DP"),
        "p25": ("P2", "P5"), "p45": ("P4", "P5")}


def study(rows, factors):
    groups = defaultdict(list)
    for r in rows:
        groups[tuple(r[f] for f in factors)].append(r)
    out = {}
    for k in sorted(groups, key=lambda t: tuple(-float(x) if i == 2 else float(x) for i, x in enumerate(t))):
        out[k] = (len(groups[k]), shares(groups[k], SPEC))
    return out


def ftab(stats, first_label, only_q=None, show_q=False):
    lines = []
    for k, (n, s) in stats.items():
        a, rho, fee, q = k
        if only_q is not None and q != only_q:
            continue
        head = f"{float(a):g} & {float(rho):g} & {float(fee):g}" + (f" & {float(q):g}" if show_q else "")
        lines.append(head + f" & {n} & " + " & ".join(cell(s[x], 2, ci=False) for x in ("ol", "pi", "p4", "p5", "p2"))
                     + f" & {cell(s['p25'])} & {cell(s['p45'], 2, ci=False)}" + r" \\")
    return "\n".join(lines) + "\n"


st2 = study(s2, ("c", "rho", "fee", "q"))
st2b = study(b_rows, ("c", "rho", "fee", "q"))
write("tab_s2.tex", ftab(st2, "c", only_q="0.5"))
write("tab_s2b.tex", ftab(st2b, "CV", only_q="0.5"))
write("tab_s2_full.tex", ftab(st2, "c", show_q=True))
write("tab_s2b_full.tex", ftab(st2b, "CV", show_q=True))


def rng(stats, key, scale=100, d=2):
    v = [s[key][2] for _, s in stats.values()]
    return f"{scale * min(v):.{d}f}", f"{scale * max(v):.{d}f}"


for tag, st in (("STwo", st2), ("STwoB", st2b)):
    for key, m in (("p25", "PtwoFive"), ("p45", "PfourFive"), ("ol", "OL"), ("pi", "PI"), ("p4", "Pfour"),
                   ("p5", "Pfive"), ("p2", "Ptwo"), ("p3", "Pthree"), ("fv", "FV"), ("fix", "Fix")):
        lo, hi = rng(st, key)
        num(f"{tag}{m}Min", lo); num(f"{tag}{m}Max", hi)
    if tag == "STwoB":  # q does not change the capacity under the spike law: count distinct settings (q = 0.5)
        st = {k: v for k, v in st.items() if k[3] == "0.5"}
    n_sig = sum(1 for _, s in st.values() if s["p25"][2] > 0.01 and s["p25"][0] > 0)
    n_pos = sum(1 for _, s in st.values() if s["p25"][0] > 0)
    num(f"{tag}Settings", str(len(st))); num(f"{tag}Sig", str(n_sig)); num(f"{tag}LoPos", str(n_pos))
    num(f"{tag}PfourBeats", str(sum(1 for _, s in st.values() if s["p45"][1] < 0)))
lade = st2b[("4.82", "0.17", "8.0", "0.5")][1]
for key, m in (("p25", "LadePtwoFive"), ("p45", "LadePfourFive"), ("ol", "LadeOL"), ("pi", "LadePI"),
               ("p4", "LadePfour"), ("p5", "LadePfive")):
    p, lo, hi = pct(lade[key]); num(m, p); num(m + "Lo", lo); num(m + "Hi", hi)
share_gap = defaultdict(list)
for r in b_rows:
    if (r["c"], r["rho"], r["fee"], r["q"]) == ("4.82", "0.17", "8.0", "0.5"):
        share_gap["pi"].append(r["V_DP"] - r["V_PI"] > 0.01 * r["V_DP"])
num("LadePIInst", f"{100 * np.mean(share_gap['pi']):.1f}")

# per-instance view of the order-adaptive gap V_FIX - V_DP
for tag, rows in (("GTwo", g2), ("STwo", s2), ("STwoB", [r for r in b_rows if r["q"] == "0.5"])):
    pos = [r for r in rows if r["V_FIX"] - r["V_DP"] > 1e-9]
    num(f"{tag}FixPosShare", f"{100 * len(pos) / len(rows):.1f}")
    num(f"{tag}FixInstMax", f"{100 * max((r['V_FIX'] - r['V_DP']) / r['V_DP'] for r in rows):.1f}")
# E4 q identity check: capacities equal for q = 0.5 and 0.8 on every instance and setting
capq = defaultdict(dict)
for r in b_rows:
    capq[(r["c"], r["rho"], r["fee"]) + ikey(r)][r["q"]] = r["capacity"]
num("STwoBqSame", "yes" if all(len(v) < 2 or v["0.5"] == v["0.8"] for v in capq.values()) else "no")
s1max_hi = max(shares([r for r in s1 if r["fee"] == f and r["lam"] == l], {"fix": ("V_FIX", "V_DP")})["fix"][1]
               for f in ("8.0", "1.0", "0.25") for l in ("1.0", "4.0", "16.0"))
num("SOneFixHiMax", f"{100 * s1max_hi:.2f}")
g2_city_hi = max(shares([r for r in g2 if r["city"] == c], {"fix": ("V_FIX", "V_DP")})["fix"][1]
                 for c in ("jl", "yt", "sh", "hz", "cq"))
num("GTwoFixCityHi", f"{100 * g2_city_hi:.2f}")

# ---------------------------------------------------------------- S2c = E5 (base order x treatment of uncertainty)
SPEC_C = {"p5": ("P5", "V_DP"), "p5o": ("P5o", "V_DP"), "p4e": ("P4e", "V_DP"), "p4": ("P4", "V_DP"),
          "ord_dist": ("P5", "P5o"), "ord_mean": ("P4e", "P4"), "unc_edd": ("P4e", "P5"), "unc_opt": ("P4", "P5o")}
C_COLS = ("p5", "p5o", "p4e", "p4", "ord_dist", "ord_mean", "unc_edd", "unc_opt")
C_NAME = {"p5": "Pfive", "p5o": "Pfiveo", "p4e": "Pfoure", "p4": "Pfour", "ord_dist": "OrdDist",
          "ord_mean": "OrdMean", "unc_edd": "UncEdd", "unc_opt": "UncOpt"}
c_laws = (("STwoC", "s2c_s2_instances.csv", "s2c_s2_skipped.csv", "c"),
          ("STwoBC", "s2c_instances.csv", "s2c_skipped.csv", "CV"))
c_stats, c_rows_all = {}, {}
for tag, f_ok, f_skip, _ in c_laws:
    rows = load(f_ok)
    with open(RES / f_skip, newline="") as f:
        skip = list(csv.DictReader(f))
    num(f"{tag}Solved", f"{len(rows):,}".replace(",", "{,}")); num(f"{tag}Skipped", str(len(skip)))
    groups = defaultdict(list)
    for r in rows:
        groups[(r["c"], r["rho"], r["fee"], r["q"])].append(r)
    keys = sorted(groups, key=lambda t: tuple(-float(x) if i == 2 else float(x) for i, x in enumerate(t)))
    c_stats[tag] = {k: (len(groups[k]), shares(groups[k], SPEC_C)) for k in keys}
    c_rows_all[tag] = rows
    num(f"{tag}Settings", str(len(keys)))
    for key in C_COLS:
        v = [s[key][2] for _, s in c_stats[tag].values()]
        num(f"{tag}{C_NAME[key]}Min", f"{100 * min(v):.2f}")
        num(f"{tag}{C_NAME[key]}Max", f"{100 * max(v):.2f}")
    # P5o: per-tour view (it is the closest rule to the optimum)
    pos = [r for r in rows if r["P5o"] - r["V_DP"] > 1e-9]
    num(f"{tag}PfiveoPos", str(len(pos)))
    num(f"{tag}PfiveoInstMax", f"{100 * max((r['P5o'] - r['V_DP']) / r['V_DP'] for r in rows):.2f}")
    num(f"{tag}PfiveoMaxFine", f"{100 * max(s['p5o'][2] for _, s in c_stats[tag].values()):.3f}")
    # share of the P5 gap explained by the base order (distribution base), pooled over settings
    num(f"{tag}OrdShareMin", f"{100 * min(s['ord_dist'][2] / s['p5'][2] for _, s in c_stats[tag].values()):.0f}")
    # uncertainty effect with the optimised order: settings with interval above zero
    num(f"{tag}UncOptPos", str(sum(1 for _, s in c_stats[tag].values() if s["unc_opt"][0] > 0)))
    num(f"{tag}UncEddPos", str(sum(1 for _, s in c_stats[tag].values() if s["unc_edd"][0] > 0)))
    num(f"{tag}UncEddNeg", str(sum(1 for _, s in c_stats[tag].values() if s["unc_edd"][1] < 0)))
# reproduction of V_DP, P4, P5 against the E3/E4 checkpoints
ref = {}
for r in s2 + b_rows:
    if r["q"] == "0.5":
        ref[(r["c"], r["rho"], r["fee"], r["q"]) + ikey(r)] = r
c_repro = 0.0
c_viol = 0
p4_worse = p4e_worse = 0
for rows in c_rows_all.values():
    for r in rows:
        k = (r["c"], r["rho"], r["fee"], r["q"]) + ikey(r)
        if k in ref:
            c_repro = max(c_repro, *(abs(r[x] - ref[k][x]) for x in ("V_DP", "P4", "P5")))
        c_viol += sum(r["V_DP"] > r[x] + 1e-9 for x in ("P4", "P5", "P5o", "P4e"))
        if k in ref:  # Proposition (rollout): P5o <= V_FIX <= P3 and P5 <= P3 must hold; P4, P4e need not
            b = ref[k]
            c_viol += (r["P5o"] > b["V_FIX"] + 1e-9) + (b["V_FIX"] > b["P3"] + 1e-9) + (r["P5"] > b["P3"] + 1e-9)
            p4_worse += r["P4"] > b["P3"] + 1e-9
            p4e_worse += r["P4e"] > b["P3"] + 1e-9
tot_ok = sum(len(v) for v in c_rows_all.values())
tot_skip = sum(len(list(csv.DictReader(open(RES / f, newline="")))) for _, _, f, _ in c_laws)
num("STwoCAllSolved", f"{tot_ok:,}".replace(",", "{,}")); num("STwoCAllSkipped", str(tot_skip))
num("STwoCAllSettings", str(sum(len(v) for v in c_stats.values())))
import math
allst = [st for v in c_stats.values() for _, st in v.values()]
num("STwoCPfiveoAllMax", f"{math.ceil(1000 * 100 * max(st['p5o'][2] for st in allst)) / 1000:.3f}")
num("STwoCUncAbsMax", f"{100 * max(abs(st[k][2]) for st in allst for k in ('unc_edd', 'unc_opt')):.2f}")
num("STwoCOrdShareAllMin", f"{math.floor(1000 * min(st['ord_dist'][2] / st['p5'][2] for st in allst)) / 10:.1f}")
all_rows = [r for v in c_rows_all.values() for r in v]
num("STwoCPfiveoPosAll", str(sum(1 for r in all_rows if r["P5o"] - r["V_DP"] > 1e-9)))
num("STwoCPfiveoPosTours", str(len({ikey(r) for r in all_rows if r["P5o"] - r["V_DP"] > 1e-9})))
num("STwoCPfiveoInstAllMax", f"{100 * max((r['P5o'] - r['V_DP']) / r['V_DP'] for r in all_rows):.2f}")
num("STwoCRepro", "0" if c_repro == 0 else f"{c_repro:.1e}")
num("STwoCViolations", str(c_viol))
num("PfourWorseThree", str(p4_worse)); num("PfoureWorseThree", str(p4e_worse))
lade_c = c_stats["STwoBC"][("4.82", "0.17", "8.0", "0.5")][1]
for key in C_COLS:
    p, lo, hi = pct(lade_c[key]); m = "LadeC" + C_NAME[key]
    num(m, p); num(m + "Lo", lo); num(m + "Hi", hi)


def ctab(stats):
    lines = []
    for k, (n, s) in stats.items():
        a, rho, fee, _ = k
        lines.append(f"{float(a):g} & {float(rho):g} & {float(fee):g} & {n} & "
                     + " & ".join(cell(s[x], 3 if x == "p5o" else 2, ci=False) for x in ("p5", "p5o", "p4e", "p4"))
                     + " & " + " & ".join(cell(s[x], 2, ci=False) for x in ("ord_dist", "ord_mean", "unc_edd", "unc_opt"))
                     + r" \\")
    return "\n".join(lines) + "\n"


write("tab_s2c_s2_full.tex", ctab(c_stats["STwoC"]))
write("tab_s2c_full.tex", ctab(c_stats["STwoBC"]))
summ = []
for tag, label in (("STwoC", "E3 law"), ("STwoBC", "E4 law")):
    vals = [[s[x][2] for _, s in c_stats[tag].values()] for x in C_COLS]
    summ.append(f"{label} ({len(c_stats[tag])}) & " + " & ".join(
        f"{100 * min(v):.{3 if x == 'p5o' else 2}f}--{100 * max(v):.{3 if x == 'p5o' else 2}f}" for x, v in zip(C_COLS, vals))
        + r" \\")
summ.append(r"LaDe point & " + " & ".join(cell(lade_c[x]) if x in ("ord_dist", "unc_opt") else cell(lade_c[x], 3 if x == "p5o" else 2, ci=False)
                                         for x in C_COLS) + r" \\")
write("tab_s2c.tex", "\n".join(summ) + "\n")

# ---------------------------------------------------------------- S3 = E6 (cost of ignoring cross-area dependence)
S3_FLOATS = ("V_DP", "V_Q", "V_IND", "TV", "chi2", "chi2_closed", "osc_D", "bound", "sum_P", "sum_Q")


def load_s3(name):
    with open(RES / name, newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k in S3_FLOATS:
            r[k] = float(r[k]) if r.get(k, "") not in ("", "nan") else float("nan")
    return rows


SPEC_S3 = {"gap": (lambda r: r["V_IND"] - r["V_DP"], lambda r: r["V_DP"]),
           "bound": (lambda r: r["bound"], lambda r: r["V_DP"])}
s3_laws = (("SThreeL", "s3_lade_instances.csv", "s3_lade_skipped.csv"),
           ("SThreeC", "s3_s2_instances.csv", "s3_s2_skipped.csv"),
           ("SThreeB", "s3_s2b_instances.csv", "s3_s2b_skipped.csv"))
s3_stats, s3_viol, s3_n = {}, 0, {}
for tag, f_ok, f_skip in s3_laws:
    rows = load_s3(f_ok)
    with open(RES / f_skip, newline="") as f:
        skip = list(csv.DictReader(f))
    num(f"{tag}Solved", f"{len(rows):,}".replace(",", "{,}")); num(f"{tag}Skipped", str(len(skip)))
    groups = defaultdict(list)
    for r in rows:
        groups[(r["c"], r["rho"], r["fee"], r["q"])].append(r)
        s3_viol += (r["V_IND"] < r["V_DP"] - 1e-9) + (r["V_IND"] - r["V_DP"] > r["bound"] + 1e-9)
        s3_viol += (abs(r["sum_P"] - r["V_DP"]) > 1e-9) + (abs(r["sum_Q"] - r["V_Q"]) > 1e-9)
        s3_viol += r["TV"] > 0.5 * math.sqrt(r["chi2"]) + 1e-12
        if not math.isnan(r["chi2_closed"]):
            s3_viol += abs(r["chi2"] - r["chi2_closed"]) > 1e-9
    s3_stats[tag] = {}
    for k, g in groups.items():
        st = bootstrap_shares(g, SPEC_S3)
        st["tv"] = float(np.mean([r["TV"] for r in g]))
        st["pos"] = float(np.mean([r["V_IND"] - r["V_DP"] > 1e-9 for r in g]))
        st["n"] = len(g)
        s3_stats[tag][k] = st
    s3_n[tag] = len(groups)
num("SThreeViolations", str(s3_viol))
s3_ok = s3_skip = 0
for _, f_ok, f_skip in s3_laws:
    s3_ok += len(list(csv.DictReader(open(RES / f_ok, newline=""))))
    s3_skip += len(list(csv.DictReader(open(RES / f_skip, newline=""))))
num("SThreeSolvedAll", f"{s3_ok:,}".replace(",", "{,}")); num("SThreeSkippedAll", str(s3_skip))
num("SThreeSettings", str(sum(s3_n.values())))
lade3 = next(iter(s3_stats["SThreeL"].values()))
for key, m in (("gap", "Gap"), ("bound", "Bound")):
    p, lo, hi = pct(lade3[key], 3)
    num(f"SThreeL{m}", p); num(f"SThreeL{m}Lo", lo); num(f"SThreeL{m}Hi", hi)
num("SThreeLTV", f"{lade3['tv']:.3f}")
num("SThreeLPos", f"{100 * lade3['pos']:.0f}")
num("SThreeLRatio", f"{lade3['bound'][2] / lade3['gap'][2]:.0f}")
ladeb3 = s3_stats["SThreeB"][("4.82", "0.17", "8.0", "0.5")]
for key, m in (("gap", "Gap"), ("bound", "Bound")):
    p, lo, hi = pct(ladeb3[key], 3)
    num(f"SThreeP{m}", p); num(f"SThreeP{m}Lo", lo); num(f"SThreeP{m}Hi", hi)
num("SThreePTV", f"{ladeb3['tv']:.4f}")
gmax = max(st["gap"][2] for v in s3_stats.values() for st in v.values())
num("SThreeGapMax", f"{100 * gmax:.2f}")
zero_rho = max(abs(st["gap"][2]) for t in ("SThreeC", "SThreeB") for k, st in s3_stats[t].items() if float(k[1]) == 0)
num("SThreeZeroRho", "0" if zero_rho < 1e-12 else f"{100 * zero_rho:.1e}")
s3_lines = [r"LaDe & -- & 1 & " + f"{lade3['n']} & {cell(lade3['gap'], 3)} & {cell(lade3['bound'], 2, ci=False)} & "
            f"{lade3['tv']:.3f} & {100 * lade3['pos']:.0f}" + r" \\"]
for tag, label in (("SThreeC", "E3"), ("SThreeB", "E4")):
    rhos = sorted({k[1] for k in s3_stats[tag]}, key=float)
    for rho in rhos:
        if float(rho) == 0:
            continue
        sts = [st for k, st in s3_stats[tag].items() if k[1] == rho]
        g = [st["gap"][2] for st in sts]; b = [st["bound"][2] for st in sts]
        pos = [st["pos"] for st in sts]; n = [st["n"] for st in sts]
        s3_lines.append(f"{label} & {float(rho):g} & {len(sts)} & {min(n)}--{max(n)} & "
                        f"{100 * min(g):.3f}--{100 * max(g):.3f} & {100 * min(b):.2f}--{100 * max(b):.2f} & "
                        f"{np.mean([st['tv'] for st in sts]):.3f} & {100 * min(pos):.0f}--{100 * max(pos):.0f}" + r" \\")
s3_lines.append(r"E4, LaDe pt & 0.17 & 1 & " + f"{ladeb3['n']} & {cell(ladeb3['gap'], 3)} & {cell(ladeb3['bound'], 2, ci=False)} & "
                f"{ladeb3['tv']:.3f} & {100 * ladeb3['pos']:.0f}" + r" \\")
write("tab_s3.tex", "\n".join(s3_lines) + "\n")

# ---------------------------------------------------------------- S4 = E7 (information-relaxation certificates)
S4_FLOATS = ("U_EDD", "U_o", "LB_R", "LB_E", "LB_R0", "LB_E0", "LB", "cert", "seconds")


def load_s4(name):
    p = RES / name
    if not p.exists():
        return None
    with open(p, newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k in S4_FLOATS:
            r[k] = float(r[k])
        r["n_tasks"] = int(r["n_tasks"])
    return rows


s1_ref = {}
for r in csv.DictReader(open(RES / "s1_instances.csv", newline="")):
    if float(r["fee"]) == 8 and float(r["lam"]) == 1:
        s1_ref[ikey(r)] = {k: float(r[k]) for k in ("V_DP", "V_FIX", "V_PI")}
s4v = load_s4("s4_validation_instances.csv")
s4v_skip = list(csv.DictReader(open(RES / "s4_validation_skipped.csv", newline="")))
for r in s4v:
    r.update(s1_ref[ikey(r)])
num("SFourVSolved", str(len(s4v))); num("SFourVSkipped", str(len(s4v_skip)))
SPEC_S4 = {"tight": (lambda r: r["V_DP"] - r["LB"], lambda r: r["V_DP"]),
           "tightR": (lambda r: r["V_DP"] - r["LB_R"], lambda r: r["V_DP"]),
           "cert": (lambda r: r["cert"], lambda r: r["LB"]),
           "fixgap": (lambda r: r["V_FIX"] - r["V_DP"], lambda r: r["V_DP"])}
s4st = bootstrap_shares(s4v, SPEC_S4)
for key, m, d in (("tight", "Tight", 3), ("tightR", "TightR", 2), ("cert", "Cert", 3), ("fixgap", "FixGap", 3)):
    p, lo, hi = pct(s4st[key], d)
    num(f"SFourV{m}", p); num(f"SFourV{m}Lo", lo); num(f"SFourV{m}Hi", hi)
per = [(r["V_DP"] - r["LB"]) / r["V_DP"] for r in s4v]
num("SFourVTightMax", f"{100 * max(per):.2f}")
num("SFourVWithin", str(sum(r["cert"] <= 0.01 * r["LB"] for r in s4v)))
num("SFourVEgtR", str(sum(r["LB_E"] > r["LB_R"] + 1e-9 for r in s4v)))
num("SFourVRgtE", str(sum(r["LB_R"] > r["LB_E"] + 1e-9 for r in s4v)))
num("SFourVUfix", str(sum(abs(r["U_o"] - r["V_FIX"]) <= 1e-9 for r in s4v)))
num("SFourVZeroBetter", str(sum(max(r["LB_R0"], r["LB_E0"]) > r["LB"] + 1e-9 for r in s4v)))
num("SFourVPiDiff", f"{max(abs(r['LB_R0'] - r['V_PI']) for r in s4v):.0e}")
num("SFourVSecMean", f"{np.mean([r['seconds'] for r in s4v]):.1f}")
num("SFourVSecMax", f"{max(r['seconds'] for r in s4v):.0f}")
s4viol = sum((r["LB"] > r["V_DP"] + 1e-9) + (r["LB_R"] > r["U_o"] + 1e-9) + (r["LB_E"] > r["U_o"] + 1e-9)
             + (r["U_o"] < r["V_FIX"] - 1e-9) + (abs(r["LB_R0"] - r["V_PI"]) > 1e-9) for r in s4v)
num("SFourVViolations", str(s4viol))
s4_lines = []
for n in sorted({r["n_tasks"] for r in s4v}):
    g = [r for r in s4v if r["n_tasks"] == n]
    st = bootstrap_shares(g, SPEC_S4)
    s4_lines.append(f"{n} & {len(g)} & {cell(st['tight'], 3)} & {cell(st['cert'], 3)} & "
                    f"{sum(r['cert'] <= 0.01 * r['LB'] for r in g)} & {sum(r['LB_E'] > r['LB_R'] + 1e-9 for r in g)} & "
                    f"{np.mean([r['seconds'] for r in g]):.1f} & {max(r['seconds'] for r in g):.0f}" + r" \\")
# long tours (7 tasks, 10 per city, 12 GB per worker); pilot of 10 tours before it
s4p = load_s4("s4_long_pilot_n77_instances.csv")
num("SFourPSolved", str(len(s4p)))
num("SFourPTried", str(len(s4p) + len(list(csv.DictReader(open(RES / "s4_long_pilot_n77_skipped.csv", newline=""))))))
s4l = load_s4("s4_long_n77_instances.csv")
s4l_skip = list(csv.DictReader(open(RES / "s4_long_n77_skipped.csv", newline="")))
if s4l is not None:
    num("SFourLSolved", str(len(s4l))); num("SFourLSkipped", str(len(s4l_skip))); num("SFourLTried", str(len(s4l) + len(s4l_skip)))
    if s4l:
        st = bootstrap_shares(s4l, {"cert": SPEC_S4["cert"]})
        p, lo, hi = pct(st["cert"], 3)
        num("SFourLCert", p); num("SFourLCertLo", lo); num("SFourLCertHi", hi)
        num("SFourLWithin", str(sum(r["cert"] <= 0.01 * r["LB"] for r in s4l)))
        num("SFourLZero", str(sum(r["cert"] <= 1e-9 * r["LB"] for r in s4l)))
        num("SFourLEgtR", str(sum(r["LB_E"] > r["LB_R"] + 1e-9 for r in s4l)))
        pe, _, _ = pct(bootstrap_shares(s4l, {"e": (lambda r: r["U_EDD"] - r["U_o"], lambda r: r["U_o"])})["e"], 1)
        num("SFourLEdd", pe)
        g2ref = {ikey(r): r for r in g2}
        ov = [{**r, "V_DP": g2ref[ikey(r)]["V_DP"], "V_FIX": g2ref[ikey(r)]["V_FIX"]} for r in s4l if ikey(r) in g2ref]
        num("SFourLOverlap", str(len(ov)))
        sto = bootstrap_shares(ov, SPEC_S4)
        for key, m in (("tight", "Tight"), ("fixgap", "FixGap"), ("cert", "CertOv")):
            p_, lo_, hi_ = pct(sto[key], 3)
            num(f"SFourL{m}", p_); num(f"SFourL{m}Lo", lo_); num(f"SFourL{m}Hi", hi_)
        num("SFourLOver", str(sum(r["cert"] > 0.01 * r["LB"] for r in s4l)))
        num("SFourLZeroBetter", str(sum(max(r["LB_R0"], r["LB_E0"]) > r["LB"] + 1e-9 for r in s4l)))
        num("SFourLOverZero", str(sum(r["U_o"] - max(r["LB"], r["LB_R0"], r["LB_E0"]) > 0.01 * max(r["LB"], r["LB_R0"], r["LB_E0"]) for r in s4l)))
        num("SFourLViol", str(sum(r["LB"] > r["V_DP"] + 1e-9 or r["U_o"] < r["V_FIX"] - 1e-9 for r in ov)))
        num("SFourLCertMax", f"{100 * max(r['cert'] / r['LB'] for r in s4l):.2f}")
        num("SFourLSecMean", f"{np.mean([r['seconds'] for r in s4l]):.0f}")
        num("SFourLSecMax", f"{max(r['seconds'] for r in s4l):.0f}")
        s4_lines.append(r"\midrule" "\n" f"7 & {len(s4l)} & -- & {cell(st['cert'], 3)} & {sum(r['cert'] <= 0.01 * r['LB'] for r in s4l)} & "
                        f"{sum(r['LB_E'] > r['LB_R'] + 1e-9 for r in s4l)} & "
                        f"{np.mean([r['seconds'] for r in s4l]):.0f} & {max(r['seconds'] for r in s4l):.0f}" + r" \\")
for tag, f in (("SFourLMemGB", "s4_long_n77_rss.log"), ("SFourPMemGB", "s4_long_n77_pilot_rss.log")):
    vals = [int(l.split()[1]) for l in (RES / f).read_text().split("\n") if len(l.split()) == 2]
    num(tag, f"{max(vals) / 2 ** 20:.1f}")
write("tab_s4.tex", "\n".join(s4_lines).replace("[-0.000", "[0.000") + "\n")

# violations of the orderings, all studies
viol = 0
for rows in (s2, b_rows):
    for r in rows:
        for lo, hi in (("V_PI", "V_DP"), ("V_DP", "V_FIX"), ("V_DP", "V_OL"), ("V_DP", "P2"), ("V_DP", "P3"),
                       ("V_DP", "P4"), ("V_DP", "P5"), ("V_FIX", "P3")):
            viol += r[lo] > r[hi] + 1e-9
num("STwoViolations", str(viol))

(HERE / "numbers.tex").write_text("% generated by make_tables.py; do not edit\n" + "\n".join(NUMS) + "\n")

# ---------------------------------------------------------------- figures
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
labels = [("p4", "P4 CE look-ahead"), ("p2", "P2 prior rollout"), ("p5", "P5 posterior rollout"),
          ("p3", "P3 EDD recourse"), ("fv", "First-visit model"), ("ol", "Open-loop plan")]
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6), sharey=True)
for ax, (title, st) in zip(axes, (("E3: three-level law (54 settings)", st2), ("E4: spike law (48 grid points)", st2b))):
    for i, (k, lab) in enumerate(labels):
        v = np.array([100 * s[k][2] for _, s in st.values()])
        jit = np.linspace(-0.25, 0.25, len(v))
        ax.scatter(v, i + jit, s=6, color="#3b6ea5" if k != "p4" else "#c8553d", alpha=0.75, linewidths=0)
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels([l for _, l in labels])
    ax.axvline(0, color="0.3", lw=0.6)
    ax.set_xscale("symlog", linthresh=1)
    ax.set_xlabel("Expected cost above the optimal policy (% of $V_{DP}$)")
    ax.set_title(title, fontsize=8)
    ax.invert_yaxis()
fig.tight_layout()
fig.savefig(HERE / "fig_gaps.pdf")

fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.4), sharey=True)
for ax, (title, st) in zip(axes, (("E3", st2), ("E4", st2b))):
    items = sorted(st.values(), key=lambda t: t[1]["p25"][2])
    x = np.arange(len(items))
    p = np.array([100 * s["p25"][2] for _, s in items])
    lo = np.array([100 * s["p25"][0] for _, s in items])
    hi = np.array([100 * s["p25"][1] for _, s in items])
    ax.errorbar(x, p, yerr=[p - lo, hi - p], fmt="o", ms=2, lw=0.6, color="#3b6ea5", label="P2 $-$ P5")
    q = np.array([100 * s["p45"][2] for _, s in items])
    ax.plot(x, q, "s", ms=2, color="#c8553d", label="P4 $-$ P5")
    ax.axhline(1, color="0.4", ls="--", lw=0.6)
    ax.axhline(0, color="0.3", lw=0.6)
    ax.set_xlabel("Settings, sorted by P2 $-$ P5")
    ax.set_title(title, fontsize=8)
axes[0].set_ylabel("Contrast (% of $V_{DP}$)")
axes[1].legend(frameon=False, loc="lower right")
fig.tight_layout()
fig.savefig(HERE / "fig_contrast.pdf")
print("ok", len(NUMS), "numbers")
