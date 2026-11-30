"""Experiment C tables, figure and in-text numbers, called from make_tables.main.

Inputs:  code/results/expC/*.test_c.csv                (experiment C, test_c stream)
         code/results/expC/analysis_test_c/*.csv       (analysis_c output)
Outputs: tables/expc.tex, tables/worlds.tex, figures/share.pdf, and macros appended to
         numbers.tex (returned as a string).
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from make_tables import CODE, FIG, TAB, N_STAR, A, ci, f2, macro, pfmt, sec, table, write

RES_C = CODE / "results" / "expC"
AC = RES_C / "analysis_test_c"
DELTA_Q1 = 0.25
WORLDS = ("W0", "W3", "W6", "W9", "WS")
BRANCH_C = {"better": "better", "worse": "worse", "equivalent": "equivalent",
            "inconclusive": "inconclusive", "descriptive": "--"}


def stage_name(stage: str) -> str:
    """c_boost_F1_w6 -> BOOST-F1; c_cdp_w6 -> CDP; c_ladder_w6 -> BATON."""
    parts = stage.split("_")
    arm = parts[1]
    names = {"boost": r"\textsc{Boost}", "rlsm": r"\textsc{Rlsm}", "cdp": "CDP",
             "ladder": r"\textsc{Baton}", "full": r"\textsc{Full}", "dos": r"\textsc{Dos}"}
    if arm not in names:
        raise ValueError(f"unknown stage {stage}")
    return names[arm] + (f"-{parts[2]}" if arm in ("boost", "rlsm") else "")


def load_w6() -> pd.DataFrame:
    """BATON (ladder), FULL and CDP rows of W6 on test_c, for contrasts with A's code."""
    frames = [pd.read_csv(RES_C / f"{s}.test_c.csv")
              for s in ("c_ladder_w6", "c_full_w6", "c_cdp_w6", "c_dos_w6")]
    return pd.concat(frames, ignore_index=True)


def t_expc() -> pd.DataFrame:
    fam = pd.read_csv(AC / "family.csv")
    rows = []
    for r in fam.itertuples():
        fam_row = r.role == "family"
        holm = ci(r.holm_lo, r.holm_hi) if fam_row else "--"
        p = pfmt(r.p_holm) if fam_row else pfmt(r.p_raw)
        delta = f"{r.margin:.2f}"
        rows.append(f"{r.id} & {stage_name(r.a)} & {stage_name(r.b)} & {delta} & "
                    f"{f2(r.mean)} & {ci(r.ci95_lo, r.ci95_hi)} & {holm} & "
                    f"{ci(r.ci90_lo, r.ci90_hi)} & {r.n_better}/{r.n} & {p} & "
                    f"{BRANCH_C[r.classification]}")
    write(TAB / "expc.tex", table(
        "lllrllllrll", "id & $a$ & $b$ & $\\delta$ & $\\bar\\Delta$ (\\%) & CI95 & Holm CI & "
        "CI90 & $a$ better & $p$ & class", rows))
    return fam


def _cell(sub: pd.DataFrame, world: str) -> str:
    r = sub[sub["world"] == world]
    if len(r) != 1:
        raise ValueError(f"expected one row for {world}, got {len(r)}")
    r = r.iloc[0]
    return f"{f2(r['mean'])} ({r['ci95_lo']:+.2f}, {r['ci95_hi']:+.2f})"


def t_worlds() -> None:
    sig = pd.read_csv(AC / "sigma.csv")
    cdp = pd.read_csv(AC / "cdp.csv")
    br = pd.read_csv(AC / "breach.csv").set_index("world")
    rows = ["breach rate, no recourse & "
            + " & ".join(f"{100 * br.loc[w, 'breach_rate']:.1f}\\%" for w in WORLDS)]
    label = {"boost_F3 vs baton": r"\textsc{Boost}-F3 vs \textsc{Baton}",
             "rlsm_F3 vs baton": r"\textsc{Rlsm}-F3 vs \textsc{Baton}",
             "boost_F0 vs baton": r"\textsc{Boost}-F0 vs \textsc{Baton}",
             "cdp vs baton": r"CDP vs \textsc{Baton}",
             "baton vs thr": r"\textsc{Baton} vs \textsc{Thr}"}
    for key, name in label.items():
        sub = sig[sig["contrast"] == key]
        rows.append(name + " & " + " & ".join(_cell(sub, w) for w in WORLDS))
    sub = cdp[cdp["comparison"] == "CDP vs THR"]
    rows.append(r"CDP vs \textsc{Thr} (route form) & "
                + " & ".join(_cell(sub, w) for w in WORLDS))
    write(TAB / "worlds.tex", table("l" + "l" * len(WORLDS),
                                    "contrast & W0 ($\\rho=0$) & W3 (0.3) & W6 (0.6) & "
                                    "W9 (0.9) & WS (0.6, shared)", rows))


def fig_share() -> pd.DataFrame:
    sh = pd.read_csv(AC / "share.csv")
    order = ["F0n", "F1", "F2", "F3"]
    fig, ax = plt.subplots(figsize=(4.6, 2.8))
    width = 0.38
    for j, (lrn, col, name) in enumerate((("boost", "#1f4e79", "BOOST"),
                                          ("rlsm", "#c55a11", "RLSM"))):
        s = sh[sh["learner"] == lrn].set_index("feature_set").loc[order]
        x = [i + (j - 0.5) * width for i in range(len(order))]
        ax.bar(x, s["share"], width, color=col, label=name,
               yerr=[s["share"] - s["share_ci95_lo"], s["share_ci95_hi"] - s["share"]],
               capsize=2, error_kw={"lw": 0.8})
    ax.axhline(1, color="0.5", lw=0.8, ls="--")
    ax.set_xticks(range(len(order)), ["F0n\nnet history", "F1\nsplit", "F2\n+deviations",
                                      "F3\nall"], fontsize=8)
    ax.set_ylabel("share of the F0-to-F3 gain")
    ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIG / "share.pdf")
    plt.close(fig)
    return sh


def compute_rows() -> list[str]:
    rows = []
    for stage, pol, name in (("c_cdp_w6", "cdp", "CDP"), ("c_dos_w6", "dos", r"\textsc{Dos}"),
                             ("c_ppolong_w6", "ppo", r"\textsc{Ppo}-long")):
        s = pd.read_csv(RES_C / f"{stage}.test_c.csv")
        s = s[s["policy"] == pol]["fit_seconds"]
        rows.append(f"{name} & C & {sec(s.median())} & {sec(s.max())}".replace(",", "{,}"))
    return rows


def numbers_c() -> str:
    fam = pd.read_csv(AC / "family.csv").set_index("id")
    s = macro("MarginQone", f"{DELTA_Q1:.2f}\\%")
    words = {"C1-B": "ConeB", "C1-R": "ConeR", "C2-B": "CtwoB", "C2-R": "CtwoR",
             "C3-B": "CthreeB", "C3-R": "CthreeR", "C4-B": "CfourB", "C4-R": "CfourR",
             "C5": "Cfive", "C6": "Csix", "C7": "Cseven"}
    for cid, w in words.items():
        r = fam.loc[cid]
        s += macro(w, f"{r['mean']:+.2f}\\%")
        s += macro(f"{w}CI", ci(r["ci95_lo"], r["ci95_hi"]))
        s += macro(f"{w}CIn", ci(r["ci90_lo"], r["ci90_hi"]))
        s += macro(f"{w}Better", f"{int(r['n_better'])}/{int(r['n'])}")
        if r["role"] == "family":
            s += macro(f"{w}Holm", ci(r["holm_lo"], r["holm_hi"]))
    s += macro("CFamilySize", str(int((fam["role"] == "family").sum())))
    sh = pd.read_csv(AC / "share.csv").set_index(["learner", "feature_set"])
    for lrn, L in (("boost", "B"), ("rlsm", "R")):
        for fs, F in (("F0n", "Fnet"), ("F1", "Fsplit"), ("F2", "Fdev")):
            r = sh.loc[(lrn, fs)]
            s += macro(f"Share{L}{F}", f"{100 * r['share']:.0f}\\%")
        s += macro(f"Gain{L}", f"{sh.loc[(lrn, 'F3'), 'delta_vs_f0']:+.2f}\\%")
    sig = pd.read_csv(AC / "sigma.csv").set_index(["world", "contrast"])
    tags = {"boost_F3 vs baton": "BoostRich", "rlsm_F3 vs baton": "RlsmRich",
            "boost_F0 vs baton": "BoostLoad", "baton vs thr": "BatonThr",
            "cdp vs baton": "CdpBaton"}
    wname = {"W0": "Wzero", "W3": "Wthree", "W6": "Wsix", "W9": "Wnine", "WS": "Wshared"}
    for (w, key), r in sig.iterrows():
        s += macro(f"{tags[key]}{wname[w]}", f"{r['mean']:+.2f}\\%")
        s += macro(f"{tags[key]}{wname[w]}CI", ci(r["ci95_lo"], r["ci95_hi"]))
    br = pd.read_csv(AC / "breach.csv").set_index("world")
    for w in WORLDS:
        s += macro(f"Breach{wname[w]}", f"{100 * br.loc[w, 'breach_rate']:.0f}\\%")
    s += macro("NoBreachWshared", str(int(br.loc["WS", "routes_no_breach"])))
    cdp = pd.read_csv(AC / "cdp.csv").set_index(["world", "comparison"])
    for w in WORLDS:
        r = cdp.loc[(w, "CDP vs THR")]
        s += macro(f"CdpThr{wname[w]}", f"{r['mean']:+.2f}\\%")
        s += macro(f"CdpThr{wname[w]}CI", ci(r["ci95_lo"], r["ci95_hi"]))
    r = cdp.loc[("W6", "CDP-true vs CDP")]
    s += macro("CdpTrue", f"{r['mean']:+.2f}\\%")
    s += macro("CdpTrueCI", ci(r["ci95_lo"], r["ci95_hi"]))
    ppo = pd.read_csv(AC / "ppo.csv").set_index("comparison")
    for key, w in (("PPO-long vs FULL", "PpoLongFull"), ("PPO-long vs B's PPO", "PpoLongB")):
        r = ppo.loc[key]
        s += macro(w, f"{r['mean']:+.2f}\\%")
        s += macro(f"{w}CI", ci(r["ci95_lo"], r["ci95_hi"]))
        s += macro(f"{w}Better", f"{int(r['n_better'])}/{int(r['n'])}")
    gap = pd.read_csv(AC / "gap.csv").iloc[0]
    s += macro("GapShare", f"{100 * gap['mean_share']:.1f}\\%")
    s += macro("GapShareCI", f"[{100 * gap['ci95_lo']:.1f}, {100 * gap['ci95_hi']:.1f}]")
    w6 = load_w6()
    for a, w in (("nn_full", "CFullBaton"), ("cdp", "CCdpBatonRoute"), ("dos", "CDosBaton")):
        c = A.contrast(w6, w, a, N_STAR, "baton_eq", N_STAR)
        s += macro(w, f2(c["mean"]) + "\\%")
        s += macro(f"{w}CI", ci(*c["ci95"]))
    pl = pd.read_csv(RES_C / "c_ppolong_w6.test_c.csv")["fit_seconds"].median()
    pb = pd.read_csv(RES_C / "c_ppob_w6.test_c.csv")["fit_seconds"].median()
    s += macro("PpoLongHours", f"{pl / 3600:.0f}")
    s += macro("PpoBHours", f"{pb / 3600:.1f}")
    return s


def build() -> tuple[str, list[str]]:
    t_expc()
    t_worlds()
    fig_share()
    return numbers_c(), compute_rows()
