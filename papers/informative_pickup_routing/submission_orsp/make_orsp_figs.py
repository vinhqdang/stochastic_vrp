"""Main-text figures. Reads archived result CSVs only (nothing typed by hand) and writes
fig_pipes.pdf (compute time against realised gain of the pipelines), fig_city.pdf (gain by city under
three pipelines) and fig_curve.pdf (realised gain by size of the bound). Run from submission_orsp/:
python3 make_orsp_figs.py"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
R = HERE.parent / "manuscript_results"

# validated categorical slots 1-3 (all-pairs CVD >= 12.6); labels carry identity too (contrast relief)
C1, C2, C3 = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e3e3e3"
plt.rcParams.update({
    "font.family": "serif", "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "legend.fontsize": 7.5, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "pdf.fonttype": 42,
})
W = 6.0   # inches, text width


def tidy(ax, grid="y"):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis=grid, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def fig_pipes():
    P = pd.read_csv(R / "r7" / "r7_d_pipelines.csv")
    P = P[P.city == "Pooled"]
    T = pd.read_csv(R / "r7" / "r7_d_pipelines_headline_machine.csv")
    d = P.merge(T[["pipeline", "total_seconds_headline_machine"]], on="pipeline")
    d["lab"] = d.pipeline.str.split(")").str[0] + ")"
    desc = {"(0)": "exact where small", "(i)": "bounds, then exact where small",
            "(v)": "exact small, LP large", "(ii)": "bounds on small, exact small, LP large",
            "(iv)": "LP everywhere", "(iii)": "bounds, then LP where uncertified",
            "(iv-c)": "LP everywhere + sample certificate"}
    order = ["(0)", "(i)", "(v)", "(ii)", "(iv)", "(iii)", "(iv-c)"]
    d = d.set_index("lab").loc[order]
    bound = np.array([k in ("(i)", "(ii)", "(iii)") for k in order])
    cols = np.where(bound, C2, C1)
    y = np.arange(len(order))[::-1].astype(float)
    y = y - np.repeat([0, 0.5, 1.0], [2, 2, 3])[: len(order)][::1]  # gaps between groups
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(W, 3.0), sharey=True, gridspec_kw={"width_ratios": [1, 1], "wspace": 0.18})
    a1.barh(y, d.total_seconds_headline_machine, height=0.55, color=cols, edgecolor="white", linewidth=0.8)
    for yi, t in zip(y, d.total_seconds_headline_machine):
        a1.text(t * 1.15, yi, f"{t:,.0f} s", va="center", fontsize=7, color=INK2)
    a1.set_xscale("log")
    a1.set_xlim(10, 2e6)
    a1.set_xlabel("Compute time (s, log scale)")
    a1.set_xticks([1e2, 1e3, 1e4, 1e5])
    a1.set_yticks(y)
    a1.set_yticklabels([f"{k} {desc[k]}" for k in order])
    tidy(a1, "x")
    for yi, (_, r), c, mk in zip(y, d.iterrows(), cols, np.where(bound, "s", "o")):
        a2.errorbar(r.pct_of_prior, yi, xerr=[[r.pct_of_prior - r.pct_lo], [r.pct_hi - r.pct_of_prior]], fmt=mk, ms=4.5,
                    color=c, ecolor=c, elinewidth=1.2, capsize=0, mec="white", mew=0.7)
    a2.axvline(0, color=INK2, lw=0.8)
    a2.set_xlim(0, 1.2)
    a2.set_xlabel("Gain, % of route cost (95% CI)")
    a2.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    tidy(a2, "x")
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color=C1, marker="o", lw=0, ms=5, label="no bound computed"),
         Line2D([], [], color=C2, marker="s", lw=0, ms=5, label="bounds computed first")]
    fig.legend(handles=h, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.70, 1.0))
    fig.subplots_adjust(left=0.43, right=0.98, bottom=0.15, top=0.90)
    fig.savefig(HERE / "fig_pipes.pdf")
    plt.close(fig)


def fig_city():
    C = pd.read_csv(R / "r8" / "r8_c_city_gains.csv")
    cities = ["Jilin", "Yantai", "Shanghai", "Hangzhou", "Chongqing", "Pooled"]
    series = [("(0)", C1, "o", "(0) exact search where small"), ("(v)", C2, "s", "(v) exact where small, LP where large"),
              ("(iv)", C3, "D", "(iv) LP everywhere")]
    fig, ax = plt.subplots(figsize=(W, 2.9))
    y0 = np.arange(len(cities))[::-1].astype(float)
    for k, (p, col, mk, name) in enumerate(series):
        s = C[C.pipeline == p].set_index("city").loc[cities]
        y = y0 + (1 - k) * 0.24
        ax.errorbar(s.pct, y, xerr=[s.pct - s.pct_lo, s.pct_hi - s.pct], fmt=mk, ms=4.5, color=col, ecolor=col,
                    elinewidth=1.2, capsize=0, mec="white", mew=0.7, label=name)
    ax.axvline(0, color=INK2, lw=0.8)
    ax.axhline(0.5, color=GRID, lw=0.8)
    ax.set_yticks(y0)
    ax.set_yticklabels(cities)
    ax.set_xlabel("Realised gain, % of route cost (95% day-cluster interval)")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False, ncol=3, fontsize=7)
    tidy(ax, "x")
    fig.tight_layout()
    fig.savefig(HERE / "fig_city.pdf")
    plt.close(fig)


def fig_curve():
    O = pd.read_csv(R / "r6" / "r6_c_operating_curve.csv")
    O = O[(O.city == "Pooled") & (O.bin != "certified (bound 0)")]
    labs = ["(0, 1]", "(1, 2]", "(2, 5]", "(5, 10]", ">10"]
    O = O.set_index("bin").loc[labs]
    x = np.arange(len(labs))
    fig, ax = plt.subplots(figsize=(W, 2.5))
    ax.axhline(0, color=INK2, lw=0.8)
    ax.errorbar(x, O.mean_gain, yerr=[O.mean_gain - O.lo, O.hi - O.mean_gain], fmt="o", ms=5, color=C1, ecolor=C1,
                elinewidth=1.2, capsize=0, mec="white", mew=0.8)
    for xi, (_, r) in zip(x, O.iterrows()):
        ax.text(xi, min(O.lo) - 1.2, f"{int(r.cells):,} cells\n{100 * r.share_changed_gain_negative:.0f}% of changes lose",
                ha="center", va="top", fontsize=6.8, color=INK2)
    ax.set_xticks(x)
    ax.set_xticklabels(labs)
    ax.set_xlim(-0.5, len(labs) - 0.5)
    ax.set_ylim(min(O.lo) - 3.4, max(O.hi) + 0.5)
    ax.set_yticks([-2, 0, 2, 4, 6])
    ax.set_xlabel("Combined price bound of the cell (cost units)")
    ax.set_ylabel("Realised gain per cell\n(cost units, 95% interval)")
    tidy(ax, "y")
    fig.tight_layout()
    fig.savefig(HERE / "fig_curve.pdf")
    plt.close(fig)


if __name__ == "__main__":
    fig_pipes()
    fig_city()
    fig_curve()
