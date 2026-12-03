"""Two extra vector figures for the TRANSVRP manuscript, generated from committed files.

Usage (from papers/transvrp):
    python3 make_figs_extra.py [--preview-dir DIR]

Inputs:  code/results/expC/analysis_test_c/sigma.csv   (gain over BATON per world, % cost)
         code/plans/CON3-0.json                         (plan of instance CON3-0)
Outputs: figures/dose.pdf   gain over BATON vs demand dependence (Figure A)
         figures/route.pdf  sampled net-load paths of the longest route of CON3-0 (Figure B)
         DIR/dose.png, DIR/route.png  110-dpi previews (default: the session scratchpad)

Figure A: positive = cheaper than BATON. CDP vs BATON is read from sigma.csv
(contrast "cdp vs baton"); cdp.csv only holds the CDP-vs-THR and CDP-true-vs-CDP rows.
Figure B: demand model of the paper (gamma margins, CV 0.3; equicorrelated Gaussian
copula with rho = 0.6 for deliveries and an independent one for pickups). Each day draws
the deliveries first, then the pickups, from one numpy Generator with seed 20261203.
No titles inside figures; captions live in the LaTeX source.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from scipy.stats import gamma, norm  # noqa: E402

HERE = Path(__file__).resolve().parent
CODE = HERE / "code"
FIG = HERE / "figures"
SIGMA = CODE / "results" / "expC" / "analysis_test_c" / "sigma.csv"
PLAN = CODE / "plans" / "CON3-0.json"
DEFAULT_PREVIEW = Path("/tmp/claude-0/-home-user-stochastic-vrp/"
                       "07b66f07-f5cc-595a-be60-c6dd380ef45d/scratchpad/figprev_tv")
PREVIEW_DPI = 110

SEED = 20261203
N_DAYS = 200
RHO = 0.6
CV = 0.3
CV2 = CV ** 2  # gamma shape = 1/CV^2, scale = mean * CV^2

plt.rcParams.update({
    "pdf.fonttype": 42, "ps.fonttype": 42,
    "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 8,
    "ytick.labelsize": 8, "legend.fontsize": 8,
})
FIGSIZE = (4.6, 3.0)
MINUS = "−"


def signed(v: float, nd: int = 1) -> str:
    return f"{v:+.{nd}f}".replace("-", MINUS)


# ---------------------------------------------------------------- Figure A

def fig_dose(preview: Path) -> None:
    sig = pd.read_csv(SIGMA).set_index(["world", "contrast"])
    xs = {"W0": 0.0, "W3": 0.3, "W6": 0.6, "W9": 0.9, "WS": 1.15}
    rho_worlds = ["W0", "W3", "W6", "W9"]
    series = [
        ("boost_F3 vs baton", "Boost, rich state (F3)", "#257de0", "o", -0.036),
        ("rlsm_F3 vs baton", "RLSM, rich state (F3)", "#00b894", "^", -0.012),
        ("boost_F0 vs baton", "Boost, load only (F0)", "#f47230", "s", +0.012),
        ("cdp vs baton", "CDP (true copula family)", "#8a6bd1", "D", +0.036),
    ]
    ylo, yhi = -2.0, 1.7

    fig, ax = plt.subplots(figsize=FIGSIZE)
    ax.axhline(0, color="0.5", lw=0.8, ls="--", zorder=1)
    ax.axvline(1.025, color="0.6", lw=0.7, ls=":", zorder=1)

    print("Figure A (dose.pdf): mean [95% CI], % of recourse cost, positive = cheaper than BATON")
    for contrast, label, col, mk, off in series:
        xr, yr, lo, hi = [], [], [], []
        for w in rho_worlds + ["WS"]:
            r = sig.loc[(w, contrast)]
            print(f"  {label:<28s} {w:<3s} {r['mean']:+.3f} ({r['ci95_lo']:+.3f}, {r['ci95_hi']:+.3f})")
            xr.append(xs[w] + off)
            yr.append(r["mean"])
            lo.append(r["mean"] - r["ci95_lo"])
            hi.append(r["ci95_hi"] - r["mean"])
        xr, yr, lo, hi = map(np.asarray, (xr, yr, lo, hi))
        # connecting line over W0..W9 only
        ax.plot(xr[:4], yr[:4], color=col, lw=0.8, zorder=2)
        clipped = yr < ylo
        ok = ~clipped
        ax.errorbar(xr[ok], yr[ok], yerr=[lo[ok], hi[ok]], fmt=mk, color=col,
                    ms=4.2, capsize=2, elinewidth=0.8, capthick=0.8,
                    label=label, zorder=3)
        if clipped.any():
            # CDP at WS lies below the clipped axis: downward triangle at the bottom edge
            i = int(np.where(clipped)[0][0])
            r = sig.loc[("WS", contrast)]
            ax.plot([xr[i]], [ylo + 0.09], marker="v", color=col, ms=5.5,
                    clip_on=False, zorder=4)
            txt = (f"{signed(r['mean'])} ({signed(r['ci95_lo'])}, "
                   f"{signed(r['ci95_hi'])})")
            ax.annotate(txt, xy=(xr[i], ylo + 0.09), xytext=(xr[i], ylo + 0.28),
                        ha="center", va="bottom", fontsize=7.5, color=col)

    ax.set_xticks([0.0, 0.3, 0.6, 0.9, 1.15],
                  ["0", "0.3", "0.6", "0.9", "shared\nfactor"])
    ax.set_xlim(-0.14, 1.36)
    ax.set_ylim(ylo, yhi)
    ax.set_xlabel(r"copula correlation $\rho$")
    ax.set_ylabel("saving over BATON (% of recourse cost)")
    ax.legend(fontsize=8, loc="lower left", framealpha=0.9)
    fig.tight_layout()
    out = FIG / "dose.pdf"
    fig.savefig(out, bbox_inches="tight")
    fig.savefig(preview / "dose.png", dpi=PREVIEW_DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {out}")


# ---------------------------------------------------------------- Figure B

def fig_route(preview: Path) -> None:
    d = json.loads(PLAN.read_text())
    dbar = np.asarray(d["dbar"], dtype=float)
    pbar = np.asarray(d["pbar"], dtype=float)
    Q = float(d["Q"])
    route = max(d["res"]["Det"]["plan"], key=len)
    idx = np.asarray(route, dtype=int)
    m = len(idx)
    B = Q - dbar[idx].sum()
    if B <= 0:
        raise SystemExit(f"non-positive slack B = {B}")

    rng = np.random.default_rng(SEED)

    def sample(mean: np.ndarray, rho: float) -> np.ndarray:
        common = rng.standard_normal((N_DAYS, 1))
        idio = rng.standard_normal((N_DAYS, m))
        z = np.sqrt(rho) * common + np.sqrt(1.0 - rho) * idio
        u = norm.cdf(z)
        return gamma.ppf(u, a=1.0 / CV2, scale=mean * CV2)

    dem = sample(dbar[idx], RHO)     # deliveries, coupled across the route
    pick = sample(pbar[idx], RHO)    # pickups, independent copula
    step = pick - dem
    W = np.concatenate([np.zeros((N_DAYS, 1)), np.cumsum(step, axis=1)], axis=1) / B
    mean_path = np.concatenate([[0.0], np.cumsum(pbar[idx] - dbar[idx])]) / B

    breach = W.max(axis=1) > 1.0
    share = breach.mean()
    k = np.arange(m + 1)

    fig, ax = plt.subplots(figsize=FIGSIZE)
    for i in np.where(~breach)[0]:
        ax.plot(k, W[i], color="#9a9a9a", lw=0.6, alpha=0.35, zorder=1)
    for i in np.where(breach)[0]:
        ax.plot(k, W[i], color="#f47230", lw=0.6, alpha=0.35, zorder=2)
    ax.plot(k, mean_path, color="black", lw=1.6, zorder=4)
    ax.axhline(1.0, color="0.25", lw=0.9, ls="--", zorder=3)
    ax.text(m, 1.0, "slack B ", ha="right", va="bottom", fontsize=8, color="0.25")

    handles = [
        Line2D([], [], color="#f47230", lw=1.2, alpha=0.8, label="sampled day, breaches"),
        Line2D([], [], color="#9a9a9a", lw=1.2, alpha=0.8, label="sampled day, completes"),
        Line2D([], [], color="black", lw=1.6, label="expected net load"),
    ]
    ax.legend(handles=handles, fontsize=8, loc="upper left", framealpha=0.9)
    ax.set_xlim(0, m)
    ax.set_xticks(range(0, m + 1, max(1, m // 6)))
    ax.set_xlabel("stop $k$")
    ax.set_ylabel(r"net load $W_k$ / slack $B$")
    fig.tight_layout()
    out = FIG / "route.pdf"
    fig.savefig(out, bbox_inches="tight")
    fig.savefig(preview / "route.png", dpi=PREVIEW_DPI, bbox_inches="tight")
    plt.close(fig)

    print(f"Figure B (route.pdf): CON3-0 longest route, m = {m} stops, "
          f"B = {B:,.0f}, breach share = {share:.3f} "
          f"({int(breach.sum())}/{N_DAYS} days)")
    print(f"  max W/B over sampled days: {W.max():.3f}; "
          f"expected W_m/B = {mean_path[-1]:+.3f}")
    print(f"  wrote {out}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--preview-dir", type=Path, default=DEFAULT_PREVIEW)
    args = ap.parse_args()
    args.preview_dir.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(exist_ok=True)
    fig_dose(args.preview_dir)
    fig_route(args.preview_dir)


if __name__ == "__main__":
    main()
