"""Figure of the round-3 revision: distribution of the realised gain of the changed cells under the H = 20 construct
(bookings accepted in [t, t+20), p50 capacity, all snapshot days).

Reads ../manuscript_results/r3/e4/h20_*.csv (raw per-cell output of run_r2_snapshots.py --horizon 20), applies the definition of a changed cell of run_r2_stats.py (more than one feasible first visit, combined
price bound above 1e-9, exact search attempted, fitted regret above 1e-9, plan changed, realised gain available), and
writes fig_r3_gain.pdf (and fig_r3_gain_stats.txt with the numbers quoted in the caption). Tails beyond +-CLIP are
drawn in the end bins and counted in the annotations."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
E4 = HERE.parent / "manuscript_results" / "r3" / "e4"
TOL = 1e-9
CLIP = 80.0
WIDTH = 4.0
KEY = ["city", "strict_open", "standbys", "date", "region", "plan_hour"]
NAMES = {"jl": "Jilin", "yt": "Yantai", "sh": "Shanghai", "hz": "Hangzhou", "cq": "Chongqing"}


def load_base():
    parts = []
    for code, name in NAMES.items():
        files = [f for f in sorted(E4.glob(f"h20_{code}_*.csv")) if f.stat().st_size > 0]
        d = pd.concat([pd.read_csv(f, on_bad_lines="skip") for f in files])
        d["city"] = name
        d["region"] = d["region"].astype(str)
        parts.append(d.drop_duplicates(KEY))
    return pd.concat(parts, ignore_index=True)


def changed(d):
    m = ((d.multioption > 0) & (d.combined_bound > TOL) & d.exact_status.isin(["exact_complete", "exact_unfinished"])
         & (d.exact_regret > TOL) & (d.plan_changed == 1) & d.holdout_gain.notna())
    return d[m]


def main():
    g = changed(load_base())
    v = g.holdout_gain.to_numpy(float)
    n = len(v)
    lo_clip, hi_clip = int((v < -CLIP).sum()), int((v > CLIP).sum())
    edges = np.arange(-CLIP, CLIP + WIDTH, WIDTH)
    vc = np.clip(v, -CLIP + 1e-6, CLIP - 1e-6)
    counts, _ = np.histogram(vc, bins=edges)
    centres = 0.5 * (edges[:-1] + edges[1:])
    neg = centres < 0

    fig, ax = plt.subplots(figsize=(6.6, 3.4))
    ax.bar(centres[neg], counts[neg], width=WIDTH, color="0.72", edgecolor="0.35", linewidth=0.5, label="searched plan loses")
    ax.bar(centres[~neg], counts[~neg], width=WIDTH, color="0.30", edgecolor="0.10", linewidth=0.5, label="searched plan wins")
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_yscale("log")
    ax.set_xlim(-CLIP, CLIP)
    ax.set_xlabel("Realised gain of the searched plan over the prior-mean plan (cost units)")
    ax.set_ylabel("Changed cells (log scale)")
    ax.legend(frameon=False, loc="upper right", fontsize=8)
    small = float((np.abs(v) < 0.1).mean())
    ax.set_ylim(0.7, 6e4)
    ax.text(0.02, 0.97, f"n = {n:,}; {100 * small:.0f}% of cells within 0.1 of zero\n"
            f"{lo_clip} cells below {-CLIP:.0f} and {hi_clip} above {CLIP:.0f}\nare drawn in the end bins",
            transform=ax.transAxes, va="top", ha="left", fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(HERE / "fig_r3_gain.pdf")
    (HERE / "fig_r3_gain_stats.txt").write_text(
        f"changed cells {n}\nshare |gain|<0.1 {small:.4f}\nbelow -{CLIP:.0f}: {lo_clip}\nabove {CLIP:.0f}: {hi_clip}\n"
        f"min {v.min():.2f} max {v.max():.2f} mean {v.mean():.3f} median {np.median(v):.4f}\n"
        f"share gain>0 {float((v > TOL).mean()):.4f}\n")


if __name__ == "__main__":
    main()
