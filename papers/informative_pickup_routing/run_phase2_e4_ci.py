"""Bootstrap CI for the E4 holdout gain of the exact plan over the prior-mean plan (changed snapshots only).

Resampling unit: the calendar day (column `date`); days are resampled with replacement and all changed snapshot rows of a
drawn day enter (so pooled estimates resample days jointly across cities). 2000 resamples, seed 0, percentile 95% interval.
Rows: per city over its four design cells (closing only / both ends x 2 / 4 standbys), pooled over cities, and per design cell.
The selection of changed snapshots is that of phase2_summarize.e4().
Output: manuscript_results/phase2/e4/e4_holdout_ci.csv and e4_holdout_ci_cells.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
E4 = HERE / "manuscript_results" / "phase2" / "e4"
CITIES = {"jl": "Jilin", "yt": "Yantai", "sh": "Shanghai", "hz": "Hangzhou", "cq": "Chongqing"}
TOL, B = 1e-9, 2000


def load():
    parts = []
    for c, name in CITIES.items():
        fs = sorted(E4.glob(f"snapshots_{c}*.csv"))
        d = pd.concat([pd.read_csv(f, on_bad_lines="skip") for f in fs if f.stat().st_size > 0])
        d = d.drop_duplicates(["strict_open", "standbys", "date", "region", "plan_hour"])
        d["city"] = name
        multi = d[d.multioption > 0]
        unc = multi[multi.combined_bound > TOL]
        ex = unc[unc.exact_status.isin(["exact_complete", "exact_unfinished"])]
        imp = ex[ex.exact_regret > TOL]
        parts.append(imp[imp.plan_changed == 1].dropna(subset=["holdout_gain"]))
    return pd.concat(parts)


def boot(d, rng):
    """Percentile CI of the mean gain, resampling days."""
    days = np.array(sorted(d.date.unique()))
    s = d.groupby("date").holdout_gain.agg(["sum", "count"]).reindex(days)
    sums, cnts = s["sum"].to_numpy(), s["count"].to_numpy()
    idx = rng.integers(0, len(days), size=(B, len(days)))
    means = sums[idx].sum(1) / cnts[idx].sum(1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    g = d.holdout_gain
    return {"changed": len(g), "days": len(days), "mean_gain": g.mean(), "ci_lo": lo, "ci_hi": hi,
            "covers_zero": bool(lo <= 0 <= hi), "median_gain": g.median(),
            "share_pos": float((g > TOL).mean()), "share_neg": float((g < -TOL).mean())}


def main():
    d = load()
    rng = np.random.default_rng(0)
    rows = [{"city": c, **boot(g, rng)} for c, g in d.groupby("city", sort=False)]
    rows.append({"city": "Pooled", **boot(d, rng)})
    pd.DataFrame(rows).to_csv(E4 / "e4_holdout_ci.csv", index=False)
    cells = []
    for (c, s, f), g in d.groupby(["city", "strict_open", "standbys"], sort=False):
        cells.append({"city": c, "design": "Both ends" if s else "Closing only", "standbys": f, **boot(g, rng)})
    pd.DataFrame(cells).to_csv(E4 / "e4_holdout_ci_cells.csv", index=False)
    pd.set_option("display.width", 250)
    print(pd.DataFrame(rows).round(3).to_string(index=False))
    print(pd.DataFrame(cells).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
