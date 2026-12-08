"""R1-d (i): cross-area correlation of daily morning (06-12) pickup counts in the training window 05-01..07-31.

For each city and each of the six E4/E1 regions, areas (aoi) with mean daily count >= 1 over the 92 training days;
all pairs within a region.  Reported: median/mean Pearson correlation, share of pairs above 0.3/0.5, and the same
after removing day-of-week means (residual correlation).  Pooled over a city's regions.
Output: manuscript_results/r1/r1d_area_correlation.csv
"""
import argparse
import sys
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

import run_lade_appointment_audit as A
from run_lade_replay import CITIES, YEAR
from run_phase2_snapshots import read_counts

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "pickcast" / "code" / "data_cache"
OUT = HERE / "manuscript_results" / "r1"
NAMES = {"jl": "Jilin", "yt": "Yantai", "sh": "Shanghai", "hz": "Hangzhou", "cq": "Chongqing"}


def pair_stats(M):
    """M: days x areas. Return correlations of all area pairs (areas with zero variance dropped)."""
    keep = M.std(axis=0) > 0
    M = M[:, keep]
    if M.shape[1] < 2:
        return np.array([])
    C = np.corrcoef(M.T)
    return C[np.triu_indices(M.shape[1], 1)]


def run(city):
    path = DATA / f"pickup_{city}.csv"
    _, _, train = A.read_logs(path, city)
    counts, _ = read_counts(path, city)
    regions = [r for r, _ in train.most_common(6)]
    labels = [(date(YEAR, 5, 1) + timedelta(days=i)) for i in range(92)]
    dow = np.array([d.weekday() for d in labels])
    by = {}
    for (lab, region, aoi), n in counts.items():
        if region in regions and lab <= "07-31":
            by.setdefault(region, {}).setdefault(aoi, {})[lab] = n
    allr, allrr = [], []
    for region in regions:
        areas = by.get(region, {})
        M = np.array([[areas[a].get(l.strftime("%m-%d"), 0) for l in labels] for a in areas], float).T
        if not M.size:
            continue
        M = M[:, M.mean(axis=0) >= 1.0]
        if M.shape[1] < 2:
            continue
        resid = M.copy()
        for k in range(7):
            resid[dow == k] -= M[dow == k].mean(axis=0)
        allr.append(pair_stats(M))
        allrr.append(pair_stats(resid))
    r = np.concatenate(allr)
    rr = np.concatenate(allrr)
    return {"city": NAMES[city], "regions": len(allr), "pairs": len(r), "median_corr": np.median(r),
            "mean_corr": r.mean(), "share_gt_0.3": (r > 0.3).mean(), "share_gt_0.5": (r > 0.5).mean(),
            "median_corr_dow_removed": np.median(rr), "mean_corr_dow_removed": rr.mean(),
            "share_gt_0.3_dow_removed": (rr > 0.3).mean()}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--cities", nargs="*", default=list(NAMES))
    a = p.parse_args()
    rows = [run(c) for c in a.cities]
    df = pd.DataFrame(rows)
    out = OUT / "r1d_area_correlation.csv"
    if out.exists() and set(a.cities) != set(NAMES):
        df = pd.concat([pd.read_csv(out), df]).drop_duplicates("city", keep="last")
    df.to_csv(out, index=False)
    print(df.round(3).to_string(index=False))
