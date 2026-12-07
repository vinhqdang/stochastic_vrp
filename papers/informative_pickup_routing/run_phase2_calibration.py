"""Phase 2, E3: out-of-sample calibration of the fitted LaDe-P pickup-count law.

The replays fit, for every stop (a LaDe area aoi_id), the empirical distribution of daily morning
pickup counts over the training days (06:00-12:00 pickup_time, one count per calendar day, no
covariates, no smoothing; route loads keep the training days aligned across stops). This script
scores that law on the chronological holdout with the same regions, splits and stop lists as
run_operational_replay.py: PIT values (randomised for the discrete counts), coverage of the 80% and
90% central predictive intervals, per stop and for route totals, and the holdout/training level ratio.
"""

import argparse
import csv
from datetime import date, timedelta
from pathlib import Path

import numpy as np

from run_bikeshare_replay import make_routes
from run_lade_replay import CITIES, YEAR, pickup_regions

LEVELS = (0.8, 0.9)
BINS = 10


def interval(train, level):
    """Central interval of the empirical law: smallest x with F(x) >= tail, and with F(x) >= 1 - tail."""
    tail = (1 - level) / 2
    return (np.quantile(train, tail, method="inverted_cdf"), np.quantile(train, 1 - tail, method="inverted_cdf"))


def randomised_pit(train, test, rng):
    train = np.sort(train)
    below = np.searchsorted(train, test, side="left") / len(train)
    upto = np.searchsorted(train, test, side="right") / len(train)
    return below + rng.random(len(test)) * (upto - below)


def score(train, test, rng):
    """train, test: arrays of counts. Returns holdout then in-sample coverage by level, PIT histogram counts."""
    bands = [interval(train, l) for l in LEVELS]
    covers = [np.mean((test >= lo) & (test <= hi)) for lo, hi in bands]
    covers += [np.mean((train >= lo) & (train <= hi)) for lo, hi in bands]
    pit = randomised_pit(train, test, rng)
    return covers, np.histogram(pit, bins=BINS, range=(0, 1))[0]


def run(path, city, output, regions):
    start = date(YEAR, 5, 1)
    splits = ((date(YEAR, 8, 1), date(YEAR, 10, 1)), (date(YEAR, 10, 1), date(YEAR, 11, 1)))
    cohorts = pickup_regions(path, splits[0][0], limit=regions, minimum_areas=36, city=city)
    fields = ("city", "region", "split", "train_days", "test_days", "unit", "n_units", "coverage80", "coverage90", "insample80", "insample90",
              "level_ratio", "zero_share_train", "zero_share_test", *(f"pit{i}" for i in range(BINS)))
    with output.open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(fields)
        for index, (region, arrivals, locations) in enumerate(cohorts):
            rng = np.random.default_rng(20261207 + index)
            for split, end in splits:
                samples = (split - start).days
                dates = [(start + timedelta(days=i)).isoformat() for i in range((end - start).days)]
                routes, _, demand = make_routes(arrivals, locations, dates, samples)
                for unit in ("stop", "route"):
                    series = list(demand.values()) if unit == "stop" else [
                        sum(demand[j] for j in route) for route in routes]
                    covers, hist, ratios = [], np.zeros(BINS), []
                    for values in series:
                        c, h = score(values[:samples], values[samples:], rng)
                        covers.append(c)
                        hist += h
                        if values[:samples].mean() > 0:
                            ratios.append(values[samples:].mean() / values[:samples].mean())
                    covers = np.asarray(covers)
                    train = np.concatenate([v[:samples] for v in series])
                    test = np.concatenate([v[samples:] for v in series])
                    writer.writerow((city, region, split.strftime("%m-%d"), samples, len(dates) - samples, unit,
                                     len(series), f"{covers[:, 0].mean():.6f}", f"{covers[:, 1].mean():.6f}",
                                     f"{covers[:, 2].mean():.6f}", f"{covers[:, 3].mean():.6f}",
                                     f"{np.mean(ratios):.6f}", f"{np.mean(train == 0):.6f}",
                                     f"{np.mean(test == 0):.6f}", *(int(x) for x in hist)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", required=True, type=Path)
    parser.add_argument("--city", choices=sorted(CITIES), default="jl")
    parser.add_argument("--regions", type=int, default=10)
    parser.add_argument("--output", required=True, type=Path)
    arguments = parser.parse_args()
    run(arguments.csv, arguments.city, arguments.output, arguments.regions)
