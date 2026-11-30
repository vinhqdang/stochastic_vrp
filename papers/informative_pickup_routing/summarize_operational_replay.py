"""Summarize paired operating outcomes by plan, load, response deadline, and holdout."""

import argparse
import csv
from itertools import groupby
from pathlib import Path

import numpy as np


CASE = ("instance", "split", "load", "capacity", "minutes")
POLICIES = ("geographic", "prior", "fixed_visits_blocked", "full", "geographic_blocked")
CONTRASTS = ("geographic", "prior", "fixed_visits_blocked", "geographic_blocked")
METRICS = ("cost", "emergency_returns", "late_stops", "handoffs")


def summarize(path):
    with path.open() as stream:
        rows = csv.DictReader(stream)
        for setting, group in groupby(rows, key=lambda row: tuple(row[k] for k in CASE)):
            values = {policy: [] for policy in POLICIES}
            used, geo_used = [], []
            for row in group:
                if row["policy"] == "full":
                    used.append(bool(int(row["new_edge_used"])))
                    geo_used.append(bool(int(row["geographic_new_edge_used"])))
                daily = values[row["policy"]]
                assert int(row["day"]) == len(daily)
                daily.append([float(row[k]) for k in METRICS])
            array = np.asarray(list(values.values()))
            gains = np.concatenate((array[:3] - array[3], (array[4] - array[0])[None]))
            means = array.mean(axis=1)
            means_of_gains = gains.mean(axis=1)
            days = len(used)
            assert array.shape == (len(POLICIES), days, len(METRICS))
            assert not np.any(gains[2, np.logical_not(used)])
            assert not np.any(gains[3, np.logical_not(geo_used)])
            assert days > 0
            yield (
                *setting, days, sum(used), sum(geo_used), row["training_edge_gain"], row["sites_moved"],
                row["has_new_edge"], row["has_positive_new_edge"],
                *(f"{v:.9f}" for v in means[3]),
                *(f"{v:.9f}" for v in means_of_gains.ravel()),
            )


def write_summary(path, output):
    names = (
        *CASE, "days", "new_edge_days", "geographic_new_edge_days", "training_edge_gain",
        "sites_moved", "has_new_edge", "has_positive_new_edge",
        *(f"full_{metric}" for metric in METRICS),
        *(f"{policy}_gain_{metric}" for policy in CONTRASTS for metric in METRICS),
    )
    with output.open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(names)
        writer.writerows(summarize(path))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    write_summary(args.input, args.output)
