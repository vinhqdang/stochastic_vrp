"""Stress-test early-visit policies with observed Jersey City station arrivals."""

import argparse
import csv
import sys
from collections import Counter
from datetime import date, timedelta
from io import TextIOWrapper
from itertools import product
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np

from fee_frontier import with_fee
from route_menus import RouteMenus
from run_route_menus import build_route_options, early_candidates, evaluate_policy


def load_arrivals(cache):
    cache.mkdir(parents=True, exist_ok=True)
    arrivals, first_location = Counter(), {}
    for month in range(1, 13):
        extension = "zip" if month == 10 else "csv.zip"
        name = f"JC-2025{month:02d}-citibike-tripdata.{extension}"
        path = cache / name
        if not path.exists():
            with urlopen(f"https://s3.amazonaws.com/tripdata/{name}", timeout=60) as source:
                path.write_bytes(source.read())
        with ZipFile(path) as archive:
            files = [file for file in archive.namelist() if file.endswith(".csv")
                     and not file.startswith("__MACOSX/")]
            for file in files:
                with archive.open(file) as contents:
                    for row in csv.DictReader(TextIOWrapper(contents, encoding="utf-8-sig")):
                        end = row["ended_at"]
                        station = row["end_station_id"]
                        day = end[:10]
                        if not (station and day.startswith("2025-") and "06" <= end[11:13] < "10"):
                            continue
                        if not (row["end_lat"] and row["end_lng"]):
                            continue
                        lat, lon = float(row["end_lat"]), float(row["end_lng"])
                        if not (40.68 <= lat <= 40.77 and -74.10 <= lon <= -74.019):
                            continue
                        arrivals[day, station] += 1
                        if station not in first_location or day < first_location[station][0]:
                            first_location[station] = day, lat, lon
    return arrivals, first_location


def make_routes(arrivals, first_location, dates, samples, return_points=False):
    counts = Counter()
    last_training = dates[samples-1]
    for (day, station), count in arrivals.items():
        if day <= last_training:
            counts[station] += count
    stations = [station for station, _ in counts.most_common(36)]
    if len(stations) != 36:
        raise ValueError("Expected at least 36 stations in the training period")
    coordinates = np.asarray([first_location[station][1:] for station in stations])
    depot = coordinates.mean(axis=0)
    points = np.vstack((depot, coordinates))
    projected = (points - depot) * (111.2, 111.2 * np.cos(np.deg2rad(depot[0])))
    distances = np.linalg.norm(projected[:, None, :] - projected[None, :, :], axis=2)
    angular = np.argsort(np.arctan2(projected[1:, 0], projected[1:, 1]), kind="stable") + 1
    routes = []
    for group in np.array_split(angular, 6):
        remaining = set(map(int, group))
        route = []
        while remaining:
            last = route[-1] if route else 0
            stop = min(remaining, key=lambda i: (distances[last, i], i))
            route.append(stop)
            remaining.remove(stop)
        routes.append(route)
    demands = {i: np.asarray([arrivals[day, station] for day in dates], dtype=float)
               for i, station in enumerate(stations, 1)}
    if return_points:
        return routes, distances, demands, projected
    return routes, distances, demands


def paired_results(model, training, test, fee):
    prior = model.mean_score_plan(fee)
    independent = with_fee(model, fee).solve().choices
    aligned = min(
        product(*model.options),
        key=lambda choice: evaluate_policy(choice, training, model.standby, fee).mean(),
    )
    base = evaluate_policy(prior, test, model.standby, fee)
    return (
        base - evaluate_policy(independent, test, model.standby, fee),
        base - evaluate_policy(aligned, test, model.standby, fee),
    )


def replay(arrivals, locations, start, splits, *, weekday_labels=True):
    engine = Path(__file__).resolve().parents[2] / "svrpspd_wdro"
    sys.path.insert(0, str(engine))
    from core.costs import LastMileCosts

    costs = LastMileCosts(F_standby=0)
    for cutoff_date, last_date in splits:
        samples = (cutoff_date - start).days
        dates = [(start + timedelta(days=i)).isoformat() for i in range((last_date - start).days)]
        routes, distances, demands = make_routes(arrivals, locations, dates, samples)
        totals = np.stack([sum(demands[i] for i in route) for route in routes])
        training_totals = totals[:, :samples]
        pairs = np.triu_indices(len(routes), 1)
        median_corr = np.median(np.corrcoef(training_totals)[pairs])
        correlation = f"{median_corr:.3f}"
        if weekday_labels:
            weekdays = np.asarray([date.fromisoformat(day).weekday() for day in dates[:samples]])
            deviations = training_totals.copy()
            for weekday in range(7):
                days = weekdays == weekday
                deviations[:, days] -= training_totals[:, days].mean(axis=1, keepdims=True)
            adjusted_corr = np.median(np.corrcoef(deviations)[pairs])
            correlation += f", weekday-adjusted={adjusted_corr:.3f}"
        target = np.median(totals[:, :samples])
        deadline = max(distances[0, route[0]] / 25 * 60 + 2 for route in routes)
        print(f"Holdout starting {cutoff_date:%m-%d}, train={samples}, test={len(dates)-samples}, "
              f"median route-day load={target:.1f} training, {np.median(totals[:, samples:]):.1f} test; "
              f"median correlation={correlation}")
        for multiplier in (0.85, 1.0, 1.15):
            capacity = max(1, round(target * multiplier))
            limited = {i: np.minimum(values, capacity) for i, values in demands.items()}
            menus, training, test = zip(*[
                build_route_options(
                    route, early_candidates(route, distances, deadline, alternatives=2),
                    limited, distances, capacity, costs, samples,
                ) for route in routes
            ])
            for fee in (0, 5, 10, 20):
                results = [paired_results(RouteMenus(menus, b), training, test, fee) for b in (1, 2)]
                daily = np.mean(results, axis=0)
                averages = daily.mean(axis=1)
                # Daily differences can be serially dependent. Report the
                # sign count by group of seven days alongside the mean.
                weeks = [daily[:, i:i+7].mean(axis=1) for i in range(0, daily.shape[1]-6, 7)]
                positives = (np.asarray(weeks) > 1e-9).sum(axis=0)
                print(f"Q={capacity:3d} fee={fee:2d} mean={averages[0]: .5f},{averages[1]: .5f} "
                      f"positive_weeks={positives[0]}/{len(weeks)},{positives[1]}/{len(weeks)}")


def main(cache):
    arrivals, locations = load_arrivals(cache)
    print(f"Accepted {sum(arrivals.values())} arrival records in 2025 across {len(locations)} stations.")
    splits = ((date(2025, 7, 1), date(2025, 10, 1)), (date(2025, 10, 1), date(2026, 1, 1)))
    replay(arrivals, locations, date(2025, 1, 1), splits)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True, help="Directory for the public trip ZIPs")
    main(parser.parse_args().cache)
