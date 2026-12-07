"""Chronological standby-dispatch replay on observed LaDe-P pickup counts."""

import argparse
import sys
from datetime import date, timedelta
from itertools import product
from pathlib import Path

import numpy as np

from road_dispatch import match_two, optimize_visits, replay_cost, standby_start_sites
from run_bikeshare_replay import make_routes
from run_lade_replay import CITIES, YEAR, load_pickups
from run_road_dispatch import transfer_charges
from run_route_menus import build_route_options, early_candidates


def select_aligned(menus, training, charges, *, with_value=False):
    """Optimize over empirical joint posterior states, keeping training days intact."""
    def value(plan):
        scores = np.column_stack([row[a].predicted_saving for row, a in zip(training, plan)])
        transfer = np.asarray([row[a] for row, a in zip(charges, plan)])
        _, gain = match_two(scores, transfer)
        return sum(menu[a].cost for menu, a in zip(menus, plan)) - gain.mean()

    plan = min(product(*(range(len(menu)) for menu in menus)), key=value)
    return (plan, value(plan)) if with_value else plan


def replay(menus, training, holdout, charges):
    prior, _ = optimize_visits(menus, charges, prior_only=True)
    independent, _ = optimize_visits(menus, charges)
    aligned = select_aligned(menus, training, charges)
    restricted = tuple(np.where(np.isfinite(row[0]), row, np.inf) for row in charges)
    no_new = select_aligned(menus, training, restricted)

    def daily(plan, edges):
        return replay_cost([row[a] for row, a in zip(holdout, plan)],
                           np.asarray([row[a] for row, a in zip(edges, plan)]))

    base = daily(prior, charges)
    joint = daily(aligned, charges)
    return np.stack((base - daily(independent, charges), base - joint,
                     daily(no_new, restricted) - joint))


def main(path, city="jl"):
    engine = Path(__file__).resolve().parents[2] / "svrpspd_wdro"
    sys.path.insert(0, str(engine))
    from core.costs import LastMileCosts

    start = date(YEAR, 5, 1)
    splits = ((date(YEAR, 8, 1), date(YEAR, 10, 1)), (date(YEAR, 10, 1), date(YEAR, 11, 1)))
    arrivals, locations = load_pickups(path, splits[0][0], city)
    costs = LastMileCosts(F_standby=0)
    print("Holdout Capacity Fee Minutes IndependentGain AlignedGain AccessGain AlignedPositiveWeeks Weeks")
    for cutoff_date, end in splits:
        samples = (cutoff_date - start).days
        dates = [(start + timedelta(days=i)).isoformat() for i in range((end - start).days)]
        routes, distances, demands = make_routes(arrivals, locations, dates, samples)
        first_stops = [route[0] for route in routes]
        sites = standby_start_sites(distances, first_stops)
        cutoff = max(distances[0, first] / 25 * 60 + 2 for first in first_stops)
        candidates = [early_candidates(route, distances, cutoff, alternatives=2) for route in routes]
        totals = np.stack([sum(demands[i] for i in route) for route in routes])
        target = np.median(totals[:, :samples])
        median_corr = np.median(np.corrcoef(totals[:, :samples])[np.triu_indices(len(routes), 1)])
        print(f"Split {cutoff_date:%m-%d} train={samples} test={len(dates)-samples} "
              f"training-correlation={median_corr:.3f}")
        for multiplier in (0.85, 1.0, 1.15):
            capacity = max(1, round(target * multiplier))
            limited = {i: np.minimum(values, capacity) for i, values in demands.items()}
            menus, training, holdout = zip(*[
                build_route_options(route, choices, limited, distances, capacity, costs, samples)
                for route, choices in zip(routes, candidates)
            ])
            for fee, minutes in product((5, 10, 20), (5, 10, 15)):
                charges = transfer_charges(
                    routes, candidates, distances, sites, minutes, fee, costs.c_km,
                )
                results = replay(menus, training, holdout, charges)
                weeks = [results[1, i:i + 7].mean() for i in range(0, results.shape[1] - 6, 7)]
                print(f"{cutoff_date:%m-%d} {capacity} {fee} {minutes} "
                      + " ".join(f"{mean:.6f}" for mean in results.mean(axis=1))
                      + f" {sum(week > 1e-9 for week in weeks)} {len(weeks)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", required=True, type=Path, help="Path to the public Jilin pickup CSV")
    parser.add_argument("--city", choices=sorted(CITIES), default="jl")
    arguments = parser.parse_args()
    main(arguments.csv, arguments.city)
