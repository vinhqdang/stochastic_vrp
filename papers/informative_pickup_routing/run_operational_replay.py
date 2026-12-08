"""Replay dispatch access and measure physical service outcomes on paired days."""

import argparse
import csv
import sys
from dataclasses import dataclass
from datetime import date, timedelta
from itertools import combinations
from pathlib import Path

import numpy as np

from dispatch_bounds import DispatchMenus
from road_dispatch import match_two, replay_cost
from run_bikeshare_replay import make_routes
from run_lade_dispatch import select_aligned
from run_lade_replay import CITIES, YEAR, pickup_regions
import run_road_dispatch
from run_road_dispatch import nominal_windows, transfer_charges, window_screen
from run_route_menus import (
    build_route_options, early_candidates, load_saved_plan, overloads, road_pickups, travel_cost,
)


@dataclass(frozen=True)
class Instance:
    name: str
    split: str
    load: str
    routes: list
    distances: np.ndarray
    pickups: dict
    capacity: float
    samples: int
    window_seed: int
    points: object = None


def select_visits(routes, distances, feasible, margins, shortest, sites, deadline, dwell):
    """Add the shortest feasible visit that opens a new edge on each route."""
    choices = []
    times = distances * run_road_dispatch.STANDBY_PACE
    for route, eligible, margin, base in zip(routes, feasible, margins, shortest):
        base = [j for j in base if j in margin]
        original = times[list(sites), route[0]] <= min(deadline, margin[route[0]] - dwell) + 1e-9
        extra = [
            j for j in eligible if j not in base
            and np.any(~original & (times[list(sites), j] <= min(deadline, margin[j] - dwell) + 1e-9))
        ]
        if extra:
            base.append(min(extra, key=lambda j: (travel_cost(
                [0, j, *(i for i in route if i != j), 0], distances, 1,
            ), j)))
        choices.append(base)
    return choices



def timing(route, first, times, window, departure, pickups, capacity, *, standby):
    """Return emergency unloads and customer service starts past closing, by day."""
    suffix = [j for j in route if j != first]
    loads = np.zeros_like(pickups[first]) if standby else pickups[first]
    opening, closing = window
    clock, location = departure, first
    unloads = np.zeros_like(loads)
    late = np.zeros_like(loads)
    for stop, overflow in overloads(suffix, loads, pickups, capacity):
        clock = np.maximum(
            opening[stop], clock + times[location, stop] + overflow * (times[stop, 0] + times[0, stop]),
        )
        late += clock > closing[stop] + 1e-9
        unloads += overflow
        clock, location = clock + 2, stop
    return unloads, late


def outcomes(instance, windows, cutoff, sites, scores, plan, choices, charges, dwell):
    chosen = [row[a] for row, a in zip(scores, plan)]
    transfers = np.asarray([row[a] for row, a in zip(charges, plan)])
    predictions = np.column_stack([row.predicted_saving for row in chosen])
    assigned, _ = match_two(predictions, transfers)
    times = instance.distances * (60 / 25)
    standby_times = instance.distances * run_road_dispatch.STANDBY_PACE
    unloads, late = np.zeros((2, len(assigned)))
    for i, (route, a, window, options) in enumerate(zip(instance.routes, plan, windows, choices)):
        first = options[a]
        loads = {j: instance.pickups[j][instance.samples:] for j in route}
        route_unloads, route_late = timing(
            route, first, times, window, cutoff, loads, instance.capacity, standby=False,
        )
        for b, site in enumerate(sites):
            serves = assigned[:, b] == i
            if serves.any():
                new_unloads, new_late = timing(
                    route, first, times, window, cutoff + standby_times[site, first] + dwell, loads,
                    instance.capacity, standby=True,
                )
                route_unloads[serves], route_late[serves] = new_unloads[serves], new_late[serves]
        unloads += route_unloads
        late += route_late
    return np.vstack((replay_cost(chosen, transfers), unloads, late, (assigned < len(plan)).sum(axis=1))), assigned


def evaluate(instance, costs, deadline, *, aligned, width, buffer, dwell,
             fee=5.0, cost_scale=1.0, placement=None, extras=None):
    """placement: optional site tuple (row indices of instance.distances) replacing the staging search.
    extras: optional dict that receives the fitted dispatch models (phase 2 screens)."""
    routes, distances = instance.routes, instance.distances
    first = [route[0] for route in routes]
    cutoff = max(distances[0, j] / 25 * 60 + 2 for j in first)
    windows = nominal_windows(routes, distances, cutoff, np.random.default_rng(instance.window_seed))
    if width is not None:
        windows = [(
            {j: due + buffer - width for j, due in closings.items()},
            {j: due + buffer for j, due in closings.items()},
        ) for _, closings in windows]
    shortest = [early_candidates(route, distances, cutoff, alternatives=2) for route in routes]
    indices, slack = window_screen(routes, routes, distances, cutoff, windows=windows)
    feasible = [[route[a] for a in idx] for route, idx in zip(routes, indices)]
    margins = [dict(zip(options, limits)) for options, limits in zip(feasible, slack)]
    site_candidates = {j for options, margin in zip(shortest, margins) for j in options if j in margin}
    site_pairs = tuple(combinations(sorted(site_candidates), 2))
    geographic = min(site_pairs, key=lambda pair: distances[np.ix_(pair, first)].min(axis=0).sum())
    # Fit scores once per feasible visit, before any stage or plan selection.
    fitted = []
    for route, options in zip(routes, feasible):
        menu, training, holdout = build_route_options(
            route, options, instance.pickups, distances, instance.capacity, costs, instance.samples,
        )
        fitted.append(dict(zip(options, zip(menu, training, holdout))))

    def stage(sites):
        choices = select_visits(routes, distances, feasible, margins, shortest, sites, deadline, dwell)
        limits = [[margin[j] for j in options] for options, margin in zip(choices, margins)]
        charges = transfer_charges(routes, choices, distances, sites, deadline, fee * cost_scale,
                                   costs.c_km * cost_scale,
                                   windows=limits, handoff_minutes=dwell)
        menus, training, holdout = zip(*[
            tuple(zip(*(route[j] for j in options))) for route, options in zip(fitted, choices)
        ])
        model = DispatchMenus(menus, charges)
        if aligned:
            plan, value = select_aligned(menus, training, charges, with_value=True)
        else:
            solution = model.solve(quantile=True, scenario_limit=None)
            assert solution.cost - solution.lower_bound <= 1e-8
            plan, value = solution.choices, solution.cost
        return value, sites, plan, choices, charges, training, holdout, model

    # Prefer the geometric incumbent in a tie. Both stage designs use the same addresses.
    if placement is not None:
        geographic = tuple(placement)
        base = best = stage(geographic)
    else:
        base = best = stage(geographic)
        for pair in site_pairs:
            if pair == geographic:
                continue
            candidate = stage(pair)
            if candidate[0] < best[0] - 1e-8:
                best = candidate

    _, sites, plan, choices, charges, training, holdout, model = best
    prior = model.prior_plan()
    blocked = tuple(np.where(np.isfinite(row[0]), row, np.inf) for row in charges)
    full, assigned = outcomes(instance, windows, cutoff, sites, holdout, plan, choices, charges, dwell)
    restricted, _ = outcomes(instance, windows, cutoff, sites, holdout, plan, choices, blocked, dwell)
    previous, _ = outcomes(instance, windows, cutoff, sites, holdout, prior, choices, charges, dwell)
    _, geo_sites, geo_plan, geo_choices, geo_charges, _, geo_holdout, _ = base
    geo, geo_assigned = outcomes(
        instance, windows, cutoff, geo_sites, geo_holdout, geo_plan, geo_choices, geo_charges, dwell,
    )
    geo_blocked = tuple(np.where(np.isfinite(row[0]), row, np.inf) for row in geo_charges)
    geo_restricted, _ = outcomes(
        instance, windows, cutoff, geo_sites, geo_holdout, geo_plan, geo_choices, geo_blocked, dwell,
    )
    geo_uses_new = new_edge_days(geo_charges, geo_plan, geo_assigned)
    uses_new = new_edge_days(charges, plan, assigned)
    reachable = [np.isfinite(row) & ~np.isfinite(row[0]) for row in charges]
    positive = [
        mask & (np.asarray([max(score for score, _ in opt.signal.outcomes) for opt in menu])[:, None] > row)
        for mask, menu, row in zip(reachable, model.menus, charges)
    ]
    fitted_access = model.cost(plan) - DispatchMenus(model.menus, blocked).cost(plan) if not aligned else None
    if aligned:
        weights = np.column_stack([row[a].predicted_saving for row, a in zip(training, plan)])
        _, gains_full = match_two(weights, np.asarray([row[a] for row, a in zip(charges, plan)]))
        _, gains_blocked = match_two(weights, np.asarray([row[a] for row, a in zip(blocked, plan)]))
        fitted_access = (gains_blocked - gains_full).mean()
    assert fitted_access <= 1e-8
    if extras is not None:
        extras.update(model=model, prior=prior, plan=plan, sites=sites, base_model=base[7], base_plan=base[2],
                      base_sites=base[1], charges=charges, positive=positive, reachable=reachable,
                      training=training)
    assert np.allclose((restricted - full)[:, ~uses_new], 0)
    assert np.allclose((geo_restricted - geo)[:, ~geo_uses_new], 0)
    return (
        np.stack((geo, previous, restricted, full, geo_restricted)), uses_new, geo_uses_new,
        -fitted_access, sites != geographic, any(mask.any() for mask in reachable),
        any(mask.any() for mask in positive),
    )


def new_edge_days(charges, plan, assigned):
    edge_is_new = np.asarray([np.isfinite(row[a]) & ~np.isfinite(row[0])
                              for row, a in zip(charges, plan)])
    edge_is_new = np.vstack((edge_is_new, np.zeros((2, 2), dtype=bool)))
    return edge_is_new[assigned, np.arange(2)].any(axis=1)

def city_instances(engine):
    names = [
        f"{city}-100-{i}"
        for city in ("HANOI", "HCMC", "NYC", "PARIS", "SHANGHAI") for i in (1, 2, 3)
    ]
    samples = 4096
    for index, name in enumerate(names):
        plan, distances, capacity = load_saved_plan(name, "City", engine)
        routes = plan["res"]["Det"]["plan"]
        for multiplier in (1.4, 1.8):
            rng = np.random.default_rng(19211 + index)
            pickups = {}
            for route in routes:
                pickups.update(road_pickups(
                    route, plan, capacity, samples, multiplier, rng,
                    cv=0.30, rho=0.6, distribution="gamma",
                ))
            yield Instance(name, "simulated", str(multiplier), routes, distances,
                           pickups, capacity, samples, 1529 + index)


def historical_instances(path, regions, city="jl", with_points=False):
    start = date(YEAR, 5, 1)
    splits = ((date(YEAR, 8, 1), date(YEAR, 10, 1)), (date(YEAR, 10, 1), date(YEAR, 11, 1)))
    cohorts = pickup_regions(path, splits[0][0], limit=regions, minimum_areas=36, city=city)
    for index, (region, arrivals, locations) in enumerate(cohorts):
        for split, end in splits:
            samples = (split - start).days
            dates = [(start + timedelta(days=i)).isoformat() for i in range((end - start).days)]
            made = make_routes(arrivals, locations, dates, samples, return_points=with_points)
            routes, distances, demand = made[:3]
            points = made[3] if with_points else None
            totals = np.stack([sum(demand[j][:samples] for j in route) for route in routes])
            for ratio in (0.85, 1.0):
                capacity = max(1, round(np.median(totals) * ratio))
                pickups = {j: np.minimum(loads, capacity) for j, loads in demand.items()}
                yield Instance(region, split.strftime("%m-%d"), str(ratio), routes, distances,
                               pickups, capacity, samples, 7913 + index, points)


def validate_timing():
    positions = np.asarray([0, 5, 10])
    times = abs(positions[:, None] - positions[None, :])
    window = ({1: 0, 2: 0}, {1: 20, 2: 20})
    pickups = {1: np.asarray([6.0, 0.0]), 2: np.asarray([6.0, 6.0])}
    primary = timing((1, 2), 1, times, window, 7, pickups, 10, standby=False)
    standby = timing((1, 2), 1, times, window, 13, pickups, 10, standby=True)
    assert np.array_equal(primary, [[1, 0], [1, 0]])
    assert np.array_equal(standby, [[0, 0], [0, 0]])
    blocked = transfer_charges(
        [(1, 2)], [(1,)], times * (25 / 60), [1, 2], 5, 0, 1,
        windows=[[1]], handoff_minutes=2,
    )
    assert np.isinf(blocked[0]).all()


def run(suite, path, output, regions, case, width, buffer, dwell, city="jl"):
    engine = Path(__file__).resolve().parents[2] / "svrpspd_wdro"
    sys.path.insert(0, str(engine))
    sys.path.insert(0, str(engine / "scripts"))
    from core.costs import LastMileCosts

    validate_timing()
    aligned = suite == "lade"
    instances = historical_instances(path, regions, city) if aligned else city_instances(engine)
    costs = LastMileCosts(F_standby=0)
    with output.open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("instance", "split", "load", "capacity", "minutes", "day",
                         "new_edge_used", "geographic_new_edge_used", "training_edge_gain",
                         "sites_moved", "has_new_edge", "has_positive_new_edge", "policy", "cost",
                         "emergency_returns", "late_stops", "handoffs"))
        for instance in instances:
            if case and case != instance.name:
                continue
            for deadline in (3, 5, 10):
                values, used, geo_used, edge_gain, moved, reachable, positive = evaluate(
                    instance, costs, deadline, aligned=aligned, width=width, buffer=buffer, dwell=dwell,
                )
                policies = ("geographic", "prior", "fixed_visits_blocked", "full", "geographic_blocked")
                for name, outcomes_by_day in zip(policies, values):
                    for day, metrics in enumerate(outcomes_by_day.T):
                        writer.writerow((instance.name, instance.split, instance.load, instance.capacity,
                                         deadline, day, int(used[day]), int(geo_used[day]),
                                         f"{edge_gain:.9f}", int(moved), int(reachable), int(positive),
                                         name, *(f"{value:.9f}" for value in metrics)))
                delta = values[:3] - values[3]
                print(instance.name, instance.split, instance.load, deadline, f"edge-days {sum(used)}",
                      f"edge gain {delta[2, 0].mean():.3f}", f"staging gain {delta[0, 0].mean():.3f}",
                      f"geographic edge-days {sum(geo_used)}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=("city", "lade"), required=True)
    parser.add_argument("--csv", type=Path, help="Path for the public Jilin pickup CSV")
    parser.add_argument("--regions", type=int, default=10)
    parser.add_argument("--window-minutes", type=int, help="Keep closing times and set fixed window widths")
    parser.add_argument("--closing-buffer", type=int, default=0, help="Shift fixed-width windows later")
    parser.add_argument("--handoff-minutes", type=float, default=0, help="Load transfer duration")
    parser.add_argument("--case", help="Run one named City plan or Jilin region")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--city", choices=sorted(CITIES), default="jl", help="LaDe-P city for --suite lade")
    args = parser.parse_args()
    if args.regions < 1:
        parser.error("--regions must be positive")
    if args.suite == "lade" and args.csv is None:
        parser.error("--suite lade requires --csv")
    if args.window_minutes is not None and args.window_minutes < 1:
        parser.error("--window-minutes must be positive")
    if args.closing_buffer < 0 or (args.closing_buffer and args.window_minutes is None):
        parser.error("--closing-buffer requires fixed-width windows and a nonnegative shift")
    if not np.isfinite(args.handoff_minutes) or args.handoff_minutes < 0:
        parser.error("--handoff-minutes must be finite and nonnegative")
    run(args.suite, args.csv, args.output, args.regions, args.case, args.window_minutes,
        args.closing_buffer, args.handoff_minutes, args.city)
