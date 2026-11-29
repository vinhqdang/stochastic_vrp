"""Compare information and reachability policies on matched City road instances."""

import sys
from itertools import product
from math import isclose
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from fleet_batches import Signal
from road_dispatch import (
    expected_cost, fixed_backups, match_two, optimize_visits, replay_cost, standby_start_sites,
)
from route_menus import RouteOption
from run_route_menus import build_menus, early_candidates, load_saved_plan


def validate():
    rng = np.random.default_rng(702)
    for routes in (1, 2, 6, 10):
        scores = rng.normal(3, 5, size=(120, routes))
        charges = rng.normal(2, 3, size=(routes, 2))
        charges[rng.random(charges.shape) < 0.4] = np.inf
        choices, gains = match_two(scores, charges)
        for day, (selected, gain) in enumerate(zip(choices, gains)):
            weights = np.maximum(0, scores[day, :, None] - charges)
            rows, columns = linear_sum_assignment(weights, maximize=True)
            assert isclose(gain, sum(weights[rows, columns]), abs_tol=1e-10)
            assert selected[0] != selected[1]
            assert all(i >= routes or weights[i, j] > 0 for j, i in enumerate(selected))

    original = RouteOption(0, Signal(((6, 1),), 0))
    moved = RouteOption(7, Signal(((-4, 0.5), (16, 0.5)), 0))
    menus = ((original, moved), (original,))
    charges = (np.asarray([[0, np.inf], [0, 0]]), np.asarray([[0, np.inf]]))
    informative, optimum = optimize_visits(menus, charges)
    prior, _ = optimize_visits(menus, charges, prior_only=True)
    assert informative == (1, 0) and prior == (0, 0) and isclose(optimum, -7)
    restricted = tuple(np.where(np.isfinite(row[0]), row, np.inf) for row in charges)
    assert optimize_visits(menus, restricted)[0] == (0, 0)

    more_precise = RouteOption(0, Signal(((0, 0.5), (12, 0.5)), 0))
    narrow = np.asarray([[0, np.inf], [0, np.inf]])
    wide = np.asarray([[0, 0], [0, np.inf]])
    narrow_information_value = expected_cost((original, original), narrow)
    narrow_information_value -= expected_cost((more_precise, original), narrow)
    wide_information_value = expected_cost((original, original), wide)
    wide_information_value -= expected_cost((more_precise, original), wide)
    assert isclose(narrow_information_value, 3) and isclose(wide_information_value, 0)
    print("Two-standby evaluator matched general assignment on 480 draws and recovered the corridor example.")


def transfer_charges(routes, candidates, distances, sites, deadline, fee, cost_per_km):
    """Price driving to the handoff and then to the first residual customer."""
    charges = []
    for route, choices in zip(routes, candidates):
        row = []
        for first in choices:
            remaining = next((i for i in route if i != first), None)
            prices = []
            for origin in sites:
                kilometers = distances[origin, first]
                if remaining is None or kilometers * (60 / 25) > deadline:
                    prices.append(np.inf)
                else:
                    extra = kilometers + distances[first, remaining] - distances[0, remaining]
                    prices.append(fee + cost_per_km * extra)
            row.append(prices)
        charges.append(np.asarray(row))
    return tuple(charges)


def compare(menus, held_out, charges):
    first_options = [menu[0] for menu in menus]
    original_transfer = np.asarray([row[0] for row in charges])
    fixed_transfer, _ = fixed_backups(first_options, original_transfer)
    prior, _ = optimize_visits(menus, charges, prior_only=True)
    informative, _ = optimize_visits(menus, charges)

    restricted = tuple(np.where(np.isfinite(row[0]), row, np.inf) for row in charges)
    no_new_edges, _ = optimize_visits(menus, restricted)
    restricted_prior, _ = optimize_visits(menus, restricted, prior_only=True)
    original_routes = [runs[0] for runs in held_out]
    fixed_cost = replay_cost(original_routes, fixed_transfer)
    original_cost = replay_cost(original_routes, original_transfer)

    def play(plan, edges):
        routes = [runs[index] for runs, index in zip(held_out, plan)]
        travel = np.asarray([rows[index] for rows, index in zip(edges, plan)])
        return replay_cost(routes, travel)

    prior_cost = play(prior, charges)
    info_cost = play(informative, charges)
    restricted_cost = play(no_new_edges, restricted)
    restricted_prior_cost = play(restricted_prior, restricted)
    return (
        fixed_cost - original_cost,
        original_cost - prior_cost,
        prior_cost - info_cost,
        restricted_cost - info_cost,
        (prior_cost - info_cost) - (restricted_prior_cost - restricted_cost),
    ), sum(a != b for a, b in zip(informative, prior))


def benchmark():
    engine = Path(__file__).resolve().parents[2] / "svrpspd_wdro"
    sys.path.insert(0, str(engine))
    sys.path.insert(0, str(engine / "scripts"))
    from core.costs import LastMileCosts

    cost_per_km = LastMileCosts().c_km
    plans = [f"{city}-100-{i}" for city in ("HANOI", "HCMC") for i in (1, 2)]
    gains = {}
    print("Plan  Layout  Pickup  Fee  Deadline  Fixed-to-flexible  Flexible-to-prior  "
          "Prior-to-info  Access-ablation  Interaction  Changed")
    for index, name in enumerate(plans):
        plan, distances, _ = load_saved_plan(name, "City", engine)
        routes = plan["res"]["Det"]["plan"]
        first_stops = [route[0] for route in routes]
        sites = {
            "distributed": standby_start_sites(distances, first_stops),
            "depot-satellite": (
                0, min(sorted(set(first_stops)), key=lambda s: np.minimum(
                    distances[0, first_stops], distances[s, first_stops]
                ).sum()),
            ),
        }
        cutoff = max(distances[0, first] / 25 * 60 + 2 for first in first_stops)
        candidates = [early_candidates(route, distances, cutoff, alternatives=2) for route in routes]
        for volume in (1.0, 1.4, 1.8):
            menus, held_out = build_menus(
                name, "City", engine, np.random.default_rng(3915 + index), volume, 0,
                alternatives=2,
            )
            for (layout, locations), fee, deadline in product(sites.items(), (5, 20), (5, 10, 15)):
                charges = transfer_charges(
                    routes, candidates, distances, locations, deadline, fee, cost_per_km,
                )
                result, changed = compare(menus, held_out, charges)
                gains.setdefault((layout, volume, fee, deadline), []).append(result)
                print(f"{name} {layout} {volume:g} {fee} {deadline} "
                      + " ".join(f"{row.mean():.6f}" for row in result) + f" {changed}")

    print("Summary: daily paired mean and 95% Monte Carlo margin over four plans")
    for (layout, volume, fee, deadline), rows in sorted(gains.items()):
        days = np.mean(rows, axis=0)
        means = days.mean(axis=1)
        margins = 1.96 * days.std(axis=1, ddof=1) / np.sqrt(days.shape[1])
        wins = sum(row[2].mean() > 1e-9 for row in rows)
        losses = sum(row[2].mean() < -1e-9 for row in rows)
        print(f"{layout} {volume:g} {fee} {deadline} "
              + " ".join(f"{mean:.6f} ± {margin:.6f}" for mean, margin in zip(means, margins))
              + f"  info wins/losses {wins}/{losses}")


if __name__ == "__main__":
    validate()
    benchmark()
