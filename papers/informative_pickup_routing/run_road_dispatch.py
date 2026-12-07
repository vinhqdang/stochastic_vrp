"""Compare information and reachability policies on matched City road instances."""

import argparse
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
    competitor = RouteOption(0, Signal(((16, 1),), 0))
    refined = RouteOption(0, moved.signal)
    variants = ((original, narrow), (refined, narrow), (original, wide), (refined, wide))
    assert [-expected_cost((option, competitor), edges) for option, edges in variants] == [
        16, 16, 22, 24,
    ]
    class LowerEndpoint:
        @staticmethod
        def uniform(low, high):
            return low

    positions = np.arange(4) * 2
    distance = abs(positions[:, None] - positions[None, :]) * 25 / 60
    retained, slack = window_screen([(1, 2, 3)], [(1, 2, 3)], distance, 6, LowerEndpoint())
    assert retained == [[0]] and isclose(slack[0][0], 4)
    print("Two-standby evaluator matched general assignment on 480 draws.")
    print("Recovered both interactions and checked the customer-window screen.")


def nominal_windows(routes, distances, cutoff, rng):
    """Draw service windows around each original route's nominal schedule."""
    times = distances * (60 / 25)
    windows = []
    for route in routes:
        nominal = {route[0]: times[0, route[0]]}
        clock, previous = cutoff, route[0]
        for j in route[1:]:
            nominal[j] = clock + times[previous, j]
            clock, previous = nominal[j] + 2, j
        opening = {j: max(0, nominal[j] - rng.uniform(10, 30)) for j in route}
        closing = {j: nominal[j] + rng.uniform(4, 18) for j in route}
        windows.append((opening, closing))
    return windows


def window_screen(routes, candidates, distances, cutoff, rng=None, *, windows=None):
    """Screen first visits and compute nominal latest departures from handoffs."""
    times = distances * (60 / 25)
    if windows is None:
        windows = nominal_windows(routes, distances, cutoff, rng)
    retained, departures = [], []
    for route, choices, (opening, closing) in zip(routes, candidates, windows):
        indices, limits = [], []
        for a, first in enumerate(choices):
            service = max(times[0, first], opening[first])
            if service > closing[first] or service + 2 > cutoff + 1e-9:
                continue
            latest, successor = np.inf, 0
            for j in reversed([stop for stop in route if stop != first]):
                latest = min(closing[j], latest - times[j, successor] - 2)
                if latest < opening[j]:
                    break
                successor = j
            else:
                departure = latest - times[first, successor]
                if departure >= cutoff - 1e-9:
                    indices.append(a)
                    limits.append(max(0, departure - cutoff))
        assert indices and indices[0] == 0
        retained.append(indices)
        departures.append(limits)
    return retained, departures


# Minutes per kilometre for a standby vehicle (60/25 = 25 km/h). Phase 2 sensitivity runs reassign it.
STANDBY_PACE = 60 / 25


def transfer_charges(routes, candidates, distances, sites, deadline, fee, cost_per_km,
                     *, windows=None, handoff_minutes=0):
    """Price driving to the handoff and then to the first residual customer."""
    charges = []
    for i, (route, choices) in enumerate(zip(routes, candidates)):
        row = []
        for a, first in enumerate(choices):
            limit = deadline if windows is None else min(deadline, windows[i][a] - handoff_minutes)
            remaining = next((i for i in route if i != first), None)
            prices = []
            for origin in sites:
                kilometers = distances[origin, first]
                if remaining is None or kilometers * STANDBY_PACE > limit + 1e-9:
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


def benchmark(*, additional=False, windowed=False):
    engine = Path(__file__).resolve().parents[2] / "svrpspd_wdro"
    sys.path.insert(0, str(engine))
    sys.path.insert(0, str(engine / "scripts"))
    from core.costs import LastMileCosts

    cost_per_km = LastMileCosts().c_km
    if additional:
        plans = ["HANOI-100-3", "HCMC-100-3"] + [
            f"{city}-100-{i}" for city in ("NYC", "PARIS", "SHANGHAI") for i in (1, 2, 3)
        ]
    else:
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
        if windowed:
            indices, slack = window_screen(
                routes, candidates, distances, cutoff, np.random.default_rng(831 + index),
            )
            candidates = [[row[a] for a in chosen] for row, chosen in zip(candidates, indices)]
            print(f"Window screen {name}: retained {sum(map(len, candidates))} options")
        for volume in (1.0, 1.4, 1.8):
            menus, held_out = build_menus(
                name, "City", engine, np.random.default_rng(3915 + index + 100 * additional), volume, 0,
                alternatives=2,
            )
            if windowed:
                menus = [[row[a] for a in chosen] for row, chosen in zip(menus, indices)]
                held_out = [[row[a] for a in chosen] for row, chosen in zip(held_out, indices)]
            for (layout, locations), fee, deadline in product(sites.items(), (5, 20), (5, 10, 15)):
                charges = transfer_charges(
                    routes, candidates, distances, locations, deadline, fee, cost_per_km,
                    windows=slack if windowed else None,
                )
                result, changed = compare(menus, held_out, charges)
                gains.setdefault((layout, volume, fee, deadline), []).append(result)
                print(f"{name} {layout} {volume:g} {fee} {deadline} "
                      + " ".join(f"{row.mean():.6f}" for row in result) + f" {changed}")

    print(f"Summary: daily paired mean and 95% Monte Carlo margin over {len(plans)} plans")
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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--additional", action="store_true", help="Run the 11 additional City plans")
    parser.add_argument("--windowed", action="store_true", help="Screen customer service windows")
    args = parser.parse_args()
    validate()
    benchmark(additional=args.additional, windowed=args.windowed)
