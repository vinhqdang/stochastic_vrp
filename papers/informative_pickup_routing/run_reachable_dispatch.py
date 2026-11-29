"""Verify corridor assignment and reproduce the geometric counterexample."""

import json
import sys
from itertools import combinations, product
from math import fsum, isclose, prod
from pathlib import Path
from random import Random

from scipy.optimize import linear_sum_assignment

from fleet_batches import Signal
from reachable_dispatch import (
    CorridorOption, expected_corridor_savings, optimize_corridor_menus, plan_cost,
)
from run_route_menus import early_candidates


def matching_value(weights):
    """Evaluate an optional matching with zero weights on unavailable edges."""
    if not weights or not weights[0]:
        return 0.0
    rows, cols = linear_sum_assignment(weights, maximize=True)
    return fsum(weights[i][j] for i, j in zip(rows, cols))


def verify_corridor():
    rng = Random(1409)
    for _ in range(60):
        standbys = [rng.randrange(14) for _ in range(rng.randrange(7))]
        handoffs = [rng.randrange(14) for _ in range(rng.randrange(8))]
        radius = rng.randrange(6)
        laws = [
            tuple((score, p) for score, p in zip(rng.sample(range(-3, 11), 3), (0.2, 0.3, 0.5)))
            for _ in handoffs
        ]
        enumerated = fsum(
            prod(p for _, p in state) * matching_value([
                [max(0, score) if abs(x - y) <= radius else 0 for y in standbys]
                for x, (score, _) in zip(handoffs, state)
            ])
            for state in product(*laws)
        )
        calculated = expected_corridor_savings(standbys, handoffs, laws, radius)
        assert isclose(calculated, enumerated, abs_tol=1e-10)
    for _ in range(20):
        standbys = [rng.randrange(20) for _ in range(5)]
        radius = rng.randrange(8)
        menus = [
            [CorridorOption(rng.randrange(20), rng.randrange(5),
                            Signal(((rng.randrange(-4, 5), 0.4), (rng.randrange(15), 0.6)), 0))
             for _ in range(2)] for _ in range(5)
        ]
        expected = min(plan_cost(chosen, standbys, radius) for chosen in product(*menus))
        assert isclose(optimize_corridor_menus(menus, standbys, radius).cost, expected, abs_tol=1e-10)
    print("Corridor valuation matched scenario enumeration on 60 cases.")
    print("Component optimization matched global enumeration on 20 menu problems.")


def verify_coupling():
    """Compare the quantile relaxation with alternatives in random binary examples."""
    rng = Random(748)
    states = ((0, 0), (0, 1), (1, 0), (1, 1))
    for _ in range(20):
        menus = [
            [(rng.randrange(6), sorted(rng.sample(range(-4, 12), 2)),
              [rng.randrange(7) if rng.random() < 0.65 else None for _ in range(3)])
             for _ in range(2)] for _ in range(3)
        ]
        realized_values = {}
        for state in product(states, repeat=3):
            weights = []
            for options, draws in zip(menus, state):
                cheapest = min(cost for cost, _, _ in options)
                weights.append([
                    max(0, max(
                        (scores[draw] + cheapest - cost - edges[k]
                         for (cost, scores, edges), draw in zip(options, draws)
                         if edges[k] is not None),
                        default=0,
                    ))
                    for k in range(3)
                ])
            realized_values[state] = matching_value(weights)

        def value(masses):
            weights = [dict(zip(states, (q, 0.5 - q, 0.5 - q, q))) for q in masses]
            return fsum(prod(w[draw] for w, draw in zip(weights, state)) * gain
                        for state, gain in realized_values.items())

        common_quantile = value((0.5,) * 3)
        assert all(common_quantile <= value(masses) + 1e-10
                   for masses in product((0, 0.125, 0.25, 0.375, 0.5), repeat=3))
    print("Common quantiles minimized the relaxation across a coupling grid on 20 cases.")


def corridor_example(groups, radius):
    """A costly first visit changes both the signal and the reachable standby set."""
    menus, standbys = [], []
    original = (0, 0, 5, 5, 0)
    alternate = (0, 5, 0, 5, 0)
    detour = sum(abs(a - b) for a, b in zip(alternate, alternate[1:]))
    detour -= sum(abs(a - b) for a, b in zip(original, original[1:]))
    early_cost = 0.7 * detour
    for group in range(groups):
        origin = 40 * group
        standbys.extend((origin, origin + 10))
        at_origin = CorridorOption(origin, 0, Signal(((6, 1),), 0))
        moved = CorridorOption(origin + 5, early_cost, Signal(((-4, 0.5), (16, 0.5)), 0))
        menus.extend(((at_origin, moved), (at_origin,)))

    result = optimize_corridor_menus(menus, standbys, radius)
    baseline = plan_cost([menu[0] for menu in menus], standbys, radius)
    baseline_means = [[CorridorOption(a.position, a.cost, Signal(((a.signal.mean, 1),), 0))
                       for a in menu] for menu in menus]
    prior = optimize_corridor_menus(baseline_means, standbys, radius)
    assert not any(prior.choices)
    gain = baseline - result.cost
    assert isclose(gain, groups if 5 <= radius < 10 else 0, abs_tol=1e-10)
    print(f"{2*groups} routes and standbys, radius={radius:g}: saved {gain:.1f}; "
          f"{result.evaluations} evaluations, largest component {result.largest_component}.")


def screen_road_networks():
    """Count early visits that change reachability on saved City road matrices."""
    engine = Path(__file__).resolve().parents[2] / "svrpspd_wdro"
    sys.path.insert(0, str(engine / "scripts"))
    sys.path.insert(0, str(engine))
    from dethloff_runner import parse_dethloff

    minutes = (5, 10, 15)
    totals = {budget: [0, 0] for budget in minutes}
    count = alternative_count = 0
    for city, index in product(("HANOI", "HCMC"), (1, 2)):
        name = f"{city}-100-{index}"
        plan = json.loads((engine / "results" / "plans" / f"{name}.json").read_text())
        distances, _, _, _, scale = parse_dethloff(engine / "data" / "City" / f"{name}.vrpspd")
        distances = distances / scale
        routes = plan["res"]["Det"]["plan"]
        original = [route[0] for route in routes]
        handoff_times = distances * (60 / 25)
        cutoff = max(handoff_times[0, stop] + 2 for stop in original)
        sites = min(
            combinations(sorted(set(original)), 2),
            key=lambda pair: fsum(min(handoff_times[b, first] for b in pair) for first in original),
        )
        for route in routes:
            options = early_candidates(route, distances, cutoff)
            count += 1
            alternative_count += len(options) > 1
            for budget in minutes:
                reach = [frozenset(b for b in sites if handoff_times[b, first] <= budget)
                         for first in options]
                totals[budget][0] += any(neighbors != reach[0] for neighbors in reach[1:])
                totals[budget][1] += any(neighbors - reach[0] for neighbors in reach[1:])
    print(f"City road screen: {alternative_count}/{count} routes have a feasible alternative.")
    for budget, (changed, added) in totals.items():
        print(f"{budget} min: {changed}/{count} can change eligibility; "
              f"{added}/{count} can add an eligible standby.")


if __name__ == "__main__":
    verify_corridor()
    verify_coupling()
    for limit in (4, 5, 9, 10):
        corridor_example(groups=30, radius=limit)
    screen_road_networks()
