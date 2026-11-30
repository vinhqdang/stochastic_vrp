"""Replay fitted two-epoch dispatch on saved City routes."""

import argparse
import csv
import sys
from itertools import combinations, product
from pathlib import Path

import numpy as np

from road_dispatch import standby_start_sites
from run_road_dispatch import nominal_windows, transfer_charges, window_screen
from run_route_menus import build_route_options, early_candidates, load_saved_plan, road_pickups, travel_cost
from two_epoch_dispatch import continuation, early_choice, make_plan, matching_rewards, paired_plans, replay


def validate():
    from fleet_batches import Signal
    from route_menus import RouteOption

    def value(x):
        return RouteOption(0, Signal(((x, 1),), 0))

    first = [(value(8),), (value(7),)]
    second = [(value(10),)]
    e_charges = [np.array([[0, np.inf]]), np.array([[np.inf, 0]])]
    e_busy = [np.ones((1, 2), bool)] * 2
    late_charge = [np.zeros((1, 2))]
    e_plan = make_plan(first, e_charges, e_busy, (0, 0))
    l_plan = make_plan(second, late_charge, [np.zeros((1, 2), bool)], (0,))
    future = continuation(l_plan)
    assert list(future) == [0, 10, 10, 10]
    reward = matching_rewards(e_plan, e_plan.scores)
    assert reward[0, early_choice(e_plan, reward, future, "myopic")[0]] == 15
    assert e_plan.occupied[early_choice(e_plan, reward, future, "optimal")[0]] == 1
    assert e_plan.occupied[early_choice(e_plan, reward, future, "marginal")[0]] == 3
    assert paired_plans([e_plan], [l_plan])["optimal"][0] == -18
    assert paired_plans([e_plan], [l_plan])["myopic"][0] == -15

    before = RouteOption(0, Signal(((4, .5), (12, .5)), 0))
    after = RouteOption(0, Signal(((0, .5), (16, .5)), 0))
    charge = [np.zeros((1, 1))]
    later = make_plan([(after,)], charge, [np.zeros((1, 1), bool)], (0,))
    busy_first = make_plan([(before,)], charge, [np.ones((1, 1), bool)], (0,))
    reusable_first = make_plan([(before,)], charge, [np.zeros((1, 1), bool)], (0,))
    assert paired_plans([busy_first], [later])["optimal"][0] == -10
    assert paired_plans([busy_first], [later])["myopic"][0] == -8
    assert paired_plans([reusable_first], [later])["optimal"][0] == -16

    rng = np.random.default_rng(921)
    for _ in range(36):
        b, n = 3, 4
        early_scores, late_scores = rng.integers(-3, 18, (2, n))
        transfers = [rng.integers(0, 9, (1, b)).astype(float) for _ in range(n)]
        for charge in transfers:
            charge[rng.random(charge.shape) < 0.3] = np.inf
        locks = [rng.random((1, b)) < 0.5 for _ in range(n)]
        e = make_plan([(value(x),) for x in early_scores], transfers, locks, (0,) * n)
        l = make_plan([(value(x),) for x in late_scores], transfers, locks, (0,) * n)
        j = continuation(l)
        full = len(j) - 1
        h = matching_rewards(e, e.scores)[0]
        realized = h + j[full ^ e.occupied]
        optimal = early_choice(e, h[None, :], j, "optimal")[0]
        marginal = early_choice(e, h[None, :], j, "marginal")[0]
        assert np.isclose(realized[optimal], realized.max())
        assert all(j[x] + j[y] >= j[x & y] + j[x | y] - 1e-9
                   for x, y in combinations(range(full+1), 2))
        blocked = e.occupied[marginal]
        linear = sum(j[full] - j[full ^ (1 << k)] for k in range(b) if blocked & (1 << k))
        interaction = j[full] - j[full ^ blocked] - linear
        assert realized[optimal] - realized[marginal] <= interaction + 1e-9


def release_bound(route, first, site, delays, times, cutoff):
    """Worst-case return to staging, allowing an unload before each later pickup."""
    current = times[site, first] + 2  # Load transfer at the first stop.
    previous = first
    for k, j in enumerate(stop for stop in route if stop != first):
        detour = times[j, 0] + times[0, j] if k else 0
        current = max(delays[j] - cutoff, current + times[previous, j] + detour) + 2
        previous = j
    return current + times[previous, 0] + times[0, site]


def visits_for_wave(routes, sites, distances, pickups, capacity, samples, costs, seed, profile):
    cutoff = max(distances[0, route[0]] * (60 / 25) + 2 for route in routes)
    window = nominal_windows(routes, distances, cutoff, np.random.default_rng(seed))
    if profile == "buffered":
        window = [({j: u - 90 for j, u in close.items()}, {j: u + 30 for j, u in close.items()})
                  for _, close in window]
    short = [early_candidates(route, distances, cutoff, alternatives=2) for route in routes]
    retained, slack = window_screen(routes, short, distances, cutoff, windows=window)
    candidates = [[short[i][a] for a in row] for i, row in enumerate(retained)]
    fitted = [
        build_route_options(route, first, pickups, distances, capacity, costs, samples)
        for route, first in zip(routes, candidates)
    ]
    times = distances * (60 / 25)
    release = [
        np.asarray([[release_bound(route, a, b, opening, times, cutoff) for b in sites] for a in first])
        for route, first, (opening, _) in zip(routes, candidates, window)
    ]
    return candidates, slack, fitted, release, cutoff


def wave_plans(routes, sites, distances, options, deadline, cost_per_km, *, gap=None):
    candidates, slack, fitted, release, _ = options
    charge = transfer_charges(
        routes, candidates, distances, sites, deadline, 5, cost_per_km,
        windows=slack, handoff_minutes=2,
    )
    if gap is None:
        busy = [np.zeros(row.shape, dtype=bool) for row in charge]
    else:
        busy = [t > gap for t in release]
        reposition = distances[0, list(sites)] * cost_per_km
        charge = tuple(row + np.where(lock, 0, reposition) for row, lock in zip(charge, busy))
    menus = [row[0] for row in fitted]
    runs = [row[2] for row in fitted]
    plans = [make_plan(menus, charge, busy, visits)
             for visits in product(*(range(len(menu)) for menu in menus))]
    reusable = sum((np.isfinite(row) & ~lock).sum() for row, lock in zip(charge, busy))
    return plans, runs, reusable


def compare(early, late, early_runs, late_runs):
    plans = paired_plans(early, late)

    def apply(decision, policy):
        _, first, second, future = decision
        runs = ([row[i] for row, i in zip(early_runs, first.visits)],
                [row[i] for row, i in zip(late_runs, second.visits)])
        return replay(first, second, future, *runs, policy)

    exact, myopic, separate = (plans[policy] for policy in ("optimal", "myopic", "separate"))
    fitted_gain = myopic[0] - exact[0]
    assert separate[0] >= myopic[0] - 1e-8 >= exact[0] - 2e-8
    exact_values = apply(exact, "optimal")
    myopic_values = apply(myopic, "myopic")
    frozen = apply(exact, "myopic")
    linear = apply(exact, "marginal")
    separate_values = apply(separate, "myopic")
    cost = myopic_values[0] - exact_values[0]
    margin = 1.96 * cost.std(ddof=1) / np.sqrt(len(cost))
    return (
        fitted_gain, cost.mean(), margin, (frozen[0] - exact_values[0]).mean(),
        (linear[0] - exact_values[0]).mean(), (separate_values[0] - exact_values[0]).mean(),
        (exact_values[1] - myopic_values[1]).mean(), (exact_values[2] - myopic_values[2]).mean(),
        (myopic_values[3] - exact_values[3]).mean(), myopic_values[3].mean(),
        (exact_values[2] - frozen[2]).mean(), (frozen[3] - exact_values[3]).mean(),
        exact[3][-1] - sum(exact[3][-1] - exact[3][(len(exact[3])-1) ^ (1 << b)]
                           for b in range(exact[1].charges.shape[1])),
        sum(a != b for pair in (1, 2) for a, b in zip(exact[pair].visits, myopic[pair].visits)),
    )


FIELDS = (
    "plan", "phase", "load", "profile", "deadline", "gap", "reusable_edges", "fitted_gain",
    "test_cost_gain", "mc_margin", "same_visits_gain", "marginal_gain", "separate_gain",
    "early_handoffs_change", "late_handoffs_change", "late_blocked_reward_gain",
    "myopic_blocked_reward", "same_visits_late_handoffs", "same_visits_late_reward",
    "late_interaction", "changed_visits",
)


def benchmark(output, name_filter):
    validate()
    engine = Path(__file__).resolve().parents[2] / "svrpspd_wdro"
    sys.path.insert(0, str(engine))
    sys.path.insert(0, str(engine / "scripts"))
    from core.costs import LastMileCosts

    costs = LastMileCosts(F_standby=0)
    samples = 4096
    with output.open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(FIELDS)
        names = [f"{city}-100-{i}" for city in ("HANOI", "HCMC", "NYC", "PARIS", "SHANGHAI")
                 for i in (1, 2, 3)]
        for index, name in enumerate(names):
            if name_filter and name != name_filter:
                continue
            plan, distances, capacity = load_saved_plan(name, "City", engine)
            routes = plan["res"]["Det"]["plan"]
            order = sorted(range(len(routes)), key=lambda i: (
                travel_cost([0, *routes[i], 0], distances, 1), i,
            ))
            sites = standby_start_sites(distances, [route[0] for route in routes])
            for load in (1.4, 1.8):
                rng = np.random.default_rng(19211 + index)
                pickups = {}
                for route in routes:
                    pickups.update(road_pickups(route, plan, capacity, samples, load, rng,
                                                cv=0.30, rho=0.6, distribution="gamma"))
                for phase, profile in product((0, 1), ("tight", "buffered")):
                    first = [routes[i] for i in order[phase::2]]
                    second = [routes[i] for i in order[1-phase::2]]
                    early = visits_for_wave(first, sites, distances, pickups, capacity, samples,
                                            costs, 3099 + index, profile)
                    late = visits_for_wave(second, sites, distances, pickups, capacity, samples,
                                           costs, 4101 + index, profile)
                    for response in (5, 10):
                        l_plans, l_runs, _ = wave_plans(second, sites, distances, late, response, costs.c_km)
                        for gap in (30, 90, 180):
                            assert late[-1] <= gap, "Later wave departs before the first dispatch"
                            e_plans, e_runs, reusable = wave_plans(
                                first, sites, distances, early, response, costs.c_km, gap=gap,
                            )
                            values = compare(e_plans, l_plans, e_runs, l_runs)
                            writer.writerow((name, phase, load, profile, response, gap, reusable,
                                             *(f"{v:.9f}" for v in values)))
            stream.flush()
            print(name, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", help="Run one named 100-customer plan")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    benchmark(args.output, args.case)
