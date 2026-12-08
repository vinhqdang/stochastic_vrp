"""Tests for the R1 revision code (python -m pytest test_r1.py -q)."""
from collections import Counter
from itertools import product

import numpy as np
import pytest

from dispatch_bounds import DispatchMenus
from fleet_batches import Signal
from r1_lib import (day_bootstrap, describe, joint_cost, joint_regret, joint_tensor, paired_certificate,
                    split_divisor, mean_excluding_top, top_share, trimmed_mean)
from road_dispatch import match_two
from route_menus import RouteOption


def toy():
    """Three routes, two options each, two standbys; binary signals; independent by construction."""
    rng = np.random.default_rng(3)
    menus, charges, digit_scores = [], [], []
    for i in range(3):
        row, sc = [], []
        for a in range(2):
            lo, hi = rng.uniform(0, 4), rng.uniform(5, 12)
            row.append(RouteOption(float(rng.uniform(0, 3)), Signal(((lo, 0.5), (hi, 0.5)), 0)))
            sc.append((lo, hi))
        menus.append(row)
        charges.append(rng.uniform(1, 5, size=(2, 2)))
        digit_scores.append(sc)
    return menus, np.asarray(charges), digit_scores


def product_days(digit_scores):
    """Scores over the 2^3 equally likely days of the product law: scores[i][a][d]."""
    days = list(product((0, 1), repeat=3))
    return [np.array([[digit_scores[i][a][day[i]] for day in days] for a in range(2)]) for i in range(3)]


def test_joint_cost_equals_dispatch_cost_on_product_days():
    menus, charges, ds = toy()
    scores = product_days(ds)
    model = DispatchMenus(menus, charges)
    rewards = joint_tensor(scores, model.charges)
    for plan in product(range(2), repeat=3):
        assert joint_cost(menus, rewards, plan) == pytest.approx(model.cost(plan), abs=1e-9)


def test_joint_regret_matches_bruteforce_and_independent_exact_on_product_days():
    menus, charges, ds = toy()
    scores = product_days(ds)
    model = DispatchMenus(menus, charges)
    prior = model.prior_plan()
    rewards = joint_tensor(scores, model.charges)
    brute = min(joint_cost(menus, rewards, p) for p in product(range(2), repeat=3))
    reg, exact, best = joint_regret(menus, scores, model.charges, prior)
    assert exact
    assert reg == pytest.approx(joint_cost(menus, rewards, prior) - brute, abs=1e-9)
    # on product days the aligned law IS the independent law: regret equals the exact independent regret
    sol = model.solve(quantile=True, scenario_limit=None)
    assert reg == pytest.approx(model.cost(prior) - sol.cost, abs=1e-9)


def test_joint_regret_coordinate_descent_flag():
    menus, charges, ds = toy()
    scores = product_days(ds)
    model = DispatchMenus(menus, charges)
    reg_small, exact_small, _ = joint_regret(menus, scores, model.charges, model.prior_plan(), cap=1)
    reg_full, _, _ = joint_regret(menus, scores, model.charges, model.prior_plan())
    assert not exact_small and reg_small <= reg_full + 1e-9


def test_joint_matching_equals_match_two():
    rng = np.random.default_rng(1)
    days, routes = 40, 5
    s = rng.uniform(0, 10, size=(days, routes))
    c = rng.uniform(1, 6, size=(routes, 2))
    c[0, 1] = np.inf
    _, gain = match_two(s, c)
    menus = [[RouteOption(0.0, Signal(((1.0, 1.0),), 0))] for _ in range(routes)]
    rewards = joint_tensor([s[:, i][None, :] for i in range(routes)], [c[i][None, :] for i in range(routes)])
    assert -joint_cost(menus, rewards, (0,) * routes) == pytest.approx(float(np.mean(gain)), abs=1e-9)


def test_paired_certificate_deterministic_and_valid():
    menus, charges, ds = toy()
    model = DispatchMenus(menus, charges)
    sol = model.solve(quantile=True, scenario_limit=None)
    prior = model.prior_plan()
    exact_gain = model.cost(prior) - model.cost(sol.choices)
    if tuple(sol.choices) == tuple(prior):
        pytest.skip("toy has no improving plan")
    est, span, lower, upper = paired_certificate(model, prior, sol.choices, samples=4000, delta=0.05, seed=1)
    assert span >= 0 and lower <= est <= upper
    assert abs(est - exact_gain) < 0.25 * max(span, 1.0)
    assert lower <= exact_gain + 1e-9  # holds with probability >= 0.95 for this seed
    assert paired_certificate(model, prior, prior)[0] == 0.0


def test_stats_helpers():
    x = np.array([10.0, -1, -1, -1, -1, 0, 0, 0, 0, 1])
    assert top_share(x, 0.1) == pytest.approx(10 / 7)
    assert trimmed_mean(x, 0.1) == pytest.approx(np.sort(x)[1:-1].mean())
    assert mean_excluding_top(x, 0.1) == pytest.approx(np.sort(x)[:-1].mean())
    d = describe(np.arange(10), x, B=200, seed=0)
    assert d["n"] == 10 and d["share_pos"] == 0.2 and d["share_neg"] == 0.4 and d["share_zero"] == 0.4
    (a, b), (c, e) = day_bootstrap(np.arange(10), x, B=200, seed=0), day_bootstrap(np.arange(10), x, B=200, seed=0)
    assert a == c and b == e


def test_split_divisor_modes():
    route, region = Counter({7: 2, 8: 1}), Counter({7: 5, 8: 1})
    assert split_divisor(7, "none", route, region) == 1.0
    assert split_divisor(7, "route", route, region) == 2.0
    assert split_divisor(7, "region", route, region) == 5.0
    assert split_divisor(None, "region", route, region) == 1.0
    # shares of an area sum to the area count
    series = np.array([4.0, 9.0])
    assert sum(series / split_divisor(7, "region", route, region) for _ in range(5)) == pytest.approx(series)


def test_changed_selection_and_ratio_of_sums():
    import pandas as pd
    import run_r1_stats as S
    d = pd.DataFrame({
        "multioption": [2, 2, 2, 2, 0], "combined_bound": [1.0, 1.0, 0.0, 1.0, 1.0],
        "exact_status": ["exact_complete", "exact_unfinished", "certified", "skipped", "exact_complete"],
        "exact_regret": [1.0, 1.0, 0.0, None, 1.0], "plan_changed": [1, 1, 0, 0, 1],
        "holdout_gain": [-2.0, 3.0, None, None, 5.0], "prior_cost": [10.0, 30.0, 5.0, 5.0, 5.0],
        "date": ["08-01", "08-02", "08-01", "08-01", "08-01"], "city": ["Jilin"] * 5})
    m = S.changed(d)
    assert list(m.holdout_gain) == [-2.0, 3.0]  # certified, skipped and single-option cells never count
    assert list(m.rel_gain) == pytest.approx([-20.0, 10.0])
    r = S.ratio_of_sums(m.date.values, m.holdout_gain.values, m.prior_cost.values, B=50)
    assert r["mean"] == pytest.approx(100 * 1.0 / 40.0)
