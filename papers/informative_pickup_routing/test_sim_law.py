"""Tests for sim_law.py (SIM_SPEC section 2 and 3).  Run from this directory: python -m pytest test_sim_law.py -q"""

import itertools

import numpy as np
import pytest

import sim_law as L


GRID = [(c, rho) for c in (0.25, 0.6, 0.9) for rho in (0.0, 0.5, 0.9, 1.0)]


@pytest.mark.parametrize("c,rho", GRID)
def test_probabilities_sum_to_one(c, rho):
    days, levels, prob, X = L.full_table([3.0, 1.5, 0.0], c, rho)
    assert prob.sum() == pytest.approx(1.0, abs=1e-12)
    assert np.all(prob >= 0)
    assert len(prob) == 3 ** (3 + 1)
    lv, p, Xm = L.merged_table([3.0, 1.5, 0.0], c, rho)
    assert p.sum() == pytest.approx(1.0, abs=1e-12)
    assert np.all(p > 0)


@pytest.mark.parametrize("c,rho", GRID)
def test_marginal_of_each_level_is_uniform(c, rho):
    days, levels, prob, X = L.full_table([2.0, 5.0], c, rho)
    for a in range(2):
        for lev in range(3):
            pr = prob[levels[:, a] == lev].sum()
            assert pr == pytest.approx(1.0 / 3.0, abs=1e-12)


@pytest.mark.parametrize("c,rho", GRID)
def test_expected_area_count_equals_mean_exactly(c, rho):
    mu = np.array([4.0, 0.7, 12.5])
    days, levels, prob, X = L.full_table(mu, c, rho)
    assert np.allclose(prob @ X, mu, rtol=0, atol=1e-12)
    lv, p, Xm = L.merged_table(mu, c, rho)
    assert np.allclose(p @ Xm, mu, rtol=0, atol=1e-12)


def test_rho_one_all_areas_equal_the_day_level():
    days, levels, prob, X = L.full_table([1.0, 2.0, 3.0], 0.6, 1.0)
    on = prob > 0
    assert np.all(levels[on] == days[on][:, None])
    lv, p, Xm = L.merged_table([1.0, 2.0, 3.0], 0.6, 1.0)
    assert len(p) == 3                      # the three constant level vectors
    assert all(len(set(row)) == 1 for row in lv)


def test_rho_zero_areas_are_independent_and_day_free():
    days, levels, prob, X = L.full_table([1.0, 2.0], 0.9, 0.0)
    # Joint law of (l_1, l_2) is uniform on 9 cells, and independent of the day.
    for l1, l2 in itertools.product(range(3), repeat=2):
        pr = prob[(levels[:, 0] == l1) & (levels[:, 1] == l2)].sum()
        assert pr == pytest.approx(1.0 / 9.0, abs=1e-12)
    for d in range(3):
        for l1, l2 in itertools.product(range(3), repeat=2):
            on = (days == d) & (levels[:, 0] == l1) & (levels[:, 1] == l2)
            assert prob[on].sum() / prob[days == d].sum() == pytest.approx(1.0 / 9.0, abs=1e-12)
    lv, p, Xm = L.merged_table([1.0, 2.0], 0.9, 0.0)
    assert len(p) == 9
    assert np.allclose(p, 1.0 / 9.0, atol=1e-12)


def test_multipliers_and_level_values():
    lv, p, X = L.merged_table([10.0], 0.5, 0.5)
    assert set(np.round(np.unique(X), 9)) == {5.0, 10.0, 15.0}


def test_merge_gives_the_same_expectations_as_full_table():
    mu = np.array([3.0, 1.0, 2.0])
    c, rho = 0.6, 0.5
    days, levels, prob, X = L.full_table(mu, c, rho)
    lv, p, Xm = L.merged_table(mu, c, rho)
    aois = [0, 1, None, 2, 0]
    n_area = [3, 2, 4]
    full_load = L.total_load(aois, n_area, X)
    merged_load = L.total_load(aois, n_area, Xm)
    assert prob @ full_load == pytest.approx(p @ merged_load, abs=1e-12)
    assert prob @ (full_load ** 2) == pytest.approx(p @ (merged_load ** 2), abs=1e-12)


def test_capacity_hand_example():
    # One area with mu = 4, c = 0.5 -> X in {2, 4, 6} each w.p. 1/3; n_area = 2 -> v in {2, 3, 4} (1 + X/2).
    # Two tasks of that area plus one unknown-area task: total = 1 + 2 v, so L in {5, 7, 9} each w.p. 1/3.
    lv, p, X = L.merged_table([4.0], 0.5, 0.0)
    loads = L.total_load([0, 0, None], [2], X)
    assert sorted(loads.tolist()) == pytest.approx([5.0, 7.0, 9.0])
    assert L.capacity_quantile(loads, p, 0.5) == 7.0          # P(L <= 7) = 2/3 >= 0.5
    assert L.capacity_quantile(loads, p, 0.8) == 9.0          # P(L <= 7) = 2/3 < 0.8
    assert L.capacity_quantile(loads, p, 0.3) == 5.0          # P(L <= 5) = 1/3 >= 0.3


def test_capacity_rounds_up_to_whole_parcel():
    loads = np.array([4.2, 5.0, 6.7])
    prob = np.array([0.5, 0.25, 0.25])
    assert L.capacity_quantile(loads, prob, 0.5) == 5.0       # P(L <= 4.2) = 0.5 >= 0.5 -> 4.2 rounded up to 5
    assert L.capacity_quantile(loads, prob, 0.6) == 5.0       # P(L <= 5) = 0.75
    assert L.capacity_quantile(loads, prob, 0.8) == 7.0       # P(L <= 6.7) = 1 >= 0.8 -> 6.7 rounded up to 7


def test_s2_table_and_capacity_consistent():
    weights, X, Q = L.s2_table_and_capacity([2.0, 4.0], [0, 1, None, 0], [3, 2], 0.25, 0.5, 0.5)
    assert weights.sum() == pytest.approx(1.0)
    assert X.shape == (9, 2)
    assert Q >= 4
    assert float(Q) == int(Q)


def test_invalid_inputs_are_rejected():
    with pytest.raises(ValueError):
        L.full_table([1.0], 1.0, 0.5)
    with pytest.raises(ValueError):
        L.full_table([1.0], 0.5, 1.5)
    with pytest.raises(ValueError):
        L.capacity_quantile(np.array([1.0]), np.array([1.0]), 1.0)
