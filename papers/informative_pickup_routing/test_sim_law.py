"""Tests for sim_law.py (SIM_SPEC section 2 and 3).  Run from this directory: python -m pytest test_sim_law.py -q"""

import itertools
import math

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


# ----- Spike law of study S2b (SIM_SPEC section 8) -------------------------------------------------------------------
SPIKE_RHOS = (0.0, 0.17, 0.5, 0.9, 1.0)
SPIKE_CVS = (4.82, 2.41, 0.5)


@pytest.mark.parametrize("rho", SPIKE_RHOS)
@pytest.mark.parametrize("cv", SPIKE_CVS)
def test_spike_probabilities_sum_to_one_and_merge_positive(rho, cv):
    mu = [3.0, 1.5, 0.0]
    days, levels, prob, X = L.spike_full_table(mu, cv, rho)
    assert prob.sum() == pytest.approx(1.0, abs=1e-12)
    assert np.all(prob >= 0)
    assert len(prob) == 2 ** (3 + 1)
    lv, p, Xm = L.spike_merged_table(mu, cv, rho)
    assert p.sum() == pytest.approx(1.0, abs=1e-12)
    assert np.all(p > 0)
    assert len(p) <= 2 ** 3


@pytest.mark.parametrize("rho", SPIKE_RHOS)
@pytest.mark.parametrize("cv", SPIKE_CVS)
def test_each_area_is_a_spike_with_probability_p(rho, cv):
    days, levels, prob, X = L.spike_full_table([2.0, 5.0], cv, rho)
    for a in range(2):
        assert prob[levels[:, a] == 1].sum() == pytest.approx(L.SPIKE_P, abs=1e-12)


@pytest.mark.parametrize("rho", SPIKE_RHOS)
@pytest.mark.parametrize("cv", SPIKE_CVS)
def test_spike_expected_count_equals_mean(rho, cv):
    mu = np.array([4.0, 0.7, 12.5])
    days, levels, prob, X = L.spike_full_table(mu, cv, rho)
    assert np.allclose(prob @ X, mu, rtol=0, atol=1e-12)
    lv, p, Xm = L.spike_merged_table(mu, cv, rho)
    assert np.allclose(p @ Xm, mu, rtol=0, atol=1e-12)


@pytest.mark.parametrize("rho", SPIKE_RHOS)
@pytest.mark.parametrize("cv", SPIKE_CVS)
def test_spike_cv_equals_target(rho, cv):
    mu = np.array([3.0])
    lv, p, Xm = L.spike_merged_table(mu, cv, rho)
    x = Xm[:, 0] / mu[0]
    mean = p @ x
    var = p @ (x - mean) ** 2
    assert mean == pytest.approx(1.0, abs=1e-12)
    assert math.sqrt(var) == pytest.approx(cv, rel=1e-10)


@pytest.mark.parametrize("cv", SPIKE_CVS)
def test_spike_multipliers_are_mean_preserving(cv):
    K, b = L.spike_multipliers(L.SPIKE_P, cv)
    assert b >= 0.0
    assert L.SPIKE_P * K + (1 - L.SPIKE_P) * b == pytest.approx(1.0, abs=1e-12)


def test_spike_multipliers_at_the_study_values():
    K, b = L.spike_multipliers(0.04, 4.82)
    assert K == pytest.approx(24.613081120429836, rel=1e-12)
    assert b == pytest.approx(0.016121619982090163, rel=1e-9)
    K2, b2 = L.spike_multipliers(0.04, 2.41)
    assert K2 == pytest.approx(12.806540560214918, rel=1e-12)
    assert b2 > 0.5


def test_spike_multipliers_reject_an_unreachable_spread():
    # A spike law with p = 0.5 cannot reach a CV of 4.82 with b >= 0.
    with pytest.raises(ValueError):
        L.spike_multipliers(0.5, 4.82)


@pytest.mark.parametrize("cv", SPIKE_CVS)
def test_spike_indicator_correlation_is_rho_squared(cv):
    mu = [1.0, 1.0]
    for rho in SPIKE_RHOS:
        days, levels, prob, X = L.spike_full_table(mu, cv, rho)
        i1 = (levels[:, 0] == 1).astype(float)
        i2 = (levels[:, 1] == 1).astype(float)
        p = L.SPIKE_P
        cov = prob @ (i1 * i2) - (prob @ i1) * (prob @ i2)
        corr = cov / (p * (1 - p))
        assert corr == pytest.approx(rho ** 2, abs=1e-12)


def test_spike_rho_zero_areas_are_independent():
    mu = [1.0, 2.0]
    lv, p, X = L.spike_merged_table(mu, 4.82, 0.0)
    assert len(p) == 4
    for l1, l2 in itertools.product(range(2), repeat=2):
        on = (lv[:, 0] == l1) & (lv[:, 1] == l2)
        expect = (L.SPIKE_P if l1 else 1 - L.SPIKE_P) * (L.SPIKE_P if l2 else 1 - L.SPIKE_P)
        assert p[on].sum() == pytest.approx(expect, abs=1e-12)


def test_spike_capacity_is_a_whole_parcel_at_or_above_the_quantile():
    mu = np.array([5.0, 2.0])
    aois = [0, 1, None, 0]
    n_area = [4, 3]
    weights, X, Q = L.spike_s2b_table_and_capacity(mu, aois, n_area, 4.82, 0.17, 0.8)
    loads = L.total_load(aois, n_area, X)
    assert Q == float(int(Q))
    assert weights[loads <= Q].sum() >= 0.8 - 1e-12
