"""Tests for seq_cells.py (SEQ_MODEL.md sections 1-2).  Run from this directory: python -m pytest test_seq_cells.py -q"""

from pathlib import Path

import numpy as np
import pytest

import seq_cells as S

CSV_JL = Path("/home/user/stochastic_vrp/papers/pickcast/code/data_cache/pickup_jl.csv")


def toy_cell():
    tasks_a = [S.Task("c1-0", "A", (126.0, 43.0), 0, 100, 0, 1000),
               S.Task("c1-1", "B", (126.1, 43.0), 0, 100, 0, 1000)]
    tasks_b = [S.Task("c2-0", "A", (126.2, 43.1), 0, 100, 0, 1000)]
    couriers = [S.Courier("c1", (126.0, 43.0), tasks_a, 10.0), S.Courier("c2", (126.2, 43.1), tasks_b, 5.0)]
    prior = np.array([[0.0, 2.0], [1.0, 2.0], [3.0, 0.0], [3.0, 4.0]])
    return S.Cell("jl", "R", "08-01", 8, couriers, ["A", "B"], {"A": 2, "B": 1}, prior, np.zeros(2), 0.0)


def test_posterior_uniform_when_nothing_observed():
    prior = np.random.default_rng(0).poisson(3.0, size=(92, 3)).astype(float)
    w = S.posterior_weights(prior, {})
    assert w.shape == (92,)
    assert w.sum() == pytest.approx(1.0)
    assert np.allclose(w, 1.0 / 92)


def test_posterior_weights_sum_to_one_and_favour_matching_days():
    prior = np.random.default_rng(1).poisson(4.0, size=(92, 3)).astype(float)
    target = prior[10].copy()
    w = S.posterior_weights(prior, {0: target[0], 2: target[2]})
    assert w.sum() == pytest.approx(1.0)
    assert np.all(w >= 0)
    # day 10 matches the observation exactly (distance 0), so it has the largest kernel value
    assert int(np.argmax(w)) == 10
    assert w[10] > 1.0 / 92


def test_exact_posterior_on_toy_table():
    prior = np.array([[0.0, 1.0], [0.0, 2.0], [1.0, 1.0], [1.0, 2.0]])
    assert np.allclose(S.exact_posterior(prior, {0: 0.0}), [0.5, 0.5, 0.0, 0.0])
    # column 1 equals 1.0 on rows 0 and 2 only
    assert np.allclose(S.exact_posterior(prior, {1: 1.0}), [0.5, 0.0, 0.5, 0.0])
    assert np.allclose(S.exact_posterior(prior, {0: 1.0, 1: 2.0}), [0.0, 0.0, 0.0, 1.0])
    assert np.allclose(S.exact_posterior(prior, {}), [0.25, 0.25, 0.25, 0.25])
    assert S.exact_posterior(prior, {0: 5.0}) is None


def test_exact_posterior_sums_to_one_when_defined():
    prior = np.array([[0.0, 1.0], [0.0, 2.0], [1.0, 1.0], [1.0, 2.0]])
    w = S.exact_posterior(prior, {1: 1.0})
    assert w.sum() == pytest.approx(1.0)
    assert np.allclose(w, [0.5, 0.0, 0.5, 0.0])


def test_volume_arithmetic():
    cell = toy_cell()
    task_a = cell.couriers[0].tasks[0]
    assert S.volume(task_a, {"A": 2.0, "B": 0.0}, cell) == pytest.approx(1.0 + 2.0 / 2)
    assert S.volume(task_a, {"A": 0.0}, cell) == pytest.approx(1.0)
    unknown = S.Task("x", None, (0.0, 0.0), 0, 1, 0, 1)
    assert S.volume(unknown, {}, cell) == 1.0


def test_expected_load_under_uniform_and_point_mass():
    cell = toy_cell()
    uniform = S.posterior_weights(cell.prior, {})
    # c1: task A has E[X_A] = mean(0,1,3,3) = 1.75 over n_A = 2; task B has E[X_B] = mean(2,2,0,4) = 2.0 over n_B = 1.
    expected = (1.0 + 1.75 / 2) + (1.0 + 2.0 / 1)
    assert S.expected_load(cell.couriers[0], cell, uniform) == pytest.approx(expected)
    point = np.zeros(4)
    point[3] = 1.0  # the posterior concentrated on day 3: X_A = 3, X_B = 4
    assert S.expected_load(cell.couriers[0], cell, point) == pytest.approx((1.0 + 3 / 2) + (1.0 + 4 / 1))


@pytest.mark.skipif(not CSV_JL.exists(), reason="LaDe Jilin CSV not available")
def test_build_cells_smoke_jl_two_days():
    cells = S.build_cells("jl", CSV_JL, limit_regions=6, limit_days=2)
    assert cells, "expected at least one cell on the first two evaluation days"
    assert {c.hour for c in cells} <= {8, 10}
    assert {c.day_label for c in cells} <= {"08-01", "08-02"}
    for cell in cells:
        assert cell.prior.shape == (92, len(cell.areas))
        assert cell.realised.shape == (len(cell.areas),)
        assert set(cell.n_area) == set(cell.areas)
        assert all(v >= 1 for v in cell.n_area.values())
        assert cell.couriers, "cells without couriers are not returned"
        for courier in cell.couriers:
            assert courier.capacity >= 1
            assert len(courier.tasks) >= 1
            for task in courier.tasks:
                assert task.aoi is None or task.aoi in cell.areas
                assert task.accepted <= cell.planning < min(task.picked, task.due)
