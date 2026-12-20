"""Tests for study S3 (SIM_SPEC section 10): seq_dependence (value function, policy, realised costs, tables, bound, closed
forms) and the run_seq_s3 helpers.  Small toy instances only, plus sim_law tables for the closed-form checks.  Run from this
directory: python -m pytest test_seq_s3.py -q
"""

import dataclasses
import math

import numpy as np
import pytest

import run_seq_s3 as R
import seq_dependence as SD
import seq_dp as D
import sim_law as L
from test_seq_dp import toy_instance
from test_seq_s2 import weighted_toy

ZERO = 1e-9


def _solver(inst, area_handoff):
    return D._Solver(inst, area_handoff=area_handoff)


def _product_instance(inst):
    """The instance with P replaced by its own product of marginals (a product law by construction)."""
    rows, w = SD.product_table(inst.prior, inst.weights)
    return dataclasses.replace(inst, prior=rows, weights=w)


# ----- value function equals the DP; policy recursion equals V_DP ------------------------------------------------------
@pytest.mark.parametrize("seed", range(8))
@pytest.mark.parametrize("area_handoff", [False, True])
def test_optimal_value_function_equals_dp_exactly(seed, area_handoff):
    inst = weighted_toy(seed, n_tasks=3 + seed % 2) if seed % 2 else toy_instance(seed, n_tasks=3)
    s = _solver(inst, area_handoff)
    val, V = SD.optimal_value_function(s)
    assert val == s.dp()[0]
    assert V(0, s.START, s.t0, 0.0, s.full) == val


@pytest.mark.parametrize("seed", range(8))
@pytest.mark.parametrize("area_handoff", [False, True])
def test_choose_optimal_policy_value_equals_v_dp(seed, area_handoff):
    inst = weighted_toy(seed, n_tasks=4) if seed % 2 else toy_instance(seed, n_tasks=4)
    s = _solver(inst, area_handoff)
    v_dp, V = SD.optimal_value_function(s)
    assert SD.policy_recursion_value(s, V) == pytest.approx(v_dp, abs=ZERO)


def test_choose_optimal_attains_the_value_at_every_visited_state():
    inst = weighted_toy(3, n_tasks=3)
    s = _solver(inst, True)
    v_dp, V = SD.optimal_value_function(s)
    mask, loc, t, load, S = 0, s.START, s.t0, 0.0, s.full
    what, a, payload = SD.choose_optimal(s, V, mask, loc, t, load, S)
    assert what in ("visit", "return", "driver", "area")
    assert v_dp == pytest.approx(V(mask, loc, t, load, S), abs=ZERO)


def test_choose_optimal_breaks_exact_ties_by_task_index():
    """Two identical unknown-area tasks (same stop and window): the visits of task 0 and task 1 tie exactly, and the
    PolicyEngine order (visits by task index first) returns task 0."""
    base = toy_instance(0, n_tasks=2)
    t = base.tasks[0]
    twin = dataclasses.replace(t, id="c-twin", aoi=None)
    tasks = [dataclasses.replace(t, aoi=None), twin]
    inst = dataclasses.replace(base, tasks=tasks, capacity=100.0)
    s = _solver(inst, False)
    _, V = SD.optimal_value_function(s)
    c0, comp0, ln0 = s.visit(s.START, s.t0, 0.0, 0, 1.0)
    c1, comp1, ln1 = s.visit(s.START, s.t0, 0.0, 1, 1.0)
    assert c0 == c1 and comp0 == comp1 and ln0 == ln1
    q0 = c0 + V(1, 0, comp0, ln0, s.full)
    q1 = c1 + V(2, 1, comp1, ln1, s.full)
    assert q0 == pytest.approx(q1, abs=1e-12)
    assert SD.choose_optimal(s, V, 0, s.START, s.t0, 0.0, s.full) == ("visit", 0, None)


# ----- path sums and the bound ------------------------------------------------------------------------------------------
@pytest.mark.parametrize("seed", range(8))
@pytest.mark.parametrize("area_handoff", [False, True])
def test_path_sums_equal_recursion_values(seed, area_handoff):
    inst = weighted_toy(seed, n_tasks=3) if seed % 2 else toy_instance(seed, n_tasks=3)
    out = SD.dependence_values(inst, area_handoff=area_handoff)
    assert out["sum_P"] == pytest.approx(out["V_DP"], abs=ZERO)
    assert out["sum_Q"] == pytest.approx(out["V_Q"], abs=ZERO)


@pytest.mark.parametrize("seed", range(10))
@pytest.mark.parametrize("area_handoff", [False, True])
def test_independent_p_gives_v_ind_equal_v_dp_and_tv_zero(seed, area_handoff):
    inst = _product_instance(weighted_toy(seed, n_tasks=3) if seed % 2 else toy_instance(seed, n_tasks=3))
    out = SD.dependence_values(inst, area_handoff=area_handoff)
    assert out["V_IND"] == pytest.approx(out["V_DP"], abs=ZERO)
    assert out["TV"] == pytest.approx(0.0, abs=1e-12)
    assert out["chi2"] == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize("seed", range(12))
@pytest.mark.parametrize("area_handoff", [False, True])
def test_correlated_toys_satisfy_v_ind_ge_v_dp_and_bound(seed, area_handoff):
    inst = weighted_toy(seed, n_tasks=3 + seed % 2) if seed % 2 else toy_instance(seed, n_tasks=3)
    out = SD.dependence_values(inst, area_handoff=area_handoff)
    gap = out["V_IND"] - out["V_DP"]
    assert gap >= -ZERO, (seed, gap)
    assert gap <= out["bound"] + ZERO, (seed, gap, out["bound"])
    assert out["TV"] <= 0.5 * math.sqrt(out["chi2"]) + ZERO


def test_bound_and_gap_on_a_strongly_correlated_table():
    """Two areas perfectly correlated (x = (0,0) w.p. 0.3, (2,2) w.p. 0.7): the product Q has the off-diagonal points
    (0,2), (2,0) outside supp P, so the extension (switch to pi^Q) is exercised.  Hand-computed: Q = 0.09, 0.21, 0.21,
    0.49 on (0,0), (0,2), (2,0), (2,2); TV = 0.5 * (0.21 + 0.21 + 0.21 + 0.21) = 0.42; chi2 = 0.21^2/0.09 + ... ."""
    inst = toy_instance(1, n_tasks=3)
    inst = dataclasses.replace(inst, prior=np.asarray([[0.0, 0.0], [2.0, 2.0]]), weights=np.asarray([0.3, 0.7]))
    out = SD.dependence_values(inst, area_handoff=True)
    assert out["rows_P"] == 2 and out["rows_Q"] == 4
    assert out["TV"] == pytest.approx(0.42, abs=1e-12)
    expected_chi2 = 0.21 ** 2 / 0.09 + 0.21 ** 2 / 0.21 + 0.21 ** 2 / 0.21 + 0.21 ** 2 / 0.49
    assert out["chi2"] == pytest.approx(expected_chi2, abs=1e-12)
    assert out["V_IND"] - out["V_DP"] >= -ZERO
    assert out["V_IND"] - out["V_DP"] <= out["bound"] + ZERO
    assert out["sum_P"] == pytest.approx(out["V_DP"], abs=ZERO)
    assert out["sum_Q"] == pytest.approx(out["V_Q"], abs=ZERO)


def test_extension_matches_plain_policy_on_the_support_of_p():
    inst = toy_instance(2, n_tasks=3)
    rows, w = SD.merge_rows(inst.prior, inst.weights)
    qrows, qw = SD.product_table(rows, w)
    sP = _solver(dataclasses.replace(inst, prior=rows, weights=w), True)
    sQ = _solver(dataclasses.replace(inst, prior=qrows, weights=qw), True)
    _, VP = SD.optimal_value_function(sP)
    _, VQ = SD.optimal_value_function(sQ)
    for r in range(rows.shape[0]):
        x = tuple(float(v) for v in rows[r])
        plain = SD.realised_cost(sP, VP, x)
        ext = SD.realised_cost(sP, VP, x, extension=(sQ, VQ))
        assert ext == pytest.approx(plain, abs=ZERO)


def test_reveal_of_a_value_outside_the_table_empties_the_row_set():
    inst = toy_instance(0, n_tasks=3)
    s = _solver(inst, False)
    assert SD._reveal(s, s.full, 0, 12345.0) == 0
    first = s.vals[0][0]
    assert SD._reveal(s, s.full, 0, first) == s.masks[0][first]


# ----- tables ---------------------------------------------------------------------------------------------------------
def test_merge_rows_sums_identical_rows_and_normalises():
    prior = np.asarray([[0.0, 1.0], [0.0, 1.0], [2.0, 1.0]])
    rows, p = SD.merge_rows(prior, None)
    assert rows.shape == (2, 2) and p.sum() == pytest.approx(1.0, abs=1e-15)
    d = {tuple(r): float(q) for r, q in zip(rows.tolist(), p.tolist())}
    assert d[(0.0, 1.0)] == pytest.approx(2.0 / 3.0, abs=1e-15)
    assert d[(2.0, 1.0)] == pytest.approx(1.0 / 3.0, abs=1e-15)
    rows2, p2 = SD.merge_rows(prior, np.asarray([1.0, 3.0, 4.0]))
    assert p2.sum() == pytest.approx(1.0, abs=1e-15) and np.all(p2 > 0)
    d2 = {tuple(r): float(q) for r, q in zip(rows2.tolist(), p2.tolist())}
    assert d2[(0.0, 1.0)] == pytest.approx(4.0 / 8.0, abs=1e-15)


def test_merge_rows_drops_zero_weight_rows_and_rejects_bad_weights():
    rows, p = SD.merge_rows(np.asarray([[0.0], [1.0]]), np.asarray([0.0, 1.0]))
    assert rows.shape == (1, 1) and p == pytest.approx([1.0])
    with pytest.raises(ValueError):
        SD.merge_rows(np.asarray([[0.0]]), np.asarray([-1.0]))


def test_product_table_has_product_rows_and_marginal_weights():
    prior = np.asarray([[0.0, 1.0], [0.0, 2.0], [3.0, 2.0]])
    w = np.asarray([0.5, 0.25, 0.25])
    rows, q = SD.product_table(prior, w)
    assert rows.shape == (4, 2)                      # 2 values of area 0 x 2 values of area 1
    assert q.sum() == pytest.approx(1.0, abs=1e-15)
    # marginal of area 0 at value 0 is 0.75; of area 1 at value 2 is 0.5
    d = {tuple(r): p for r, p in zip(rows.tolist(), q.tolist())}
    assert d[(0.0, 2.0)] == pytest.approx(0.75 * 0.5)
    assert d[(3.0, 1.0)] == pytest.approx(0.25 * 0.5)     # area 1 takes 1.0 only on row 0 (weight 0.5)


def test_product_table_size_limit_raises_before_building():
    prior = np.asarray([[float(i), float(i)] for i in range(10)])
    with pytest.raises(SD.ProductTooLarge):
        SD.product_table(prior, None, max_rows=50)
    rows, _ = SD.product_table(prior, None, max_rows=100)
    assert rows.shape == (100, 2)


def test_tv_and_chi2_on_a_hand_checked_pair():
    P = (np.asarray([[0.0], [1.0]]), np.asarray([0.8, 0.2]))
    Q = (np.asarray([[0.0], [1.0]]), np.asarray([0.5, 0.5]))
    assert SD.tv_distance(P, Q) == pytest.approx(0.3)
    assert SD.chi2(P, Q) == pytest.approx((0.3 ** 2) / 0.5 + (0.3 ** 2) / 0.5)
    assert SD.tv_distance(P, P) == 0.0 and SD.chi2(P, P) == 0.0


def test_chi2_is_infinite_when_p_charges_outside_q():
    P = (np.asarray([[0.0], [1.0]]), np.asarray([0.5, 0.5]))
    Q = (np.asarray([[0.0]]), np.asarray([1.0]))
    assert math.isinf(SD.chi2(P, Q))


# ----- closed forms against the exact chi2 of the sim_law tables ------------------------------------------------------
MUS = np.asarray([1.0, 2.0, 0.5, 3.0])


@pytest.mark.parametrize("m", [1, 2, 3, 4])
@pytest.mark.parametrize("rho", [0.0, 0.17, 0.5, 0.9])
def test_chi2_three_level_closed_form_equals_exact(m, rho):
    lv, p, X = L.merged_table(MUS[:m], 0.6, rho)
    exact = SD.chi2((X, p), SD.product_table(X, p))
    assert exact == pytest.approx(SD.chi2_three_level(rho, m), abs=1e-9)
    assert SD.nondegenerate_areas(X) == m


@pytest.mark.parametrize("m", [1, 2, 3, 4])
@pytest.mark.parametrize("rho", [0.0, 0.17, 0.5, 0.9])
@pytest.mark.parametrize("p,cv", [(0.04, 2.41), (0.04, 4.82), (0.2, 1.0)])
def test_chi2_spike_closed_form_equals_exact(m, rho, p, cv):
    lv, pr, X = L.spike_merged_table(MUS[:m], cv, rho, p)
    exact = SD.chi2((X, pr), SD.product_table(X, pr))
    assert exact == pytest.approx(SD.chi2_spike(rho, m, p), abs=1e-9)


def test_closed_forms_at_the_boundaries():
    assert SD.chi2_three_level(0.0, 3) == pytest.approx(0.0, abs=1e-15)
    assert SD.chi2_spike(0.0, 3, 0.04) == pytest.approx(0.0, abs=1e-15)
    assert SD.chi2_three_level(0.5, 0) == pytest.approx(0.0, abs=1e-15)
    assert SD.chi2_spike(0.5, 0, 0.04) == pytest.approx(0.0, abs=1e-15)


def test_degenerate_area_is_excluded_from_m():
    mu = np.asarray([1.0, 0.0, 2.0])
    lv, p, X = L.merged_table(mu, 0.6, 0.5)
    assert SD.nondegenerate_areas(X) == 2
    exact = SD.chi2((X, p), SD.product_table(X, p))
    assert exact == pytest.approx(SD.chi2_three_level(0.5, 2), abs=1e-9)


# ----- runner helpers: worker, checkpoints, summary --------------------------------------------------------------------
def test_s2b_worker_on_a_toy_instance_is_ordered_and_matches_closed_form():
    inst = toy_instance(4, n_tasks=3)
    status, _, out = R.solve_job((inst, 4.82, 0.17, 8.0, 0.5), "s2b")
    assert status == "ok", out
    assert out["V_IND"] - out["V_DP"] >= -ZERO
    assert out["V_IND"] - out["V_DP"] <= out["bound"] + ZERO
    assert out["chi2"] == pytest.approx(out["chi2_closed"], abs=1e-9)
    assert out["q_rho0_diff"] <= 1e-9


def test_lade_worker_on_a_toy_instance_uses_the_spread_instance_and_no_handoff():
    inst = toy_instance(5, n_tasks=3)
    status, _, out = R.solve_job((inst, None, None, 8.0, None), "lade")
    assert status == "ok", out
    assert math.isnan(out["chi2_closed"]) and math.isnan(out["q_rho0_diff"])
    assert out["sum_P"] == pytest.approx(out["V_DP"], abs=ZERO)


def test_worker_reports_product_skip_for_a_large_table(monkeypatch):
    inst = toy_instance(6, n_tasks=3)
    monkeypatch.setattr(SD, "PRODUCT_ROW_LIMIT", 1)
    status, _, payload = R.solve_job((inst, None, None, 8.0, None), "lade")
    assert status == "product"


def test_checkpoint_loader_converts_numbers_and_summary_runs(tmp_path):
    """Regression: string columns of a checkpoint must not reach arithmetic (the S2 loader converts only its own columns)."""
    inst = toy_instance(7, n_tasks=3)
    status, job, out = R.solve_job((inst, 0.25, 0.5, 8.0, 0.5), "s2b")
    assert status == "ok", out
    path = tmp_path / "inst.csv"
    stream, writer = R.open_writer(path, R.SOLVED_FIELDS)
    base = {"c": R._opt(0.25), "rho": R._opt(0.5), "fee": R._opt(8.0), "q": R._opt(0.5), "city": inst.city,
            "region": inst.region, "day": inst.day_label, "hour": inst.hour, "courier": inst.courier_id,
            "n_tasks": len(inst.tasks), "n_areas": len(inst.areas)}
    vals = {k: repr(float(out[k])) for k in ("capacity", "V_DP", "V_Q", "V_IND", "TV", "chi2", "chi2_closed", "osc_D",
                                              "bound", "sum_P", "sum_Q", "q_rho0_diff")}
    writer.writerow({**base, **vals, "R": out["R"], "rows_P": out["rows_P"], "rows_Q": out["rows_Q"], "m": out["m"],
                     "states_P": out["states_P"], "states_Q": out["states_Q"], "seconds": f"{out['seconds']:.3f}"})
    stream.close()
    rows = R.load_csv(path)
    assert isinstance(rows[0]["V_DP"], float) and isinstance(rows[0]["rows_P"], int)
    assert isinstance(rows[0]["c"], float) and rows[0]["hour"] == str(inst.hour)
    st = R.setting_stats(rows)
    assert math.isfinite(st["ind"][2])
    assert R.violations_of(rows)["V_IND >= V_DP"] == 0
    summary = tmp_path / "s.md"
    R.write_summary(summary, "s2b", rows, [], [(0.25, 0.5, 8.0, 0.5)], 1, {"jl": 1}, {"matched": 0, "missing": 0,
                                                                              "max_abs": float("nan")}, 0.0, 1)
    assert summary.read_text(encoding="utf-8").startswith("# S3")


def test_checkpoint_loader_handles_empty_parameter_cells_for_lade(tmp_path):
    inst = toy_instance(8, n_tasks=3)
    status, job, out = R.solve_job((inst, None, None, 8.0, None), "lade")
    assert status == "ok", out
    path = tmp_path / "lade.csv"
    stream, writer = R.open_writer(path, R.SOLVED_FIELDS)
    base = {"c": "", "rho": "", "fee": "8.0", "q": "", "city": inst.city, "region": inst.region, "day": inst.day_label,
            "hour": inst.hour, "courier": inst.courier_id, "n_tasks": 3, "n_areas": len(inst.areas)}
    vals = {k: repr(float(out[k])) for k in ("capacity", "V_DP", "V_Q", "V_IND", "TV", "chi2", "chi2_closed", "osc_D",
                                              "bound", "sum_P", "sum_Q", "q_rho0_diff")}
    writer.writerow({**base, **vals, "R": out["R"], "rows_P": out["rows_P"], "rows_Q": out["rows_Q"], "m": out["m"],
                     "states_P": out["states_P"], "states_Q": out["states_Q"], "seconds": "0.1"})
    stream.close()
    rows = R.load_csv(path)
    assert rows[0]["c"] is None and rows[0]["q"] is None and math.isnan(rows[0]["chi2_closed"])
    assert R.violations_of(rows)["sum_P = V_DP"] == 0
    assert R._rkey(rows[0]) == R._key(None, None, 8.0, None, inst.city, inst.region, inst.day_label, inst.hour,
                                      inst.courier_id)


def test_grid_sizes_match_the_spec():
    assert len(R.LAW_SETTINGS["s2"]) == 27 and all(s[3] == 0.5 for s in R.LAW_SETTINGS["s2"])
    assert len(R.LAW_SETTINGS["s2b"]) == 24 and R.LADE_POINT in R.LAW_SETTINGS["s2b"]
    assert R.LAW_SETTINGS["lade"] == ((None, None, 8.0, None),)
    assert R.LAWS["lade"]["area_handoff"] is False
    assert R.LAWS["s2"]["area_handoff"] is True and R.LAWS["s2b"]["area_handoff"] is True
