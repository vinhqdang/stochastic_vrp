"""Tests for seq_sens.py and the S1 additions to seq_dp.py (SEQ_MODEL.md section 6, S1).  Run from this directory:
python -m pytest test_seq_sens.py -q

Covers: the spread transform; row-vector forms of `visit` and `driver_cost` against the scalar originals; the no-learning
control V_OL against an enumeration of all open-loop plans written from the definition (3 tasks); its ordering with
V_PI, V_DP, V_FIX and V_EDD; the deterministic-prior identity; the driver-fee parameter; the first-action flag.
"""

import dataclasses
import itertools
import math

import numpy as np
import pytest

import seq_dp as D
import seq_sens as SS
from seq_cells import Task
from test_seq_dp import toy_instance, ref_value, ref_driver, BOX, point

TOL = 1e-9


def toy_with_rows(seed, n_rows=5, n_tasks=3):
    return toy_instance(seed, n_rows=n_rows, n_tasks=n_tasks)


# ----- spread transform -------------------------------------------------------------------------------------------
def test_spread_lambda_one_reproduces_prior_up_to_rounding():
    rng = np.random.default_rng(3)
    X = rng.integers(0, 9, size=(92, 3)).astype(float)
    Xp = SS.spread_prior(X, 1.0)
    assert np.allclose(Xp, X, rtol=0, atol=1e-12)


def test_spread_preserves_column_means_without_clipping():
    rng = np.random.default_rng(4)
    X = rng.integers(8, 15, size=(92, 2)).astype(float)   # mean ~11, min 8: 11 + 2(8 - 11) = 5 > 0, no clipping for lam <= 2
    for lam in (1.0, 2.0):
        Xp = SS.spread_prior(X, lam)
        assert np.allclose(Xp.mean(axis=0), X.mean(axis=0), rtol=0, atol=1e-9)


def test_spread_scales_deviations_and_clips_at_zero():
    X = np.array([[0.0], [2.0], [10.0]])          # mean 4
    Xp = SS.spread_prior(X, 4.0)
    assert np.allclose(Xp[:, 0], [0.0, 0.0, 28.0])  # 4 + 4*(0-4) = -12 -> 0; 4 + 4*(2-4) = -4 -> 0; 4 + 4*6 = 28
    Xp = SS.spread_prior(X, 1.0)
    assert np.allclose(Xp[:, 0], X[:, 0])


def test_spread_keeps_equal_values_equal_and_distinct_values_distinct():
    X = np.array([[1.0, 5.0], [1.0, 7.0], [3.0, 5.0], [3.0, 5.0]])
    for lam in (1.0, 4.0, 16.0):
        Xp = SS.spread_prior(X, lam)
        for a in range(2):
            for r in range(4):
                for q in range(4):
                    assert (X[r, a] == X[q, a]) == (Xp[r, a] == Xp[q, a])


def test_spread_instance_changes_only_the_prior():
    inst = toy_with_rows(1)
    inst2 = SS.spread_instance(inst, 4.0)
    assert inst2.tasks == inst.tasks and inst2.capacity == inst.capacity and inst2.n_area == inst.n_area
    assert inst2.areas == inst.areas and inst2.position == inst.position and inst2.depot == inst.depot
    assert inst2.prior.shape == inst.prior.shape
    assert np.allclose(inst2.prior, SS.spread_prior(inst.prior, 4.0))
    assert np.array_equal(inst.prior, toy_with_rows(1).prior)     # original untouched


def test_spread_rejects_bad_lambda():
    with pytest.raises(ValueError):
        SS.spread_prior(np.ones((3, 2)), 0.0)


# ----- row-vector primitives equal the scalar originals -----------------------------------------------------------
@pytest.mark.parametrize("seed", range(6))
def test_visit_rows_equals_scalar_visit(seed):
    inst = toy_with_rows(seed)
    inst = SS.spread_instance(inst, 16.0)          # large volumes, so overflow with several depot trips occurs
    s = D._Solver(inst)
    rng = np.random.default_rng(seed)
    R = s.R
    time = rng.uniform(560.0, 700.0, size=R)
    load = rng.uniform(0.0, s.Q, size=R)
    for j in range(s.n):
        loc = int(rng.integers(0, s.n + 2))
        loc = s.START if loc == s.n + 1 else (s.D if loc == s.n else loc)
        if loc == j:
            loc = s.D
        vols = s._vol_all(j)
        c_vec, comp_vec, ln_vec = s.visit_rows(loc, time, load, j, vols)
        for r in range(R):
            c, comp, ln = s.visit(loc, float(time[r]), float(load[r]), j, s.vol_row(j, r))
            assert math.isclose(c, c_vec[r], rel_tol=0, abs_tol=1e-12)
            assert math.isclose(comp, comp_vec[r], rel_tol=0, abs_tol=1e-12)
            assert math.isclose(ln, ln_vec[r], rel_tol=0, abs_tol=1e-12)


@pytest.mark.parametrize("seed", range(6))
def test_driver_rows_equals_scalar_driver_cost(seed):
    inst = toy_with_rows(seed, n_tasks=4)
    s = D._Solver(inst, driver_fee=2.5)
    rng = np.random.default_rng(seed)
    T = rng.uniform(560.0, 800.0, size=s.R)
    nodes = [0, 2, 3]
    vec = s.driver_rows(nodes, T)
    for r in range(s.R):
        assert math.isclose(vec[r], s.driver_cost(nodes, float(T[r])), rel_tol=0, abs_tol=1e-12)


# ----- V_OL -------------------------------------------------------------------------------------------------------
def plan_cost(s, perm, rets, k, r):
    """One row's cost of an open-loop plan, written from the definition with the scalar primitives."""
    n, Dn, K, M = s.n, s.D, s.K, s.M
    loc, time, load, cost = s.START, s.t0, 0.0, 0.0
    handed = False
    for i in range(n):
        if i == k:
            handed = True
            break
        if i in rets and loc != Dn:
            cost += D.COST_KM * K[loc][Dn]
            time = time + M[loc][Dn]
            loc, load = Dn, 0.0
        j = perm[i]
        c, time, load = s.visit(loc, time, load, j, s.vol_row(j, r))
        cost += c
        loc = j
    if handed:
        return cost + D.COST_KM * K[loc][Dn] + s.driver_cost(list(perm[k:]), time)
    return cost + D.COST_KM * K[loc][Dn]


def brute_open_loop(inst):
    s = D._Solver(inst)
    n = s.n
    best = math.inf
    for perm in itertools.permutations(range(n)):
        for k in range(n + 1):
            for m in range(n + 1):
                for rets in itertools.combinations(range(n), m):
                    tot = sum(plan_cost(s, perm, set(rets), k, r) for r in range(s.R))
                    best = min(best, tot / s.R)
    return best


@pytest.mark.parametrize("seed", range(25))
def test_open_loop_equals_brute_force_enumeration_three_tasks(seed):
    inst = toy_with_rows(seed, n_rows=4, n_tasks=3)
    s = D._Solver(inst)
    assert abs(s.open_loop() - brute_open_loop(inst)) <= TOL


@pytest.mark.parametrize("seed", range(20))
def test_ordering_with_open_loop_on_random_toy_instances(seed):
    inst = toy_with_rows(seed, n_rows=6, n_tasks=4)
    out = D.solve_instance(inst, open_loop=True)
    assert out["V_PI"] <= out["V_DP"] + TOL
    assert out["V_DP"] <= out["V_OL"] + TOL         # the DP can mimic any open-loop plan
    assert out["V_PI"] <= out["V_OL"] + TOL
    assert out["V_FIX"] <= out["V_OL"] + TOL        # open-loop plans are fixed-order policies with fixed choices
    assert out["V_OL"] <= out["V_EDD"] + TOL        # the EDD plan without returns is one of the plans
    assert out["viol_dp_ol"] == out["viol_pi_ol"] == out["viol_fix_ol"] == out["viol_ol_edd"] == 0


@pytest.mark.parametrize("seed", range(10))
def test_deterministic_prior_gives_open_loop_equal_to_dp(seed):
    inst = toy_with_rows(seed, n_rows=5, n_tasks=4)
    inst = dataclasses.replace(inst, prior=np.tile(inst.prior[0], (inst.prior.shape[0], 1)))
    out = D.solve_instance(inst, open_loop=True)
    assert abs(out["V_OL"] - out["V_DP"]) <= TOL
    assert abs(out["V_PI"] - out["V_DP"]) <= TOL


def test_open_loop_reports_and_skips_when_absent():
    out = D.solve_instance(toy_with_rows(0))
    assert "V_OL" not in out
    out = D.solve_instance(toy_with_rows(0), open_loop=True)
    assert "V_OL" in out


# ----- driver fee parameter ---------------------------------------------------------------------------------------
def test_default_fee_equals_explicit_submitted_fee():
    inst = toy_with_rows(5, n_tasks=4)
    a = D.solve_instance(inst)
    b = D.solve_instance(inst, driver_fee=D.DRIVER_FEE)
    for k in ("V_PI", "V_DP", "V_FIX", "V_FV", "V_EDD"):
        assert a[k] == b[k]


def test_lower_fee_never_raises_dp_value():
    inst = toy_with_rows(7, n_tasks=4)
    hi = D.solve_instance(inst, driver_fee=8.0)
    lo = D.solve_instance(inst, driver_fee=0.25)
    assert lo["V_DP"] <= hi["V_DP"] + TOL
    assert lo["V_FIX"] <= hi["V_FIX"] + TOL


# ----- first-action statistic -------------------------------------------------------------------------------------
@pytest.mark.parametrize("seed", range(12))
def test_first_handoff_flag_matches_reference_recursion(seed):
    inst = toy_with_rows(seed, n_rows=4, n_tasks=3)
    out = D.solve_instance(inst)
    rows = list(range(inst.prior.shape[0]))
    v_ref = ref_value(inst, rows, {}, frozenset(), inst.position, "start", inst.planning, 0.0, False)
    hand_ref = 0.1 * _km(inst.position, inst.depot) + ref_driver(inst, list(range(3)), inst.planning)
    assert out["V_DP"] == pytest.approx(v_ref, abs=TOL)
    assert out["first_handoff"] == int(hand_ref <= v_ref + TOL)


def _km(p, q):
    import run_lade_appointment_audit as A
    return A.minutes(p, q) * A.VEHICLE_SPEED / 60.0


def test_first_handoff_flag_consistent_with_direct_comparison_fee_zero():
    inst = toy_with_rows(2, n_rows=4, n_tasks=3)
    out = D.solve_instance(inst, driver_fee=0.0)
    s = D._Solver(inst, driver_fee=0.0)
    hand = 0.1 * s.K[s.START][s.D] + s.driver_cost(list(range(s.n)), s.t0)
    assert out["first_handoff"] == int(hand <= out["V_DP"] + TOL)


def test_split_groups_spread_rows_by_exact_value():
    inst = SS.spread_instance(toy_with_rows(9, n_rows=12, n_tasks=3), 4.0)
    s = D._Solver(inst)
    for a in range(s.prior.shape[1]):
        union = 0
        for x, mk in s.masks[a].items():
            assert union & mk == 0                     # groups are disjoint
            union |= mk
            for r in s.rows_of(mk):
                assert s.prior[r, a] == x              # every row in a group carries the group's value
        assert union == s.full                          # the groups partition all rows


def test_first_handoff_takes_both_values_across_fees():
    """With low driver fees the hand-off is sometimes optimal at the start and sometimes not, so both branches of the
    flag are exercised; each flag agrees with the direct hand-off-versus-DP comparison."""
    seen = set()
    for seed in range(40):
        inst = toy_with_rows(seed, n_rows=4, n_tasks=3)
        for fee in (0.0, 0.25):
            out = D.solve_instance(inst, driver_fee=fee)
            s = D._Solver(inst, driver_fee=fee)
            hand = COST_OF(s) + s.driver_cost(list(range(s.n)), s.t0)
            assert out["first_handoff"] == int(hand <= out["V_DP"] + TOL)
            seen.add(out["first_handoff"])
    assert seen == {0, 1}


def COST_OF(s):
    return D.COST_KM * s.K[s.START][s.D]
