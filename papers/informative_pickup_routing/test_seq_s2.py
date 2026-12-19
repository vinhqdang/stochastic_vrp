"""Tests for the S2 extensions: row weights and area hand-off in seq_dp (SIM_SPEC steps 1-2) and policies P2-P5
(seq_policies, SIM_SPEC step 4).  Run from this directory: python -m pytest test_seq_s2.py -q

The weighted, hand-off reference below is written from the definitions (plain loops, no bitmasks, no memo), like
test_seq_dp.ref_value, which it extends with row weights and the area hand-off action.
"""

import dataclasses

import numpy as np
import pytest

import run_lade_appointment_audit as A
import seq_dp as D
import seq_policies as P
import sim_law as L
from seq_cells import Task
from test_seq_dp import point, ref_driver, ref_visit, toy_instance


def weighted_toy(seed, n_rows=5, n_tasks=3):
    inst = toy_instance(seed, n_rows=n_rows, n_tasks=n_tasks)
    rng = np.random.default_rng(1000 + seed)
    w = rng.uniform(0.2, 1.0, size=n_rows)
    return dataclasses.replace(inst, weights=w / w.sum())


def product_prior(inst):
    """All level vectors of a toy instance's two areas at equal weights: the product law used by the policies."""
    mu = inst.prior.mean(axis=0)
    lv, p, X = L.merged_table(mu, 0.5, 0.0)
    return X


# ----- weighted, hand-off reference (definitions only) -------------------------------------------------------------
def ref_w(inst, rows, w, obs, handed, visited, loc_pt, loc_id, time, load, last_return, handoff):
    dep = inst.depot
    n = len(inst.tasks)
    unv = [j for j in range(n) if j not in visited and j not in handed]
    back = 0.1 * ref_km(loc_pt, dep)
    if not unv:
        return back
    best = back + ref_driver(inst, unv, time)
    if not last_return and loc_id != "depot":
        best = min(best, back + ref_w(inst, rows, w, obs, handed, visited, dep, "depot",
                                      time + A.minutes(loc_pt, dep), 0.0, True, handoff))
    if handoff:
        for a in range(len(inst.areas)):
            ts = [j for j in unv if inst.tasks[j].aoi == inst.areas[a]]
            if ts:
                cand = ref_driver(inst, ts, time) + ref_w(inst, rows, w, obs, handed | set(ts), visited, loc_pt,
                                                          loc_id, time, load, last_return, handoff)
                best = min(best, cand)
    for j in unv:
        task = inst.tasks[j]
        if task.aoi is None or task.aoi in obs:
            v = 1.0 if task.aoi is None else 1.0 + obs[task.aoi] / inst.n_area[inst.areas.index(task.aoi)]
            c, comp, ln = ref_visit(inst, loc_pt, time, load, j, v)
            value = c + ref_w(inst, rows, w, obs, handed, visited | {j}, task.stop, j, comp, ln, False, handoff)
        else:
            col = inst.areas.index(task.aoi)
            total_w = sum(w[q] for q in rows)
            value = 0.0
            for r in rows:
                x = float(inst.prior[r, col])
                c, comp, ln = ref_visit(inst, loc_pt, time, load, j, 1.0 + x / inst.n_area[col])
                rows_r = [q for q in rows if float(inst.prior[q, col]) == x]
                obs_r = dict(obs)
                obs_r[task.aoi] = x
                sub = ref_w(inst, rows_r, w, obs_r, handed, visited | {j}, task.stop, j, comp, ln, False, handoff)
                value += (w[r] / total_w) * (c + sub)
        best = min(best, value)
    return best


def ref_km(p, q):
    return A.minutes(p, q) * A.VEHICLE_SPEED / 60.0


def ref_total_w(inst, handoff):
    rows = list(range(inst.prior.shape[0]))
    w = np.asarray(inst.weights, dtype=float) if inst.weights is not None else np.ones(len(rows))
    w = w / w.sum()
    return ref_w(inst, rows, list(w), {}, set(), set(), inst.position, "start", inst.planning, 0.0, False, handoff)


# ----- row weights ----------------------------------------------------------------------------------------------
@pytest.mark.parametrize("seed", range(6))
def test_explicit_uniform_weights_equal_default_path(seed):
    inst = toy_instance(seed)
    R = inst.prior.shape[0]
    base = D.solve_instance(inst, open_loop=True)
    wt = D.solve_instance(dataclasses.replace(inst, weights=np.full(R, 1.0 / R)), open_loop=True)
    for k in ("V_PI", "V_DP", "V_FIX", "V_FV", "V_EDD", "V_OL"):
        assert wt[k] == pytest.approx(base[k], abs=1e-9)


@pytest.mark.parametrize("seed", range(10))
def test_weighted_dp_matches_weighted_reference(seed):
    inst = weighted_toy(seed)
    out = D.solve_instance(inst)
    assert out["V_DP"] == pytest.approx(ref_total_w(inst, handoff=False), abs=1e-9)


@pytest.mark.parametrize("seed", range(8))
def test_weighted_dp_with_handoff_matches_reference(seed):
    inst = weighted_toy(seed)
    out = D.solve_instance(inst, area_handoff=True)
    assert out["V_DP"] == pytest.approx(ref_total_w(inst, handoff=True), abs=1e-9)


def test_weighted_perfect_information_is_weighted_mean():
    inst = weighted_toy(2)
    s = D._Solver(inst)
    per_row = [s.perfect_information_row(r) for r in range(inst.prior.shape[0])]
    w = np.asarray(inst.weights)
    out = D.solve_instance(inst)
    assert out["V_PI"] == pytest.approx(float(np.dot(w / w.sum(), per_row)), abs=1e-9)


def test_frac_and_wsum_are_consistent():
    inst = weighted_toy(4)
    s = D._Solver(inst)
    for j in range(s.n):
        for Sg, _ in s.split(s.full, j):
            assert s.frac(Sg, s.full) == pytest.approx(s.wsum(Sg) / s.wsum(s.full))
    assert s.wsum(s.full) == pytest.approx(1.0)


def test_rows_beyond_64_are_supported():
    inst = toy_instance(3, n_rows=243, n_tasks=3)
    w = np.full(243, 1.0 / 243)
    inst = dataclasses.replace(inst, weights=w)
    out = D.solve_instance(inst, area_handoff=True)
    assert out["V_PI"] <= out["V_DP"] + 1e-9
    assert out["V_DP"] <= out["V_FIX"] + 1e-9


def test_zero_weight_rejected():
    inst = toy_instance(0)
    w = np.ones(inst.prior.shape[0])
    w[0] = 0.0
    with pytest.raises(ValueError):
        D._Solver(dataclasses.replace(inst, weights=w))


# ----- area hand-off -----------------------------------------------------------------------------------------------
@pytest.mark.parametrize("seed", range(20))
def test_handoff_ordering(seed):
    inst = toy_instance(seed) if seed % 2 == 0 else weighted_toy(seed)
    on = D.solve_instance(inst, area_handoff=True, open_loop=True)
    off = D.solve_instance(inst, area_handoff=False, open_loop=True)
    tol = 1e-9
    assert on["V_PI"] <= on["V_DP"] + tol
    assert on["V_DP"] <= on["V_FIX"] + tol
    assert on["V_DP"] <= on["V_OL"] + tol
    assert on["V_PI"] <= on["V_OL"] + tol
    for k in ("V_PI", "V_DP", "V_FIX", "V_OL"):
        assert on[k] <= off[k] + tol
    assert on["V_FV"] == pytest.approx(off["V_FV"], abs=1e-12)     # V_FV is the submitted model: no hand-off
    assert on["viol_dp_fix"] == on["viol_pi_dp"] == on["viol_dp_ol"] == 0


def test_handoff_hand_checked_case():
    """Hand-checked case where the area hand-off is strictly better than every flag-off plan.

    Task 0 (area A) lies 1 km north of the depot and must be served by 14:00-style window closing 4 min after t0; its
    volume is 61 parcels (X = 60, n_A = 1) with Q = 1, so the courier's own visit costs about 120 depot trips.
    Task 1 (unknown area) lies 1 km south of the depot, is open from t0 + 2 min and has no deadline; the courier starts there.

    With the hand-off at t0 the driver serves task 0 on time (2.4 min drive, window closes at t0 + 4), and the courier
    serves task 1 at its start point (no travel, waits 2 min) and drives back: value = driver({0}, t0) + 0.1 * km(G, depot).
    Flag off, hand-all at t0 costs the same return plus a driver tour through both tasks (2 km longer); serving task 1
    first and handing task 0 off afterwards makes the driver late (+1.5); visiting task 0 costs about 120 km of trips.
    So flag on < flag off, and the flag-on value is the expression above exactly.
    """
    depot = point(0.0, 0.0)
    north = point(0.0, 0.009)     # about 1 km
    south = point(0.0, -0.009)    # about 1 km, the courier's start
    t0 = 600.0
    tasks = [Task(id="c-0", aoi="A", stop=north, opened=t0, due=t0 + 4.0, accepted=0.0, picked=t0 + 900.0),
             Task(id="c-1", aoi=None, stop=south, opened=t0 + 2.0, due=t0 + 500.0, accepted=0.0, picked=t0 + 900.0)]
    inst = D.Instance(city="jl", region="R", day_label="08-01", hour=8, courier_id="c", planning=t0,
                      position=south, depot=depot, capacity=1.0, tasks=tasks, areas=["A"], n_area=[1],
                      prior=np.array([[60.0]]), weights=None)
    s = D._Solver(inst, area_handoff=True)
    drv = s.driver_cost([0], t0)
    late_free = D.DRIVER_FEE + D.DRIVER_KM_RATE * (s.K[s.D][0] + s.K[0][s.D])
    assert drv == pytest.approx(late_free, abs=1e-9)           # on time: no late charge
    expected_on = drv + D.COST_KM * s.K[s.START][s.D]
    on = D.solve_instance(inst, area_handoff=True)
    off = D.solve_instance(inst, area_handoff=False)
    assert on["V_DP"] == pytest.approx(expected_on, abs=1e-9)
    assert off["V_DP"] > on["V_DP"] + 1e-6
    # The optimal first action is the hand-off of area A, not a visit.
    assert P.PolicyEngine(s, P.make_product_solver(inst, np.ones((1, 1)) * 60.0, D.DRIVER_FEE)).choose(
        "P5", 0, s.START, s.t0, 0.0, s.full)[0] == "area"


# ----- policies ----------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("seed", range(12))
def test_policies_are_at_least_v_dp(seed):
    inst = weighted_toy(seed)
    out = D.solve_instance(inst, area_handoff=True)
    pol = P.policy_values(inst, product_prior(inst))
    for k, v in pol.items():
        assert v >= out["V_DP"] - 1e-9, (k, v, out["V_DP"])


@pytest.mark.parametrize("seed", range(12))
def test_p3_at_least_v_fix(seed):
    inst = weighted_toy(seed)
    out = D.solve_instance(inst, area_handoff=True)
    pol = P.policy_values(inst, product_prior(inst))
    assert pol["P3"] >= out["V_FIX"] - 1e-9


@pytest.mark.parametrize("seed", range(6))
def test_policy_value_equals_row_simulation(seed):
    """The recursion's value equals the weighted average of the policy's realised cost over the rows, each row
    simulated along its own path with the same action rule (independent check of the expectation and the filtering)."""
    inst = weighted_toy(seed, n_tasks=3)
    s = D._Solver(inst, area_handoff=True)
    sp = P.make_product_solver(inst, product_prior(inst), D.DRIVER_FEE)
    eng = P.PolicyEngine(s, sp)
    w = np.asarray(inst.weights, dtype=float)
    for kind in P.POLICIES:
        rec = eng.value(kind)
        sim = sum(w[r] * eng.simulate_row(kind, r) for r in range(inst.prior.shape[0]))
        assert rec == pytest.approx(sim, abs=1e-9), kind


def test_deterministic_table_p4_equals_v_dp():
    inst = toy_instance(3)
    row = inst.prior[1].copy()
    inst = dataclasses.replace(inst, prior=np.tile(row, (inst.prior.shape[0], 1)), weights=None)
    out = D.solve_instance(inst, area_handoff=True)
    pol = P.policy_values(inst, np.tile(row, (4, 1)))
    assert pol["P4"] == pytest.approx(out["V_DP"], abs=1e-9)
    for k, v in pol.items():
        assert v >= out["V_DP"] - 1e-9


def test_deterministic_table_policies_at_least_v_dp_and_p2_p3_p5_can_differ():
    """On a single-row table P2, P3 and P5 use EDD recourse, which need not be optimal.  Only the inequality is
    guaranteed; here the bound is checked on several seeds, and P4 equals V_DP on every one of them."""
    for seed in range(6):
        inst = toy_instance(seed)
        row = inst.prior[0].copy()
        inst = dataclasses.replace(inst, prior=row[None, :], weights=None)
        out = D.solve_instance(inst, area_handoff=True)
        pol = P.policy_values(inst, np.tile(row, (4, 1)))
        assert pol["P4"] == pytest.approx(out["V_DP"], abs=1e-9)
        for k in ("P2", "P3", "P5"):
            assert pol[k] >= out["V_DP"] - 1e-9
