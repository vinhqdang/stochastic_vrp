"""Tests for study S2c (SIM_SPEC section 9): the policies P5o (best fixed order base) and P4e (EDD-head deterministic base),
and the unchanged P2-P5.  Small toy instances only; no LaDe data is read.  Run from this directory:
python -m pytest test_seq_s2c.py -q
"""

import dataclasses
import itertools

import numpy as np
import pytest

import seq_dp as D
import seq_policies as P
from seq_cells import Task
from test_seq_dp import point, toy_instance
from test_seq_s2 import product_prior, weighted_toy

# P2-P5 values of the code before S2c was added (recorded from the unchanged module; repr of float64).
GOLDEN_P2_P5 = {
    0: {"P2": "8.14922868615346", "P3": "9.366191488038556", "P4": "8.14922868615346", "P5": "8.14922868615346"},
    1: {"P2": "8.250176581465757", "P3": "9.75944427631107", "P4": "8.250176581465757", "P5": "8.250176581465757"},
    2: {"P2": "5.337504368691129", "P3": "9.963908692180711", "P4": "5.337504368691129", "P5": "5.337504368691129"},
    3: {"P2": "7.353587697037458", "P3": "8.378302899708649", "P4": "6.901206028138998", "P5": "7.25701420536334"},
    4: {"P2": "9.608771566723174", "P3": "10.870914846028102", "P4": "8.658998585986692", "P5": "9.608771566723174"},
    5: {"P2": "12.991528477087", "P3": "13.415764622639616", "P4": "12.429300232200553", "P5": "12.975263594207467"},
}


def _engine(inst):
    s = D._Solver(inst, area_handoff=True)
    sp = P.make_product_solver(inst, product_prior(inst), D.DRIVER_FEE)
    return s, P.PolicyEngine(s, sp)


def edd_dominant_instance(prior_rows=None):
    """Two tasks in two areas where the EDD order (task 1: near the depot, due 3 min after t0) is strictly best:
    visiting task 1 first is on time, visiting task 0 (5 km north, due 60 min) first makes task 1 late and costs travel.
    Capacity is never binding (volumes at most 4 with n_area 1), the driver fee (8) exceeds any saving, and a return
    to the depot is a detour.  Every order of the two tasks is therefore a fixed visiting plan, EDD is the optimum."""
    depot = point(0.0, 0.0)
    t0 = 600.0
    tasks = [Task(id="c-0", aoi="A", stop=point(0.0, 0.05), opened=t0, due=t0 + 60.0, accepted=0.0, picked=t0 + 500.0),
             Task(id="c-1", aoi="B", stop=point(0.0, 0.002), opened=t0, due=t0 + 3.0, accepted=0.0, picked=t0 + 500.0)]
    if prior_rows is None:
        prior_rows = [[0.0, 1.0], [2.0, 0.0], [1.0, 3.0]]
    return D.Instance(city="jl", region="R", day_label="08-01", hour=8, courier_id="c", planning=t0,
                      position=depot, depot=depot, capacity=10.0, tasks=tasks, areas=["A", "B"], n_area=[1, 1],
                      prior=np.asarray(prior_rows, dtype=float), weights=None)


def single_task_instance():
    inst = edd_dominant_instance()
    return dataclasses.replace(inst, tasks=inst.tasks[:1], areas=["A"], n_area=[1],
                               prior=np.asarray([[0.0], [2.0], [1.0]]), weights=None)


# ----- the existing policies are unchanged ---------------------------------------------------------------------------
@pytest.mark.parametrize("seed", range(6))
def test_p2_to_p5_values_unchanged_from_the_previous_code(seed):
    inst = weighted_toy(seed)
    pol = P.policy_values(inst, product_prior(inst))
    assert set(pol) == {"P2", "P3", "P4", "P5"}
    for k, ref in GOLDEN_P2_P5[seed].items():
        assert repr(float(pol[k])) == ref, (seed, k)


@pytest.mark.parametrize("seed", range(4))
def test_explicit_kinds_argument_matches_default_for_p2_to_p5(seed):
    inst = weighted_toy(seed)
    default = P.policy_values(inst, product_prior(inst))
    explicit = P.policy_values(inst, product_prior(inst), kinds=P.POLICIES)
    assert default == explicit


def test_default_policies_tuple_is_unchanged():
    assert P.POLICIES == ("P2", "P3", "P4", "P5")
    assert P.EXTRA == ("P5o", "P4e")


# ----- ordering -------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("seed", range(12))
def test_p5o_and_p4e_at_least_v_dp(seed):
    inst = weighted_toy(seed) if seed % 2 else weighted_toy(seed, n_tasks=4)
    out = D.solve_instance(inst, area_handoff=True)
    pol = P.policy_values(inst, product_prior(inst), kinds=("P5o", "P4e"))
    for k, v in pol.items():
        assert v >= out["V_DP"] - 1e-9, (seed, k, v, out["V_DP"])


@pytest.mark.parametrize("seed", range(6))
def test_p5o_and_p4e_at_least_v_dp_on_unweighted_toys(seed):
    inst = toy_instance(seed)
    out = D.solve_instance(inst, area_handoff=True)
    pol = P.policy_values(inst, product_prior(inst), kinds=("P5o", "P4e"))
    for k, v in pol.items():
        assert v >= out["V_DP"] - 1e-9, (seed, k)


def test_edd_dominant_instance_has_edd_as_the_optimal_order():
    inst = edd_dominant_instance()
    s = D._Solver(inst, area_handoff=True)
    assert s.edd_order(range(2)) == (1, 0)
    best = min(s.fixed_value({}, perm, s.START, s.t0, 0.0, s.full) for perm in itertools.permutations(range(2)))
    edd = s.fixed_value({}, (1, 0), s.START, s.t0, 0.0, s.full)
    assert edd == pytest.approx(best, abs=1e-12)
    assert best < s.fixed_value({}, (0, 1), s.START, s.t0, 0.0, s.full) - 1.0


# ----- equality cases -------------------------------------------------------------------------------------------------
def test_one_task_left_gives_p4e_equal_p4_and_p5o_equal_p5():
    inst = single_task_instance()
    out = D.solve_instance(inst, area_handoff=True)
    pol = P.policy_values(inst, product_prior(inst), kinds=("P4", "P4e", "P5", "P5o"))
    assert pol["P4e"] == pytest.approx(pol["P4"], abs=1e-12)
    assert pol["P5o"] == pytest.approx(pol["P5"], abs=1e-12)
    assert pol["P4"] == pytest.approx(out["V_DP"], abs=1e-9)     # one task: every rule is the optimum


def test_edd_is_the_only_relevant_order_gives_p4e_equal_p4_and_p5o_equal_p5():
    inst = edd_dominant_instance()
    pol = P.policy_values(inst, product_prior(inst), kinds=("P4", "P4e", "P5", "P5o"))
    assert pol["P4e"] == pytest.approx(pol["P4"], abs=1e-9)
    assert pol["P5o"] == pytest.approx(pol["P5"], abs=1e-9)


def test_edd_dominant_instance_policies_are_optimal():
    inst = edd_dominant_instance()
    out = D.solve_instance(inst, area_handoff=True)
    pol = P.policy_values(inst, product_prior(inst), kinds=P.ALL_KINDS)
    for k, v in pol.items():
        assert v == pytest.approx(out["V_DP"], abs=1e-9), k


# ----- base values ----------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("seed", range(6))
def test_p5o_base_is_min_over_orders_and_below_p5_base(seed):
    inst = weighted_toy(seed, n_tasks=4)
    s, eng = _engine(inst)
    rem = tuple(range(s.n))
    for S in (s.full, s.masks[0][s.vals[0][0]] if s.vals[0] else s.full):
        val = eng.base("P5o", 0, s.START, s.t0, 0.0, S)
        ref = min(D._Solver(inst, area_handoff=True).fixed_value({}, perm, s.START, s.t0, 0.0, S)
                  for perm in itertools.permutations(rem))
        assert val == pytest.approx(ref, abs=1e-9)
        assert val <= eng.base("P5", 0, s.START, s.t0, 0.0, S) + 1e-9


@pytest.mark.parametrize("seed", range(6))
def test_p4e_base_is_at_least_p4_base(seed):
    """The EDD-head restriction can only raise the deterministic base (a minimum over a smaller set)."""
    inst = weighted_toy(seed, n_tasks=4)
    s, eng = _engine(inst)
    assert eng.base("P4e", 0, s.START, s.t0, 0.0, s.full) >= eng.base("P4", 0, s.START, s.t0, 0.0, s.full) - 1e-9


def test_p4e_memo_is_separate_from_p4_memo():
    inst = weighted_toy(1, n_tasks=4)
    s, eng = _engine(inst)
    eng.base("P4", 0, s.START, s.t0, 0.0, s.full)
    eng.base("P4e", 0, s.START, s.t0, 0.0, s.full)
    _, memo4 = eng._w4[s.full]
    _, memo4e = eng._w4e[s.full]
    assert memo4 is not memo4e
    assert len(memo4e) > 0


# ----- value equals the row simulation --------------------------------------------------------------------------------
@pytest.mark.parametrize("seed", range(6))
def test_p5o_and_p4e_value_equals_weighted_row_simulation(seed):
    inst = weighted_toy(seed, n_tasks=3)
    s = D._Solver(inst, area_handoff=True)
    sp = P.make_product_solver(inst, product_prior(inst), D.DRIVER_FEE)
    eng = P.PolicyEngine(s, sp)
    w = np.asarray(inst.weights, dtype=float)
    for kind in P.EXTRA:
        rec = eng.value(kind)
        sim = sum(w[r] * eng.simulate_row(kind, r) for r in range(inst.prior.shape[0]))
        assert rec == pytest.approx(sim, abs=1e-9), kind


@pytest.mark.parametrize("seed", range(3))
def test_p5o_and_p4e_value_equals_row_simulation_with_four_tasks(seed):
    inst = weighted_toy(seed + 10, n_tasks=4)
    s = D._Solver(inst, area_handoff=True)
    sp = P.make_product_solver(inst, product_prior(inst), D.DRIVER_FEE)
    eng = P.PolicyEngine(s, sp)
    w = np.asarray(inst.weights, dtype=float)
    for kind in P.EXTRA:
        rec = eng.value(kind)
        sim = sum(w[r] * eng.simulate_row(kind, r) for r in range(inst.prior.shape[0]))
        assert rec == pytest.approx(sim, abs=1e-9), kind


def test_unknown_kind_is_rejected():
    inst = weighted_toy(0)
    s, eng = _engine(inst)
    with pytest.raises(ValueError):
        eng.value("P6")


# ----- runner helpers (synthetic toy instance; the worker and the reproduction check) ---------------------------------
def test_worker_returns_ordered_quantities_on_a_toy_instance():
    import run_seq_s2b as B
    import run_seq_s2c as C
    from test_seq_dp import toy_instance as ti
    inst = ti(2)
    status, _, out = C.solve_job((inst, 4.82, 0.17, 8.0, 0.5), B.scenario_spike)
    assert status == "ok"
    for k in ("P4", "P5", "P5o", "P4e"):
        assert out[k] >= out["V_DP"] - 1e-9, k
    assert out["R"] == 4 and out["capacity"] == float(int(out["capacity"]))


def test_reproduction_check_is_zero_on_identical_rows_and_flags_differences():
    import run_seq_s2c as C
    base = {"c": 4.82, "rho": 0.17, "fee": 8.0, "q": 0.5, "city": "jl", "region": "R", "day": "08-01", "hour": 8,
            "courier": "c1", "V_DP": 1.0, "P4": 1.2, "P5": 1.3}
    other = dict(base, day="08-02", courier="c2")
    rows = [dict(base), dict(other)]
    ref = [dict(base), dict(other)]
    rep = C.reproduction(rows, ref)
    assert rep["matched"] == 2 and rep["missing"] == 0 and rep["worst"] == 0.0
    ref[1] = dict(other, P5=1.3 + 1e-6)
    rep = C.reproduction(rows, ref)
    assert rep["max_abs"]["P5"] == pytest.approx(1e-6)
    assert rep["max_abs"]["V_DP"] == 0.0


def test_s2c_grids_have_expected_sizes():
    import run_seq_s2c as C
    assert len(C.SPIKE_SETTINGS) == 24 and C.LADE_POINT in C.SPIKE_SETTINGS
    assert len(C.S2_SETTINGS) == 27
    assert all(s[3] == 0.5 for s in C.SPIKE_SETTINGS + C.S2_SETTINGS)


def test_load_rows_converts_s2c_columns_and_setting_stats_runs(tmp_path):
    import run_seq_s2c as R
    path = tmp_path / "rows.csv"
    head = "c,rho,fee,q,city,region,day,hour,courier,n_tasks,n_areas,R,capacity,V_DP,P4,P5,P5o,P4e,states,seconds\n"
    body = "".join(f"4.82,0.0,8.0,0.5,jl,1,08-0{d},10,7,3,2,4,5.0,1.0,1.1,1.2,1.05,1.15,10,0.01\n"
                   for d in (1, 2, 3))
    path.write_text(head + body, encoding="utf-8")
    rows = R.load_rows(path)
    assert all(isinstance(r[k], float) for r in rows for k in ("P5o", "P4e", "V_DP"))
    st = R.setting_stats(rows)
    assert st is not None
