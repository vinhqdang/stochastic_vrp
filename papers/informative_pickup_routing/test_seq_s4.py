"""Tests for study S4 (SIM_SPEC section 11 and 11.1): information-relaxation bounds LB_r and LB_e, local search, certificate.

Toy instances only (test_seq_dp helpers); no LaDe data is read.  Run from this directory: python -m pytest test_seq_s4.py -q
"""

import dataclasses

import numpy as np
import pytest

import seq_dp as D
import seq_ir as I
from test_seq_dp import toy_instance
from test_seq_s2 import weighted_toy

TOL = 1e-9
SEEDS = range(12)


def _toy(seed):
    return toy_instance(seed, n_rows=5, n_tasks=3 + seed % 3)


def _counterexample(fee):
    """One task of a known area, capacity 1, volumes 0..5 over five rows: the realised visit cost varies with the volume
    revealed by the visit, so LB_r(V*) < V_DP (SIM_SPEC 11.1)."""
    base = toy_instance(0, n_rows=5, n_tasks=1)
    task = dataclasses.replace(base.tasks[0], aoi="A")
    inst = dataclasses.replace(base, capacity=1.0, prior=np.array([[0.], [1.], [2.], [3.], [5.]]), areas=["A"],
                               n_area=[2], tasks=[task])
    return inst, fee


def _random_W(seed):
    rng = np.random.default_rng(seed)
    cache = {}

    def W(mask, loc, t, load, S):
        key = (mask, loc, round(t, 6), round(load, 6), S)
        if key not in cache:
            cache[key] = float(rng.uniform(-5.0, 25.0))
        return cache[key]

    return W


# ----- LB_r(0) = V_PI ----------------------------------------------------------------------------------------------
@pytest.mark.parametrize("seed", SEEDS)
def test_realised_bound_at_zero_is_perfect_information(seed):
    s = D._Solver(_toy(seed))
    v_pi = s.mean_over(s.full, s.perfect_information_row)
    assert I.ir_lower_bound(s, I._zero_W, expected=False) == pytest.approx(v_pi, abs=TOL)


@pytest.mark.parametrize("seed", SEEDS)
def test_realised_bound_at_zero_is_perfect_information_with_handoff(seed):
    s = D._Solver(_toy(seed), area_handoff=True)
    v_pi = s.mean_over(s.full, s.perfect_information_row)
    assert I.ir_lower_bound(s, I._zero_W, expected=False) == pytest.approx(v_pi, abs=TOL)


# ----- weak duality for both bounds and any W --------------------------------------------------------------------
@pytest.mark.parametrize("seed", SEEDS)
def test_weak_duality_both_bounds(seed):
    inst = _toy(seed)
    s = D._Solver(inst)
    v_dp, _ = s.dp()
    orders = [tuple(range(s.n)), tuple(reversed(range(s.n))), s.edd_order(range(s.n))]
    Ws = [I._zero_W, _random_W(seed), _random_W(100 + seed)] + [I.fixed_order_value_function(s, o) for o in orders]
    for W in Ws:
        for expected in (False, True):
            assert I.ir_lower_bound(s, W, expected=expected) <= v_dp + TOL


@pytest.mark.parametrize("seed", SEEDS)
def test_weak_duality_with_handoff(seed):
    s = D._Solver(_toy(seed), area_handoff=True)
    v_dp, _ = s.dp()
    for W in (I._zero_W, _random_W(seed), I.fixed_order_value_function(s, tuple(range(s.n)))):
        for expected in (False, True):
            assert I.ir_lower_bound(s, W, expected=expected) <= v_dp + TOL


@pytest.mark.parametrize("seed", range(4))
def test_weak_duality_weighted_rows(seed):
    inst = weighted_toy(seed)
    s = D._Solver(inst)
    v_dp, _ = s.dp()
    for W in (I._zero_W, _random_W(seed), I.fixed_order_value_function(s, tuple(range(s.n)))):
        for expected in (False, True):
            assert I.ir_lower_bound(s, W, expected=expected) <= v_dp + TOL


# ----- strong duality of LB_e; LB_r(V*) <= V_DP ----------------------------------------------------------------
@pytest.mark.parametrize("seed", SEEDS)
def test_expected_bound_strong_duality(seed):
    s = D._Solver(_toy(seed))
    v_dp, _ = s.dp()
    V = I.exact_value_function(s)
    assert V(0, s.START, s.t0, 0.0, s.full) == pytest.approx(v_dp, abs=TOL)
    assert I.ir_lower_bound(s, V, expected=True) == pytest.approx(v_dp, abs=TOL)


@pytest.mark.parametrize("seed", [3, 4, 5])
def test_expected_bound_strong_duality_on_seeds_that_failed_before(seed):
    s = D._Solver(_toy(seed))
    v_dp, _ = s.dp()
    assert I.ir_lower_bound(s, I.exact_value_function(s), expected=True) == pytest.approx(v_dp, abs=TOL)


@pytest.mark.parametrize("seed", [0, 3, 4, 5, 8])
def test_expected_bound_strong_duality_with_handoff(seed):
    s = D._Solver(_toy(seed), area_handoff=True)
    v_dp, _ = s.dp()
    assert I.ir_lower_bound(s, I.exact_value_function(s), expected=True) == pytest.approx(v_dp, abs=TOL)


@pytest.mark.parametrize("fee", [0.0, 2.0, 8.0])
def test_counterexample_expected_bound_is_tight_and_realised_is_not(fee):
    inst, fee = _counterexample(fee)
    s = D._Solver(inst, driver_fee=fee)
    v_dp, _ = s.dp()
    V = I.exact_value_function(s)
    lb_e = I.ir_lower_bound(s, V, expected=True)
    lb_r = I.ir_lower_bound(s, V, expected=False)
    assert lb_e == pytest.approx(v_dp, abs=TOL)
    assert lb_r <= v_dp + TOL
    if fee < 8.0:  # 11.1 counterexample: the realised bound is strictly below V_DP
        assert lb_r < v_dp - 1e-3


def test_counterexample_values_match_spec_amendment():
    inst, _ = _counterexample(0.0)
    s = D._Solver(inst, driver_fee=0.0)
    assert s.dp()[0] == pytest.approx(2.9582600, abs=1e-6)
    assert I.ir_lower_bound(s, I.exact_value_function(s), expected=False) == pytest.approx(2.8585, abs=1e-4)


@pytest.mark.parametrize("seed", SEEDS)
def test_realised_bound_with_V_star_is_below_dp(seed):
    s = D._Solver(_toy(seed))
    v_dp, _ = s.dp()
    assert I.ir_lower_bound(s, I.exact_value_function(s), expected=False) <= v_dp + TOL


# ----- penalty: zero beyond the first visit to an area -----------------------------------------------------------
def test_visit_term_is_realised_cost_for_non_first_visit():
    """Two tasks of the same area: after the first is visited the posterior is single-valued, so both bound variants
    charge the realised visit cost of the second, with no penalty."""
    inst = _toy(2)
    inst = dataclasses.replace(inst, tasks=[dataclasses.replace(t, aoi="A") for t in inst.tasks])
    s = D._Solver(inst)
    W = _random_W(7)
    for r in range(s.R):
        S_first = s.full
        j0 = 0
        groups = s.split(S_first, j0)
        # state after visiting j0 under row r: posterior restricted to the row's value of area A
        S_after = S_first & s.masks[0][float(s.prior[r, 0])]
        mask = 1 << j0
        loc, time, load = j0, 0.0, 0.0
        _, comp, ln = s.visit(s.START, s.t0, 0.0, j0, s.vol_row(j0, r))
        loc, time, load = j0, comp, ln
        for j in range(1, s.n):
            c_r = s.visit(loc, time, load, j, s.vol_row(j, r))[0]
            for expected in (False, True):
                term = I.visit_term(s, W, mask, loc, time, load, j, S_after, r, expected)
                assert term == pytest.approx(c_r, abs=1e-12)


def test_visit_term_zero_penalty_for_unknown_area():
    inst = _toy(1)
    inst = dataclasses.replace(inst, tasks=[dataclasses.replace(t, aoi=None) for t in inst.tasks])
    s = D._Solver(inst)
    W = _random_W(3)
    for r in range(s.R):
        c_r = s.visit(s.START, s.t0, 0.0, 0, s.vol_row(0, r))[0]
        for expected in (False, True):
            term = I.visit_term(s, W, 0, s.START, s.t0, 0.0, 0, s.full, r, expected)
            assert term == pytest.approx(c_r, abs=1e-12)


def test_visit_term_first_visit_penalty_is_nonzero_for_nonconstant_W():
    s = D._Solver(_toy(0))
    W = _random_W(11)
    assert any(abs(I.visit_term(s, W, 0, s.START, s.t0, 0.0, j, s.full, 0, False)
                   - s.visit(s.START, s.t0, 0.0, j, s.vol_row(j, 0))[0]) > 1e-9
               for j in range(s.n) if s.aoi[j] >= 0)


# ----- local search and certificate -------------------------------------------------------------------------------
@pytest.mark.parametrize("seed", SEEDS)
def test_fixed_order_value_is_at_least_V_FIX(seed):
    inst = _toy(seed)
    s = D._Solver(inst)
    v_fix = s.fixed_order()
    order, u_best, u_edd, evals = I.local_search_order(s)
    assert u_best >= v_fix - TOL
    assert u_edd >= v_fix - TOL
    W = I.fixed_order_value_function(s, order)
    assert W(0, s.START, s.t0, 0.0, s.full) == pytest.approx(u_best, abs=TOL)


@pytest.mark.parametrize("seed", SEEDS)
def test_local_search_reaches_V_FIX_on_tiny_instances(seed):
    inst = _toy(seed)  # n = 3..5: all orders can be enumerated
    s = D._Solver(inst)
    v_fix = s.fixed_order()
    _, u_best, _, _ = I.local_search_order(s)
    assert u_best == pytest.approx(v_fix, abs=TOL)


@pytest.mark.parametrize("seed", SEEDS)
def test_certificate_bounds_fixed_order_gap(seed):
    inst = _toy(seed)
    s = D._Solver(inst)
    v_dp, _ = s.dp()
    v_fix = s.fixed_order()
    c = I.certify(inst)
    assert c["cert"] >= v_fix - v_dp - TOL
    assert c["LB"] <= v_dp + TOL
    assert c["LB"] == pytest.approx(max(c["LB_R"], c["LB_E"]), abs=TOL)
    assert c["viol_lb_u"] == 0
    assert c["LB_R0"] == pytest.approx(s.mean_over(s.full, s.perfect_information_row), abs=TOL)


def test_certificate_fields_and_seconds():
    c = I.certify(_toy(0))
    for key in ("n", "areas", "R", "U_EDD", "U_o", "LB_R", "LB_E", "LB_R0", "LB_E0", "LB", "cert", "E_gt_R",
                "evals", "seconds", "order", "viol_lb_u"):
        assert key in c
    assert c["cert"] == pytest.approx(c["U_o"] - c["LB"], abs=1e-12)
    assert c["seconds"] >= 0.0
    assert sorted(c["order"]) == list(range(c["n"]))


def test_nearest_neighbour_order_is_a_permutation_and_greedy():
    s = D._Solver(_toy(4))
    nn = I.nearest_neighbour_order(s)
    assert sorted(nn) == list(range(s.n))
    assert nn[0] == min(range(s.n), key=lambda k: (s.M[s.START][k], k))


def test_fixed_order_value_function_rejects_non_permutation():
    s = D._Solver(_toy(0))
    with pytest.raises(ValueError):
        I.fixed_order_value_function(s, (0, 0, 1))


# ----- runner: checkpoint CSV round trip and summary -------------------------------------------------------------
def _summary_rows(seeds):
    import run_seq_s4 as R
    rows, refs = [], {}
    for k, seed in enumerate(seeds):
        inst = dataclasses.replace(_toy(seed), city="jl", region="R", day_label=f"08-0{k + 1}", hour=8,
                                   courier_id=f"c{k}")
        out = I.certify(inst, driver_fee=8.0)
        rows.append(R._instance_row(inst, out))
        s = D._Solver(inst, driver_fee=8.0)
        refs[("jl", "R", f"08-0{k + 1}", "8", f"c{k}")] = {
            "V_DP": s.dp()[0], "V_FIX": s.fixed_order(), "V_PI": s.mean_over(s.full, s.perfect_information_row)}
    return rows, refs


@pytest.mark.parametrize("part", ["validation", "long"])
def test_checkpoint_round_trip_and_summary(tmp_path, part):
    import run_seq_s4 as R
    rows, refs = _summary_rows([0, 1, 2])
    path = tmp_path / f"s4_{part}_instances.csv"
    stream, writer = R.open_writer(path, R.INST_FIELDS)
    for r in rows:
        writer.writerow(r)
    stream.close()
    loaded = R.load_rows(path)
    assert len(loaded) == len(rows)
    for got, sent in zip(loaded, rows):
        assert isinstance(got["LB"], float) and isinstance(got["n_tasks"], int)
        assert got["LB"] == pytest.approx(float(sent["LB"]), abs=0.0)
        assert got["order"] == sent["order"]
    assert R.read_keys(path) == {R._key(8.0, 1.0, "jl", "R", r["day"], "8", r["courier"]) for r in loaded}
    chosen = {"jl": []}
    summary = tmp_path / f"s4_{part}_summary.md"
    R.write_summary(summary, part, f"s4_{part}", chosen, {"jl": 3}, ["jl"], loaded, [], refs, 3, 1.0, 3)
    text = summary.read_text(encoding="utf-8")
    assert "cert share" in text and "Checks" in text
    if part == "validation":
        assert "Joined with s1_instances.csv: 3 solved tours" in text
        assert "LB_R <= V_DP violations | 0" in text
