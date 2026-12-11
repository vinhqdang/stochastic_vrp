"""Tests for transvrp/robust (THEORY_V5.md): sequence-form LP, budget-level DP,
single-coin layered form, closed forms, counterexamples."""
from __future__ import annotations

import numpy as np
import pytest

from transvrp.robust.experiments import diamond, random_instance, repeated_danger
from transvrp.robust.fast import Grid
from transvrp.robust.lp import solve_frontier, solve_rstar
from transvrp.robust.model import build_tree, make_instance
from transvrp.robust.policies import (budget_dp, evaluate, frontier_closed_form,
                                      greedy_box_plan, greedy_survival_plan,
                                      layered_frontier, markov_frontier,
                                      per_stage_clip_plan, rstar_formula,
                                      sandwich_frontier, stubborn_cautious)
from transvrp.robust.rstar_pairs import pair_lower_bound


def test_one_decision_ski_rental():
    inst = make_instance([[0], [0, 1]], 0, 3.0, 10.0, P=[[1.0], [0.5, 0.5]])
    rs, _ = solve_rstar(inst)
    assert rs == pytest.approx(3 * 7 / 10)
    # advice pi=0.5: pi E = 5 > H = 3, Bayes hands off; frontier = (1 - r/H)(pi E - H)
    for r in [2.1, 2.5, 3.0]:
        F, _ = solve_frontier(inst, r)
        assert F == pytest.approx(max(0, 1 - r / 3) * (5 - 3), abs=1e-9)


@pytest.mark.parametrize("var_E", [False, True])
def test_dp_layered_equal_lp(var_E):
    rng = np.random.default_rng(100 + var_E)
    for _ in range(25):
        inst = random_instance(rng, m_hi=5, var_E=var_E)
        tree = build_tree(inst)
        rs, _ = solve_rstar(inst, tree)
        assert rs == pytest.approx(rstar_formula(inst), abs=1e-8)
        for r in [rs, rs + 0.3]:
            F, _ = solve_frontier(inst, r, tree)
            D, c = budget_dp(inst, r, tree)
            Lf, _ = layered_frontier(inst, r)
            R, C = evaluate(inst, c, tree)
            assert R <= r + 1e-7
            assert D == pytest.approx(F, abs=1e-8) and C == pytest.approx(F, abs=1e-8)
            assert Lf == pytest.approx(F, abs=1e-8)


def test_closed_form_and_greedy_constant_costs():
    rng = np.random.default_rng(7)
    for _ in range(25):
        inst = random_instance(rng, m_hi=5)
        tree = build_tree(inst)
        H, E = inst.const_costs
        dS, dC = stubborn_cautious(inst)
        assert dS / (E - H) + dC / H <= 1 + 1e-9          # Theorem 4 key inequality
        rs = rstar_formula(inst)
        for r in [rs, rs + 0.2 * H]:
            F, _ = solve_frontier(inst, r, tree)
            assert frontier_closed_form(inst, r) == pytest.approx(F, abs=1e-8)
            R, C = evaluate(inst, greedy_survival_plan(inst, r, tree), tree)
            assert R <= r + 1e-7 and C == pytest.approx(F, abs=1e-8)


def test_per_stage_clipping_loses_robustness():
    for n in [2, 3, 4]:
        inst = repeated_danger(n, 1.0, 2.0, 0.05)
        tree = build_tree(inst)
        R, _ = evaluate(inst, per_stage_clip_plan(inst, 0.5, tree), tree)
        assert R == pytest.approx(1 - 0.5 ** n)
        assert rstar_formula(inst) == pytest.approx(0.5)


def test_greedy_fails_with_variable_breach_cost():
    """Section 5.3 counterexample: a later, costlier breach caps survival downstream and
    the cap should be met by handing off early, not by clipping the later Bayes action."""
    Et = {2: 2.0, 3: 4.0}
    inst = make_instance([[0], [1, 2], [0, 2]], 1, 1.0, lambda f, w: Et[f],
                         P=[[1.0], [0.67, 0.33], [0.88, 0.12]])
    tree = build_tree(inst)
    r = 1.05
    F, _ = solve_frontier(inst, r, tree)
    R, C = evaluate(inst, greedy_box_plan(inst, r, tree), tree)
    assert R <= r + 1e-9
    assert F == pytest.approx(0.01196, abs=1e-5)
    assert C == pytest.approx(0.22646, abs=1e-5)


def test_markov_kw_strictly_worse_on_diamond():
    inst = diamond(1.0, 2.0, 0.05)
    tree = build_tree(inst)
    F, _ = budget_dp(inst, 0.5, tree)
    Mk, _ = markov_frontier(inst, 0.5, tree, starts=10)
    assert F == pytest.approx(0.0415, abs=1e-4)
    assert Mk > F + 0.3


def test_pair_bound_valid_variable_costs():
    rng = np.random.default_rng(4)
    for _ in range(20):
        inst = random_instance(rng, m_lo=3, m_hi=5, var_E=True, var_H=True)
        rs, _ = solve_rstar(inst)
        assert pair_lower_bound(inst) <= rs + 1e-8


def test_sandwich_variable_costs():
    rng = np.random.default_rng(41)
    for _ in range(15):
        inst = random_instance(rng, m_lo=3, m_hi=5, var_E=True, var_H=True)
        tree = build_tree(inst)
        rs, _ = solve_rstar(inst, tree)
        r = rs + 1.0
        F, _ = solve_frontier(inst, r, tree)
        lo, up, plan = sandwich_frontier(inst, r, tree)
        assert lo <= F + 1e-8 <= up + 2e-8
        if plan is not None:
            assert evaluate(inst, plan, tree)[0] <= r + 1e-7


def test_fast_grid_matches_layered():
    rng = np.random.default_rng(3)
    for _ in range(8):
        m = int(rng.integers(3, 5))
        g = list(range(-2, 3))
        P = [rng.dirichlet(np.ones(5)) for _ in range(m)]
        B = int(rng.integers(1, 4))
        Ef = lambda f, W, B=B: 2.0 + 0.5 * (np.asarray(W) - B) + 0.1 * f
        inst = make_instance([g] * m, B, 1.0, lambda f, w: float(Ef(f, w)),
                             P=[list(p) for p in P])
        rs, _ = solve_rstar(inst)
        gr = Grid(m, g, P, B, 1.0, Ef, -2 * m)
        for r in [rs + 0.05, rs + 0.4]:
            assert gr.frontier(r)[0] == pytest.approx(layered_frontier(inst, r)[0], abs=1e-9)
