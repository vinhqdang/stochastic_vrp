"""Tests for transvrp/robust/q4.py (Q4 experiment): pathwise greedy robustness on enumerated
sequences, r large equals Bayes, exact expected cost of the randomised greedy against coin
simulation, discretisation round trip, and the real-route advice law against realistic.py."""
from __future__ import annotations

import itertools

import numpy as np
import pytest

from transvrp.robust import q4
from transvrp.robust.lp import solve_rstar
from transvrp.robust.model import make_instance


def _tiny(m=3, gv=(-1, 0, 1), B=1, H=(0.0, 3.0, 2.0, 1.0), E=(0.0, 4.0, 5.0, 6.0, 7.0),
          seed=0):
    rng = np.random.default_rng(seed)
    gv = np.asarray(gv, dtype=np.int64)
    P = [rng.dirichlet(np.ones(len(gv))) for _ in range(m)]
    H = np.asarray(H[:m], dtype=float)
    E = np.asarray(E[: m + 1], dtype=float)
    model = q4.build_model(gv, P, 1.0, np.full(m, gv[0]), np.full(m, gv[-1]), B, H, E, m)
    return model, gv, P, H, E


def _all_sequences(model, gv):
    m = model.sg.m
    return np.array(list(itertools.product(gv.tolist(), repeat=m)), dtype=np.int64)


def _pathprob(seqs, gv, P):
    idx = np.stack([np.searchsorted(gv, seqs[:, k]) for k in range(seqs.shape[1])], 1)
    pr = np.ones(len(seqs))
    for k in range(seqs.shape[1]):
        pr *= P[k][idx[:, k]]
    return pr


def test_greedy_robust_on_all_sequences_and_matches_lp():
    """Enumerate every increment sequence of a tiny instance: the greedy's worst-case regret is
    at most r for every r >= r*, r* equals the exact LP value, and r < r* is infeasible."""
    for seed in range(4):
        model, gv, P, H, E = _tiny(m=3 + seed % 2, seed=seed,
                                   gv=(-1, 0, 1) if seed < 2 else (-2, -1, 0, 1))
        m = model.sg.m
        seqs = _all_sequences(model, gv)
        inst = make_instance([gv.tolist()] * m, model.sg.B,
                             lambda k, w, H=H: float(H[k]), lambda f, w, E=E: float(E[f]),
                             P=[list(p) for p in P])
        rs_lp, _ = solve_rstar(inst)
        assert model.rstar == pytest.approx(rs_lp, abs=1e-8)
        opt = np.minimum(model.sg.E[q4.breach_stop(model.sg, seqs)], model.Hpref[q4.breach_stop(model.sg, seqs)])
        for r in [model.rstar, model.rstar + 0.3, model.rstar + 1.5]:
            cost, _ = q4.greedy_survival(model, seqs, r)
            assert np.max(cost - opt) <= r + 1e-9
        if model.rstar > 1e-6:
            with pytest.raises(ValueError):
                q4.greedy_survival(model, seqs, model.rstar - 1e-3)


def test_greedy_regret_breach_helper_consistent():
    """The regret test above uses the grid increments directly; check the helper on a path that
    breaches at stop 2 (W_2 = 2 > B = 1)."""
    model, gv, P, H, E = _tiny(m=3)
    n = np.array([[1, 1, 0]], dtype=np.int64)
    assert q4.breach_stop(model.sg, n)[0] == 2
    assert model.Hpref[2] == H[1]
    assert min(model.sg.E[2], model.Hpref[2]) == min(E[2], H[1])


def test_r_large_equals_bayes_pathwise():
    model, gv, P, H, E = _tiny(m=4, gv=(-2, -1, 0, 1), B=1, H=(0.0, 4.0, 2.5, 1.0, 0.5),
                               E=(0.0, 6.0, 5.0, 4.0, 3.0, 2.0), seed=7)
    seqs = _all_sequences(model, gv)
    cost_g, _ = q4.greedy_survival(model, seqs, 1e6)
    np.testing.assert_allclose(cost_g, q4.bayes_cost(model, seqs), atol=1e-12)


def test_bayes_pathwise_expectation_is_dp_value():
    model, gv, P, H, E = _tiny(m=3, seed=3)
    seqs = _all_sequences(model, gv)
    pr = _pathprob(seqs, gv, P)
    exp_cost = float(pr @ q4.bayes_cost(model, seqs))
    assert exp_cost == pytest.approx(model.vstar, abs=1e-10)


def test_randomised_expected_cost_matches_coin_simulation():
    """Exact expected cost given a path (survival formula) vs a coin simulation: one U per path,
    handoff at the first decision stop k with U > c_k, breach cost E_f if U <= c_{f-1}."""
    model, gv, P, H, E = _tiny(m=4, gv=(-1, 0, 1, 2), B=2, H=(0.0, 3.0, 2.0, 1.5, 0.5),
                               E=(0.0, 5.0, 4.0, 3.0, 2.5), seed=11)
    m = model.sg.m
    rng = np.random.default_rng(5)
    seqs = np.array([[rng.choice(gv) for _ in range(m)] for _ in range(12)], dtype=np.int64)
    r = model.rstar + 0.2
    exact, surv = q4.greedy_survival(model, seqs, r)
    f = q4.breach_stop(model.sg, seqs)
    N = 200000
    for i in range(len(seqs)):
        U = rng.random(N)
        lim = f[i] - 1 if f[i] > 0 else m - 1
        cost = np.zeros(N)
        done = np.zeros(N, bool)
        for k in range(1, lim + 1):
            hit = (~done) & (U > surv[i, k])
            cost[hit] = model.sg.H[k]
            done |= hit
        if f[i] > 0:
            cost[~done] = model.sg.E[f[i]]
        se = cost.std(ddof=1) / np.sqrt(N)
        assert abs(cost.mean() - exact[i]) <= 3 * se + 1e-12, (i, cost.mean(), exact[i], se)


def test_discretisation_round_trip():
    u = 0.7
    gv = np.arange(-5, 9)
    mu, sd = 0.4, 1.3
    p = q4.pmf_on_grid(gv, mu, sd, u, -5, 8)
    assert p.sum() == pytest.approx(1.0)
    assert np.sum(p * gv) * u == pytest.approx(mu, abs=0.25 * u + 0.02)
    # a value inside the bin of n maps back to n, and out-of-range values are clipped and counted
    lo = np.array([-5, -5]); hi = np.array([8, 8])
    n_true = np.array([[3, -2], [0, 8]], dtype=np.int64)
    g = n_true * u + np.array([[0.3 * u, -0.4 * u], [-0.2 * u, 0.1 * u]])
    n, nc, tot = q4.discretise_paths(g, u, lo, hi)
    np.testing.assert_array_equal(n, n_true)
    assert (nc, tot) == (0, 4)
    n2, nc2, tot2 = q4.discretise_paths(np.array([[100.0 * u, -50.0 * u]]), u, lo, hi)
    np.testing.assert_array_equal(n2, [[8, -5]])
    assert (nc2, tot2) == (2, 2)


def test_advice_law_matches_realistic_on_a_route():
    from transvrp.expa.paths import route_specs
    from transvrp.reseq.gr0 import load_routes
    from transvrp.robust.realistic import route_grid
    rt = load_routes()[0]
    sp = {s.route_id: s for s in route_specs(rt.inst)}[rt.route_id]
    mine = q4.route_advice_model(rt, sp)
    ref = route_grid(rt, sp)
    assert mine.sg.g.tolist() == ref.g.tolist()
    for k in range(mine.sg.m):
        np.testing.assert_allclose(mine.sg.P[k], ref.P[k], atol=1e-14)
    assert mine.sg.B == ref.B
    # the lower load end of the grid covers every reachable load
    assert mine.sg.wlo <= mine.sg.m * int(mine.sg.g.min())
