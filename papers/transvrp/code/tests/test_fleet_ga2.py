"""Fast tests for the G-A2 reusable-vehicle prototype (synthetic fleets, no data files)."""
from __future__ import annotations

import numpy as np
import pytest
from scipy.optimize import linprog

from transvrp.fleet import ga1
from transvrp.fleet import ga2
from transvrp.fleet.dual_bound import ab_terms
from transvrp.fleet.ga1 import (FleetRoute, clairvoyant_terms, draw_test, draw_train,
                                event_order, fit_route, route_tables, simulate_fleet, stop_demand)
from transvrp.fleet.ga2 import (DayContext, _day_lp, bound_days, busy_durations, cbase_from,
                                draw_joint, draw_return_noise, fit_route_vec, geometry_from_matrix,
                                route_terms, simulate, tables_for_route)


def synth_fleet(R=3, m=4, seed=0, slack=2.0):
    rng = np.random.default_rng(seed)
    fleet = []
    for _ in range(R):
        pbar = rng.uniform(1.0, 3.0, m)
        dbar = rng.uniform(1.0, 3.0, m)
        H = np.linspace(0.5, 1.5, m)
        E = np.full(m, 4.0)
        t = np.cumsum(rng.uniform(1.0, 2.0, m))
        fleet.append(FleetRoute(m=m, B=float(slack * pbar.sum() / m), H=H, E=E, t=t,
                                pbar=pbar, dbar=dbar))
    return fleet


def synth_base(fleet, seed=5):
    rng = np.random.default_rng(seed)
    return [rng.uniform(2.0, 6.0, rd.m) for rd in fleet]


@pytest.fixture(scope="module")
def world():
    fleet = synth_fleet()
    a = 0.3
    n = 300
    g_test = draw_test(fleet, a, n=n)
    g_train = [draw_train(rd, pos, a)[:1500] for pos, rd in enumerate(fleet)]
    lambdas = np.linspace(0.0, 4.0, 5)
    tabs = [route_tables(rd, g_train[i], g_test[i], lambdas) for i, rd in enumerate(fleet)]
    W = [np.cumsum(g, axis=1) for g in g_test]
    events = event_order(fleet)
    cb = [np.ones(rd.m) for rd in fleet]
    mine = [tables_for_route(rd, g_train[i], [W[i]], lambdas, cb[i]) for i, rd in enumerate(fleet)]
    return dict(fleet=fleet, g_test=g_test, g_train=g_train, lambdas=lambdas, tabs=tabs, W=W,
                events=events, mine=mine, cb=cb, n=n, a=a)


def _ctx(w, T, tabs=None, starts=None, events=None, cb=None):
    tabs = tabs if tabs is not None else [
        {"price": m["price"][0], "rent": m["rent"][0]} for m in w["mine"]]
    starts = starts if starts is not None else [rd.t for rd in w["fleet"]]
    events = events if events is not None else w["events"]
    cb = cb if cb is not None else w["cb"]
    return DayContext(w["fleet"], starts, events, w["W"], T, tabs, cb, w["lambdas"])


def test_fit_route_vec_constant_equals_ga1(world):
    fleet, g_train = world["fleet"], world["g_train"]
    for pos, rd in enumerate(fleet):
        for lam in world["lambdas"]:
            ref = fit_route(rd, g_train[pos], float(lam))
            new = fit_route_vec(rd, g_train[pos], np.full(rd.m, float(lam)))
            assert new.V_lagr == ref.V_lagr
            assert new.V_cost == ref.V_cost
            assert new.p_handoff == ref.p_handoff
            for k in ref.models:
                x = np.linspace(-5, 5, 40)
                np.testing.assert_array_equal(new.models[k][0].predict(x), ref.models[k][0].predict(x))
                np.testing.assert_array_equal(new.models[k][1].predict(x), ref.models[k][1].predict(x))


def test_tables_match_ga1_route_tables(world):
    for pos, rd in enumerate(world["fleet"]):
        ref = world["tabs"][pos]["C"]
        mine = world["mine"][pos]["price"][0]
        np.testing.assert_array_equal(mine, ref)


def test_oneshot_without_offsets_matches_ga1(world):
    fleet, W, lambdas, tabs = world["fleet"], world["W"], world["lambdas"], world["tabs"]
    events = world["events"]
    T = busy_durations(synth_base(fleet), *draw_return_noise(world["n"], len(fleet), 4, 1), None)
    ctx = _ctx(world, T)
    for K in (1, 2, 3):
        fc = simulate(ctx, "fcfs", K)
        ref = simulate_fleet("fcfs", K, fleet, W, tabs, lambdas, events)
        np.testing.assert_allclose(fc["cost"], ref["cost"], rtol=0, atol=1e-9)
        np.testing.assert_allclose(fc["handoffs"], ref["handoffs"])
        for g in (1, 3):
            st = simulate(ctx, "price", K, g=g)
            ref_s = simulate_fleet("static", K, fleet, W, tabs, lambdas, events, lam_star=g)
            np.testing.assert_allclose(st["cost"], ref_s["cost"], rtol=0, atol=1e-9)


def test_busy_count_never_exceeds_K(world):
    fleet = world["fleet"]
    zeta, Zf = draw_return_noise(world["n"], len(fleet), 4, 2)
    T = busy_durations(synth_base(fleet), zeta, Zf, (0.3, 0.2))
    ctx = _ctx(world, T)
    for K in (1, 2):
        rec: list = []
        out = simulate(ctx, "price", K, g=2, record=rec)
        assert out["handoffs"].sum() > 0
        for tev, _, _ in rec:
            busy = np.zeros(world["n"], dtype=int)
            for tj, Tj, gj in rec:
                busy += (gj & (tj <= tev) & (tev < tj + Tj)).astype(int)
            assert busy.max() <= K


def test_tiny_return_equals_unconstrained(world):
    fleet = world["fleet"]
    base = synth_base(fleet)
    zeta, Zf = draw_return_noise(world["n"], len(fleet), 4, 3)
    tiny = busy_durations([b * 1e-9 for b in base], zeta, Zf, (0.0, 0.0))
    ctx_tiny = _ctx(world, tiny)
    ctx_inf = _ctx(world, busy_durations(base, zeta, Zf, None))
    for pol, g in (("fcfs", None), ("price", 2), ("rent", 2)):
        a = simulate(ctx_tiny, pol, 2, g=g)
        b = simulate(ctx_inf, pol, len(fleet), g=g)
        np.testing.assert_allclose(a["cost"], b["cost"], rtol=0, atol=1e-9)
        np.testing.assert_allclose(a["handoffs"], b["handoffs"])
        assert a["refused"].sum() == 0


def test_route_terms_matches_dual_ab(world):
    fleet, W = world["fleet"], world["W"]
    rng = np.random.default_rng(9)
    for rd, Wr in zip(fleet, W):
        M = np.zeros((Wr.shape[0], rd.m + 1))
        M[:, 1:] = np.cumsum(rng.standard_normal((Wr.shape[0], rd.m)) * 0.3, axis=1)
        A, b = route_terms(rd, M, Wr)
        a_ref, b_ref = ab_terms(M, Wr, rd)
        np.testing.assert_allclose(A.min(axis=1), a_ref)
        np.testing.assert_allclose(b, b_ref)


def _starts_pad(fleet):
    mm = max(rd.m for rd in fleet)
    S = np.zeros((len(fleet), mm))
    for r, rd in enumerate(fleet):
        S[r, :rd.m] = rd.t
    return S, mm


def test_lp_m0_oneshot_equals_topK(world):
    fleet, W = world["fleet"], world["W"]
    S, mm = _starts_pad(fleet)
    As, bs, Ts = [], [], []
    for rd, Wr in zip(fleet, W):
        A, b = route_terms(rd, np.zeros((Wr.shape[0], rd.m + 1)), Wr)
        As.append(np.pad(A, ((0, 0), (0, mm - rd.m)), constant_values=np.inf))
        bs.append(b)
        Ts.append(np.full((Wr.shape[0], mm), np.inf))
    A, b, T = np.stack(As), np.stack(bs), np.stack(Ts)
    c0, s = zip(*(clairvoyant_terms(rd, Wr) for rd, Wr in zip(fleet, W)))
    c0, s = np.array(c0), np.array(s)
    for K in (1, 2, 3, len(fleet)):
        lp = bound_days(A, b, S, T, K)
        top = -np.sort(-s, axis=0)[:K].sum(axis=0) if K > 0 else 0.0
        ref = c0.sum(axis=0) - top
        np.testing.assert_allclose(lp, ref, rtol=0, atol=1e-6)


def _brute_lp(gain, starts, dur, K):
    rr, kk = np.nonzero(gain > 0)
    if rr.size == 0:
        return 0.0
    g = gain[rr, kk]
    st = starts[rr, kk]
    en = st + dur[rr, kk]
    routes = np.unique(rr)
    A_ub, b_ub = [], []
    for r in routes:
        A_ub.append((rr == r).astype(float))
        b_ub.append(1.0)
    for i in range(rr.size):
        row = ((st <= st[i]) & (st[i] < en)).astype(float)
        A_ub.append(row)
        b_ub.append(float(K))
    res = linprog(-g, A_ub=np.array(A_ub), b_ub=np.array(b_ub), bounds=(0, 1), method="highs")
    return -res.fun


def test_lp_filtered_equals_brute_force():
    rng = np.random.default_rng(4)
    R, m = 4, 5
    for trial in range(40):
        gain = rng.normal(1.0, 2.0, (R, m))
        starts = np.sort(rng.uniform(0, 10, (R, m)), axis=1)
        dur = rng.uniform(0.5, 6.0, (R, m))
        dur[rng.random((R, m)) < 0.2] = np.inf
        for K in (1, 2, 3, 4):
            assert abs(_day_lp(gain, starts, dur, K) - _brute_lp(gain, starts, dur, K)) < 1e-6


def test_lp_bound_below_every_policy(world):
    fleet, W = world["fleet"], world["W"]
    n = world["n"]
    S, mm = _starts_pad(fleet)
    zeta, Zf = draw_return_noise(n, len(fleet), 4, 6)
    T_list = busy_durations(synth_base(fleet), zeta, Zf, (0.3, 0.2))
    ctx = _ctx(world, T_list)
    As, bs = [], []
    for rd, Wr in zip(fleet, W):
        A, b = route_terms(rd, np.zeros((Wr.shape[0], rd.m + 1)), Wr)
        As.append(np.pad(A, ((0, 0), (0, mm - rd.m)), constant_values=np.inf))
        bs.append(b)
    A, b = np.stack(As), np.stack(bs)
    Tpad = np.stack([np.pad(x, ((0, 0), (0, mm - x.shape[1])), constant_values=0.0) for x in T_list])
    for K in (1, 2):
        bnd = bound_days(A, b, S, Tpad, K)
        for pol, g in (("fcfs", None), ("price", 2), ("rent", 2)):
            cost = simulate(ctx, pol, K, g=g)["cost"]
            d = cost - bnd
            m_, se_ = d.mean(), d.std(ddof=1) / np.sqrt(n)
            assert m_ > -3 * se_, (pol, K, m_, se_)


def test_draw_joint_matches_ga1_draw_test(world):
    fleet = world["fleet"]
    a = world["a"]
    ref = draw_test(fleet, a, n=300)
    mine = draw_joint(fleet, a, ga2.TEST_SEED, 300)
    for x, y in zip(ref, mine):
        np.testing.assert_array_equal(x, y)


def test_geometry_from_matrix_by_hand():
    rng = np.random.default_rng(11)
    D = rng.uniform(1.0, 5.0, (6, 6))
    scale = 2.0
    route = [2, 4, 1]
    g = geometry_from_matrix(D, scale, route, 3)
    p = [0, 2, 4, 1, 0]
    legs = np.array([D[p[i], p[i + 1]] for i in range(4)]) / scale
    np.testing.assert_allclose(g["clock"], np.cumsum(legs)[:3])
    np.testing.assert_allclose(g["base"], [D[0, 2] / scale + legs[1:].sum(),
                                           D[0, 4] / scale + legs[2:].sum(),
                                           D[0, 1] / scale + legs[3:].sum()])
    assert abs(g["dur"] - legs.sum()) < 1e-12
    cb = cbase_from([g, g])
    assert abs(np.concatenate([c[:2] for c in cb]).mean() - 1.0) < 1e-12
