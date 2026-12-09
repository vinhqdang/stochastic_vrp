"""Fast tests for the G-A1 standby-vehicle prototype (synthetic fleets, no data files)."""
from __future__ import annotations

import numpy as np
import pytest

from transvrp.fleet.ga1 import (FleetRoute, POLICIES, clairvoyant_terms, draw_test,
                                draw_train, event_order, fit_route, route_lagr,
                                route_tables, simulate_fleet, stop_demand)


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


@pytest.fixture(scope="module")
def world():
    fleet = synth_fleet()
    a = 0.3
    g_test = draw_test(fleet, a, n=300)
    g_train = [draw_train(rd, pos, a) for pos, rd in enumerate(fleet)]
    # draw_train uses N_TRAIN days; shrink for speed by slicing
    g_train = [g[:1500] for g in g_train]
    lambdas = np.linspace(0.0, 4.0, 5)
    tabs = [route_tables(rd, g_train[i], g_test[i], lambdas) for i, rd in enumerate(fleet)]
    W = [np.cumsum(g, axis=1) for g in g_test]
    events = event_order(fleet)
    return fleet, g_train, g_test, W, lambdas, tabs, events


def test_k0_equals_none(world):
    fleet, _, _, W, lambdas, tabs, events = world
    none = simulate_fleet("none", 0, fleet, W, tabs, lambdas, events)
    for pol in ("fcfs", "static", "clearing"):
        out = simulate_fleet(pol, 0, fleet, W, tabs, lambdas, events, lam_star=2)
        np.testing.assert_allclose(out["cost"], none["cost"])
        assert out["handoffs"].sum() == 0


def test_fcfs_with_k_equal_r_matches_independent_lam0_routes(world):
    fleet, _, _, W, lambdas, tabs, events = world
    out = simulate_fleet("fcfs", len(fleet), fleet, W, tabs, lambdas, events)
    indep = np.zeros(W[0].shape[0])
    for r, rd in enumerate(fleet):
        cst, _ = route_lagr(rd, W[r], tabs[r], lambdas)
        indep += cst[0]
    np.testing.assert_allclose(out["cost"], indep, rtol=0, atol=1e-9)


@pytest.mark.parametrize("K", [1, 2])
@pytest.mark.parametrize("pol", POLICIES)
def test_cost_never_below_clairvoyant_per_day(world, K, pol):
    fleet, _, _, W, lambdas, tabs, events = world
    c0s, ss = zip(*(clairvoyant_terms(rd, Wr) for rd, Wr in zip(fleet, W)))
    c0 = np.array(c0s)
    s = np.array(ss)
    bound = c0.sum(axis=0) - (-np.sort(-s, axis=0)[:K].sum(axis=0))
    out = simulate_fleet(pol, K, fleet, W, tabs, lambdas, events, lam_star=1)
    assert np.all(out["cost"] >= bound - 1e-9)


@pytest.mark.parametrize("K", [1, 2, 4])
@pytest.mark.parametrize("pol", ["fcfs", "static", "clearing"])
def test_handoffs_per_day_at_most_k(world, K, pol):
    fleet, _, _, W, lambdas, tabs, events = world
    out = simulate_fleet(pol, K, fleet, W, tabs, lambdas, events, lam_star=1)
    assert out["handoffs"].max() <= K


def test_pi_hat_in_unit_interval(world):
    tabs = world[5]
    for tab in tabs:
        assert np.all(tab["PI"] >= 0.0) and np.all(tab["PI"] <= 1.0)
        assert np.all(tab["PH"] >= 0.0) and np.all(tab["PH"] <= 1.0)


def test_huge_price_never_hands_off(world):
    fleet, g_train, g_test, *_ = world
    rd = fleet[0]
    fit = fit_route(rd, g_train[0], 1e9)
    assert fit.p_handoff == 0.0
    tab = route_tables(rd, g_train[0], g_test[0], np.array([1e9]))
    cst, ho = route_lagr(rd, np.cumsum(g_test[0], axis=1), tab, np.array([1e9]))
    assert ho.sum() == 0


def test_v_lagr_nondecreasing_in_lambda(world):
    fleet, g_train, _, _, lambdas, tabs, _ = world
    for tab in tabs:
        diffs = np.diff(tab["V_lagr"])
        assert np.all(diffs >= -1e-6), diffs


def test_stop_demand_zero_where_mean_zero():
    fleet = synth_fleet(R=1, m=3)
    rd = FleetRoute(m=3, B=1.0, H=fleet[0].H, E=fleet[0].E, t=fleet[0].t,
                    pbar=np.array([0.0, 2.0, 1.0]), dbar=np.array([1.0, 0.0, 1.0]))
    rng = np.random.default_rng(3)
    p, d = stop_demand(rd, 0.3, rng.standard_normal(5), rng.standard_normal(5),
                       rng.standard_normal((5, 3)), rng.standard_normal((5, 3)))
    assert np.all(p[:, 0] == 0.0) and np.all(d[:, 1] == 0.0)


def test_single_stop_route_has_no_decisions():
    rd = FleetRoute(m=1, B=0.5, H=np.array([1.0]), E=np.array([2.0]), t=np.array([1.0]),
                    pbar=np.array([1.0]), dbar=np.array([1.0]))
    g = np.full((50, 1), 0.2)
    fit = fit_route(rd, g, 0.0)
    assert fit.models == {}
    assert fit.p_handoff == 0.0


@pytest.mark.parametrize("K", [1, 2])
@pytest.mark.parametrize("pol", ["clearing_all", "resolve"])
def test_b_policies_respect_k_and_clairvoyant(world, K, pol):
    fleet, _, _, W, lambdas, tabs, events = world
    c0s, ss = zip(*(clairvoyant_terms(rd, Wr) for rd, Wr in zip(fleet, W)))
    c0 = np.array(c0s)
    s = np.array(ss)
    bound = c0.sum(axis=0) - (-np.sort(-s, axis=0)[:K].sum(axis=0))
    out = simulate_fleet(pol, K, fleet, W, tabs, lambdas, events)
    assert out["handoffs"].max() <= K
    assert np.all(out["cost"] >= bound - 1e-9)


def test_clearing_all_with_k_equal_r_equals_fcfs(world):
    # demand(0) <= running routes <= j whenever the vehicles cover all running routes,
    # so lam_dag = 0 at every event and the policy reduces to fcfs.
    fleet, _, _, W, lambdas, tabs, events = world
    R = len(fleet)
    f = simulate_fleet("fcfs", R, fleet, W, tabs, lambdas, events)
    c = simulate_fleet("clearing_all", R, fleet, W, tabs, lambdas, events)
    np.testing.assert_allclose(c["cost"], f["cost"], rtol=0, atol=1e-9)
    np.testing.assert_array_equal(c["handoffs"], f["handoffs"])


def test_resolve_with_k_equal_r_uses_lam_zero(world):
    fleet, _, _, W, lambdas, tabs, events = world
    R = len(fleet)
    tr: list = []
    r_out = simulate_fleet("resolve", R, fleet, W, tabs, lambdas, events, trace=tr)
    f = simulate_fleet("fcfs", R, fleet, W, tabs, lambdas, events)
    used = np.concatenate(tr) if tr else np.zeros(0)
    assert np.all(used == 0.0), f"resolve chose lam > 0 at {np.count_nonzero(used)} events"
    np.testing.assert_allclose(r_out["cost"], f["cost"], rtol=0, atol=1e-9)
