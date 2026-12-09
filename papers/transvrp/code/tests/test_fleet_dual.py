"""Fast tests for the G-A1c dual bound on a small synthetic fleet."""
from __future__ import annotations

import math

import numpy as np
import pytest

from transvrp.fleet.dual_bound import (lb_path, martingale, posterior, prepare_obs,
                                        route_bounds, draw_test_pd)
from transvrp.fleet.ga1 import (FleetRoute, event_order, fit_route, route_tables,
                                simulate_fleet, stop_demand)

A = 0.3
N_DAYS = 600
LAMS = np.linspace(0.0, 4.0, 5)


def synth_fleet(R=3, m=4, seed=0, slack=2.0):
    rng = np.random.default_rng(seed)
    fleet = []
    for _ in range(R):
        pbar = rng.uniform(1.0, 3.0, m)
        dbar = rng.uniform(1.0, 3.0, m)
        fleet.append(FleetRoute(
            m=m, B=float(slack * pbar.sum() / m), H=np.linspace(0.5, 1.5, m),
            E=np.full(m, 4.0), t=np.cumsum(rng.uniform(1.0, 2.0, m)),
            pbar=pbar, dbar=dbar))
    return fleet


@pytest.fixture(scope="module")
def world():
    fleet = synth_fleet()
    P, D = draw_test_pd(fleet, A, n=N_DAYS)
    rng = np.random.default_rng(11)
    # training days from the same model (smaller than the production 20,000)
    from transvrp.fleet.ga1 import stop_demand
    gtr = []
    Zp = rng.standard_normal(3000)
    Zd = rng.standard_normal(3000)
    for rd in fleet:
        ep = rng.standard_normal((3000, rd.m))
        ed = rng.standard_normal((3000, rd.m))
        p, d = stop_demand(rd, A, Zp, Zd, ep, ed)
        gtr.append(p - d)
    g_test = [p - d for p, d in zip(P, D)]
    events = event_order(fleet)
    obs = prepare_obs(fleet, P, D, events, A)
    tabs = [route_tables(rd, gtr[i], g_test[i], LAMS) for i, rd in enumerate(fleet)]
    W = [np.cumsum(g, axis=1) for g in g_test]
    return fleet, gtr, P, D, W, obs, tabs, events


def _dual_day(world, lam_idx, K, which="fleet"):
    """Per-day sum over routes of the bound minus lam*K at grid index lam_idx."""
    fleet, gtr, P, D, W, obs, tabs, events = world
    lam = float(LAMS[lam_idx])
    total = np.zeros(P[0].shape[0])
    mart = []
    for pos, rd in enumerate(fleet):
        fit = fit_route(rd, gtr[pos], lam)
        C_models = {k: v[0] for k, v in fit.models.items()}
        out = route_bounds(rd, pos, P[pos], D[pos], C_models, lam, obs[pos], A)
        key = {"fleet": "M", "zero": "M0", "own": "own"}[which]
        total += out[key]
        mart.append(out["Mm"])
    return total - lam * K, mart


def test_posterior_matches_brute_force():
    rho = 0.5
    xs = np.array([0.3, -1.1, 0.8, 0.05])
    n, S = len(xs), xs.sum()
    mean, sd = posterior(n, np.array([S]), rho)
    grid = np.linspace(-10, 10, 200001)
    loglik = np.zeros_like(grid) - 0.5 * grid ** 2            # prior N(0,1)
    for x in xs:
        loglik += -0.5 * (x - math.sqrt(rho) * grid) ** 2 / (1 - rho)
    w = np.exp(loglik - loglik.max())
    w /= w.sum()
    bm = float((w * grid).sum())
    bv = float((w * (grid - bm) ** 2).sum())
    assert mean[0] == pytest.approx(bm, abs=1e-6)
    assert sd ** 2 == pytest.approx(bv, abs=1e-6)


def test_posterior_no_data_is_prior():
    mean, sd = posterior(0, np.zeros(3), 0.5)
    assert np.allclose(mean, 0.0)
    assert sd == pytest.approx(1.0)


def test_zero_martingale_equals_direct_clairvoyant_route_bound(world):
    fleet, gtr, P, D, W, obs, tabs, events = world
    lam = float(LAMS[2])
    for rd, Wr in zip(fleet, W):
        zero = np.zeros((Wr.shape[0], rd.m + 1))
        got = lb_path(zero, Wr, rd, lam)
        # direct: min over admissible stages, computed day by day
        ref = np.empty(Wr.shape[0])
        for n in range(Wr.shape[0]):
            breach = np.flatnonzero(Wr[n] > rd.B)
            if breach.size:
                f = breach[0] + 1
                cands = [rd.E[f - 1]] + [rd.H[k - 1] + lam for k in range(1, min(f - 1, rd.m - 1) + 1)]
            else:
                cands = [0.0] + [rd.H[k - 1] + lam for k in range(1, rd.m)]
            ref[n] = min(cands)
        np.testing.assert_allclose(got, ref, rtol=0, atol=1e-12)


def test_martingale_mean_zero(world):
    # 4,000 days, not the 600 of the other tests: increments are strongly right-skewed
    # (skew up to ~12 at 20,000 days), so the 4-se check is unreliable at 600 days.
    fleet, gtr = world[0], world[1]
    events = world[7]
    P, D = draw_test_pd(fleet, A, n=4000)
    obs = prepare_obs(fleet, P, D, events, A)
    lam = float(LAMS[2])
    for pos, rd in enumerate(fleet):
        fit = fit_route(rd, gtr[pos], lam)
        C_models = {k: v[0] for k, v in fit.models.items()}
        M = martingale(rd, pos, P[pos], D[pos], C_models, lam, obs[pos], A)
        for v in ("fleet", "own"):
            x = M[v][:, rd.m]
            se = x.std(ddof=1) / math.sqrt(x.size)
            assert abs(x.mean()) <= 4 * se + 1e-12, (pos, v, x.mean(), se)


@pytest.mark.parametrize("K", [1, 2])
def test_dual_bound_below_feasible_policies(world, K):
    fleet, gtr, P, D, W, obs, tabs, events = world
    lam_idx = 2
    bound_day, _ = _dual_day(world, lam_idx, K, "fleet")
    for name in ("fcfs", "static", "resolve"):
        lam_star = 2
        out = simulate_fleet(name, K, fleet, W, tabs, LAMS, events, lam_star=lam_star)
        diff = out["cost"] - bound_day
        m_, se_ = diff.mean(), diff.std(ddof=1) / math.sqrt(diff.size)
        assert m_ >= -3 * se_, (name, m_, se_)


def test_martingale_bound_not_worse_than_zero(world):
    K = 1
    b_m, _ = _dual_day(world, 2, K, "fleet")
    b_0, _ = _dual_day(world, 2, K, "zero")
    diff = b_m - b_0
    m_, se_ = diff.mean(), diff.std(ddof=1) / math.sqrt(diff.size)
    assert m_ >= -3 * se_, (m_, se_)


# ---------------------------------------------------------------- G-A1d: penalty bound

from transvrp.fleet.dual_bound import ab_terms, penalty_day  # noqa: E402
from transvrp.fleet.ga1 import clairvoyant_terms  # noqa: E402


def _pen_ab(world, idx):
    """(a, b) stacks (R, N) from the fleet martingale at LAMS[idx]; idx = None gives M = 0."""
    fleet, gtr, P, D, W, obs, tabs, events = world
    lam = float(LAMS[idx]) if idx is not None else None
    a_list, b_list = [], []
    for pos, rd in enumerate(fleet):
        if lam is None:
            M = np.zeros((P[pos].shape[0], rd.m + 1))
        else:
            fit = fit_route(rd, gtr[pos], lam)
            Cm = {k: v[0] for k, v in fit.models.items()}
            M = martingale(rd, pos, P[pos], D[pos], Cm, lam, obs[pos], A)["fleet"]
        a, b = ab_terms(M, W[pos], rd)
        a_list.append(a)
        b_list.append(b)
    return np.array(a_list), np.array(b_list)


def test_penalty_zero_martingale_equals_clairvoyant_topk(world):
    fleet, gtr, P, D, W, obs, tabs, events = world
    a, b = _pen_ab(world, None)
    c0, s = zip(*(clairvoyant_terms(rd, Wr) for rd, Wr in zip(fleet, W)))
    c0 = np.array(c0)
    s = np.array(s)
    for K in range(0, len(fleet) + 1):
        ref = c0.sum(axis=0) - (-np.sort(-s, axis=0)[:K].sum(axis=0) if K > 0 else 0.0)
        np.testing.assert_allclose(penalty_day(a, b, K), ref, rtol=0, atol=1e-9)


def test_penalty_bound_nonincreasing_in_k(world):
    a, b = _pen_ab(world, 2)
    vals = [penalty_day(a, b, K).mean() for K in range(0, a.shape[0] + 1)]
    assert all(vals[i + 1] <= vals[i] + 1e-12 for i in range(len(vals) - 1)), vals


def test_penalty_k_at_least_r_equals_sum_min_a_b(world):
    a, b = _pen_ab(world, 2)
    expect = np.minimum(a, b).sum(axis=0)
    for K in (a.shape[0], a.shape[0] + 3):
        np.testing.assert_allclose(penalty_day(a, b, K), expect, rtol=0, atol=1e-9)


@pytest.mark.parametrize("K", [1, 2])
def test_penalty_bound_below_feasible_policies(world, K):
    fleet, gtr, P, D, W, obs, tabs, events = world
    a, b = _pen_ab(world, 2)
    bound = penalty_day(a, b, K)
    for name in ("fcfs", "static", "resolve"):
        out = simulate_fleet(name, K, fleet, W, tabs, LAMS, events, lam_star=2)
        diff = out["cost"] - bound
        m_, se_ = diff.mean(), diff.std(ddof=1) / math.sqrt(diff.size)
        assert m_ >= -3 * se_, (name, m_, se_)
