"""Fast tests for the G-A3 policy-search prototype (synthetic fleets, no data files)."""
from __future__ import annotations

import numpy as np
import pytest

from transvrp.fleet import ga1, ga2, ga3
from transvrp.fleet.ga1 import FleetRoute, draw_test, draw_train, event_order
from transvrp.fleet.ga3 import Ctx3, coordinate_descent, simulate3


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
    a, n = 0.3, 300
    g_test = draw_test(fleet, a, n=n)
    g_train = [draw_train(rd, pos, a)[:1500] for pos, rd in enumerate(fleet)]
    lambdas = np.linspace(0.0, 4.0, 5)
    W = [np.cumsum(g, axis=1) for g in g_test]
    cb = [np.ones(rd.m) for rd in fleet]
    tabs_raw = [ga2.tables_for_route(rd, g_train[i], [W[i]], lambdas, cb[i])
                for i, rd in enumerate(fleet)]
    tabs = [{"price": t["price"][0], "rent": t["rent"][0]} for t in tabs_raw]
    events = event_order(fleet)
    starts = [rd.t for rd in fleet]
    L = max(float(s[-1]) for s in starts)
    base = [np.random.default_rng(5).uniform(2.0, 6.0, rd.m) for rd in fleet]
    zeta, Zf = ga2.draw_return_noise(n, len(fleet), 4, 1)
    T = ga2.busy_durations(base, zeta, Zf, (0.3, 0.2))
    ctx = Ctx3(fleet, starts, events, W, T, tabs, cb, lambdas, base, L)
    return dict(fleet=fleet, ctx=ctx, lambdas=lambdas, n=n, base=base, zeta=zeta, Zf=Zf)


def test_constant_table_reproduces_static_price(world):
    ctx = world["ctx"]
    for K in (1, 2, 3):
        for g in (1, 3):
            table = np.full(12, g, dtype=int)
            a = simulate3(ctx, K, table=table)
            b = ga2.simulate(ctx, "price", K, g=g)
            np.testing.assert_allclose(a["cost"], b["cost"], rtol=0, atol=1e-9)
            np.testing.assert_allclose(a["handoffs"], b["handoffs"])
    # busy-aware table with a constant value is also the static price
    table = np.full(24, 2, dtype=int)
    a = simulate3(ctx, 2, table=table, use_busy=True)
    b = ga2.simulate(ctx, "price", 2, g=2)
    np.testing.assert_allclose(a["cost"], b["cost"], rtol=0, atol=1e-9)


def test_reserve_theta_zero_equals_fcfs(world):
    ctx = world["ctx"]
    for K in (1, 2, 3):
        a = simulate3(ctx, K, theta=np.zeros(4, dtype=int))
        b = ga2.simulate(ctx, "fcfs", K)
        np.testing.assert_allclose(a["cost"], b["cost"], rtol=0, atol=1e-9)
        np.testing.assert_allclose(a["handoffs"], b["handoffs"])


def test_busy_vehicles_never_exceed_K(world):
    ctx = world["ctx"]
    rng = np.random.default_rng(3)
    for K in (1, 2):
        table = rng.integers(0, 5, 24)
        rec: list = []
        out = simulate3(ctx, K, table=table, use_busy=True, record=rec)
        assert out["handoffs"].sum() > 0
        for tev, _, _ in rec:
            busy = np.zeros(world["n"], dtype=int)
            for tj, Tj, gj in rec:
                busy += (gj & (tj <= tev) & (tev < tj + Tj)).astype(int)
            assert busy.max() <= K


def test_coordinate_descent_never_increases_tuning_cost(world):
    ctx = world["ctx"]
    gcell = np.arange(12)
    K = 2

    def evalf(p):
        return simulate3(ctx, K, table=p[gcell])["cost"].mean()

    init = np.full(12, 2, dtype=int)
    params, hist, sweeps = coordinate_descent(evalf, init, n_values=5)
    assert all(b <= a + 1e-12 for a, b in zip(hist[:-1], hist[1:]))
    assert hist[-1] <= hist[0] + 1e-12
    assert abs(hist[-1] - evalf(params)) < 1e-12


def test_coordinate_descent_on_reserve_is_exhaustive_for_one_group(world):
    ctx = world["ctx"]
    K = 2

    def evalf(p):
        return simulate3(ctx, K, theta=np.full(4, p[0], dtype=int))["cost"].mean()

    params, hist, sweeps = coordinate_descent(evalf, np.zeros(1, dtype=int), n_values=5)
    best = min(evalf(np.array([v])) for v in range(5))
    assert abs(hist[-1] - best) < 1e-12
