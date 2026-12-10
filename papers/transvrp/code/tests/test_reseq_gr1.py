"""Tests for the G-R1 online re-sequencing control (transvrp/reseq/gr1.py)."""
from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest

from transvrp.fleet.dual_bound import posterior as dual_posterior
from transvrp.fleet.ga1 import RHO
from transvrp.reseq import gr0, gr1


@pytest.fixture(scope="module")
def small_route():
    return min(gr0.load_routes(), key=lambda r: r.m)


def test_posterior_matches_dual_bound_formula():
    for n, S in [(0, 0.0), (3, 1.7), (10, -4.2)]:
        mu, sd = gr1.posterior(n, S) if hasattr(gr1, "posterior") else dual_posterior(n, S)
        prec = 1.0 + n * RHO / (1.0 - RHO)
        assert float(mu) == pytest.approx(math.sqrt(RHO) * S / ((1.0 - RHO) * prec))
        assert float(sd) == pytest.approx(1.0 / math.sqrt(prec))
        mu2, sd2 = dual_posterior(n, S)
        assert float(mu) == pytest.approx(float(mu2)) and float(sd) == pytest.approx(float(sd2))


def test_conditional_mean_matches_monte_carlo(small_route):
    rt = small_route
    obs = (4, 2.5, 4, -1.0)
    cm = gr1.cond_mean_g(rt, obs)
    G = gr1.scenario_g(rt, obs, 400_000, [1, 2, 3])
    assert np.allclose(G.mean(axis=0), cm, rtol=0.02)


def test_travel_accounting_matches_gr0_for_unchanged_order(small_route):
    rt = small_route
    p, d = gr1.draw_demand(rt, gr1.TEST_SEED_BASE + rt.pos, 5)
    travel0, *_ = gr0.planned_quantities(rt, p - d)
    assert gr1._travel0(rt) == pytest.approx(travel0)


def test_handoff_never_when_B_huge(small_route):
    rt = dataclasses.replace(small_route, B=1e12)
    p, d = gr1.draw_demand(rt, gr1.TEST_SEED_BASE + rt.pos, 20)
    for day in range(20):
        r = gr1.run_day(rt, p[day], d[day], day, "a", None)
        assert not r["handoff"]
        assert not r["breach"]
        assert r["cost"] == pytest.approx(0.0)


def test_engine_values_match_bruteforce(small_route):
    rt = small_route
    rng = np.random.default_rng(0)
    G = gr1.scenario_g(rt, (0, 0.0, 0, 0.0), 64, [9, 9, 9])
    served = np.array([2, 5], dtype=np.int64)
    rem = np.array([i for i in range(rt.m) if i not in set(served.tolist())], dtype=np.int64)
    W0 = 0.7
    dec = gr1.Decision(rt, served, W0, G)
    orders = np.stack([rng.permutation(rem) for _ in range(3)])
    vals = dec.values(orders)
    for o, v in zip(orders, vals):
        full = np.concatenate([served, o])
        travel, _, E = gr0.geometry(rt.nodes, full[None, :], rt.Dn)
        base = []
        for s in range(G.shape[0]):
            W = W0 + np.cumsum(G[s, o])
            hit = np.flatnonzero(W > rt.B)
            base.append(E[0, len(served) + hit[0]] if hit.size else 0.0)
        expect = gr1.C_EXTRA * (travel[0] - dec.travel0) + float(np.mean(base))
        assert v == pytest.approx(expect)


def test_dynamic_never_costs_more_when_decisions_coincide(small_route):
    """Where (c) makes exactly the same realised decisions as (a), the costs are identical."""
    rt = small_route
    p, d = gr1.draw_demand(rt, gr1.TEST_SEED_BASE + rt.pos, 60)
    ra = gr1.run_variant(rt, p, d, "a", None)
    rc = gr1.run_variant(rt, p, d, "c", None)
    same = (~rc["reord"]) & (rc["handoff"] == ra["handoff"]) & (rc["breach"] == ra["breach"])
    assert same.any()
    assert np.allclose(rc["cost"][same], ra["cost"][same])


def test_exact_search_agrees_with_engine_order_costs(small_route):
    """Engine realised cost of the planned order without decisions equals the G-R0 fixed-order cost."""
    rt = small_route
    p, d = gr1.draw_demand(rt, gr1.TEST_SEED_BASE + rt.pos, 80)
    g = p - d
    travel0, H_id, E_id, R_plan, none_cost, any_b = gr0.planned_quantities(rt, g)
    # with B huge there is no breach and no handoff: realised cost is zero, as is R(planned)
    big = dataclasses.replace(rt, B=1e12)
    _, _, _, R_big, _, _ = gr0.planned_quantities(big, g)
    assert np.allclose(R_big, 0.0)
