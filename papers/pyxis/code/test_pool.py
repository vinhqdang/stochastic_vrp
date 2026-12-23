"""Tests for pool.py (PYXIS Revision 1, section A). Run from papers/pyxis/code: python -m pytest test_pool.py -q"""

from __future__ import annotations

import numpy as np
import pytest

from engine import Params, make_grid, make_instance, lognormal_prior, mission, fly
from policies import FleetPrice, _seed
from pool import POLICY_NAMES, Pool, Table, _dp, _path_samp, make_policy

T = 4
K = 2


@pytest.fixture(scope="module")
def inst():
    p = Params(rmax=2.5)
    grid = make_grid(p)
    q = lognormal_prior(grid, median=1.2, sdlog=1.0)
    return make_instance(q, p, field_seed=3, grid=grid)


def _looks_after_flight(inst, pool, n=T):
    """looks after one sortie of the pool (a non-trivial state for the tests)"""
    cands = pool.at(np.zeros(inst.C), n)
    c = cands[-1]
    rng = np.random.default_rng(5)
    counts = np.zeros(inst.C)
    comp, _ = fly(inst, c.sortie.route, c.sortie.cont, rng)
    counts[comp] += 1.0
    return counts


def test_conservation_of_gains(inst):
    pool = Pool(inst)
    for n in (T, 2):
        cands = pool.at(np.zeros(inst.C), n)
        assert len(cands) > 0
        for c in cands:
            assert c.sortie.route.size > 0
            assert c.g0 >= -1e-12 and c.g1 >= -1e-12
            if c.l > 0:
                assert c.g1 <= c.g / c.l + 1e-12
            if c.l < 1 - 1e-9:
                assert (1 - c.l) * c.g0 + c.l * c.g1 == pytest.approx(c.g, abs=1e-9)


def test_pool_independent_of_policy(inst):
    looks = _looks_after_flight(inst, Pool(inst))
    shared = Pool(inst)
    before = [(c.sortie.route.copy(), c.g, c.l) for c in shared.at(looks, T)]
    for name, arg in (("gain", None), ("cap", 0.1), ("const", 0.05), ("tmean", 0.0)):
        pol = make_policy(shared, name, arg)
        pol.plan(np.zeros(inst.C), K, T)
        pol.plan(looks, K - 1 if K > 1 else 1, T - 1)
    after = shared.at(looks, T)
    fresh = Pool(inst).at(looks, T)
    assert [r.tolist() for r, _, _ in before] == [c.sortie.route.tolist() for c in after]
    assert [c.sortie.route.tolist() for c in after] == [c.sortie.route.tolist() for c in fresh]
    assert all(a.g == b.g and a.l == b.l for a, b in zip(after, fresh))
    # the same pool object returns the same list (cache), not a recomputed one
    assert shared.at(looks, T) is after


def test_mean_table_equals_fleetprice(inst):
    for cost in (0.0, 0.05):
        tab = Table(Pool(inst), T, K, cost, "mean")
        f = FleetPrice(inst, cost=cost)
        f._recompute(np.zeros(inst.C), K, T)
        assert np.array_equal(tab.V, f._V)
        assert np.array_equal(tab.M, f._M)
        # the generic recursion with g0 = g1 = g reproduces the mean table
        dp = _dp(f._M, inst.mass, f._G, f._L, f._G, f._G, T, K, cost)
        assert np.allclose(dp, f._V, atol=1e-10, rtol=0)


def test_samp_average_m_nondecreasing(inst):
    ms, gs, ls, g0s, g1s = _path_samp(inst, 0.08, T, _seed(1, 3, T))
    assert np.all(np.diff(ms) >= -1e-12)
    assert np.all(gs >= -1e-12) and np.all(ls >= -1e-12)


def test_policies_return_pool_members_or_none(inst):
    pool = Pool(inst)
    lk = _looks_after_flight(inst, pool)
    for name in POLICY_NAMES:
        arg = {"cap": 0.1, "kn": None, "const": 0.05, "state": 0.0, "tmean": 0.0,
               "tcond": 0.0, "tsamp": 0.0, "gain": None}.get(name, 1.0)
        pol = make_policy(pool, name, arg)
        # first call defines the tables of the mission: k = K, n = T
        for looks, k, n in ((np.zeros(inst.C), K, T), (lk, K, T - 1), (lk, 1, T - 1), (lk, 1, 1)):
            s = pol.plan(looks, k, n)
            if s is None:
                continue
            members = [c.sortie for c in pool.at(looks, n)]
            assert any(s is m for m in members), name


def test_cap_respects_bound(inst):
    pool = Pool(inst)
    d = 0.1
    pol = make_policy(pool, "cap", d)
    for looks, k, n in ((np.zeros(inst.C), K, T), (np.zeros(inst.C), 1, 2)):
        s = pol.plan(looks, k, n)
        if s is None:
            continue
        loss = [c.l for c in pool.at(looks, n) if c.sortie is s][0]
        assert loss <= d


def test_state_with_zero_cost_and_spare_drones_behaves_as_gain(inst):
    pool = Pool(inst)
    st = make_policy(pool, "state", 0.0)
    gn = make_policy(pool, "gain", None)
    lk = _looks_after_flight(inst, pool, n=3)
    # first launch with k >= n fixes the price table: K = min(k, n) = T
    calls = [(np.zeros(inst.C), 3, 3), (np.zeros(inst.C), 2, 2), (lk, 3, 2), (lk, 2, 1)]
    for looks, k, n in calls:
        a = st.plan(looks, k, n)
        b = gn.plan(looks, k, n)
        assert (a is None) == (b is None)
        if a is not None:
            assert a is b


def test_policies_respect_k_and_n_zero(inst):
    pool = Pool(inst)
    for name in POLICY_NAMES:
        pol = make_policy(pool, name, 0.0 if name in ("state", "tmean", "tcond", "tsamp") else
                          (0.1 if name == "cap" else (0.05 if name == "const" else None)))
        assert pol.plan(np.zeros(inst.C), 0, T) is None
        assert pol.plan(np.zeros(inst.C), K, 0) is None


def test_mission_runs_with_shared_pool(inst):
    pool = Pool(inst)
    for name, arg in (("gain", None), ("tcond", 0.0)):
        r = mission(make_policy(pool, name, arg), inst, K, T, 11)
        assert 0.0 <= r.found <= inst.mass + 1e-9
        assert r.losses <= K
