"""Tests for ev/pooling_ext.py: history pickups and estimators, kappa-aware
likelihood, joint posterior sampling, asynchronous timing, extended policies
and test-day scenarios. Uses the smallest cached Dethloff instance (CON3-0,
4 routes) with a small policy library so the file runs in well under a
minute."""

import math
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ev import pooling as pl  # noqa: E402
from ev.fleet import CV, FleetPlan, PolicyLibrary, parse_instance  # noqa: E402
from ev.pooling import (BG, POL, SCENARIOS, SHAPE, Scenario,  # noqa: E402
                        build_structure, draw_day, history_estimate,
                        hier_means, loglik)
from ev.pooling_ext import (EXT_POL, EXT_SCENARIOS, ExtContext,  # noqa: E402
                            ExtScenario, Timing, draw_day_ext, estimate_cv,
                            gp_cholesky, hier_sample, hist_log_mean,
                            hist_scenario, history_pickups, loglik_k,
                            ml_from_pickups, mds_coords, mom_from_pickups,
                            route_times, simulate_day_ext,
                            simulate_policy_ext)

INST = Path(__file__).resolve().parent.parent / "data" / "Dethloff" / "CON3-0.vrpspd"


@pytest.fixture(scope="module")
def world():
    fl = FleetPlan.from_instance(INST)
    D = parse_instance(INST)[0]
    st = build_structure(fl, D)
    lib = PolicyLibrary(fl, seed=1, N=200, G=300)     # small, test only
    return fl, D, st, lib


def _ctx(scn, **kw):
    base = dict(s_c=scn.s_c, s_z=scn.s_z, sc_hat=0.25, sz_hat=0.15,
                sc_ml=0.2, sz_ml=0.2, cv_ml=0.3, m_hist=0.05,
                rng_policy=(7, 3))
    base.update(kw)
    return ExtContext(**base)


# ------------------------------------------------------------
# 1. History pickups and estimators
# ------------------------------------------------------------


@pytest.mark.parametrize("name", ["mixed", "wrongzone"])
def test_history_pickups_match_history_estimate(world, name):
    fl, D, _, _ = world
    scn = SCENARIOS[name]
    st = build_structure(fl, D, alt=(scn.zones_true == "alt"))
    H = 30
    P = history_pickups(st.zc, st.sk, st.pb, st.Z, scn, H,
                        np.random.default_rng(5), zct=st.zct, Zt=st.Zt)
    assert P.shape == (H, len(st.pb))
    got = mom_from_pickups(st.zc, st.pb, st.Z, P)
    exp = history_estimate(st.zc, st.sk, st.pb, st.Z, scn, H,
                           np.random.default_rng(5), zct=st.zct, Zt=st.Zt)
    assert got == pytest.approx(exp, abs=1e-12)


def test_ml_recovers_hyperparameters_on_synthetic_history():
    zc = np.repeat(np.arange(3), 8)
    rng = np.random.default_rng(12)
    pb = rng.uniform(0.5, 2.0, len(zc))
    sk = np.ones(len(zc), dtype=int)
    scn = Scenario("synthetic", 0.2, 0.2)
    P = history_pickups(zc, sk, pb, 3, scn, 600, np.random.default_rng(13))
    sc, sz = ml_from_pickups(zc, pb, 3, P, CV)
    assert abs(sc - 0.2) < 0.1 and abs(sz - 0.2) < 0.1
    assert 0.0 <= sc <= 0.6 and 0.0 <= sz <= 0.6


def test_estimate_cv_recovers_cv_and_clips():
    zc = np.repeat(np.arange(4), 20)
    rng = np.random.default_rng(14)
    pb = rng.uniform(0.5, 2.0, len(zc))
    sk = np.ones(len(zc), dtype=int)
    P = history_pickups(zc, sk, pb, 4, Scenario("cv", 0.0, 0.0, cv_true=0.3),
                        200, np.random.default_rng(15))
    assert abs(estimate_cv(zc, pb, P) - 0.3) < 0.03
    P_low = history_pickups(zc, sk, pb, 4,
                            Scenario("cvlow", 0.0, 0.0, cv_true=0.05),
                            50, np.random.default_rng(16))
    assert estimate_cv(zc, pb, P_low) == pytest.approx(0.1)


def test_hist_log_mean_recovers_scale():
    rng = np.random.default_rng(17)
    pb = rng.uniform(0.5, 2.0, 60)
    P = 1.3 * pb * rng.gamma(SHAPE, 1.0, (400, 60)) / SHAPE
    assert abs(hist_log_mean(pb, P) - math.log(1.3)) < 0.01


def test_loglik_k_matches_loglik_at_global_shape():
    p, b = 1.7, 0.9
    assert np.allclose(loglik_k(p, b, SHAPE), loglik(p, b), rtol=1e-12, atol=1e-12)
    assert not np.allclose(loglik_k(p, b, 2.0), loglik(p, b))


# ------------------------------------------------------------
# 2. Joint posterior sampling
# ------------------------------------------------------------


@pytest.mark.parametrize("s_c, s_z", [(0.2, 0.2), (0.0, 0.3), (0.3, 0.0)])
def test_hier_sample_matches_hier_means(s_c, s_z):
    rng = np.random.default_rng(21)
    Lz = rng.normal(0.0, 1.0, size=(3, len(BG)))
    S = 20000
    draws = hier_sample(Lz, s_c, s_z, S, np.random.default_rng(22))
    assert draws.shape == (S, 3)
    got = np.exp(draws).mean(axis=0)
    ref = np.array(hier_means(Lz, s_c, s_z))
    assert np.all(np.abs(got - ref) < 0.01), (got, ref)


# ------------------------------------------------------------
# 3. Engine: lockstep reproduction and timing
# ------------------------------------------------------------


def test_timing_none_matches_pooling_simulate_policy(world):
    fl, D, st, lib = world
    scn = SCENARIOS["mixed"]
    ctx = _ctx(scn)
    for seed in (31, 32, 33):
        day = draw_day(fl, st, scn, np.random.default_rng(seed))
        for pol in POL:
            ref = pl.simulate_policy(pol, fl, lib, st, day, scn.s_c, scn.s_z,
                                     ctx.sc_hat, ctx.sz_hat)
            got = simulate_policy_ext(pol, fl, lib, st, day, ctx)
            assert got["nd"] == ref["nd"], pol
            assert got["cost"] == pytest.approx(ref["cost"], rel=1e-12, abs=1e-12), pol
            assert got["se"] == pytest.approx(ref["se"], rel=1e-12, abs=1e-12), pol


def test_lockstep_timing_equals_timing_none_for_all_policies(world):
    fl, D, st, lib = world
    scn = SCENARIOS["mixed"]
    ctx = _ctx(scn)
    lock = Timing([np.arange(1, rt.m + 1, dtype=float) for rt in fl.routes], 0.0)
    for seed in (41, 42, 43):
        day = draw_day(fl, st, scn, np.random.default_rng(seed))
        for pol in EXT_POL:
            a = simulate_policy_ext(pol, fl, lib, st, day, ctx)
            b = simulate_policy_ext(pol, fl, lib, st, day, ctx, timing=lock)
            assert a == b, pol


def test_huge_latency_makes_full_equal_route(world):
    fl, D, st, lib = world
    scn = SCENARIOS["mixed"]
    ctx = _ctx(scn)
    timing = Timing(route_times(fl, D), latency=1e9)
    day = draw_day(fl, st, scn, np.random.default_rng(51))
    a = simulate_policy_ext("route", fl, lib, st, day, ctx, timing=timing)
    b = simulate_policy_ext("full", fl, lib, st, day, ctx, timing=timing)
    assert a == b


def test_known_ignores_evidence_and_reporting(world):
    fl, D, st, lib = world
    scn = SCENARIOS["mixed"]
    day = draw_day(fl, st, scn, np.random.default_rng(52))
    base = simulate_policy_ext("known", fl, lib, st, day, _ctx(scn))
    timing = Timing(route_times(fl, D), latency=0.0)
    lat = simulate_policy_ext("known", fl, lib, st, day, _ctx(scn), timing=timing)
    slow = Timing(route_times(fl, D), latency=1e9)
    far = simulate_policy_ext("known", fl, lib, st, day, _ctx(scn), timing=slow)
    rep = simulate_policy_ext("known", fl, lib, st, day,
                              _ctx(scn, report_after_handoff=True), timing=timing)
    assert base == lat == far == rep


def test_trace_sums_to_se_for_extended_policies(world):
    fl, D, st, lib = world
    scn = SCENARIOS["mixed"]
    ctx = _ctx(scn)
    day = draw_day(fl, st, scn, np.random.default_rng(53))
    for pol in ["fixed_cal", "route_eb", "hier_ml", "hier_eb_bayes", "hier_eb_ts"]:
        tr = {}
        res = simulate_policy_ext(pol, fl, lib, st, day, ctx, trace=tr)
        assert sum(v[0] for v in tr.values()) == pytest.approx(res["se"], rel=1e-12)
        assert sum(v[1] for v in tr.values()) == res["nd"]


def test_randomised_policies_are_reproducible(world):
    fl, D, st, lib = world
    scn = SCENARIOS["mixed"]
    day = draw_day(fl, st, scn, np.random.default_rng(54))
    timing = Timing(route_times(fl, D), latency=0.5 * float(route_times(fl, D)[0][0]))
    for pol in ["hier_eb_bayes", "hier_eb_ts"]:
        a = simulate_policy_ext(pol, fl, lib, st, day, _ctx(scn), timing=timing)
        b = simulate_policy_ext(pol, fl, lib, st, day, _ctx(scn), timing=timing)
        assert a == b and math.isfinite(a["cost"]) and a["nd"] > 0


def test_route_times_are_increasing_and_cumulative(world):
    fl, D, _, _ = world
    times = route_times(fl, D, svc_frac=0.25)
    Dm = np.asarray(D, dtype=float)
    legs = []
    for rt in fl.routes:
        prev, cur = 0, []
        for c in rt.customers:
            cur.append(Dm[prev, c])
            prev = c
        legs.append(np.array(cur))
    svc = 0.25 * float(np.mean(np.concatenate(legs)))
    for rt, t, leg in zip(fl.routes, times, legs):
        assert t.shape == (rt.m,)
        assert np.all(np.diff(t) > 0)
        assert t[0] == pytest.approx(leg[0] + svc)
        assert t[-1] == pytest.approx(leg.sum() + rt.m * svc)


def test_timing_rejects_non_increasing_stop_times(world):
    fl, D, st, lib = world
    scn = SCENARIOS["mixed"]
    day = draw_day(fl, st, scn, np.random.default_rng(55))
    bad = [np.arange(1, rt.m + 1, dtype=float)[::-1] for rt in fl.routes]
    with pytest.raises(ValueError):
        simulate_policy_ext("route", fl, lib, st, day, _ctx(scn),
                            timing=Timing(bad, 0.0))


def test_simulate_day_ext_returns_requested_policies(world):
    fl, D, st, lib = world
    scn = SCENARIOS["mixed"]
    day = draw_day(fl, st, scn, np.random.default_rng(56))
    out = simulate_day_ext(fl, lib, st, day, _ctx(scn), ["fixed", "known"])
    assert set(out) == {"fixed", "known"}


# ------------------------------------------------------------
# 4. Test-day scenarios
# ------------------------------------------------------------


def test_draw_day_ext_default_equals_draw_day(world):
    fl, D, st, _ = world
    scn = SCENARIOS["mixed"]
    xs = ExtScenario(scn)
    a = draw_day(fl, st, scn, np.random.default_rng(61))
    b = draw_day_ext(fl, st, xs, np.random.default_rng(61))
    assert np.array_equal(a.B, b.B)
    for r in range(st.K):
        assert np.array_equal(a.p[r], b.p[r])
        assert np.array_equal(a.d[r], b.d[r])
        assert np.array_equal(a.dec_known[r], b.dec_known[r])


def test_mean_shift_multiplies_factors_and_pickups(world):
    fl, D, st, _ = world
    scn = SCENARIOS["mixed"]
    base = draw_day(fl, st, scn, np.random.default_rng(62))
    shifted = draw_day_ext(fl, st, ExtScenario(scn, mean_shift=0.2),
                           np.random.default_rng(62))
    for r in range(st.K):
        assert np.allclose(shifted.af[r], base.af[r] * math.exp(0.2), rtol=1e-12)
        assert np.allclose(shifted.p[r], base.p[r] * math.exp(0.2), rtol=1e-12)


def test_pd_corr_scales_deliveries_by_factor_power(world):
    fl, D, st, _ = world
    scn = SCENARIOS["mixed"]
    base = draw_day(fl, st, scn, np.random.default_rng(63))
    pdc = draw_day_ext(fl, st, ExtScenario(scn, pd_corr=0.5),
                       np.random.default_rng(63))
    for r in range(st.K):
        assert np.allclose(pdc.d[r], base.d[r] * np.sqrt(base.af[r]), rtol=1e-12)
        assert np.allclose(pdc.p[r], base.p[r], rtol=1e-12)


def test_mds_coords_reproduce_planar_distances():
    rng = np.random.default_rng(64)
    pts = rng.uniform(0, 10, size=(12, 2))
    D = np.sqrt(((pts[:, None, :] - pts[None, :, :]) ** 2).sum(-1))
    customers = [3, 1, 7, 9, 11, 2, 5]
    X = mds_coords(D, customers)
    assert X.shape == (len(customers), 2)
    for i, ci in enumerate(customers):
        for j, cj in enumerate(customers):
            dx = math.dist(X[i], X[j])
            assert dx == pytest.approx(D[ci, cj], abs=1e-8)


def test_gp_day_is_customer_level_and_needs_cholesky(world):
    fl, D, st, _ = world
    xs = EXT_SCENARIOS["gp"]
    L = gp_cholesky(D, fl, xs)
    n = sum(rt.m for rt in fl.routes)
    assert L.shape == (n, n)
    assert np.all(np.triu(L, 1) == 0)
    day1 = draw_day_ext(fl, st, xs, np.random.default_rng(65), gp_chol=L)
    day2 = draw_day_ext(fl, st, xs, np.random.default_rng(65), gp_chol=L)
    for r in range(st.K):
        assert np.array_equal(day1.af[r], day2.af[r])
    flat = np.concatenate(day1.af)
    assert flat.std() > 0.0
    assert np.all(np.isfinite(np.concatenate(day1.p)))
    with pytest.raises(ValueError):
        draw_day_ext(fl, st, xs, np.random.default_rng(65))


def test_extended_scenario_registry():
    assert set(EXT_SCENARIOS) == {"histvar", "histmean", "gp", "pdcorr"}
    hv = EXT_SCENARIOS["histvar"]
    assert hv.base.s_c == 0.3 and hv.base.s_z == 0.3
    assert hist_scenario(hv).name == "h"
    assert hist_scenario(EXT_SCENARIOS["histmean"]) is EXT_SCENARIOS["histmean"].base
    assert EXT_SCENARIOS["histmean"].mean_shift == 0.2
    assert EXT_SCENARIOS["pdcorr"].pd_corr == 0.5
    assert EXT_SCENARIOS["gp"].gp and EXT_SCENARIOS["gp"].base.s_z == 0.0
    assert replace(EXT_SCENARIOS["gp"], gp_sd=0.1).gp_sd == 0.1
    assert len(EXT_POL) == 15 and EXT_POL[-1] == "known"
