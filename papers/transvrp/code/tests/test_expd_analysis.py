"""D5 tests: estimand formula, exclusion rule, Holm order, class boundaries and margins,
moving-block bootstrap, gates. Hand-made numbers only; no data files."""
import numpy as np
import pandas as pd
import pytest

from transvrp.expd import analysis_d as A
from transvrp.expd.run_d import ARMS


def test_margins_and_seed_are_the_fixed_values():
    assert A.DELTA_QD1 == 0.25
    assert A.DELTA_QD2 == 0.7
    assert A.QD1 == ("boost_f3", "baton")
    assert A.QD2 == ("baton", "thr")
    assert A.BOOT_DRAWS == 10_000 and A.BOOT_SEED == 20261208 and A.BLOCK_LEN == 7


def test_instance_ratio_formula_and_mean():
    sa = np.array([80.0, 90.0])
    sb = np.array([100.0, 100.0])
    esum = np.array([1000.0, 1000.0])               # threshold 1.0, far below sb
    pe = A.point_estimate(sa, sb, esum)
    np.testing.assert_allclose(pe["delta"], [20.0, 10.0])
    assert pe["point"] == pytest.approx(15.0)
    assert pe["n_inst"] == 2 and pe["n_excluded"] == 0


def test_exclusion_rule_and_boundary():
    # threshold is 1e-3 * sum E0 over the same sum; equality is kept (>=)
    sa = np.array([50.0, 0.2, 0.5])
    sb = np.array([100.0, 0.5, 1.0])
    esum = np.array([1000.0, 1000.0, 1000.0])       # thresholds 1.0, 1.0, 1.0
    pe = A.point_estimate(sa, sb, esum)
    assert pe["keep"].tolist() == [True, False, True]
    assert pe["n_excluded"] == 1 and pe["n_inst"] == 2
    assert pe["point"] == pytest.approx((50.0 + 50.0) / 2)   # (100-50)/100 and (1-0.5)/1
    pe_all_out = A.point_estimate(sa, sb, np.full(3, 1e6))
    assert pe_all_out["n_excluded"] == 3 and np.isnan(pe_all_out["point"])


def test_holm_step_down_values_and_order():
    np.testing.assert_allclose(A.holm([0.01, 0.04, 0.03, 0.2]), [0.04, 0.09, 0.09, 0.2])
    np.testing.assert_allclose(A.holm([0.04, 0.04, 0.5]), [0.12, 0.12, 0.5])
    p = np.array([0.3, 0.001, 0.02, 0.6])
    adj = A.holm(p)
    order = np.argsort(p)
    assert np.all(np.diff(adj[order]) >= -1e-12)      # monotone in the raw order
    assert np.all(adj >= p - 1e-12)
    assert adj[1] == pytest.approx(0.004)              # smallest times K
    assert adj[0] == pytest.approx(0.6)                # 0.3 * 2 with the 0.02 step before it
    assert adj[2] == pytest.approx(0.06)               # 0.02 * 3


def test_classify_boundaries_and_margin_sensitivity():
    d = 0.25
    # equivalence: CI strictly inside (-d, d)
    assert A.classify(0.0, -0.24, 0.24, 0.9, d) == "equivalent"
    assert A.classify(0.0, -0.25, 0.24, 0.9, d) != "equivalent"
    assert A.classify(0.0, -0.24, 0.25, 0.9, d) != "equivalent"
    # gain / loss need Holm significance and the sign
    assert A.classify(0.5, 0.3, 0.7, 0.04, d) == "gain"
    assert A.classify(-0.5, -0.7, -0.3, 0.04, d) == "loss"
    assert A.classify(0.5, 0.3, 0.7, 0.05, d) == "inconclusive"   # not below alpha
    assert A.classify(0.5, -0.1, 0.9, 0.5, d) == "inconclusive"
    # a margin change must change the class of the same CI
    assert A.classify(0.1, -0.2, 0.2, 0.9, 0.25) == "equivalent"
    assert A.classify(0.1, -0.2, 0.2, 0.9, 0.15) == "inconclusive"


def test_moving_blocks_are_consecutive_without_wrap_and_return_n_days():
    rng = np.random.default_rng(1)
    for n in (7, 20, 27, 75):
        for _ in range(200):
            idx = A.moving_block_indices(n, rng)
            assert idx.shape == (n,)
            assert idx.min() >= 0 and idx.max() <= n - 1
            for s in range(0, n, 7):
                blk = idx[s:s + 7]
                assert np.all(np.diff(blk) == 1)     # one block, no circular wrap
    with pytest.raises(ValueError):
        A.moving_block_indices(6, rng)


def test_bootstrap_identical_arms_give_zero_and_p_one():
    costs = np.random.default_rng(3).uniform(1, 2, size=(5, 27))
    keep = np.ones(5, bool)
    draws = A.bootstrap_draws(costs, costs, keep, n_draws=200)
    assert np.all(draws == 0.0)
    assert A.sign_p(draws) == 1.0


def test_bootstrap_is_seeded_and_sign_p_extremes():
    rng = np.random.default_rng(4)
    cb = rng.uniform(5, 6, size=(4, 30))
    ca = cb * 0.9                                   # a is 10% cheaper everywhere
    keep = np.ones(4, bool)
    d1 = A.bootstrap_draws(ca, cb, keep, n_draws=300, seed=7)
    d2 = A.bootstrap_draws(ca, cb, keep, n_draws=300, seed=7)
    np.testing.assert_array_equal(d1, d2)
    assert np.allclose(d1, 10.0)
    assert A.sign_p(d1) == 0.0
    assert A.sign_p(np.array([1.0, 2.0, -1.0, 3.0])) == pytest.approx(0.5)


def _arrays(effects, n_inst=3, n_days=30, seed=0):
    """Synthetic per-source arrays where arm a = arm b * (1 - effect/100) plus noise."""
    rng = np.random.default_rng(seed)
    base = rng.uniform(5, 6, size=(n_inst, n_days))
    costs = {arm: base.copy() for arm in ARMS}
    costs["baton"] = base
    costs["boost_f3"] = base * (1 - effects / 100.0)
    costs["thr"] = base * 1.02
    return {"insts": [f"i{k}" for k in range(n_inst)], "costs": costs,
            "esum": np.full(n_inst, 1.0), "n_days": n_days}


def test_family_holm_over_sources_is_monotone_and_counts_k():
    by_source = {"hz": _arrays(2.0, seed=1), "cq": _arrays(0.0, seed=2),
                 "sh": _arrays(-1.5, seed=3), "divvy": _arrays(5.0, seed=4)}
    qd = A.family_table(by_source, A.QD1, A.DELTA_QD1, "QD1", n_draws=400)
    assert len(qd) == 4
    assert set(qd["holm_k"]) == {4}
    assert set(qd["margin"]) == {A.DELTA_QD1}
    order = np.argsort(qd["p_raw"].to_numpy())
    ph = qd["p_holm"].to_numpy()[order]
    assert np.all(np.diff(ph) >= -1e-12)
    assert np.all(qd["p_holm"] >= qd["p_raw"] - 1e-12)
    src = dict(zip(qd["source"], qd["point"]))
    assert src["divvy"] > src["hz"] > src["sh"]


def test_contrast_point_and_ci_columns_present():
    arrs = _arrays(3.0, seed=9)
    r = A.contrast_for_source(arrs, "boost_f3", "baton", A.DELTA_QD1, n_draws=300)
    assert r["point"] == pytest.approx(3.0, abs=1e-9)
    assert r["n_inst"] == 3 and r["n_days"] == 30


def test_gate_g1_flags_oracle_worse_than_an_arm():
    rows = []
    for arm in ARMS:
        for day in range(3):
            cost = 5.0
            if arm == "oracle":
                cost = 6.0                           # oracle above the others: violation
            rows.append({"source": "hz", "inst": "i0", "route_id": 0, "q": 0, "day": day,
                         "arm": arm, "cost": cost})
    rows = pd.DataFrame(rows)
    jobs = pd.DataFrame([{"inst": "i0", "route_id": 0, "q": 0, "E0": 10.0, "n_eval": 3}])
    g1 = A.gate_g1({"hz": rows}, {"hz": jobs})
    assert g1["passed"] is False and g1["violations"] > 0
    rows.loc[rows["arm"] == "oracle", "cost"] = 4.0
    assert A.gate_g1({"hz": rows}, {"hz": jobs})["passed"] is True


def test_gate_g2_tolerance_boundary():
    jobs = pd.DataFrame({"gen_W_mean": [-105.0, -105.0], "hist_W_mean": [-100.0, -100.0],
                         "rho_d": [0.1, 0.1], "rho_p": [0.1, 0.1], "rho_pd": [0.0, 0.0]})
    g2 = A.gate_g2({"hz": jobs})
    assert g2["rel_diff"].iloc[0] == pytest.approx(0.05)
    assert bool(g2["passed"].iloc[0]) is True        # 5% is inside the tolerance
    jobs2 = jobs.assign(gen_W_mean=[-106.0, -106.0])
    assert bool(A.gate_g2({"hz": jobs2})["passed"].iloc[0]) is False


def test_rho_summary_is_mean_over_jobs():
    jobs = pd.DataFrame({"rho_d": [0.1, 0.3], "rho_p": [0.0, 0.2], "rho_pd": [0.5, 0.1]})
    r = A.rho_table({"hz": jobs}).iloc[0]
    assert r["rho_d"] == pytest.approx(0.2)
    assert r["rho_p"] == pytest.approx(0.1)
    assert r["rho_pd"] == pytest.approx(0.3)
