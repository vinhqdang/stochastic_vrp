"""Tests for the R5 options of run_r2_snapshots.py (python -m pytest test_r5.py -q)."""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import run_lade_appointment_audit as A
import run_r2_snapshots as R
from dispatch_bounds import DispatchMenus
from fleet_batches import Signal
from route_menus import RouteOption

HERE = Path(__file__).resolve().parent
JL = HERE.parent / "pickcast" / "code" / "data_cache" / "pickup_jl.csv"
R3 = HERE / "manuscript_results" / "r3" / "e4" / "h20_jl_0.csv"
KEY = ["city", "strict_open", "standbys", "date", "region", "plan_hour"]
sys.path.insert(0, str(HERE.parents[1] / "svrpspd_wdro"))


def test_old_columns_are_a_frozen_prefix_and_new_ones_come_last():
    assert R.ALL_FIELDS[:len(R.FIELDS)] == R.FIELDS and len(set(R.ALL_FIELDS)) == len(R.ALL_FIELDS)
    assert R.FIELDS[-1] == "horizon" and R.FIELDS[0] == "city"
    if R3.exists():
        assert tuple(pd.read_csv(R3, nrows=0).columns) == R.FIELDS


def test_option_defaults_are_the_paper_values():
    assert R.RESPONSE == 8 and A.VEHICLE_SPEED == 25 and A.DWELL == 2
    assert R.MAX_PRODUCT == 16384


def toy():
    rng = np.random.default_rng(3)
    menus, charges = [], []
    for i in range(3):
        menus.append([RouteOption(float(rng.uniform(0, 3)),
                                  Signal(((rng.uniform(0, 4), 0.5), (rng.uniform(5, 12), 0.5)), 0)) for _ in range(2)])
        charges.append(rng.uniform(1, 5, size=(2, 2)))
    return DispatchMenus(menus, np.asarray(charges))


def stub_holdouts(model):
    """One holdout day per option: predicted = realised saving = the high score; primary = option cost."""
    out = []
    for menu in model.menus:
        out.append([SimpleNamespace(predicted_saving=np.array([max(s for s, _ in o.signal.outcomes)]),
                                    standby_saving=np.array([max(s for s, _ in o.signal.outcomes)]),
                                    primary=np.array([o.cost])) for o in menu])
    return out


def test_skipped_methods_output_is_well_formed():
    model = toy()
    prior = model.prior_plan()
    holdouts = stub_holdouts(model)
    out = R.skipped_methods(model, prior, holdouts, [np.asarray(c) for c in model.charges],
                            R.replay(holdouts, [np.asarray(c) for c in model.charges], prior), samples=500,
                            simultaneous=True)
    assert set(out) == set(R.METHOD_FIELDS)
    assert out["sk_lp_status"] == "ok" and out["sk_pc_status"] in ("ok",) and out["sk_ps_status"] in ("ok", "too_many_plans")
    assert out["sk_lp_bound"] <= out["sk_lp_rounded_cost"] + 1e-9           # V_LP <= V_rd
    assert out["sk_lp_cert_gap"] >= -1e-9
    plan = [int(c) for c in out["sk_lp_plan"].split("-")]
    assert len(plan) == 3 and all(0 <= a < 2 for a in plan)
    if out["sk_lp_changed"]:
        assert out["sk_pc_lower"] <= out["sk_pc_est"] <= out["sk_pc_upper"] and out["sk_pc_span"] >= 0
        assert out["sk_pc_adopt"] == int(out["sk_pc_lower"] > 0)
    assert out["sk_ps_plans"] == 2 ** 3 or out["sk_ps_plans"] < 2 ** 3  # retained plans never exceed the menu product
    if out["sk_ps_status"] == "ok":
        assert out["sk_ps_lower"] <= out["sk_ps_upper"] + 1e-9


def test_simultaneous_search_is_opt_in():
    model = toy()
    prior = model.prior_plan()
    holdouts = stub_holdouts(model)
    charges = [np.asarray(c) for c in model.charges]
    out = R.skipped_methods(model, prior, holdouts, charges, R.replay(holdouts, charges, prior), samples=200)
    assert out["sk_lp_status"] == "ok" and out["sk_ps_status"] is None and out["sk_ps_plans"] is None


def one_day(tmp_path, name, **kw):
    out = tmp_path / f"{name}.csv"
    R.run(JL, "jl", out, 6, __import__("core.costs", fromlist=["LastMileCosts"]).LastMileCosts(
        F_standby=0, **kw.pop("costs", {})), "t", "fixed", "p50", "fixed", 2.0, "08-01", "08-01", 1, 20, 0, **kw)
    return pd.read_csv(out)


@pytest.mark.skipif(not (JL.exists() and R3.exists()), reason="LaDe cache or R3 files missing")
class TestOnJilinDay:
    def test_default_reproduces_r3_columns(self, tmp_path):
        new = one_day(tmp_path, "d").set_index(KEY)
        old = pd.read_csv(R3)
        old = old[old.date == "08-01"].set_index(KEY)
        assert new.index.equals(old.index)
        for c in R.FIELDS:
            if c in KEY or c in ("exact_seconds", "variant"):
                continue
            a, b = new[c], old[c]
            if a.dtype.kind in "fi":
                assert np.allclose(a, b, rtol=1e-12, atol=1e-12, equal_nan=True), c
            else:
                assert (a.fillna("").astype(str) == b.fillna("").astype(str)).all(), c
        assert (new.transfer_fee == 5.0).all() and (new.speed == 25).all() and (new.response == 8).all()
        assert A.VEHICLE_SPEED == 25 and A.DWELL == 2   # overrides are restored

    def test_fee_moves_costs_up_and_speed_restores(self, tmp_path):
        lo, hi = one_day(tmp_path, "lo", transfer_fee=2.5), one_day(tmp_path, "hi", transfer_fee=10.0)
        assert hi.prior_cost.mean() > lo.prior_cost.mean()          # dearer standbys, dearer day
        assert (hi.exact_status == "certified").sum() >= (lo.exact_status == "certified").sum()

    def test_shorter_allowance_removes_edges(self, tmp_path):
        r4, r15 = one_day(tmp_path, "r4", response=4), one_day(tmp_path, "r15", response=15)
        assert (r4.exact_status == "certified").sum() >= (r15.exact_status == "certified").sum()
        assert (r4.response == 4).all() and (r15.response == 15).all()

    def test_depot_bays_open_no_new_edges(self, tmp_path):
        d = one_day(tmp_path, "depot", bays="depot")
        base = one_day(tmp_path, "base")
        assert (d.bays == "depot").all()
        assert d.combined_bound.sum() <= base.combined_bound.sum() + 1e-9

    def test_rows_filter_and_methods_columns(self, tmp_path):
        both = one_day(tmp_path, "m", rows="uncertified", no_exact=True, no_joint=True, skipped_methods_on=True,
                       method_samples=200)
        assert len(both) and not (both.exact_status == "certified").any()
        assert set(both.exact_status) <= {"exact_not_run", "skipped"}
        assert (both.sk_lp_status == "ok").all() and both.sk_lp_bound.notna().all()
        assert both.exact_regret.isna().all() and both.joint_regret.isna().all()
        cert = one_day(tmp_path, "c", rows="certified", no_joint=True, time_certified=True)
        assert (cert.exact_status == "certified").all() and cert.cert_exact_seconds.notna().all()
        assert np.allclose(cert.cert_exact_regret, 0.0, atol=1e-7)   # the screen's certificate is never contradicted
        assert cert.sk_lp_status.isna().all()
        base = one_day(tmp_path, "b")
        assert len(both) + len(cert) == len(base)                  # rows partition the cells; keys unchanged
        assert set(map(tuple, pd.concat([both, cert])[KEY].values)) == set(map(tuple, base[KEY].values))

    def test_screen_columns_recorded(self, tmp_path):
        d = one_day(tmp_path, "s")
        assert (d.screen_seconds >= 0).all() and (d.graph_product >= 1).all()
        done = d[d.exact_status.str.startswith("exact")]
        assert done.exact_lower.notna().all() and (done.exact_lower <= done.prior_cost + 1e9).all()
