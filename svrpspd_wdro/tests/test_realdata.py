"""Tests for the TEMPO experiment R data and estimation layer (synthetic tables only)."""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ev import realdata as R  # noqa: E402
from ev import real_r1 as RR  # noqa: E402
import math  # noqa: E402

from ev.pooling import BG, hier_means  # noqa: E402

DAY = 20221017
DS = R.local_day_start(DAY)          # local midnight, UTC+8


def _ts(hh, mm=0, ss=0, day_start=DS):
    return day_start + hh * 3600 + mm * 60 + ss


# ------------------------------------------------------------
# Time, slots
# ------------------------------------------------------------


def test_local_day_start_is_beijing_midnight():
    # 2020-02-01 00:00 UTC+8 is 2020-01-31 16:00 UTC
    import datetime as dt
    want = int(dt.datetime(2020, 1, 31, 16, tzinfo=dt.timezone.utc).timestamp())
    assert R.local_day_start(20200201) == want == 1580486400
    assert R.local_day_start(DAY) == DS
    assert DS % 86400 == (-8 * 3600) % 86400


def test_slot_boundaries():
    t = np.array([_ts(8, 0, 0), _ts(8, 29, 59), _ts(8, 30, 0), _ts(23, 59, 59),
                  _ts(7, 59, 59), _ts(24, 0, 0) - 0])
    s = R.slot_index(t, DS)
    assert s.tolist() == [0, 0, 1, 31, -1, -1]


def test_slot_outside_day_is_minus_one():
    t = np.array([DS - 1, DS + R.DAY_S])
    assert (R.slot_index(t, DS) == -1).all()


def test_meituan_slot_counts_land_in_the_right_cell():
    df = pd.DataFrame({
        "dt": [DAY, DAY, DAY, DAY], "order_id": [1, 2, 3, 4], "courier_id": [1, 1, 2, 2],
        "da_id": [7, 7, 7, 9], "is_courier_grabbed": [1, 1, 1, 1], "poi_id": [1, 2, 3, 4],
        "fetch_time": [_ts(8, 5), _ts(8, 40), _ts(10, 0), _ts(10, 0)],
        "arrive_time": [_ts(9), _ts(9), _ts(11), _ts(11)],
    })
    usable, info = R.meituan_usable(df)
    assert usable.all()
    N, zones, days = R.meituan_pickup_counts(df[usable], [7, 9], [DAY])
    assert zones == [7, 9] and days == [DAY]
    assert N[0, 0, 0] == 1           # zone 7, slot 08:00
    assert N[0, 1, 0] == 1           # zone 7, slot 08:30
    assert N[0, 4, 0] == 1           # zone 7, slot 10:00
    assert N[1, 4, 0] == 1           # zone 9, slot 10:00
    assert N.sum() == 4


# ------------------------------------------------------------
# Usable filter
# ------------------------------------------------------------


def test_meituan_usable_filter_counts_each_reason():
    base = {"dt": DAY, "courier_id": 1, "da_id": 1, "is_courier_grabbed": 1, "poi_id": 1}
    rows = [
        dict(base, order_id=1, fetch_time=_ts(12), arrive_time=_ts(12, 20)),        # usable
        dict(base, order_id=2, fetch_time=0, arrive_time=0),                       # never grabbed
        dict(base, order_id=3, fetch_time=_ts(13), arrive_time=0),                 # no arrive
        dict(base, order_id=4, fetch_time=_ts(14), arrive_time=_ts(13)),           # fetch after arrive
        dict(base, order_id=5, fetch_time=DS - 60, arrive_time=_ts(1)),            # fetch before the day
        dict(base, order_id=6, fetch_time=_ts(23, 50), arrive_time=DS + R.DAY_S + 60),  # arrive next day
    ]
    df = pd.DataFrame(rows)
    usable, info = R.meituan_usable(df)
    assert usable.tolist() == [True, False, False, False, False, False]
    assert info["waybills"] == 6
    assert info["both_times_nonzero"] == 4
    assert info["usable"] == 1
    assert abs(info["usable_share"] - 1 / 6) < 1e-12


def test_eleme_usable_requires_type_time_day_and_box():
    day = 20200201
    d0 = R.local_day_start(day)
    act = pd.DataFrame({
        "courier": [1, 1, 1, 1, 1, 1],
        "route": [0] * 6,
        "date": [day] * 6,
        "action": ["ASSIGN", "PICKUP", "PICKUP", "DELIVERY", "PICKUP", "DELIVERY"],
        "t": [d0 + 40000, d0 + 41000, d0 + 42000, d0 + 43000, d0 + 90000, np.nan],
        "act_order": [1, 2, 3, 4, 5, 6],
        "lng": [116.4, 116.4, 116.4, 116.4, 116.4, 116.4],
        "lat": [39.9, 39.9, 10.0, 39.9, 39.9, 39.9],
    })
    usable, info = R.eleme_usable(act, day)
    # ASSIGN is not an event; PICKUP at lat 10 is outside the box; the day+90000 time is
    # on the same local day (d0+90000 < d0+86400? no: 90000 > 86400 -> next day); NaN time
    assert usable.tolist() == [False, True, False, True, False, False]
    assert info["events"] == 5 and info["usable"] == 2


def test_eleme_k_rule():
    assert R.eleme_k(9555) == 8          # round(3.8) = 4, floored at 8
    assert R.eleme_k(30000) == 12        # round(12) = 12
    assert R.eleme_k(100) == 8


# ------------------------------------------------------------
# On-board profile
# ------------------------------------------------------------


def test_onboard_profile_rise_after_fall_and_peak():
    # courier 1: pick, pick, drop, pick -> 1, 2, 1, 2 : peak 2, rises after a fall
    # courier 2: pick, pick, pick -> peak 3, no fall
    courier = np.array([1, 1, 1, 1, 2, 2, 2])
    day = np.array([DAY] * 7)
    t = np.array([_ts(9), _ts(9, 10), _ts(9, 20), _ts(9, 30), _ts(9), _ts(9, 5), _ts(9, 10)], float)
    delta = np.array([1, 1, -1, 1, 1, 1, 1])
    ev = R.onboard_events(courier, day, t, delta)
    prof = R.courier_day_profile(ev).set_index("courier")
    assert prof.loc[1, "peak"] == 2
    assert bool(prof.loc[1, "rises_after_fall"]) is True
    assert prof.loc[1, "n_pickups"] == 3
    assert prof.loc[2, "peak"] == 3
    assert bool(prof.loc[2, "rises_after_fall"]) is False


def test_onboard_drop_before_pickup_at_same_second():
    # a drop and a pickup at the same second: drop first, so the peak is 1, not 2
    ev = R.onboard_events([1, 1, 1], [DAY] * 3, [100.0, 100.0, 50.0], [1, -1, 1])
    prof = R.courier_day_profile(ev)
    assert prof["peak"].iloc[0] == 1


def test_meituan_profiles_use_fetch_plus_and_arrive_minus():
    df = pd.DataFrame({
        "dt": [DAY, DAY], "order_id": [1, 2], "courier_id": [5, 5], "da_id": [1, 1],
        "is_courier_grabbed": [1, 1], "poi_id": [1, 2],
        "fetch_time": [_ts(10), _ts(10, 5)], "arrive_time": [_ts(10, 20), _ts(10, 40)],
    })
    usable, _ = R.meituan_usable(df)
    prof = R.meituan_profiles(df[usable])
    assert prof["peak"].iloc[0] == 2
    assert bool(prof["rises_after_fall"].iloc[0]) is False


# ------------------------------------------------------------
# Baselines, leakage, estimators
# ------------------------------------------------------------


def _toy_counts(seed=3, Z=3, S=32, T=6):
    rng = np.random.default_rng(seed)
    lam = rng.uniform(5, 30, size=(Z, S))
    f = np.exp(rng.normal(0, 0.1, size=T))
    return rng.poisson(lam[:, :, None] * f[None, None, :]).astype(np.int64)


def test_leave_one_day_out_baseline_excludes_held_out_day():
    N = _toy_counts()
    t = 2
    B = RR.base_mean(N, [d for d in range(N.shape[2]) if d != t])
    manual = np.mean([N[:, :, u] for u in range(N.shape[2]) if u != t], axis=0)
    assert np.allclose(B, manual)
    # changing the held-out day must not change its baseline
    N2 = N.copy()
    N2[:, :, t] += 10_000
    B2 = RR.base_mean(N2, [d for d in range(N.shape[2]) if d != t])
    assert np.allclose(B, B2)


def test_held_out_day_does_not_enter_its_moments():
    N = _toy_counts()
    rows, mom = RR.r1_loo(N, range(N.shape[2]), label=lambda t: t)
    N2 = N.copy()
    N2[:, :, 4] += 500                      # only the target of day 4 changes
    rows2, mom2 = RR.r1_loo(N2, range(N.shape[2]), label=lambda t: t)
    m_old = mom.set_index("day").loc[4, ["s_c", "s_z"]].to_numpy()
    m_new = mom2.set_index("day").loc[4, ["s_c", "s_z"]].to_numpy()
    assert np.allclose(m_old, m_new)
    # but the realised target (hence the RMSE) of day 4 does change
    r_old = rows[rows.day == 4]["rmse"].to_numpy()
    r_new = rows2[rows2.day == 4]["rmse"].to_numpy()
    assert not np.allclose(r_old, r_new)


def test_chronological_baseline_uses_history_only():
    N = _toy_counts(T=6)
    rows, mom = RR.r1_chrono(N, hist=[0, 1, 2, 3], evaluation=[4, 5], label=lambda t: t)
    assert set(rows["day"]) == {4, 5}
    # changing an evaluation day does not change the moments of the other evaluation day
    N2 = N.copy()
    N2[:, :, 4] += 777
    _, mom2 = RR.r1_chrono(N2, hist=[0, 1, 2, 3], evaluation=[4, 5], label=lambda t: t)
    assert np.allclose(mom.set_index("day").loc[5].to_numpy(), mom2.set_index("day").loc[5].to_numpy())


def test_pooled_estimator_equals_hier_means_on_hand_case():
    N = _toy_counts(Z=3)
    B = RR.base_mean(N, [0, 1, 2, 3, 4])
    Lz = RR.loglik_grid(N[:, :12, 5], B[:, :12])
    est = RR.estimates(Lz, s_c=0.15, s_z=0.1)
    ref = hier_means(Lz, 0.15, 0.1)
    assert np.allclose(est["pooled"], ref)
    assert np.allclose(est["prior"], 1.0)


def test_own_marginal_uses_city_and_zone_variance():
    # own_marginal has prior sd hypot(s_c, s_z); own has prior sd s_z only
    Lz = RR.loglik_grid(np.array([[12.0] * 6]), np.array([[10.0] * 6]))
    est = RR.estimates(Lz, s_c=0.3, s_z=0.05)
    lp_z = np.log(RR.gauss(BG, 0.05) + 1e-300)
    lp_m = np.log(RR.gauss(BG, math.hypot(0.3, 0.05)) + 1e-300)
    assert np.isclose(est["own"][0], RR.post_mean(lp_z + Lz[0]))
    assert np.isclose(est["own_marginal"][0], RR.post_mean(lp_m + Lz[0]))
    assert est["own_marginal"][0] > est["own"][0]          # looser prior, less shrinkage


def test_own_estimator_is_zone_only_and_moves_toward_its_zone():
    # a zone with a clear high factor moves up; the others stay near 1
    Lz = np.zeros((2, len(BG)))
    n_hi = np.array([[50.0] * 10, [10.0] * 10])
    B = np.array([[10.0] * 10, [10.0] * 10])
    Lz = RR.loglik_grid(n_hi, B)
    est = RR.estimates(Lz, s_c=0.05, s_z=0.05)
    assert est["own"][0] > 1.5
    assert abs(est["own"][1] - 1.0) < 0.1


def test_loglik_grid_maximum_at_observed_ratio():
    n = np.array([[20.0]])                 # ratio 2 is inside the grid (factors 0.35..2.8)
    B = np.array([[10.0]])
    Lz = RR.loglik_grid(n, B)
    g = BG[int(np.argmax(Lz[0]))]
    assert abs(g - np.log(2.0)) < 0.02


def test_moments_match_history_estimate_algebra():
    rng = np.random.default_rng(1)
    L = rng.normal(0, 0.1, size=(7, 5))
    v = np.full((7, 5), 0.002)
    sc, sz = RR.moments(L, v)
    within = L.var(axis=1, ddof=1).mean()
    sz2 = max(0.0, within - v.mean())
    sc2 = max(0.0, L.mean(axis=1).var(ddof=1) - (sz2 + v.mean()) / 5)
    assert np.isclose(sc, np.sqrt(sc2)) and np.isclose(sz, np.sqrt(sz2))


# ------------------------------------------------------------
# RD1, bootstrap, Holm, decision
# ------------------------------------------------------------


def test_bootstrap_reproducible_and_seed_sensitive():
    d = np.array([0.1, -0.02, 0.05, 0.03, 0.08, 0.01, -0.01, 0.04])
    a = RR.bootstrap_days(d)
    b = RR.bootstrap_days(d)
    c = RR.bootstrap_days(d, seed=1)
    assert a.shape == (10_000,)
    assert np.array_equal(a, b)
    assert not np.array_equal(a, c)


def test_decision_words():
    assert RR.decide(0.001, 0.002, 0.07) == "pooled better"
    assert RR.decide(-0.001, 0.001, 0.07) == "equivalent"        # inside 2% of 0.07 = 0.0014
    assert RR.decide(-0.01, 0.002, 0.07) == "inconclusive"
    assert RR.decide(-0.05, -0.02, 0.07) == "inconclusive"


def test_holm_adjustment():
    adj = RR.holm([0.01, 0.04])
    assert np.allclose(adj, [0.02, 0.04])
    assert RR.holm([0.6, 0.02])[1] == pytest.approx(0.04)


# ------------------------------------------------------------
# Downloads and pins
# ------------------------------------------------------------


def test_verify_pin_detects_mismatch(tmp_path):
    f = tmp_path / "x.bin"
    f.write_bytes(b"abc")
    sha, n = R.sha256_file(f)
    pins = {"files": {"k": {"sha256": sha, "bytes": n}}}
    R.verify_pin(f, pins, "k")
    pins["files"]["k"]["bytes"] = 4
    with pytest.raises(ValueError):
        R.verify_pin(f, pins, "k")


# ------------------------------------------------------------
# Freeze gate
# ------------------------------------------------------------


def _git(cwd, *args):
    env = {"GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@example.org",
           "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@example.org",
           "PATH": "/usr/bin:/bin:/usr/local/bin"}
    return subprocess.run(["git", *args], cwd=cwd, env=env, capture_output=True,
                          text=True, check=True).stdout.strip()


def g2_ok(tmp_path):
    p = tmp_path / "g2_ok.md"
    p.write_text("G2 status: PASS\n", encoding="utf-8")
    return p


@pytest.fixture
def gate_repo(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q")
    (repo / "a.txt").write_text("x")
    _git(repo, "add", "a.txt")
    _git(repo, "commit", "-q", "-m", "init")
    head = _git(repo, "rev-parse", "HEAD")
    log = tmp_path / "RESEARCH_LOG.md"
    log.write_text(f"FROZEN COMMIT R: {head}\n")
    g1 = tmp_path / "g1.md"
    g1.write_text("G1 status: PASS\n")
    g1.with_name("g2.md").write_text("G2 status: PASS\n")
    return repo, log, g1, head


def test_freeze_gate_passes_on_clean_matching_tree(gate_repo):
    repo, log, g1, head = gate_repo
    assert RR.check_freeze_gate(repo=repo, log=log, g1_report=g1, g2_report=g1.with_name("g2.md")) == head


def test_freeze_gate_refuses_on_dirty_tree(gate_repo):
    repo, log, g1, head = gate_repo
    (repo / "a.txt").write_text("changed")
    with pytest.raises(RR.FreezeGateError, match="not clean"):
        RR.check_freeze_gate(repo=repo, log=log, g1_report=g1, g2_report=g1.with_name("g2.md"))


def test_freeze_gate_refuses_on_untracked_file(gate_repo):
    repo, log, g1, head = gate_repo
    (repo / "new.py").write_text("x")
    with pytest.raises(RR.FreezeGateError, match="not clean"):
        RR.check_freeze_gate(repo=repo, log=log, g1_report=g1, g2_report=g1.with_name("g2.md"))


def test_freeze_gate_refuses_on_stale_hash_or_missing_g1(gate_repo):
    repo, log, g1, head = gate_repo
    log.write_text("FROZEN COMMIT R: " + "0" * 40 + "\n")
    with pytest.raises(RR.FreezeGateError, match="differs"):
        RR.check_freeze_gate(repo=repo, log=log, g1_report=g1, g2_report=g1.with_name("g2.md"))
    log.write_text(f"FROZEN COMMIT R: {head}\n")
    g1.write_text("G1 status: FAIL\n")
    with pytest.raises(RR.FreezeGateError, match="G1"):
        RR.check_freeze_gate(repo=repo, log=log, g1_report=g1, g2_report=g1.with_name("g2.md"))


def _log_repo(tmp_path):
    repo = tmp_path / "lrepo"
    (repo / "papers").mkdir(parents=True)
    _git(repo, "init", "-q")
    (repo / "a.txt").write_text("x")
    log = repo / "papers" / "RESEARCH_LOG.md"
    log.write_text("log\n")
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", "init")
    frozen = _git(repo, "rev-parse", "HEAD")
    log.write_text(f"log\nFROZEN COMMIT R: {frozen}\n")
    _git(repo, "commit", "-q", "-am", "freeze")
    g1 = tmp_path / "g1.md"
    g1.write_text("G1 status: PASS\n")
    g1.with_name("g2.md").write_text("G2 status: PASS\n")
    return repo, log, g1, frozen


def test_freeze_gate_accepts_log_only_follow_up_commit(tmp_path):
    repo, log, g1, frozen = _log_repo(tmp_path)
    head = _git(repo, "rev-parse", "HEAD")
    assert head != frozen
    assert RR.check_freeze_gate(repo=repo, log=log, g1_report=g1, g2_report=g1.with_name("g2.md")) == head


def test_freeze_gate_refuses_other_changes_after_frozen_commit(tmp_path):
    repo, log, g1, frozen = _log_repo(tmp_path)
    (repo / "a.txt").write_text("changed")
    _git(repo, "commit", "-q", "-am", "edit")
    with pytest.raises(RR.FreezeGateError, match="changed since"):
        RR.check_freeze_gate(repo=repo, log=log, g1_report=g1, g2_report=g1.with_name("g2.md"))


def test_freeze_gate_refuses_without_log(gate_repo, tmp_path):
    repo, log, g1, head = gate_repo
    with pytest.raises(RR.FreezeGateError, match="does not exist"):
        RR.check_freeze_gate(repo=repo, log=tmp_path / "missing.md", g1_report=g1, g2_report=g1.with_name("g2.md"))


# ------------------------------------------------------------
# G1 corrected denominator (assigned waybills with event times)
# ------------------------------------------------------------


def test_meituan_g1_denominator_excludes_never_picked_up():
    base = {"dt": DAY, "courier_id": 1, "da_id": 1, "poi_id": 1, "sender_lng": 1, "sender_lat": 1}
    rows = [
        dict(base, order_id=1, is_courier_grabbed=1, fetch_time=_ts(12), arrive_time=_ts(12, 20)),
        dict(base, order_id=2, is_courier_grabbed=1, fetch_time=_ts(12), arrive_time=_ts(11)),   # usable false
        dict(base, order_id=3, is_courier_grabbed=1, fetch_time=0, arrive_time=0),               # assigned, no times
        dict(base, order_id=4, is_courier_grabbed=0, fetch_time=0, arrive_time=0),               # never picked up
    ]
    usable, info = R.meituan_usable(pd.DataFrame(rows))
    assert info["assigned"] == 3
    assert info["assigned_with_times"] == 2
    assert info["never_picked_up"] == 2
    assert info["usable_assigned"] == 1
    assert abs(info["usable_share_assigned"] - 0.5) < 1e-12


# ------------------------------------------------------------
# R2: ratios, grid, adapter, oracle, bootstrap
# ------------------------------------------------------------

from ev import real_r2 as R2  # noqa: E402


def test_ratio_matrix_excludes_held_out_day():
    rng = np.random.default_rng(5)
    counts = rng.integers(5, 50, size=(4, 9)).astype(float)
    base = [0, 1, 2, 3, 4, 5, 6]          # target 7 is held out, 8 unused
    R_a = R2.ratio_matrix(counts, base, 7)
    c2 = counts.copy()
    c2[:, 7] += 1000                       # changing the held-out day
    R_b = R2.ratio_matrix(c2, base, 7)
    assert np.allclose(R_a[:, :-1], R_b[:, :-1])   # no base ratio sees day 7
    assert not np.allclose(R_a[:, -1], R_b[:, -1])  # the target ratio does
    # base day u's ratio uses the baseline without u
    u = 2
    b = counts[:, [0, 1, 3, 4, 5, 6]].mean(axis=1)
    assert np.allclose(R_a[:, base.index(u)], counts[:, u] / b)
    # target ratio uses the whole base
    assert np.allclose(R_a[:, -1], counts[:, 7] / counts[:, base].mean(axis=1))


def test_ratio_matrix_rejects_zero_baseline():
    counts = np.zeros((2, 8))
    counts[0] = 3.0
    with pytest.raises(ValueError):
        R2.ratio_matrix(counts, list(range(7)), 7)


def test_grid_rule_takes_largest_cell_size_with_enough_cells():
    rng = np.random.default_rng(2)
    # 60 hot spots of ~6 pickups a day on 7 days, far apart, plus noise
    centres = rng.uniform(0, 20, size=(60, 2))
    days = [20200201 + i for i in range(7)]
    pts, dd = [], []
    for c in centres:
        for d in days:
            k = rng.poisson(6) + 1
            pts.append(c + rng.normal(0, 0.005, size=(k, 2)))
            dd += [d] * k
    X = np.vstack(pts)
    dates = np.array(dd)
    s_m, x0, y0 = R2.grid_cell_size(X, dates, days, n_min=50)
    s = s_m / 1000.0
    ix = np.floor((X[:, 0] - x0) / s).astype(int)
    iy = np.floor((X[:, 1] - y0) / s).astype(int)
    tab = pd.crosstab(ix * 1000000 + iy, dates).reindex(columns=days, fill_value=0)
    n_ok = int(((tab.mean(axis=1) >= 5) & (tab > 0).all(axis=1)).sum())
    assert n_ok >= 50
    # the next larger size must fail the rule
    if s_m + R2.GRID_STEP_M <= R2.GRID_MAX_M:
        s2 = (s_m + R2.GRID_STEP_M) / 1000.0
        ix2 = np.floor((X[:, 0] - x0) / s2).astype(int)
        iy2 = np.floor((X[:, 1] - y0) / s2).astype(int)
        tab2 = pd.crosstab(ix2 * 1000000 + iy2, dates).reindex(columns=days, fill_value=0)
        assert int(((tab2.mean(axis=1) >= 5) & (tab2 > 0).all(axis=1)).sum()) < 50


def _divvy_fixture():
    from ev.replay import load_divvy, ratios, ReplayInstance
    from ev.fleet import FleetPlan, parse_instance
    from ev.pooling import build_structure
    path = ROOT / "data" / "Dethloff" / "CON3-0.vrpspd"
    fl = FleetPlan.from_instance(path)
    D = parse_instance(path)[0]
    st = build_structure(fl, D)
    dd = load_divvy()
    return fl, D, st, dd, ratios, ReplayInstance


def test_adapter_reproduces_bike_share_replay_on_divvy_ratios():
    """Feeding the Divvy weekday-profile ratios through the adapter's path gives the
    same days and histories as ev.replay.ReplayInstance (sample instance, one day)."""
    fl, D, st, dd, ratios, ReplayInstance = _divvy_fixture()
    ref = ReplayInstance(fl, D, st, dd, n_hist=120, orient=0)
    adp = R2.UnitReplay.__new__(R2.UnitReplay)
    ReplayInstance.__init__(adp, fl, D, st, dd, n_hist=120, orient=0)
    adp.R = ratios(dd, 120)
    assert np.array_equal(ref.station, adp.station)
    assert np.allclose(ref.history(), adp.history())
    t = ref.test_days()[0]
    d1 = ref.day(t, np.random.default_rng(7))
    d2 = adp.day(t, np.random.default_rng(7))
    assert np.allclose(np.concatenate(d1.p), np.concatenate(d2.p))
    assert np.allclose(np.concatenate(d1.d), np.concatenate(d2.d))


def test_replay_policies_give_finite_costs_on_sample_days():
    """Known factors (oracle) against fixed, route and hier_eb over the replayed days
    of the sample instance (per-day costs; mean over days)."""
    from ev.pooling_ext import ExtContext, simulate_day_ext
    from ev.fleet import PolicyLibrary
    fl, D, st, dd, ratios, ReplayInstance = _divvy_fixture()
    lib = PolicyLibrary(fl, seed=1)
    rp = ReplayInstance(fl, D, st, dd, n_hist=120, orient=0)
    est = R2._estimates(st, rp.history())
    sums = {p: 0.0 for p in R2.RD2_POLICIES}
    days = rp.test_days()[:2]
    for t in days:
        day = rp.day(t, np.random.default_rng(100 + t))
        ctx = ExtContext(s_c=est["sc_hat"], s_z=est["sz_hat"], rng_policy=(1, 2, t), **est)
        res = simulate_day_ext(fl, lib, st, day, ctx, pols=list(R2.RD2_POLICIES))
        for p in sums:
            sums[p] += res[p]["cost"]
    # "known" acts on the day's true factors but not on the realised demands, so it is
    # optimal in expectation, not pathwise: on two days it can cost more. Check that the
    # pipeline produces finite, non-negative costs for every policy.
    for p, v in sums.items():
        assert np.isfinite(v) and v >= 0.0, (p, sums)


def test_two_way_bootstrap_reproducible_and_centred():
    M = np.array([[1.0, 2.0, 3.0], [0.0, 1.0, 2.0], [2.0, 2.0, 2.0]])
    a = R2.two_way_draws(M)
    b = R2.two_way_draws(M)
    c = R2.two_way_draws(M, seed=3)
    assert a.shape == (10_000,)
    assert np.array_equal(a, b)
    assert not np.array_equal(a, c)
    assert abs(a.mean() - M.mean()) < 0.05


def test_margin_decision_words():
    assert R2.decide_margin(0.1, 0.4) == "pooled better"
    assert R2.decide_margin(-0.3, 0.4) == "equivalent"
    assert R2.decide_margin(-0.8, -0.1) == "inconclusive"


def test_freeze_gate_requires_g2(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q")
    (repo / "a.txt").write_text("x")
    _git(repo, "add", "a.txt")
    _git(repo, "commit", "-q", "-m", "init")
    head = _git(repo, "rev-parse", "HEAD")
    log = tmp_path / "RESEARCH_LOG.md"
    log.write_text(f"FROZEN COMMIT R: {head}\n")
    g1 = tmp_path / "g1.md"
    g1.write_text("G1 status: PASS\n")
    g2 = tmp_path / "g2.md"
    g2.write_text("G2 status: FAIL\n")
    with pytest.raises(RR.FreezeGateError, match="G2"):
        RR.check_freeze_gate(repo=repo, log=log, g1_report=g1, g2_report=g2)
    g2.write_text("G2 status: PASS\n")
    assert RR.check_freeze_gate(repo=repo, log=log, g1_report=g1, g2_report=g2) == head
