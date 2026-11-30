"""Tests for ev/replay.py: Divvy loading, ratios, customer-to-station map,
replayed days and the data summary. Fast and deterministic."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ev.fleet import FleetPlan, parse_instance  # noqa: E402
from ev.pooling import build_structure  # noqa: E402
from ev.replay import (ReplayInstance, load_divvy, map_customers,  # noqa: E402
                       mds_coords, ratios, summary)

ROOT = Path(__file__).resolve().parent.parent
N_HIST = 120


@pytest.fixture(scope="module")
def dd():
    return load_divvy()


def test_load_shapes_and_weekday_convention(dd):
    n_s, T = dd.counts.shape
    assert (n_s, T) == (458, 214)
    assert dd.ids.shape == (n_s,) and dd.xy.shape == (n_s, 2)
    assert dd.dates.shape == (T,) and dd.dow.shape == (T,)
    assert str(dd.dates[0]) == "2024-04-01"
    assert dd.dow[0] == 0                      # 2024-04-01 is a Monday
    assert set(np.unique(dd.dow)) <= set(range(7))
    assert np.isfinite(dd.xy).all() and np.isfinite(dd.counts).all()
    assert (dd.counts >= 0).all()


def test_ratios_average_one_per_station_weekday(dd):
    R = ratios(dd, N_HIST)
    assert R.shape == dd.counts.shape
    hist = np.arange(N_HIST)
    for w in range(7):
        days = hist[dd.dow[:N_HIST] == w]
        assert days.size > 0
        np.testing.assert_allclose(R[:, days].mean(axis=1), 1.0, atol=1e-9)


def test_map_customers_unique_deterministic_and_guarded():
    rng = np.random.default_rng(3)
    cust = rng.uniform(0, 10, size=(60, 2))
    stations = rng.uniform(0, 10, size=(458, 2))
    a = map_customers(cust, stations)
    b = map_customers(cust, stations)
    assert a.shape == (60,)
    assert len(set(a.tolist())) == 60
    assert (a >= 0).all() and (a < 458).all()
    np.testing.assert_array_equal(a, b)
    with pytest.raises(ValueError):
        map_customers(rng.uniform(size=(5, 2)), rng.uniform(size=(4, 2)))


def test_mds_coords_reproduce_euclidean_distances():
    rng = np.random.default_rng(5)
    pts = rng.uniform(0, 100, size=(12, 2))
    D = np.sqrt(((pts[:, None] - pts[None]) ** 2).sum(-1))
    Y = mds_coords(D, list(range(12)))
    assert Y.shape == (12, 2)
    dY = np.sqrt(((Y[:, None] - Y[None]) ** 2).sum(-1))
    np.testing.assert_allclose(dY, D, atol=1e-6)


@pytest.fixture(scope="module")
def replay():
    inst = ROOT / "data" / "Dethloff" / "CON3-0.vrpspd"
    plan = ROOT / "results" / "plans" / "CON3-0.json"
    if not (inst.exists() and plan.exists()):
        pytest.skip("CON3-0 instance or cached plan missing")
    D, Q, _, scale = parse_instance(inst)
    fl = FleetPlan.from_instance(inst)
    st = build_structure(fl, D)
    dd = load_divvy()
    return ReplayInstance(fl, D, st, dd, n_hist=N_HIST), D, fl, st, dd


def test_replay_shapes_and_history(replay):
    ri, _, fl, st, dd = replay
    assert ri.n == sum(rt.m for rt in fl.routes)
    assert len(set(ri.station.tolist())) == ri.n
    H = ri.history()
    assert H.shape == (N_HIST, ri.n)
    np.testing.assert_allclose(H, ri.history(None))
    assert ri.test_days() == list(range(N_HIST, dd.counts.shape[1]))
    assert len(ri.test_days()) == 94


def test_day_pickups_equal_pbar_times_ratio(replay):
    ri, _, fl, _, _ = replay
    t = ri.test_days()[0]
    day = ri.day(t, np.random.default_rng(1))
    assert len(day.p) == len(fl.routes)
    for r, rt in enumerate(fl.routes):
        lo = int(ri.offsets[r])
        expect = rt.pbar * ri.R[ri.station[lo:lo + rt.m], t]
        np.testing.assert_allclose(day.p[r], expect, rtol=1e-12, atol=0)
        assert day.p[r].shape == (rt.m,)


def test_dec_known_in_range_and_last_entry_one(replay):
    ri, _, fl, _, _ = replay
    for t in ri.test_days()[::10]:
        day = ri.day(t, np.random.default_rng(t))
        for r, rt in enumerate(fl.routes):
            dk = day.dec_known[r]
            assert dk.shape == (rt.m,)
            assert np.all((dk >= 0.2) & (dk <= 5.0))
            assert dk[-1] == 1.0
        assert day.B.shape == (fl.m_max, ri.Z)


def test_delivery_rng_consumption_reproducible(replay):
    ri, _, fl, _, _ = replay
    t = ri.test_days()[3]
    d1 = ri.day(t, np.random.default_rng(42)).d
    d2 = ri.day(t, np.random.default_rng(42)).d
    d3 = ri.day(t, np.random.default_rng(43)).d
    for a, b in zip(d1, d2):
        np.testing.assert_array_equal(a, b)
    assert any(not np.array_equal(a, c) for a, c in zip(d1, d3))


def test_oracle_variances_nonnegative_and_finite(replay):
    ri = replay[0]
    s_c, s_z = ri.oracle_variances()
    assert np.isfinite(s_c) and np.isfinite(s_z)
    assert s_c >= 0.0 and s_z >= 0.0


def test_summary_keys_and_ranges(dd):
    s = summary(dd, N_HIST)
    assert s["n_stations"] == 458 and s["n_days"] == 214
    assert s["n_test"] == 94
    assert 0.0 < s["city_logfactor_sd_hist"] < 1.0
    assert 0.0 < s["city_logfactor_sd_test"] < 1.0
    assert abs(s["city_logfactor_ar1"]) <= 1.0
    assert len(s["zone_dev_sd"]) == 4 and sum(s["zone_sizes"]) == 458
    assert all(v > 0 for v in s["zone_dev_sd"])
    assert 0 < s["n_stations_resid"] <= 458
    assert s["station_resid_logsd"] > 0


def test_orientation_default_unchanged_and_changes_mapping():
    import numpy as np
    from pathlib import Path
    from ev.fleet import FleetPlan, parse_instance
    from ev.pooling import build_structure
    from ev.replay import ReplayInstance, load_divvy
    W = Path(__file__).resolve().parent.parent
    p = next(q for q in sorted((W / "data" / "Dethloff").glob("*.vrpspd"))
             if (W / "results" / "plans" / f"{q.stem}.json").exists())
    fl = FleetPlan.from_instance(p)
    D = parse_instance(p)[0]
    st = build_structure(fl, D)
    dd = load_divvy()
    a = ReplayInstance(fl, D, st, dd)
    b = ReplayInstance(fl, D, st, dd, orient=0)
    c = ReplayInstance(fl, D, st, dd, orient=2)
    assert np.array_equal(a.station, b.station)
    assert not np.array_equal(a.station, c.station)
    assert len(set(c.station)) == len(c.station)
