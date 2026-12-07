import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestRegressor

from pickcast import context, courier_days, data, g2, leakage, weights
from conftest import dl_row, pk_row, raw_delivery, raw_pickup


def _frames():
    # courier 7 works ds 0101..0110; pickups accepted 07:00 on the day; day 0103 has one
    # record accepted 09:00 (after cutoff) and one accepted the evening before (23:00 on 0102).
    pk, dl = [], []
    oid = 0
    for i in range(1, 11):
        ds = f"01{i:02d}"
        n = i  # i pickups on day i
        for _ in range(n):
            oid += 1
            pk.append(pk_row(str(oid), "1", "7", f"01-{i:02d} 07:00:00", "5", "120.0", "30.0", ds))
        dl.append(dl_row(str(1000 + i), "1", "7", "5", "120.0", "30.0", ds))
    oid += 1
    pk.append(pk_row(str(oid), "1", "7", "01-03 09:00:00", "5", "120.0", "30.0", "0103"))
    oid += 1
    pk.append(pk_row(str(oid), "1", "7", "01-02 23:00:00", "5", "120.0", "30.0", "0103"))
    return data.to_typed(raw_pickup(pk), "pickup"), data.to_typed(raw_delivery(dl), "delivery")


def test_context_excludes_post_cutoff_and_counts_evening_booking():
    pk, dl = _frames()
    dm = data.day_index(set(pk.ds))
    cb = context.ContextBuilder(pk, dl, dm)
    d = dm["0103"]
    f = cb.features(7, d)
    # day 0103: 3 regular (07:00) + 1 evening-before accept = 4 booked; the 09:00 record is excluded
    assert f["booked"] == 4
    rec = cb.admissible(7, d)
    assert leakage.abs_accept(rec).max() < d * 1440 + 480
    # a leaking record handed to the guard is rejected
    leak = pk[pk.ds == "0103"].assign(day_idx=d)
    with pytest.raises(leakage.LeakageError):
        leakage.assert_no_leakage(leak, d, 480)


def test_lag_definitions():
    pk, dl = _frames()
    dm = data.day_index(set(pk.ds))
    cb = context.ContextBuilder(pk, dl, dm)
    f = cb.features(7, dm["0109"])
    assert f["lag1"] == 8 and f["gap1"] == 1          # most recent working day total
    assert f["lag7"] == 2                             # day d-7 = 0102: 2 regular pickups (23:00 one is ds 0103)
    assert f["mean14"] == pytest.approx(38 / 8)   # totals 1,2,5,4,5,6,7,8: past days are admissible whole
    assert f["n_hist"] == 8
    assert f["wd"] == dm["0109"] % 7
    f0 = cb.features(99, dm["0105"])                  # unknown entity: everything 0
    assert f0["lag1"] == 0 and f0["lag7"] == 0 and f0["mean14"] == 0 and f0["booked"] == 0
    assert f["n_deliv"] == 1


def test_courier_day_listing_and_instance():
    pk, dl = _frames()
    cd = courier_days.list_courier_days(pk, dl)
    assert len(cd) == 10 and set(cd.courier_id) == {7}
    r = cd[cd.ds == "0103"].iloc[0]
    assert r.n_pickups == 5 and r.n_booked == 4
    inst = courier_days.build_courier_day_instance(pk, dl, 7, "0108", [f"01{i:02d}" for i in range(1, 6)])
    assert inst.pickups.sum() == 8 and inst.dist.shape[0] == len(inst.aoi_ids) + 1
    with pytest.raises(ValueError):
        courier_days.build_courier_day_instance(pk, dl, 7, "0103", ["0103"])


def test_weighted_quantile():
    assert weights.weighted_quantile([1, 2, 3, 4], [1, 1, 1, 1], 0.5) == 2
    assert weights.weighted_quantile([1, 2, 3, 4], [1, 1, 1, 1], 0.9) == 4
    assert weights.weighted_quantile([5, 1, 3], [1, 1, 8], 0.5) == 3
    W = np.array([[0.1, 0.1, 0.8], [0.5, 0.5, 0.0]])
    assert list(weights.quantile_matrix([1, 3, 5], W, 0.5)) == [5, 1]   # sorted support 1,3,5; row0 cum .1,.2,1 -> 5


def test_pinball_hand_values():
    assert weights.pinball(10, 6, 0.9) == pytest.approx(3.6)
    assert weights.pinball(6, 10, 0.9) == pytest.approx(0.4)
    assert weights.pinball(4, 4, 0.5) == 0
    assert weights.pinball(np.array([1, 3]), 2, 0.5).tolist() == [0.5, 0.5]


def test_knn_rf_weights_valid():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(60, 4)); y = X[:, 0] * 3 + rng.normal(size=60)
    Xq = rng.normal(size=(7, 4))
    Wk = weights.knn_weights(X, Xq, 5)
    assert (Wk >= 0).all() and np.allclose(Wk.sum(1), 1) and ((Wk > 0).sum(1) == 5).all()
    rf = RandomForestRegressor(n_estimators=20, min_samples_leaf=5, random_state=0).fit(X, y)
    Wr = weights.rf_weights(rf, X, Xq)
    assert (Wr >= 0).all() and np.allclose(Wr.sum(1), 1)


def test_bootstrap_reproducible():
    rng = np.random.default_rng(1)
    cl = np.repeat(np.arange(20), 10)
    b = rng.gamma(2, 1, 200); a = b * 0.9
    r1 = g2.cluster_bootstrap(cl, a, b, 500, seed=3)
    r2 = g2.cluster_bootstrap(cl, a, b, 500, seed=3)
    assert r1 == r2
    assert r1[0] == pytest.approx(0.1) and r1[1] == pytest.approx(0.1) and r1[2] == pytest.approx(0.1)
    assert g2.cluster_bootstrap(cl, a, b[::-1].copy(), 500, seed=3) != r1


def test_half_split():
    days = np.arange(10, 20)
    h = g2.half_split(days, days)
    assert (h[:5] == 1).all() and (h[5:] == 2).all()
