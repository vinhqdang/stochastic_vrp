import numpy as np
import pytest

from pickcast import data, instances as I
from conftest import dl_row, pk_row, raw_delivery, raw_pickup


def frames():
    pk = raw_pickup([
        # training day 0101: AOI 1 at (120.00,30.00) x2, AOI 2 at (120.10,30.00)
        pk_row("1", "9", "5", "01-01 09:00:00", "1", "120.00", "30.00", "0101", agl=("120.05", "30.05")),
        pk_row("2", "9", "5", "01-01 10:00:00", "1", "120.02", "30.00", "0101", agl=("120.05", "30.05")),
        pk_row("3", "9", "5", "01-01 10:00:00", "2", "120.10", "30.00", "0101", agl=("120.05", "30.05")),
        # test day 0102: 3 pickups on AOI 1 (booked: 07:00 prev day, 07:59; late 08:00), 1 on AOI 2, 1 on unseen AOI 3
        pk_row("4", "9", "5", "01-01 23:00:00", "1", "150.0", "50.0", "0102"),
        pk_row("5", "9", "5", "01-02 07:59:00", "1", "150.0", "50.0", "0102"),
        pk_row("6", "9", "5", "01-02 08:00:00", "1", "150.0", "50.0", "0102"),
        pk_row("7", "9", "5", "01-02 09:00:00", "2", "150.0", "50.0", "0102"),
        pk_row("8", "9", "5", "01-02 09:00:00", "3", "150.0", "50.0", "0102"),
        # other region, must be ignored
        pk_row("9", "8", "5", "01-02 09:00:00", "1", "100.0", "10.0", "0102"),
    ])
    dl = raw_delivery([
        dl_row("11", "9", "6", "1", "120.00", "30.00", "0101"),
        dl_row("12", "9", "6", "4", "120.00", "30.10", "0101"),
        dl_row("13", "9", "6", "1", "999", "99", "0102"),
        dl_row("14", "9", "6", "1", "999", "99", "0102"),
        dl_row("15", "9", "6", "4", "999", "99", "0102"),
    ])
    return data.to_typed(pk, "pickup"), data.to_typed(dl, "delivery")


def test_eligible_region_days():
    pk, dl = frames()
    e = I.eligible_region_days(pk, dl)
    assert [(r.region_id, r.ds, r.n_deliveries, r.n_pickups) for r in e.itertuples()] == \
        [(9, "0101", 2, 3), (9, "0102", 3, 5)]


def test_counts_and_booked():
    pk, dl = frames()
    inst = I.build_instance(pk, dl, 9, "0102", ["0101"], cutoff_min=480)
    # node set: AOIs 1, 2, 4 have training coords; AOI 3 unseen in training -> dropped
    assert list(inst.aoi_ids) == [1, 2, 4]
    assert list(inst.deliveries) == [2, 0, 1]
    assert list(inst.pickups) == [3, 1, 0]
    assert list(inst.booked) == [2, 0, 0]
    assert inst.dropped_pickups == 1 and inst.dropped_deliveries == 0


def test_cutoff_configurable():
    pk, dl = frames()
    inst = I.build_instance(pk, dl, 9, "0102", ["0101"], cutoff_min=481)
    assert list(inst.booked) == [3, 0, 0]


def test_coordinates_use_training_window_only():
    pk, dl = frames()
    inst = I.build_instance(pk, dl, 9, "0102", ["0101"])
    i1 = list(inst.aoi_ids).index(1)
    assert inst.coords[i1] == pytest.approx([120.00, 30.00])  # median of 120.00, 120.02, 120.00(delivery)
    assert (inst.coords < 130).all()  # test-day 150/999 coordinates never used
    assert inst.depot == pytest.approx([120.05, 30.05])


def test_distance_matrix_symmetric_zero_diag_detour():
    pk, dl = frames()
    a = I.build_instance(pk, dl, 9, "0102", ["0101"], detour=1.0)
    b = I.build_instance(pk, dl, 9, "0102", ["0101"], detour=1.3)
    n = len(a.aoi_ids) + 1
    assert a.dist.shape == (n, n)
    assert np.allclose(a.dist, a.dist.T) and np.all(np.diag(a.dist) == 0)
    assert np.allclose(b.dist, 1.3 * a.dist)
    # 0.1 deg lng at lat 30 ~ 9.6 km
    assert I.haversine_matrix(np.array([120.0, 120.1]), np.array([30.0, 30.0]))[0, 1] == pytest.approx(9.63, abs=0.1)


def test_test_day_in_training_rejected():
    pk, dl = frames()
    with pytest.raises(ValueError):
        I.build_instance(pk, dl, 9, "0102", ["0101", "0102"])
