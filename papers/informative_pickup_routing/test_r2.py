"""Tests for the R2 revision code (python -m pytest test_r2.py -q), including the leakage assertions of R2-a."""
from pathlib import Path

import numpy as np
import pytest

import run_lade_appointment_audit as A
from r2_lib import (FIXED_DAYS, HORIZON, NewBookings, capacity_rule, day_labels, read_new_bookings,
                    recorded_choice, training_range, edd_choice)

HEAD = "order_id,region_id,city,courier_id,accept_time,time_window_start,time_window_end,lng,lat,aoi_id,aoi_type," \
       "pickup_time,pickup_gps_time,pickup_gps_lng,pickup_gps_lat,accept_gps_time,accept_gps_lng,accept_gps_lat,ds\n"


def write(tmp, rows):
    p = tmp / "p.csv"
    lines = [HEAD]
    for k, (day, hhmm, aoi, pick) in enumerate(rows):
        lines.append(f"{k},5,x,9,{day} {hhmm}:30,{day} 06:00:00,{day} 20:00:00,126.5,43.5,{aoi},1,{day} {pick}:00,,,,,,,ds\n")
    p.write_text("".join(lines))
    return p


def test_window_is_half_open_and_only_accept_time_counts(tmp_path):
    rows = [("08-01", "07:59", "7", "11:00"),   # before t: not a new booking at the 08:00 snapshot
            ("08-01", "08:00", "7", "20:00"),   # in window (pickup far later is irrelevant)
            ("08-01", "08:59", "7", "09:05"),   # in window
            ("08-01", "09:00", "7", "09:10"),   # t+H exactly: excluded
            ("08-01", "09:30", "7", "09:40"),   # after: excluded
            ("08-01", "10:10", "7", "10:20"),   # in the 10:00 window only
            ("08-02", "08:10", "8", "08:20")]
    nb, area = read_new_bookings(write(tmp_path, rows))
    labels = day_labels()
    s8 = nb.series(8, "5", "7", labels)
    s10 = nb.series(10, "5", "7", labels)
    assert s8[labels.index("08-01")] == 2 and s10[labels.index("08-01")] == 1
    assert nb.series(8, "5", "8", labels)[labels.index("08-02")] == 1
    assert area[("5", 126.5, 43.5)] == "7"
    nb.check()
    assert nb.span[8] == [8 * 60, 8 * 60 + 59]


def test_information_after_window_cannot_change_any_series(tmp_path):
    base = [("08-01", "08:15", "7", "08:30"), ("08-01", "08:45", "7", "09:00")]
    later = [("08-01", "09:00", "7", "09:10"), ("08-01", "11:59", "7", "12:00"), ("08-01", "09:59", "9", "10:30")]
    labels = day_labels()
    a, _ = read_new_bookings(write(tmp_path, base))
    (tmp_path / "q").mkdir()
    b, _ = read_new_bookings(write(tmp_path / "q", base + later))
    # the 08:00 window never sees anything accepted at or after 09:00 (the 10:00 window sees its own orders only)
    for aoi in ("7", "9"):
        assert (a.series(8, "5", aoi, labels) == b.series(8, "5", aoi, labels)).all()
    assert b.span[8][1] < 9 * 60 and b.span[10][1] < 11 * 60


def test_guard_trips_if_an_out_of_window_order_were_counted():
    nb = NewBookings()
    nb.counts[8]["08-01", "5", "7"] += 1
    nb.span[8] = [8 * 60, 9 * 60]   # an order at t+H would have been counted
    with pytest.raises(AssertionError):
        nb.check()


def test_training_days_precede_snapshot_day():
    for di in (92, 100, 183):
        for w in ("fixed", "roll92", "win28"):
            lo, hi = training_range(w, di)
            assert hi <= di and lo >= 0 and hi > lo
    assert training_range("fixed", 92) == (0, FIXED_DAYS) == training_range("roll92", 92)
    assert training_range("roll92", 150) == (58, 150) and training_range("win28", 150) == (122, 150)
    with pytest.raises(AssertionError):
        training_range("fixed", 50)   # a snapshot inside the fixed window would train on its own day and the future
    with pytest.raises(AssertionError):
        training_range("roll92", 80)


def test_realised_day_is_outside_training_range():
    for w in ("fixed", "roll92", "win28"):
        lo, hi = training_range(w, 120)
        assert 120 not in range(lo, hi)


def test_capacity_rule_monotone_and_uncapacitated():
    total = np.arange(1.0, 93.0)
    caps = [capacity_rule(total, m) for m in ("p50", "p75", "p90")]
    assert caps == sorted(caps) and caps[0] < caps[2]
    assert capacity_rule(total, "uncap") > total.max() * 1e6
    assert capacity_rule(np.zeros(5), "p50") == 1


def _job(accepted, picked, due=1e9):
    return A.Job(accepted, picked, 0.0, due, (126.0, 43.0))


def test_recorded_choice_maps_earliest_pickup_to_menu_option():
    order = [_job(0, 50), _job(0, 20), _job(0, 70), _job(0, 10)]   # EDF positions 0..3; earliest pickup is index 3
    menu = ((0, "a", 5.0), (1, "b", 5.0), (2, "c", 5.0))
    assert recorded_choice(order, menu) is None                    # position 3 is not in the menu
    order[1] = _job(0, 5)                                          # now index 1 is earliest
    assert recorded_choice(order, menu) == 1
    assert recorded_choice(order, ((1, "b", 1.0), (2, "c", 1.0))) == 0   # menu without option 0 shifts the index


def test_horizon_20_window_and_default(tmp_path):
    rows = [("08-01", "07:59", "7", "11:00"), ("08-01", "08:00", "7", "20:00"), ("08-01", "08:19", "7", "09:00"),
            ("08-01", "08:20", "7", "09:05"), ("08-01", "08:59", "7", "09:10"), ("08-01", "10:19", "7", "10:30"),
            ("08-01", "10:20", "7", "10:40")]
    p = write(tmp_path, rows)
    labels = day_labels()
    nb, _ = read_new_bookings(p, horizon=20)
    assert nb.series(8, "5", "7", labels)[labels.index("08-01")] == 2
    assert nb.series(10, "5", "7", labels)[labels.index("08-01")] == 1
    nb.check()
    for h in (8, 10):
        assert nb.span[h][0] >= h * 60 and nb.span[h][1] < h * 60 + 20
    nb60, _ = read_new_bookings(p)
    assert nb60.horizon == 60 == HORIZON
    assert nb60.series(8, "5", "7", labels)[labels.index("08-01")] == 4


def test_edd_choice_smallest_edf_index():
    assert edd_choice(((0, "a", 1.0), (1, "b", 1.0), (2, "c", 1.0))) == 0
    assert edd_choice(((2, "c", 1.0), (1, "b", 1.0), (3, "d", 1.0))) == 1   # EDF index 0 absent from the menu
    assert edd_choice(((3, "d", 1.0),)) == 0


def test_capacity_quantiles_p30_p40():
    total = np.arange(1.0, 93.0)
    c = {m: capacity_rule(total, m) for m in ("p30", "p40", "p50")}
    assert c["p30"] <= c["p40"] <= c["p50"] <= capacity_rule(total, "p75")
    assert c["p30"] == round(float(np.quantile(total, 0.3))) and c["p40"] == round(float(np.quantile(total, 0.4)))


JL = Path(__file__).resolve().parent.parent / "pickcast" / "code" / "data_cache" / "pickup_jl.csv"


@pytest.mark.skipif(not JL.exists(), reason="LaDe cache missing")
def test_real_jilin_bookings_respect_the_window():
    nb, _ = read_new_bookings(JL)
    for h in (8, 10):
        assert nb.span[h][0] >= h * 60 and nb.span[h][1] < h * 60 + HORIZON
        assert sum(nb.counts[h].values()) > 0
