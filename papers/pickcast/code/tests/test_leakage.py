import pandas as pd
import pytest

from pickcast import leakage as L


def frame(rows):
    return pd.DataFrame(rows, columns=["day_idx", "accept_time_min", "accept_time_off"])


def test_cutoff_plus_one_minute_rejected_previous_day_kept():
    d, cutoff = 10, 480
    df = frame([(10, 479, 0), (10, 480, 0), (10, 481, 0), (9, 1400, 0), (9, 1439, 0), (11, 0, 0)])
    kept = L.filter_records(df, d, cutoff)
    assert list(zip(kept.day_idx, kept.accept_time_min)) == [(10, 479), (9, 1400), (9, 1439)]


def test_offset_spill_past_midnight_is_rejected():
    df = frame([(9, 30, 1)])  # accepted day 10 00:30 although ds is day 9
    assert len(L.filter_records(df, 10, 480)) == 1
    assert len(L.filter_records(df, 9, 480)) == 0


def test_missing_accept_time_dropped():
    df = frame([(10, float("nan"), 0), (10, 100, 0)])
    assert len(L.filter_records(df, 10, 480)) == 1


def test_assert_no_leakage_passes_and_fails():
    ok = frame([(10, 479, 0), (9, 1439, 0)])
    L.assert_no_leakage(ok, 10, 480)
    L.assert_no_leakage({"booked": ok, "empty": frame([])}, 10, 480)
    bad = frame([(10, 481, 0)])
    with pytest.raises(L.LeakageError):
        L.assert_no_leakage(bad, 10, 480)
    with pytest.raises(L.LeakageError):
        L.assert_no_leakage({"lags": ok, "booked": bad}, 10, 480)


def test_filter_then_assert_roundtrip():
    df = frame([(10, 479, 0), (10, 500, 0), (8, 900, 0), (12, 1, 0)])
    L.assert_no_leakage(L.filter_records(df, 10, 480), 10, 480)
