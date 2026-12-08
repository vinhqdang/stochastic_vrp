"""D1 tests: filters, usable-day rule, split sizes, Divvy station rule, cache round trip.
Synthetic frames only; no download and no real day is read."""
import numpy as np
import pandas as pd
import pytest

from transvrp.expd import sources as S


def _lade_frame(rows):
    """rows: list of (aoi_id, ds, lng, lat); returns the typed frame of section 2.1."""
    df = pd.DataFrame(rows, columns=["aoi_id", "ds", "lng", "lat"])
    df["aoi_id"] = df["aoi_id"].astype(str)
    df["ds"] = df["ds"].astype(str).str.zfill(4)
    return df


# ---------------------------------------------------------------- usable days (2.1)

def test_usable_day_threshold_is_inclusive_at_half_median():
    # window 5: last five totals [10,10,10,4,5] have median 10, threshold 5.
    pick = [10, 10, 10, 10, 10, 4, 5]
    deliv = [10] * 7
    mask = S.usable_day_mask(pick, deliv, window=5)
    # day 5 (total 4) is below the threshold; day 6 (total 5) is exactly at it and usable.
    assert mask.tolist() == [True, True, True, True, True, False, True]


def test_usable_day_needs_both_city_totals():
    pick = [10] * 7
    deliv = [10, 10, 4, 10, 10, 10, 10]   # only the delivery total is low on day 2
    mask = S.usable_day_mask(pick, deliv, window=5)
    assert mask.tolist() == [True, True, False, True, True, True, True]


def test_usable_window_uses_last_days_only():
    # early huge totals must not move the median: only the last `window` days count.
    pick = [1000] * 3 + [10] * 5
    deliv = [10] * 8
    mask = S.usable_day_mask(pick, deliv, window=5)
    assert mask[3:].all()   # threshold 5 from the last 5 days, not 500


# ---------------------------------------------------------------- active units (2.1)

def _counts_with_pos_frac(n_days, n_pos, value):
    row = np.zeros(n_days)
    row[:n_pos] = value
    return row


def test_lade_active_requires_80_percent_positive_days():
    n = 10
    counts = np.vstack([
        _counts_with_pos_frac(n, 8, 4.0),   # 80% positive, mean 3.2 -> active
        _counts_with_pos_frac(n, 7, 5.0),   # 70% positive (mean 3.5) -> inactive
    ])
    mask = S.lade_active_mask(counts)
    assert mask.tolist() == [True, False]


def test_lade_active_mean_threshold_is_inclusive_at_3():
    n = 10
    counts = np.vstack([
        np.full(n, 3.0),    # mean exactly 3 -> active
        np.full(n, 2.9),    # mean below 3 -> inactive
    ])
    assert S.lade_active_mask(counts).tolist() == [True, False]


# ---------------------------------------------------------------- Divvy stations (2.2)

def test_divvy_active_requires_both_sides_on_90_percent_of_days():
    n = 10
    s = np.full((3, n), 6.0)
    e = np.full((3, n), 6.0)
    e[0, :9] = 6.0; e[0, 9] = 0.0          # 90% days with start and end -> active
    e[1, :8] = 7.5; e[1, 8:] = 0.0         # 80% of days (mean 6, so only the day rule bites) -> inactive
    s[2, :] = 4.9                          # mean starts below 5 -> inactive
    assert S.divvy_active_mask(s, e).tolist() == [True, False, False]


def test_divvy_active_mean_threshold_is_inclusive_at_5():
    n = 10
    s = np.full((1, n), 5.0)
    e = np.full((1, n), 5.0)
    assert S.divvy_active_mask(s, e).tolist() == [True]
    e[:] = 4.9
    assert S.divvy_active_mask(s, e).tolist() == [False]


# ---------------------------------------------------------------- split (2.3)

@pytest.mark.parametrize("n,expect", [
    (214, (107, 32, 75)),   # 50% = 107, floor(15% of 214 = 32.1) = 32, rest 75
    (184, (92, 27, 65)),
    (100, (50, 15, 35)),
])
def test_split_sizes_round_down_history_and_dev(n, expect):
    sp = S.split_indices(n)
    assert (len(sp["history"]), len(sp["dev"]), len(sp["test"])) == expect
    joined = np.concatenate([sp["history"], sp["dev"], sp["test"]])
    assert joined.tolist() == list(range(n))   # chronological and complete


# ---------------------------------------------------------------- LaDe builder

def test_lade_day_order_wraps_year():
    # the largest gap (0102 -> 1201) is over 180 days, so the late-year block comes first
    assert S.lade_day_order(["1201", "1202", "0101", "0102"]) == ["1201", "1202", "0101", "0102"]
    assert S.lade_day_order(["0102", "1202", "0101", "1201"]) == ["1201", "1202", "0101", "0102"]


def test_lade_day_order_plain_span_unchanged():
    assert S.lade_day_order(["0503", "0501", "0502"]) == ["0501", "0502", "0503"]


def test_lade_dow_fixed_calendar():
    # 1-based day of year of 0501 is 121, 121 mod 7 = 2; 0101 gives 1 mod 7 = 1.
    assert S.lade_dow("0501") == 2
    assert S.lade_dow("0101") == 1


def _synthetic_city(n_days=12, n_units=4):
    days = [f"05{d:02d}" for d in range(1, n_days + 1)]
    pick_rows, deliv_rows = [], []
    for ui in range(n_units):
        for day in days:
            k = 6 if ui < 3 else 1          # units 0-2 active, unit 3 has mean 1 -> inactive
            for _ in range(k):
                pick_rows.append((100 + ui, day, 120.0 + 0.01 * ui, 30.0 + 0.01 * ui))
                deliv_rows.append((200 + ui, day, 120.0 + 0.01 * ui, 30.0 + 0.01 * ui))
    return _lade_frame(pick_rows), _lade_frame(deliv_rows), days


def test_lade_from_frames_filters_and_split():
    pick, deliv, days = _synthetic_city()
    src = S.lade_from_frames("hz", pick, deliv, window=5)
    assert src.n_days == len(days)
    assert src.days[0] == "05-01" and src.days[-1] == "05-12"
    assert len(src.split["history"]) == 6 and len(src.split["dev"]) == 1
    assert len(src.split["test"]) == 5
    # units 100..102 pass; 103 has mean 1 per day, below 3
    assert list(src.pick.ids) == ["100", "101", "102"]
    assert src.pick.counts.shape == (3, src.n_days)
    assert np.all(src.pick.counts == 6)


def test_lade_from_frames_coordinates_are_medians():
    rows = [("7", "0501", 120.0, 30.0), ("7", "0501", 121.0, 31.0), ("7", "0501", 130.0, 40.0)]
    more = [("7", "0502", 120.0, 30.0)] * 3
    pick = _lade_frame(rows + more)
    deliv = _lade_frame([("9", "0501", 120.0, 30.0), ("9", "0502", 120.0, 30.0)] * 4)
    src = S.lade_from_frames("cq", pick, deliv, window=2)
    i = list(src.pick.ids).index("7")
    # median lng over the unit's records on usable days, same for lat
    assert src.pick.xy[i, 0] == pytest.approx(30.0)   # lat
    assert src.pick.xy[i, 1] == pytest.approx(120.0)  # lng


def test_lade_usable_day_drops_low_total_day():
    pick, deliv, days = _synthetic_city(n_days=12)
    # remove most pickups on day 3 so its total falls below half the median
    pick = pick[~((pick["ds"] == "0503") & (pick.index % 3 != 0))].reset_index(drop=True)
    src = S.lade_from_frames("sh", pick, deliv, window=5)
    assert "05-03" not in src.days
    assert src.n_days == len(days) - 1


# ---------------------------------------------------------------- Divvy builder

def _divvy_frames(days):
    st, en = [], []
    for day in days:
        for _ in range(6):
            st.append(("A", day, 41.9, -87.6)); en.append(("A", day))
        for _ in range(6):
            st.append(("B", day, 41.8, -87.5))           # B never ends anywhere
        for _ in range(3):
            st.append(("C", day, 41.7, -87.4)); en.append(("C", day))
    starts = pd.DataFrame(st, columns=["station", "day", "lat", "lng"])
    ends = pd.DataFrame(en, columns=["station", "day"])
    return starts, ends


def test_divvy_station_must_pass_both_start_and_end_filters():
    days = [f"2024-04-{d:02d}" for d in range(1, 11)]
    starts, ends = _divvy_frames(days)
    src = S.divvy_from_frames(starts, ends, days)
    # A passes; B has no ends (inactive); C has mean 3 < 5 (inactive)
    assert list(src.pick.ids) == ["A"]
    assert list(src.deliv.ids) == ["A"]
    assert src.pick.counts.shape == src.deliv.counts.shape == (1, len(days))
    assert np.all(src.pick.counts == 6) and np.all(src.deliv.counts == 6)
    assert src.pick.xy[0] == pytest.approx([41.9, -87.6])


def test_divvy_pickup_and_delivery_ids_identical_and_ordered():
    days = [f"2024-04-{d:02d}" for d in range(1, 11)]
    starts, ends = _divvy_frames(days)
    # add a second passing station "0" that sorts before "A" would not, use "Z" to check order
    extra_s = pd.DataFrame([("Z", d, 41.0, -87.0) for d in days for _ in range(5)],
                           columns=["station", "day", "lat", "lng"])
    extra_e = pd.DataFrame([("Z", d) for d in days for _ in range(5)], columns=["station", "day"])
    src = S.divvy_from_frames(pd.concat([starts, extra_s]), pd.concat([ends, extra_e]), days)
    assert list(src.pick.ids) == list(src.deliv.ids) == ["A", "Z"]


def test_divvy_frames_from_raw_drops_missing_ids_and_uses_own_dates():
    raw = pd.DataFrame({
        "started_at": ["2024-04-01 23:50:00", "2024-04-02 08:00:00", "2024-04-02 09:00:00"],
        "ended_at": ["2024-04-02 00:10:00", "2024-04-02 08:30:00", "2024-04-02 09:30:00"],
        "start_station_id": ["S1", None, "S1"],
        "end_station_id": ["E1", "E1", ""],
        "start_lat": ["41.9", "41.9", "41.9"],
        "start_lng": ["-87.6", "-87.6", "-87.6"],
    })
    starts, ends = S.divvy_frames_from_raw(raw)
    # row 2 has no start id -> no start; row 3 has no end id -> no end
    assert starts["station"].tolist() == ["S1", "S1"]
    assert starts["day"].tolist() == ["2024-04-01", "2024-04-02"]
    assert ends["station"].tolist() == ["E1", "E1"]
    assert ends["day"].tolist() == ["2024-04-02", "2024-04-02"]   # ended after midnight


# ---------------------------------------------------------------- cache and entry point

def test_save_and_load_round_trip(tmp_path):
    days = [f"2024-04-{d:02d}" for d in range(1, 11)]
    starts, ends = _divvy_frames(days)
    src = S.divvy_from_frames(starts, ends, days)
    S.save_source(src, tmp_path)
    back = S.load_source("divvy", tmp_path)
    assert back.days == src.days
    assert list(back.pick.ids) == list(src.pick.ids)
    np.testing.assert_array_equal(back.pick.counts, src.pick.counts)
    np.testing.assert_array_equal(back.dow, src.dow)
    for k in ("history", "dev", "test"):
        np.testing.assert_array_equal(back.split[k], src.split[k])


def test_build_source_rejects_unknown_name(tmp_path):
    with pytest.raises(ValueError):
        S.build_source("jl", cache_dir=tmp_path)


def test_summary_lines_print_counts_only():
    days = [f"2024-04-{d:02d}" for d in range(1, 11)]
    starts, ends = _divvy_frames(days)
    src = S.divvy_from_frames(starts, ends, days)
    (line,) = S.summary_lines([src])
    assert line.startswith("divvy: usable_days=10 history=5 dev=1 test=4")
    assert "first=2024-04-01 last=2024-04-10" in line
    assert "active_pickup_units=1 active_delivery_units=1" in line
