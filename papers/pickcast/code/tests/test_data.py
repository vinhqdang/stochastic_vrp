import json

import numpy as np
import pandas as pd
import pytest

from pickcast import data
from conftest import pk_row, raw_pickup


def typed(rows):
    return data.to_typed(raw_pickup(rows), "pickup")


def test_parse_minutes_and_same_day_offset():
    df = typed([pk_row("1", "1", "5", "05-18 08:16:00", "7", "120.1", "30.1", "0518")])
    assert df.accept_time_min.iloc[0] == 8 * 60 + 16
    assert df.accept_time_off.iloc[0] == 0


def test_day_offsets_prev_next_and_year_wrap():
    df = typed([
        pk_row("1", "1", "5", "05-17 23:30:00", "7", "1", "1", "0518"),
        pk_row("2", "1", "5", "05-19 00:10:00", "7", "1", "1", "0518"),
        pk_row("3", "1", "5", "12-31 10:00:00", "7", "1", "1", "0101"),
        pk_row("4", "1", "5", "01-01 10:00:00", "7", "1", "1", "1231"),
        pk_row("5", "1", "5", "03-01 10:00:00", "7", "1", "1", "0228"),
    ])
    assert list(df.accept_time_off) == [-1, 1, -1, 1, 1]
    assert df.accept_time_min.iloc[0] == 23 * 60 + 30


def test_missing_time_is_flagged_not_shifted():
    df = typed([pk_row("1", "1", "5", "05-18 08:00:00", "7", "1", "1", "0518", pickup="")])
    df2 = data.to_typed(raw_pickup([pk_row("1", "1", "5", "05-18 08:00:00", "7", "1", "1", "0518")]).assign(
        pickup_time=[None]), "pickup")
    assert df2.pickup_time_missing.iloc[0] and np.isnan(df2.pickup_time_min.iloc[0])
    assert df2.pickup_time_off.iloc[0] == 0
    a = data.audit(df2, "pickup")
    assert a["missing_times"]["pickup_time"] == 1 and a["cross_day_accept"] == 0


def test_audit_cross_day_and_duplicates():
    df = typed([pk_row("1", "1", "5", "05-17 23:30:00", "7", "1", "1", "0518"),
                pk_row("1", "1", "5", "05-18 08:00:00", "7", "1", "1", "0518")])
    a = data.audit(df, "pickup")
    assert a["cross_day_accept"] == 1 and a["accept_before_ds"] == 1 and a["duplicate_order_id"] == 1


def test_day_index_and_weekday_class():
    idx = data.day_index(["0519", "0518", "0520"])
    assert idx == {"0518": 0, "0519": 1, "0520": 2}
    wrap = data.day_index(["1230", "1231", "0101", "0102"])
    assert wrap["1230"] == 0 and wrap["0102"] == 3
    assert data.weekday_class(8, 2) == 3


def test_pin_first_use_then_mismatch(tmp_path):
    f = tmp_path / "a.csv"
    f.write_text("x\n1\n")
    pins = tmp_path / "pins.json"
    h = data.verify_pin(f, "k", pins)
    assert json.loads(pins.read_text())["k"]["sha256"] == h
    assert data.verify_pin(f, "k", pins) == h
    f.write_text("x\n2\n")
    with pytest.raises(data.PinMismatch):
        data.verify_pin(f, "k", pins)


def test_fetch_cached_mismatch_raises_and_download_mismatch_cleans(tmp_path):
    cache = tmp_path / "c"
    cache.mkdir()
    pins = tmp_path / "pins.json"
    (cache / "pickup_jl.csv").write_text("hello")
    data.fetch("jl", "pickup", cache, pins)  # records pin
    (cache / "pickup_jl.csv").write_text("tampered")
    with pytest.raises(data.PinMismatch):
        data.fetch("jl", "pickup", cache, pins)
    # download path: serve a local file via file:// URL whose hash differs from the pin
    (cache / "pickup_jl.csv").unlink()
    src = tmp_path / "src.csv"
    src.write_text("other")
    with pytest.raises(data.PinMismatch):
        data.fetch("jl", "pickup", cache, pins, source_url=src.as_uri())
    assert not (cache / "pickup_jl.csv").exists() and not (cache / "pickup_jl.part").exists()
    # and a good download succeeds
    src.write_text("hello")
    p = data.fetch("jl", "pickup", cache, pins, source_url=src.as_uri())
    assert p.read_text() == "hello"


def test_fetch_rejects_unknown_city(tmp_path):
    with pytest.raises(ValueError):
        data.fetch("zz", "pickup", tmp_path, tmp_path / "p.json")
