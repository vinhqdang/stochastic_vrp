"""Quick checks for the phase 2 city generalisation (pytest: python -m pytest test_phase2.py -q).

The full byte-for-byte reproduction of the archived Jilin outputs is check_phase2_reproduce.py.
"""

import json
from hashlib import file_digest
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import run_lade_appointment_audit as audit
import run_lade_replay as replay
from run_phase2_audit import kmeans, kmeans_xy, minutes_at

HERE = Path(__file__).resolve().parent
PINS = HERE.parent / "pickcast" / "code" / "data_pins.json"
CACHE = HERE.parent / "pickcast" / "code" / "data_cache"


def test_jilin_defaults_unchanged():
    assert replay.SHA256 == replay.CITIES["jl"]["sha256"]
    assert replay.CITIES["jl"]["box"] == (126, 128, 43, 46)
    assert audit.coordinate("126.5", "43.5") == (126.5, 43.5)
    with pytest.raises(ValueError):
        audit.coordinate("121.5", "31.2")  # Shanghai point is outside the Jilin box by default
    assert audit.coordinate("121.5", "31.2", replay.CITIES["sh"]["box"]) == (121.5, 31.2)


def test_hashes_match_pins():
    pins = json.loads(PINS.read_text())
    for city, spec in replay.CITIES.items():
        assert spec["sha256"] == pins[f"pickup_{city}"]["sha256"]
        assert pins[f"pickup_{city}"]["commit"] == replay.COMMIT


@pytest.mark.skipif(not (CACHE / "pickup_jl.csv").exists(), reason="LaDe cache missing")
def test_cached_jilin_file_verifies():
    with (CACHE / "pickup_jl.csv").open("rb") as source:
        assert file_digest(source, "sha256").hexdigest() == replay.SHA256


def test_audit_base_standby_speed_matches_audit_minutes():
    a, b = (126.5, 43.8), (126.52, 43.81)
    assert minutes_at(a, b, audit.VEHICLE_SPEED) == audit.minutes(a, b)
    assert minutes_at(a, b, 15) > minutes_at(a, b, 40)


def test_kmeans_is_deterministic_and_covers():
    pts = [(0, 0), (0.01, 0), (1, 1), (1.01, 1), (1, 1.01)]
    first, second = kmeans(pts, 2), kmeans(pts, 2)
    assert first == second and len(first) == 2
    assert len(kmeans_xy(np.array([[0.0, 0.0]]), 4)) == 1  # fewer distinct points than centres


@pytest.mark.skipif(not (HERE / "manuscript_results" / "phase2" / "e1" / "appointment_yt.csv").exists(),
                    reason="phase 2 outputs not generated")
def test_audit_sensitivity_base_equals_audit_counts():
    for city in ("yt",):
        path = HERE / "manuscript_results" / "phase2"
        full = pd.read_csv(path / "e1" / f"appointment_{city}.csv")
        full["new"] = full.adds_edge > 0
        full["joint"] = full.new & (full.distinct_original_neighborhoods >= 2) & (full.union_deficiency > 0)
        expected = full.groupby(["strict_open", "response", "standbys"])[["new", "joint"]].sum()
        sens = pd.read_csv(path / "e2" / f"audit_sens_{city}.csv")
        got = sens[(sens.axis == "speed") & (sens.value.astype(str) == "25")].set_index(
            ["strict_open", "response", "standbys"])[["new_edge", "joint"]]
        assert (got.new_edge == expected.loc[got.index, "new"]).all()
        assert (got.joint == expected.loc[got.index, "joint"]).all()
