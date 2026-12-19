"""Tests for study S2b (run_seq_s2b.py, SIM_SPEC section 8): grid, spike scenario and summary layout.  Synthetic instances
and rows only; no LaDe data is read.  Run from this directory: python -m pytest test_seq_s2b.py -q
"""

import numpy as np
import pytest

import run_seq_s2 as S2
import run_seq_s2b as B
from test_seq_dp import toy_instance


def test_grid_has_48_settings_including_the_lade_point():
    assert len(B.SETTINGS) == 48
    assert len(set(B.SETTINGS)) == 48
    assert B.LADE_POINT in B.SETTINGS
    assert {s[0] for s in B.SETTINGS} == {4.82, 2.41}
    assert {s[1] for s in B.SETTINGS} == {0.0, 0.17, 0.5, 0.9}
    assert {s[2] for s in B.SETTINGS} == {8.0, 1.0, 0.25}
    assert {s[3] for s in B.SETTINGS} == {0.5, 0.8}


def test_study_writes_s2b_files_and_keeps_s2_names():
    assert B.STUDY.prefix == "s2b"
    assert S2.S2_STUDY.prefix == "s2"
    assert B.STUDY.calibration_file is False and B.STUDY.per_instance_gap is True


def test_spike_scenario_has_positive_normalised_weights_and_product_law():
    inst = toy_instance(4)
    s2, prod, Q, prod_w = B.scenario_spike(inst, 4.82, 0.17, 0.8)
    assert s2.weights.sum() == pytest.approx(1.0)
    assert np.all(np.asarray(s2.weights) > 0)
    assert s2.prior.shape == (4, 2)            # 2^m merged spike rows for m = 2 areas (positive probabilities)
    assert prod.shape == (4, 2)
    assert prod_w.sum() == pytest.approx(1.0)
    assert Q == float(int(Q))
    assert s2.capacity == Q


def test_spike_product_law_is_not_uniform():
    inst = toy_instance(4)
    _, _, _, prod_w = B.scenario_spike(inst, 4.82, 0.0, 0.5)
    assert not np.allclose(prod_w, 1.0 / len(prod_w))


def _rows(seed, n_days=5):
    rng = np.random.default_rng(seed)
    rows = []
    for (cv, rho, fee, q) in B.SETTINGS:
        for k in range(n_days):
            vdp = float(rng.uniform(0.5, 1.5))
            fix = vdp + float(rng.uniform(0, 0.05))
            rows.append({
                "c": cv, "rho": rho, "fee": fee, "q": q, "day": f"08-{k + 1:02d}", "city": "jl",
                "V_DP": vdp, "V_PI": vdp - float(rng.uniform(0, 0.1)),
                "V_FIX": fix, "V_OL": fix + float(rng.uniform(0, 0.2)),
                "V_FV": fix + float(rng.uniform(0, 0.2)), "P2": vdp + float(rng.uniform(0, 0.1)),
                "P3": fix + float(rng.uniform(0, 0.1)), "P4": vdp + float(rng.uniform(0, 0.1)),
                "P5": vdp + float(rng.uniform(0, 0.1)),
            })
    return rows


def test_s2b_summary_has_48_rows_marked_lade_point_and_gap_table(tmp_path):
    rows = _rows(0)
    path = tmp_path / "s2b_summary.md"
    calib = {"c": 5.9, "cv": 4.8211, "rho": 0.170, "per_city": {"jl": 2}}
    results = S2.write_summary(path, rows, [], B.SETTINGS, 2, calib, 1.0, 0, study=B.STUDY)
    text = path.read_text(encoding="utf-8")
    body = [ln for ln in text.splitlines() if ln.startswith("| 4.82") or ln.startswith("| 2.41")]
    table_rows = [ln for ln in body if ln.count("|") == 19]
    assert len(table_rows) == 48
    assert sum("(LaDe)" in ln for ln in table_rows) == 1
    assert "## Share of instances with V_DP - V_PI > 1 % of that instance's V_DP" in text
    assert "pooled CV of X_a / mu_a = 4.8211" in text
    assert len(results) == 48
    for key, rr in results.items():
        for name, (lo, hi, point, nd) in rr["stats"].items():
            assert lo <= point + 1e-12 and point <= hi + 1e-12, (key, name)


def test_default_summary_layout_is_the_s2_layout(tmp_path):
    path = tmp_path / "s2_summary.md"
    calib = {"c": 0.5, "rho": 0.3, "per_city": {"jl": 2}}
    S2.write_summary(path, [], [], S2.SETTINGS, 2, calib, 1.0, 0)
    text = path.read_text(encoding="utf-8")
    assert text.splitlines()[0].startswith("# S2 semi-synthetic study")
    assert "## Table (all 54 settings)" in text
    assert "| c | rho | F | q | solved | skipped |" in text
    assert "LaDe calibration point: c = 0.500, rho = 0.300 (see s2_calibration.md)." in text
    assert "Share of instances" not in text
