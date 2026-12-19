"""Tests for the S2 runner's summary and calibration (run_seq_s2.py).  Synthetic rows only; no LaDe data is read.
Run from this directory: python -m pytest test_seq_s2_runner.py -q
"""

import math
from types import SimpleNamespace

import numpy as np
import pytest

import run_seq_s2 as R


def _rows(seed, n_days=6):
    rng = np.random.default_rng(seed)
    rows = []
    for (c, rho, fee, q) in R.SETTINGS:
        for k in range(n_days):
            vdp = float(rng.uniform(0.5, 1.5))
            fix = vdp + float(rng.uniform(0, 0.05))          # V_PI <= V_DP <= V_FIX <= {V_OL, V_FV, P3}
            rows.append({
                "c": c, "rho": rho, "fee": fee, "q": q, "day": f"08-{k + 1:02d}", "city": "jl",
                "V_DP": vdp, "V_PI": vdp - float(rng.uniform(0, 0.1)),
                "V_FIX": fix, "V_OL": fix + float(rng.uniform(0, 0.2)),
                "V_FV": fix + float(rng.uniform(0, 0.2)), "P2": vdp + float(rng.uniform(0, 0.1)),
                "P3": fix + float(rng.uniform(0, 0.1)), "P4": vdp + float(rng.uniform(0, 0.1)),
                "P5": vdp + float(rng.uniform(0, 0.1)),
            })
    return rows


def test_settings_grid_has_54_cells():
    assert len(R.SETTINGS) == 54
    assert len(set(R.SETTINGS)) == 54


def test_summary_writes_all_54_rows_and_intervals(tmp_path):
    rows = _rows(0)
    path = tmp_path / "s2_summary.md"
    calib = {"c": 0.5, "rho": 0.3, "per_city": {"jl": 2}}
    results = R.write_summary(path, rows, [], R.SETTINGS, 2, calib, 1.0, 0)
    text = path.read_text(encoding="utf-8")
    body = [ln for ln in text.splitlines() if ln.startswith("| 0.") and ln.count("|") == 19]
    assert len(body) == 54
    for key, rr in results.items():
        st = rr["stats"]
        for name, (lo, hi, point, nd) in st.items():
            assert lo <= point + 1e-12 and point <= hi + 1e-12, (key, name)
            assert nd == 6


def test_violation_counts_are_zero_for_ordered_rows(tmp_path):
    rows = _rows(1)
    v = R.violations_of(rows)
    assert all(count == 0 for count in v.values())


def test_violation_counts_detect_breaks():
    rows = _rows(2)
    rows[0]["V_PI"] = rows[0]["V_DP"] + 1.0
    assert R.violations_of(rows)["V_PI <= V_DP"] == 1


def test_calibration_fits_correlation_and_spread():
    # Two identical series: correlation 1, so rho = 1; a series with CV = c * sqrt(2/3) gives c back.
    days = 92
    rng = np.random.default_rng(3)
    base = rng.uniform(5.0, 15.0, size=days)
    mu = base.mean()
    c_true = 0.6
    s = rng.choice([-1.0, 0.0, 1.0], size=days)
    series = mu * (1.0 + c_true * s)
    prior = np.column_stack([series, series])
    inst = SimpleNamespace(prior=prior)
    calib = R.calibration({"jl": [inst]})
    assert calib["rho"] == pytest.approx(1.0, abs=1e-9)
    assert calib["r_bar"] == pytest.approx(1.0, abs=1e-9)
    assert calib["c"] == pytest.approx(c_true, rel=0.25)       # sampling noise of 92 draws


def test_calibration_negative_correlation_is_flagged():
    a = np.arange(92, dtype=float) + 1.0
    b = 100.0 - a
    inst = SimpleNamespace(prior=np.column_stack([a, b]))
    calib = R.calibration({"jl": [inst]})
    assert calib["rho_fit_negative"] is True
    assert calib["rho"] == 0.0


def test_mean_training_volumes_and_scenario_capacity_are_consistent():
    from test_seq_dp import toy_instance
    inst = toy_instance(4)
    mu = R.mean_training_volumes(inst)
    assert mu.shape == (2,)
    assert np.allclose(mu, inst.prior.mean(axis=0))
    s2, prod, Q = R.scenario(inst, 0.5, 0.5, 0.8)
    assert s2.weights.sum() == pytest.approx(1.0)
    assert Q == float(int(Q))
    assert prod.shape == (9, 2)
    assert s2.capacity == Q
