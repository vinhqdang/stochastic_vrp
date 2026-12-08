"""D4 tests: every arm runs on a tiny synthetic route, oracle is best, the dev split reads
only history and dev days, jobs are resumable, merged rows have the right shape, and the test
split is refused without a matching frozen line. Synthetic inputs only; N_train = 2000."""
import json

import numpy as np
import pandas as pd
import pytest

from transvrp.expa.paths import Paths
from transvrp.expa.paths import RouteSpec
from transvrp.expd import mapping as MAP
from transvrp.expd import run_d as R
from transvrp.expd.sources import Source, UnitDay, split_indices

N_DAYS = 60
N_TRAIN_TEST = 2000
FAKE_HEAD = "a" * 40


def _spec(m=3):
    E = np.full(m, 10.0)
    H = np.array([2.0, 3.0, 4.0])[:m]
    return RouteSpec(inst="CON3-0", route_id=0, route=tuple(range(1, m + 1)), m=m,
                     B=4.0, H=H, E=E, E0=10.0)


def _unit(seed, n_units, base_lat=41.8, base_lng=-87.6):
    rng = np.random.default_rng(seed)
    xy = np.column_stack([base_lat + 0.01 * rng.standard_normal(n_units),
                          base_lng + 0.01 * rng.standard_normal(n_units)])
    counts = rng.poisson(5.0, size=(n_units, N_DAYS)).astype(float)
    return UnitDay(ids=np.array([f"u{seed}_{i}" for i in range(n_units)], dtype=str),
                   xy=xy, counts=counts)


def _source(name="hz"):
    return Source(name=name, days=[f"d{t:03d}" for t in range(N_DAYS)],
                  split=split_indices(N_DAYS), dow=np.arange(N_DAYS) % 7,
                  pick=_unit(1, 8), deliv=_unit(2, 8))


@pytest.fixture
def synthetic(monkeypatch):
    monkeypatch.setattr(MAP, "load_plans",
                        lambda inst: {"pbar": np.full(10, 5.0), "dbar": np.full(10, 5.0)})
    src = _source()
    spec = _spec()
    orig_compute = R.compute_job

    def small_compute(source, sp, q, split, n_train=R.N_TRAIN):
        return orig_compute(source, sp, q, split, n_train=N_TRAIN_TEST)

    monkeypatch.setattr(R, "compute_job", small_compute)
    monkeypatch.setattr(R, "_source", lambda name: src)
    monkeypatch.setattr(R, "_spec", lambda inst, rid: spec)
    monkeypatch.setattr(R, "eligible_routes", lambda *a, **k: [("CON3-0", 0)])
    return src, spec


def test_compute_job_all_arms_finite_and_oracle_best(synthetic):
    src, spec = synthetic
    out = R.compute_job(src, spec, q=0, split="dev", n_train=N_TRAIN_TEST)
    costs = out["costs"]
    n_dev = len(src.split["dev"])
    assert set(costs) == set(R.ARMS)
    for arm, c in costs.items():
        assert c.shape == (n_dev,), arm
        assert np.all(np.isfinite(c)), arm
    for arm in R.ARMS:
        assert costs["oracle"].mean() <= costs[arm].mean() + 1e-9, arm
    rec = out["record"]
    assert rec["n_eval"] == n_dev and rec["n_hist"] == R.FIT_WINDOW
    assert rec["n_train"] == N_TRAIN_TEST
    for key in ("rho_d", "rho_p", "rho_pd", "hist_W_mean", "gen_W_mean"):
        assert key in rec
    for arm in R.ARMS:
        assert rec[f"fit_seconds_{arm}"] >= 0.0


def test_dev_split_reads_only_history_and_dev_days(synthetic, monkeypatch):
    src, spec = synthetic
    seen = []
    orig = R.route_paths

    def spy(source, sp, mp, split_name):
        seen.append(split_name)
        return orig(source, sp, mp, split_name)

    monkeypatch.setattr(R, "route_paths", spy)
    R.compute_job(src, spec, q=1, split="dev", n_train=N_TRAIN_TEST)
    assert set(seen) == {"history", "dev"}
    assert "test" not in seen


def test_job_is_resumable(synthetic, tmp_path, monkeypatch):
    job = R.Job("hz", "CON3-0", 0, 0)
    assert R.run_job(("dev", job, tmp_path)) == "done"
    assert R.partial_path("dev", job, tmp_path).exists()

    def boom(*a, **k):
        raise AssertionError("a finished job must not be recomputed")

    monkeypatch.setattr(R, "compute_job", boom)
    assert R.run_job(("dev", job, tmp_path)) == "skip"


def test_run_split_writes_merged_rows_and_second_run_skips(synthetic, tmp_path):
    src, _ = synthetic
    res = R.run_split("dev", ["hz"], routes_limit=1, qs=(0, 1), workers=1,
                      results_root=tmp_path, log=lambda m: None)
    assert res["computed"] == 2
    base = tmp_path / "dev"
    rows = pd.read_csv(base / "rows_hz.csv.gz")
    assert list(rows.columns) == ["source", "inst", "route_id", "q", "day", "day_label",
                                  "arm", "cost"]
    n_dev = len(src.split["dev"])
    assert len(rows) == 2 * n_dev * len(R.ARMS)
    assert set(rows["arm"]) == set(R.ARMS)
    assert set(rows["day_label"]) == {src.days[int(i)] for i in src.split["dev"]}
    jobs = pd.read_csv(base / "jobs_hz.csv")
    assert len(jobs) == 2
    again = R.run_split("dev", ["hz"], routes_limit=1, qs=(0, 1), workers=1,
                        results_root=tmp_path, log=lambda m: None)
    assert again["computed"] == 0


def test_partial_file_roundtrip(tmp_path):
    costs = {arm: np.arange(3, dtype=float) for arm in R.ARMS}
    rec = {"source": "hz", "inst": "CON3-0", "route_id": 0, "q": 0}
    path = tmp_path / "x.npz"
    R._save_job(path, {"costs": costs, "record": rec})
    got = R.load_partial(path)
    assert got["record"] == rec
    for arm in R.ARMS:
        np.testing.assert_array_equal(got["costs"][arm], costs[arm])


# ---------------------------------------------------------------- gate

def _log(tmp_path, text):
    p = tmp_path / "RESEARCH_LOG.md"
    p.write_text(text, encoding="utf-8")
    return p


def test_dev_split_needs_no_gate(monkeypatch, tmp_path):
    monkeypatch.setattr(R, "RESEARCH_LOG", tmp_path / "missing.md")
    R.verify_split_gate("dev")          # must not raise


def test_test_split_refused_without_frozen_line(monkeypatch, tmp_path):
    monkeypatch.setattr(R, "RESEARCH_LOG", _log(tmp_path, "no freeze here\n"))
    monkeypatch.setattr(R, "current_commit", lambda *a, **k: FAKE_HEAD)
    monkeypatch.setattr(R, "tree_is_clean", lambda *a, **k: True)
    with pytest.raises(R.SplitGateError):
        R.verify_split_gate("test")


def test_test_split_refused_when_frozen_line_is_not_head(monkeypatch, tmp_path):
    monkeypatch.setattr(R, "RESEARCH_LOG",
                        _log(tmp_path, f"FROZEN COMMIT D: {'b' * 40}\n"))
    monkeypatch.setattr(R, "current_commit", lambda *a, **k: FAKE_HEAD)
    monkeypatch.setattr(R, "tree_is_clean", lambda *a, **k: True)
    with pytest.raises(R.SplitGateError):
        R.verify_split_gate("test")


def test_test_split_refused_on_dirty_tree(monkeypatch, tmp_path):
    monkeypatch.setattr(R, "RESEARCH_LOG", _log(tmp_path, f"FROZEN COMMIT D: {FAKE_HEAD}\n"))
    monkeypatch.setattr(R, "current_commit", lambda *a, **k: FAKE_HEAD)
    monkeypatch.setattr(R, "tree_is_clean", lambda *a, **k: False)
    with pytest.raises(R.SplitGateError):
        R.verify_split_gate("test")


def test_test_split_accepted_only_with_matching_line_and_clean_tree(monkeypatch, tmp_path):
    monkeypatch.setattr(R, "RESEARCH_LOG", _log(tmp_path, f"FROZEN COMMIT D: {FAKE_HEAD}\n"))
    monkeypatch.setattr(R, "current_commit", lambda *a, **k: FAKE_HEAD)
    monkeypatch.setattr(R, "tree_is_clean", lambda *a, **k: True)
    R.verify_split_gate("test")         # must not raise


def test_cli_refuses_test_before_any_work(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(R, "RESEARCH_LOG", _log(tmp_path, "nothing\n"))
    monkeypatch.setattr(R, "current_commit", lambda *a, **k: FAKE_HEAD)
    monkeypatch.setattr(R, "tree_is_clean", lambda *a, **k: True)

    def no_run(*a, **k):
        raise AssertionError("run_split must not be reached for an ungated test split")

    monkeypatch.setattr(R, "run_split", no_run)
    assert R.main(["--split", "test"]) == 2
    assert "refused" in capsys.readouterr().err


def test_run_split_refuses_test_before_building_jobs(monkeypatch, tmp_path):
    monkeypatch.setattr(R, "RESEARCH_LOG", _log(tmp_path, "nothing\n"))
    monkeypatch.setattr(R, "current_commit", lambda *a, **k: FAKE_HEAD)
    monkeypatch.setattr(R, "tree_is_clean", lambda *a, **k: True)

    def no_jobs(*a, **k):
        raise AssertionError("no job may be built for an ungated test split")

    monkeypatch.setattr(R, "make_jobs", no_jobs)
    with pytest.raises(R.SplitGateError):
        R.run_split("test", ["hz"], results_root=tmp_path)


def test_fit_window_source_precedes_split():
    import numpy as np
    from types import SimpleNamespace
    import dataclasses
    from transvrp.expd import run_d
    from transvrp.expd.sources import Source, split_indices
    n = 100
    sp = split_indices(n)
    src = Source(name="x", days=list(range(n)), split=sp, dow=np.arange(n) % 7, pick=None, deliv=None)
    for split in ("dev", "test"):
        w = run_d.fit_window_source(src, split, window=28)
        h = w.split["history"]
        assert len(h) == 28 and h[-1] == sp[split][0] - 1
        assert np.intersect1d(h, sp[split]).size == 0
        assert np.array_equal(w.split[split], sp[split])
    assert len(src.split["history"]) == 50   # original untouched
