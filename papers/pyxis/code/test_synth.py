"""Tests for synth.py and run_synth.py (PYXIS Revision 1, section D).
Run from papers/pyxis/code: python -m pytest test_synth.py -q
Only seeds >= 500000 are used (not the tuning or test seeds of the protocol).
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from engine import Params, make_hazard
from policies import FleetPrice, Survival0
from pool import TablePolicy
from run_synth import policy_for, rows
from synth import SHAPES, KS, TS, RS, _build, grid, synth, zfield

SEEDS = range(500000, 500040)


@pytest.fixture(scope="module")
def built():
    return {s: _build(s) for s in SEEDS}


def test_deterministic():
    a, b = _build(500001), _build(500001)
    assert np.array_equal(a["inst"].q, b["inst"].q)
    assert np.array_equal(a["inst"].h, b["inst"].h)
    assert (a["K"], a["T"], a["meta"], a["inst"].true_cell) == (b["K"], b["T"], b["meta"], b["inst"].true_cell)


def test_return_signature():
    inst, K, T, meta = synth(500002)
    assert set(meta) == {"shape", "hbar", "a", "r"}
    assert K in KS and T in TS and meta["shape"] in SHAPES and meta["r"] in RS
    assert 0.002 <= meta["hbar"] <= 0.03 and 0.3 <= meta["a"] <= 1.8


def test_draw_ranges(built):
    for s, d in built.items():
        p = d["inst"].params
        assert d["K"] in KS and d["T"] in TS
        assert 2.0 <= p.sigB <= 10.0 and 0.05 <= p.cv_leg <= 0.2
        assert abs(sum(p.vis_P) - 1.0) < 1e-12 and min(p.vis_P) > 0
        assert 0.7 <= d["mass"] <= 0.95
        assert 0.002 <= d["meta"]["hbar"] <= 0.03
        assert 0.3 <= d["meta"]["a"] <= 1.8


def test_prior(built):
    g = grid()
    for s, d in built.items():
        q = d["inst"].q
        assert np.all(q >= 0.0)
        assert q[g.d0 == 0.0].sum() == 0.0                      # origin cell gets no mass
        assert q.sum() == pytest.approx(d["mass"], abs=1e-12)
        assert d["inst"].true_cell == -1 or q[d["inst"].true_cell] > 0.0


def test_true_cell_is_drawn_from_q(built):
    # about a fraction `mass` of the missions has a true cell (mean over seeds of mass)
    have = np.mean([d["inst"].true_cell >= 0 for d in built.values()])
    expected = np.mean([d["mass"] for d in built.values()])
    assert abs(have - expected) < 0.2


def test_zfield_is_the_engine_field(built):
    """zfield reproduces the smooth field of engine.make_hazard: where the hazard is not clipped,
    make_hazard = hz * exp(hz_a z + hz_b) with z = zfield."""
    g = grid()
    p = Params()
    for s in list(built)[:5]:
        fs = built[s]["field_seed"]
        zf = zfield(g, p, fs)
        assert zf.mean() == pytest.approx(0.0, abs=1e-12) and zf.std() == pytest.approx(1.0, abs=1e-12)
        h_eng = make_hazard(g, p, fs)
        h_z = np.minimum(0.5, p.hz * np.exp(p.hz_a * zf + p.hz_b))
        assert np.allclose(h_eng, h_z, rtol=0, atol=1e-14)


def test_zq_are_normal_scores_of_ranks(built):
    for s in list(built)[:10]:
        d = built[s]
        q, zq = d["inst"].q, d["zq"]
        order = np.argsort(q, kind="stable")
        assert np.all(np.diff(zq[order]) >= -1e-12)              # monotone in q
        assert abs(zq.mean()) < 0.05 and abs(zq.std() - 1.0) < 0.1


def test_hazard_formula(built):
    """h = min(0.5, hbar exp(a Z) / mean(exp(a Z))), Z = r Zq + sqrt(1-r^2) Zf, and h is monotone in Z."""
    for s in list(built)[:20]:
        d = built[s]
        m = d["meta"]
        z = m["r"] * d["zq"] + math.sqrt(1.0 - m["r"] ** 2) * d["zf"]
        assert np.allclose(z, d["z"], rtol=0, atol=1e-12)
        w = np.exp(m["a"] * z)
        h = np.minimum(0.5, m["hbar"] * w / w.mean())
        assert np.allclose(d["inst"].h, h, rtol=0, atol=1e-14)
        assert np.all(d["inst"].h > 0) and np.all(d["inst"].h <= 0.5)
        assert d["inst"].h.mean() <= m["hbar"] + 1e-12           # clipping only lowers the mean
        order = np.argsort(z, kind="stable")
        assert np.all(np.diff(d["inst"].h[order]) >= -1e-15)


def test_grid_and_params_are_engine_defaults(built):
    d = built[500000]
    base = Params()
    p = d["inst"].params
    assert (p.e_km, p.e_sweep, p.h_km, p.field_sd, p.cell, p.rmax, p.battery) == \
        (base.e_km, base.e_sweep, base.h_km, base.field_sd, base.cell, base.rmax, base.battery)
    assert d["inst"].C == grid().C


def test_run_synth_rows_and_determinism():
    s = next(x for x in SEEDS if _build(x)["T"] == 4 and _build(x)["K"] == 1)
    first = list(rows(s, ["gain", "cap@0.1"], reps=2))
    assert len(first) == 4
    need = {"tag", "i", "fo", "K", "T", "m", "F", "hit", "lost", "lw", "sec", "shape", "hbar", "a", "r", "rep"}
    assert all(need <= set(r) for r in first)
    assert [r["rep"] for r in first] == [0, 1, 0, 1]
    assert all(r["i"] == s and r["T"] == 4 and r["K"] == 1 for r in first)
    again = list(rows(s, ["gain"], reps=1))
    assert again[0]["F"] == first[0]["F"] and again[0]["lw"] == first[0]["lw"]


def test_policy_dispatch():
    inst = synth(500000)[0]
    from pool import Pool
    pool = Pool(inst)
    assert isinstance(policy_for("price", None, inst, pool), FleetPrice)
    assert isinstance(policy_for("tcond", "0.02", inst, pool), TablePolicy)
    assert isinstance(policy_for("surv0", "0.5", inst, pool), Survival0)
