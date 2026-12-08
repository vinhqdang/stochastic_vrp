"""D2 tests: seeds, nearest-unit selection, weekday floor, route path scaling.
Synthetic sources and a plan of the copied CON3-0 instance (pbar/dbar lookups only)."""
import numpy as np
import pytest

from transvrp.data import load_plans
from transvrp.expa.paths import RouteSpec
from transvrp.expd import mapping as M
from transvrp.expd.sources import Source, UnitDay, split_indices

ROUTE = (1, 2, 3, 4, 5)


def _spec(route=ROUTE, inst="CON3-0", route_id=0):
    m = len(route)
    z = np.zeros(m)
    return RouteSpec(inst=inst, route_id=route_id, route=tuple(route), m=m, B=0.0,
                     H=z, E=z, E0=0.0)


def _unit(lat, lng, counts):
    lat = np.asarray(lat, float); lng = np.asarray(lng, float)
    return UnitDay(ids=np.array([str(i) for i in range(len(lat))]),
                   xy=np.column_stack([lat, lng]), counts=np.asarray(counts, float))


def _source(name, pick_lat, pick_lng, deliv_lat, deliv_lng, n_days=30, value=4.0, seed=0):
    rng = np.random.default_rng(seed)
    n_p, n_d = len(pick_lat), len(deliv_lat)
    pc = np.full((n_p, n_days), value) + rng.uniform(0, 0.5, (n_p, n_days))
    dc = np.full((n_d, n_days), value) + rng.uniform(0, 0.5, (n_d, n_days))
    return Source(name=name, days=[f"d{i}" for i in range(n_days)],
                  split=split_indices(n_days), dow=np.arange(n_days) % 7,
                  pick=_unit(pick_lat, pick_lng, pc), deliv=_unit(deliv_lat, deliv_lng, dc))


# ---------------------------------------------------------------- seeds

def test_stable_hash_is_md5_prefix_and_32_bit():
    import hashlib
    expect = int(hashlib.md5("hz|CON3-0|3|7".encode()).hexdigest()[:8], 16)
    assert M.stable_hash("hz", "CON3-0", 3, 7) == expect
    assert 0 <= M.stable_hash("x") < 2 ** 32


def test_stable_hash_distinguishes_arguments():
    vals = {M.stable_hash("hz", "CON3-0", 0, q) for q in range(5)}
    assert len(vals) == 5
    assert M.stable_hash("hz", "CON3-0", 0, 0) != M.stable_hash("cq", "CON3-0", 0, 0)


def test_mapping_is_deterministic_and_seed_follows_rule():
    src = _source("hz", np.linspace(30, 30.2, 12), np.full(12, 120.0),
                  np.linspace(30, 30.2, 12), np.full(12, 120.0))
    spec = _spec()
    a = M.mapping(src, spec, 2)
    b = M.mapping(src, spec, 2)
    assert a.seed == M.stable_hash("hz", "CON3-0", 0, 2)
    assert a.centre == b.centre
    np.testing.assert_array_equal(a.pick_idx, b.pick_idx)
    np.testing.assert_array_equal(a.deliv_idx, b.deliv_idx)
    assert M.mapping(src, spec, 3).seed != a.seed


# ---------------------------------------------------------------- nearest units

def test_haversine_one_degree_latitude():
    d = M.haversine_km(0.0, 0.0, 1.0, 0.0)
    assert float(d) == pytest.approx(111.195, rel=1e-3)


def test_pickup_units_are_nearest_to_centre_including_centre():
    rng = np.random.default_rng(5)
    lat = 30.0 + np.sort(rng.uniform(0, 0.2, 25))
    lng = 120.0 + rng.uniform(-0.05, 0.05, 25)
    src = _source("hz", lat, lng, lat, lng)
    spec = _spec(route=(1, 2, 3, 4, 5, 6))
    for q in range(4):
        mp = M.mapping(src, spec, q)
        d = M.haversine_km(lat[mp.centre], lng[mp.centre], lat, lng)
        expect = set(np.argsort(d, kind="stable")[:6].tolist())
        assert set(mp.pick_idx.tolist()) == expect
        assert mp.centre in mp.pick_idx.tolist()
        assert len(set(mp.pick_idx.tolist())) == 6


def test_centre_is_a_stop_even_with_coincident_units():
    # all pickup units at one point: every distance is 0, so only the forced centre
    # guarantees it is among the m stops.
    lat = np.full(12, 30.0)
    lng = np.full(12, 120.0)
    src = _source("hz", lat, lng, lat, lng)
    spec = _spec(route=(1, 2, 3, 4, 5))
    for q in range(12):
        mp = M.mapping(src, spec, q)
        assert mp.centre in mp.pick_idx.tolist()


def test_stop_order_is_a_seeded_random_permutation():
    rng = np.random.default_rng(8)
    lat = 30.0 + np.sort(rng.uniform(0, 0.2, 20))
    lng = np.full(20, 120.0)
    src = _source("hz", lat, lng, lat, lng)
    spec = _spec(route=(1, 2, 3, 4, 5))
    maps = [M.mapping(src, spec, q) for q in range(10)]
    # the centre is not always the first stop, and the stop orders differ across mappings
    assert sum(mp.pick_idx[0] == mp.centre for mp in maps) < 10
    assert len({tuple(mp.pick_idx.tolist()) for mp in maps}) > 5


def test_lade_delivery_units_are_nearest_to_centre():
    lat = np.linspace(30.0, 30.3, 15)
    lng = np.full(15, 120.0)
    dlat = lat + 0.001 * np.arange(15)     # distinct delivery positions
    dlng = lng + 0.002
    src = _source("cq", lat, lng, dlat, dlng)
    spec = _spec(route=(1, 2, 3, 4))
    mp = M.mapping(src, spec, 1)
    d = M.haversine_km(lat[mp.centre], lng[mp.centre], dlat, dlng)
    assert set(mp.deliv_idx.tolist()) == set(np.argsort(d, kind="stable")[:4].tolist())


def test_divvy_delivery_is_the_same_station_as_pickup():
    lat = np.linspace(41.8, 41.9, 10)
    lng = np.full(10, -87.6)
    src = _source("divvy", lat, lng, lat, lng)
    mp = M.mapping(src, _spec(route=(1, 2, 3)), 0)
    np.testing.assert_array_equal(mp.deliv_idx, mp.pick_idx)


def test_too_few_units_raises():
    src = _source("hz", [30.0, 30.1, 30.2], [120.0] * 3, [30.0, 30.1, 30.2, 30.3, 30.4], [120.0] * 5)
    with pytest.raises(ValueError):
        M.mapping(src, _spec(route=(1, 2, 3, 4, 5)), 0)   # 3 pickup units < 5
    src2 = _source("hz", [30.0 + 0.01 * i for i in range(6)], [120.0] * 6,
                   [30.0, 30.1, 30.2], [120.0] * 3)
    with pytest.raises(ValueError):
        M.mapping(src2, _spec(route=(1, 2, 3, 4, 5)), 0)  # 3 delivery units < 5


def test_eligible_routes_reads_expa_file():
    routes = M.eligible_routes()
    assert len(routes) == 62
    assert all(isinstance(i, str) and isinstance(r, int) for i, r in routes)


# ---------------------------------------------------------------- weekday weights

def _history_source(counts_by_unit, n_days=14):
    """Source whose history (first 7 days) covers each weekday once."""
    n_units = len(counts_by_unit)
    C = np.array(counts_by_unit, dtype=float)
    lat = np.full(n_units, 30.0)
    return Source(name="hz", days=[f"d{i}" for i in range(n_days)],
                  split=split_indices(n_days), dow=np.arange(n_days) % 7,
                  pick=_unit(lat, lat, C), deliv=_unit(lat, lat, C))


def test_weekday_weight_falls_back_to_overall_mean_below_half():
    n = 14
    A = [0.0 if (i % 7) == 0 else 3.0 for i in range(n)]   # zero on weekday 0 in history
    src = _history_source([A], n_days=n)
    W = M.weekday_weights(src.pick, src)
    overall = np.mean([A[i] for i in range(7)])             # history = first 7 days
    assert W[0, 0] == pytest.approx(overall)                # not 0
    assert W[0, 1] == pytest.approx(3.0)


def test_weekday_weight_floor_at_half():
    n = 14
    B = [0.2] * n
    src = _history_source([B], n_days=n)
    W = M.weekday_weights(src.pick, src)
    assert np.all(W == pytest.approx(0.5))
    assert W.min() >= 0.5


def test_weekday_weights_use_history_only():
    n = 14
    row = [1.0] * 7 + [100.0] * 7      # history days are all 1
    src = _history_source([row], n_days=n)
    W = M.weekday_weights(src.pick, src)
    assert np.all(W == pytest.approx(1.0))


# ---------------------------------------------------------------- route paths

def test_route_paths_constant_counts_give_planned_means():
    pbar = np.asarray(load_plans("CON3-0")["pbar"], float)
    dbar = np.asarray(load_plans("CON3-0")["dbar"], float)
    n_days = 30
    lat = np.linspace(30.0, 30.1, 8)
    C = np.full((8, n_days), 4.0)
    src = Source(name="hz", days=[f"d{i}" for i in range(n_days)],
                 split=split_indices(n_days), dow=np.arange(n_days) % 7,
                 pick=_unit(lat, lat, C), deliv=_unit(lat, lat, C))
    spec = _spec()
    mp = M.mapping(src, spec, 0)
    for split in ("history", "dev", "test"):
        paths = M.route_paths(src, spec, mp, split)
        assert paths.p.shape == (len(src.split[split]), spec.m)
        np.testing.assert_allclose(paths.p, np.tile(pbar[list(spec.route)], (paths.p.shape[0], 1)),
                                   rtol=0, atol=1e-12)
        np.testing.assert_allclose(paths.d, np.tile(dbar[list(spec.route)], (paths.d.shape[0], 1)),
                                   rtol=0, atol=1e-12)


def test_route_paths_invariant_to_scaling_all_counts():
    rng = np.random.default_rng(3)
    n_days = 28
    lat = np.linspace(30.0, 30.1, 9)
    C = rng.uniform(1, 10, (9, n_days))
    src1 = Source(name="cq", days=[f"d{i}" for i in range(n_days)], split=split_indices(n_days),
                  dow=np.arange(n_days) % 7, pick=_unit(lat, lat, C), deliv=_unit(lat, lat, C))
    src2 = Source(name="cq", days=src1.days, split=src1.split, dow=src1.dow,
                  pick=_unit(lat, lat, 3.0 * C), deliv=_unit(lat, lat, 3.0 * C))
    spec = _spec()
    mp = M.mapping(src1, spec, 1)
    a = M.route_paths(src1, spec, mp, "test")
    b = M.route_paths(src2, spec, mp, "test")
    np.testing.assert_allclose(a.p, b.p, rtol=1e-12)
    np.testing.assert_allclose(a.d, b.d, rtol=1e-12)


def test_route_paths_rejects_mismatched_mapping():
    lat = np.linspace(30.0, 30.1, 6)
    C = np.full((6, 14), 2.0)
    src = Source(name="hz", days=[f"d{i}" for i in range(14)], split=split_indices(14),
                 dow=np.arange(14) % 7, pick=_unit(lat, lat, C), deliv=_unit(lat, lat, C))
    spec = _spec()
    mp = M.mapping(src, spec, 0)
    other = _spec(route_id=1)
    with pytest.raises(ValueError):
        M.route_paths(src, other, mp, "test")
