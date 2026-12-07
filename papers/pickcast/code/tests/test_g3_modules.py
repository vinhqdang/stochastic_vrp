import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestRegressor

from pickcast import data, g3, leakage, routing, scenarios, trips, weights
from conftest import dl_row, pk_row, raw_delivery, raw_pickup


# ------------------------------------------------------------------ trip segmentation
def test_segment_hand_cases():
    wave, t, end, keep = trips.segment([100, 120, 200, 205, 300], gap=45, delay=10, day_end=1260)
    assert wave.tolist() == [0, 0, 1, 1, 2]
    assert t.tolist() == [130, 215, 310]
    assert end.tolist() == [215, 310, 1260]
    assert keep.all()
    # gap exactly 45 does not split; 46 does
    assert trips.segment([0, 45])[0].tolist() == [0, 0]
    assert trips.segment([0, 46])[0].tolist() == [0, 1]
    # departure at/after 21:00 is dropped, and the previous window is capped at 21:00
    wave, t, end, keep = trips.segment([1000, 1255], gap=45)
    assert keep.tolist() == [True, False] and end[0] == 1260
    # unsorted input is sorted
    assert trips.segment([300, 100])[1].tolist() == [110, 310]
    assert trips.segment([])[1].size == 0


def test_window_of():
    t, e = np.array([130.0, 215.0]), np.array([215.0, 1260.0])
    assert trips.window_of([100, 130, 214.9, 215, 1259, 1260], t, e).tolist() == [-1, 0, 0, 1, 1, -1]


# ------------------------------------------------------------------ information at departure
def _pk_day(rows):
    return pd.DataFrame(rows, columns=["day_idx", "accept_time_min", "accept_time_off", "pick_min", "aoi_id"])


def test_booked_state_hand_case_and_no_future_information():
    d, t_k = 3, 300.0
    base = [(d, 100, 0, 150, 1), (d, 200, 0, 400, 2), (d, 250, 0, 260, 3), (d, 600, 0, 700, 4)]
    s0 = trips.booked_state(_pk_day(base), d, t_k, t_prev=140.0)
    # admissible: accepted before 300 -> records 1-3; pending (pick >= 300): record 2 only
    assert s0["booked_aoi_all"].tolist() == [2] and s0["n_booked"] == 1
    assert s0["n_picked"] == 2 and s0["n_picked_prev"] == 2
    # nothing accepted at/after t_k can change the state: alter it and add more
    fut = [(d, 600, 0, 9999, 4), (d, 300, 0, 310, 7), (d, 301, 0, 350, 8), (d, 900, 0, 1000, 9)]
    s1 = trips.booked_state(_pk_day(base[:3] + fut), d, t_k, t_prev=140.0)
    assert s1["booked_aoi_all"].tolist() == [2] and s1["n_picked"] == 2 and s1["n_picked_prev"] == 2
    # the pickup time of a pending record matters only through "not yet picked up by t_k"
    moved = [(d, 200, 0, 5000, 2) if r[4] == 2 else r for r in base]
    s2 = trips.booked_state(_pk_day(moved), d, t_k, t_prev=140.0)
    assert s2["booked_aoi_all"].tolist() == [2] and s2["n_picked"] == 2
    # the guard still rejects a future record handed to it directly
    with pytest.raises(leakage.LeakageError):
        leakage.assert_no_leakage(_pk_day(fut), d, t_k)


def test_build_trip_table_end_to_end():
    dl = [dl_row("d1", "1", "7", "5", "120.0", "30.0", "0101", accept="01-01 08:00:00"),
          dl_row("d2", "1", "7", "6", "120.1", "30.0", "0101", accept="01-01 08:20:00"),
          dl_row("d3", "1", "7", "5", "120.0", "30.0", "0101", accept="01-01 11:00:00"),
          dl_row("d4", "1", "7", "5", "120.0", "30.0", "0101", accept="01-01 22:00:00")]   # wave after 21:00
    pk = [pk_row("p1", "1", "7", "01-01 07:00:00", "5", "120.0", "30.0", "0101", pickup="01-01 08:40:00"),
          pk_row("p2", "1", "7", "01-01 09:00:00", "5", "120.0", "30.0", "0101", pickup="01-01 10:00:00"),
          pk_row("p3", "1", "7", "01-01 09:30:00", "6", "120.1", "30.0", "0101", pickup="01-01 11:40:00"),
          pk_row("p4", "1", "7", "01-01 06:00:00", "5", "120.0", "30.0", "0101", pickup="01-01 08:00:00"),
          pk_row("p5", "1", "7", "01-01 06:30:00", "5", "120.0", "30.0", "0101", pickup="01-01 12:00:00")]
    raw_p = raw_pickup(pk)
    raw_p.loc[4, "pickup_time"] = None                         # p5: missing pickup time
    pkt, dlt = data.to_typed(raw_p, "pickup"), data.to_typed(raw_delivery(dl), "delivery")
    T, rep = trips.build_trip_table(pkt, dlt, {"0101": 0}, with_context=False)
    # waves: [480, 500] -> t0 = 510, window [510, 670); [660] -> t1 = 670, window [670, 1260); 22:00 wave dropped
    assert len(T) == 2 and rep["waves_dropped_after_day_end"] == 1
    assert T["t_dep"].tolist() == [510.0, 670.0] and T["t_end"].tolist() == [670.0, 1260.0]
    assert rep["pickups_missing_pickup_time"] == 1
    assert T["T"].tolist() == [2, 1]                           # p1, p2 | p3 (p4 is before the first departure)
    assert rep["pickups_before_first_departure"] == 1
    # trip 0: pending at 510: p1 (accepted 07:00, picked 08:40 >= 510 is 520, pending); p4 accepted 06:00 picked 480 -> done
    assert T.loc[0, "booked"] == 1 and T.loc[0, "picked"] == 1 and T.loc[0, "picked_prev"] == 0
    # trip 1 at 670: p3 pending (accepted 570, picked 700); p1, p2, p4 done; p2 picked in window 0 ([510, 670))
    assert T.loc[1, "booked"] == 1 and T.loc[1, "picked"] == 3 and T.loc[1, "picked_prev"] == 2
    assert T.loc[0, "n_deliv"] == 2 and T.loc[1, "n_deliv"] == 1 and T.loc[1, "n_deliv_sofar"] == 3
    assert T.loc[0, "del_aoi"].tolist() == [5, 6] and T.loc[1, "trip_idx"] == 1.0
    assert "win_len" not in trips.feature_columns(T)


# ------------------------------------------------------------------ execution rule
X = np.array([0.0, 1.0, 2.0, 3.0])
D_LINE = np.abs(X[:, None] - X[None, :])
Z = np.zeros(4, np.int64)


def _run(seq, deliv, p, Q, h):
    return routing.run_one(np.asarray(seq, np.int64), np.asarray(deliv, np.int64), np.asarray(p, np.int64),
                           D_LINE, float(Q), float(h))


def test_execution_overflow_forces_return_with_correct_cost():
    # deliveries 2 at node 1; pickups 5 at node 2; Q = 3 (= Qe).  Node 2: take 3, left 2 -> round trip
    # 2*D[2,0] + h = 4 + 2 = 6, then take 2.  Total = 1 + 1 + 6 + 2 (home) = 10, one forced return.
    c, r = _run([1, 2], [0, 2, 0, 0], [0, 0, 5, 0], 3, 2.0)
    assert (c, r) == (10.0, 1)
    # no overflow when the pickups fit: 1 + 1 + 2 = 4
    assert _run([1, 2], [0, 2, 0, 0], [0, 0, 3, 0], 3, 2.0) == (4.0, 0)
    # a larger h only changes the forced-return cost
    assert _run([1, 2], [0, 2, 0, 0], [0, 0, 5, 0], 3, 5.0) == (13.0, 1)


def test_execution_skips_empty_candidates():
    # node 3 is a plan node with nothing to deliver or collect: skipped (cost as if absent)
    assert _run([1, 2, 3], [0, 2, 0, 0], [0, 0, 3, 0], 3, 2.0) == _run([1, 2], [0, 2, 0, 0], [0, 0, 3, 0], 3, 2.0)


def test_execution_offplan_cheapest_insertion():
    deliv, p = [0, 2, 1, 0], [0, 0, 0, 1]
    c, r = _run([1, 2], deliv, p, 5, 2.0)
    base = [0, 1, 2, 0]
    best = min(sum(D_LINE[a, b] for a, b in zip(rt[:-1], rt[1:]))
               for pos in range(1, 4) for rt in [base[:pos] + [3] + base[pos:]])
    assert r == 0 and c == pytest.approx(best)
    # inserted node is really visited: more expensive than leaving it out
    assert c > _run([1, 2], deliv, [0, 0, 0, 0], 5, 2.0)[0]


def test_planned_station_visit_avoids_the_forced_return():
    p = [0, 3, 3, 0]
    forced = _run([1, 2], [0, 0, 0, 0], p, 3, 2.0)
    planned = _run([1, 0, 2], [0, 0, 0, 0], p, 3, 2.0)
    assert forced == (10.0, 1)                                # 1 + 1 + (4 + 2) + 2
    assert planned == (6.0, 0)                                # 1 + 1 (to station) + 2 + 2: no handling cost


def test_manifest_larger_than_capacity_still_executes():
    # deliveries 10 > Q = 3: effective capacity is 11, no infinite loop
    c, r = _run([1, 2], [0, 6, 4, 0], [0, 0, 0, 1], 3, 2.0)
    assert np.isfinite(c) and r == 0


# ------------------------------------------------------------------ scenarios (CRN) and planning
def test_common_random_numbers_identical_across_arms():
    u1, U1 = scenarios.draw_common(123, 50, 30)
    u2, U2 = scenarios.draw_common(123, 50, 30)
    assert np.array_equal(u1, u2) and np.array_equal(U1, U2)
    assert np.array_equal(scenarios.draw_common(123, 50, 1)[0], u1)       # u does not depend on jmax
    prob = np.array([0.0, 0.5, 0.3, 0.2])
    booked = np.zeros(4, np.int64)
    low = scenarios.inverse_cdf(np.arange(10), np.ones(10), u1)
    high = scenarios.inverse_cdf(np.arange(10) + 5, np.ones(10), u1)
    assert (high >= low).all()
    Pl, Ph = scenarios.allocate(low, booked, prob, U1), scenarios.allocate(high, booked, prob, U1)
    assert (Ph >= Pl).all()                                   # same draws -> nested allocations
    assert np.array_equal(Pl, scenarios.allocate(low, booked, prob, U1))
    assert (Pl.sum(1) == low).all() and (Pl[:, 0] == 0).all()
    # booked AOIs are fixed and the total is floored at the booked count
    b = np.array([0, 2, 0, 1])
    Pb = scenarios.allocate(np.array([1, 3, 6]), b, prob, U1[:3])
    assert (Pb[:, 1] >= 2).all() and (Pb[:, 3] >= 1).all() and Pb.sum(1).tolist()[0] == 3 and Pb.sum(1).tolist()[2] == 6
    assert scenarios.point_allocation(7, b, prob).sum() == 7


def _random_instance(seed=0, N=14):
    rng = np.random.default_rng(seed)
    xy = rng.random((N, 2)) * 10
    D = np.sqrt(((xy[:, None] - xy[None]) ** 2).sum(-1))
    deliv = np.zeros(N, np.int64)
    deliv[rng.choice(np.arange(1, N - 1), 4, replace=False)] = rng.integers(1, 4, 4)
    prob = np.zeros(N)
    prob[1:N - 1] = rng.random(N - 2)
    prob /= prob.sum()
    return D, deliv, prob, rng


def test_local_search_never_worse_than_start_and_oracle_dominates():
    D, deliv, prob, rng = _random_instance(1)
    N = len(D)
    nodes = list(range(1, N - 1))
    start = routing.initial_tour(nodes, D)
    _u, U = scenarios.draw_common(5, 40, 25)
    totals = scenarios.inverse_cdf(np.arange(0, 25), np.ones(25), _u)
    P = scenarios.allocate(totals, np.zeros(N, np.int64), prob, U)
    c0 = routing.eval_plan(start, deliv, P, D, 6.0, 2.0)[0]
    seq, c1, _ = routing.local_search(start, deliv, P, D, 6.0, 2.0, n_iter=300, seed=3)
    assert c1 <= c0 + 1e-9
    assert c1 == pytest.approx(routing.eval_plan(seq, deliv, P, D, 6.0, 2.0)[0])
    assert sorted(x for x in seq.tolist() if x != 0) == sorted(nodes)       # a permutation plus stations
    # oracle <= every arm's realised cost on the same scenario
    booked = np.zeros(N, np.int64)
    P_saa = {a: P for a in ("own", "pooled", "c_rf")}
    real = P[7]
    point = scenarios.point_allocation(8, booked, prob)
    out = g3.plan_trip(deliv, booked, prob, nodes[:8], P_saa, point, real, D, 6.0, 2.0, 3.0, 11, n_iter=200)
    for a in g3.ALL_ARMS:
        assert out["e_oracle"]["cost"] <= out[a]["cost"] + 1e-9, a


# ------------------------------------------------------------------ weights / stats
def test_sparse_rf_weights_equal_dense():
    rng = np.random.default_rng(0)
    X = rng.random((120, 4))
    y = X[:, 0] * 3 + rng.normal(0, 0.1, 120)
    rf = RandomForestRegressor(n_estimators=15, min_samples_leaf=5, random_state=0).fit(X, y)
    Xq = rng.random((9, 4))
    dense = weights.rf_weights(rf, X, Xq)
    sp = weights.rf_weights_sparse(rf, X, Xq).toarray()
    assert np.allclose(dense, sp)
    idx, w = weights.sparse_row(weights.rf_weights_sparse(rf, X, Xq), 0)
    assert w.sum() == pytest.approx(1.0)


def test_holm_adjustment():
    assert np.allclose(g3.holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
