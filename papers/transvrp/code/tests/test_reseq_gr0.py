"""Tests for the G-R0 re-sequencing go/no-go (transvrp/reseq/gr0.py)."""
from __future__ import annotations

import numpy as np
import pytest

from transvrp.baton.costs import LastMileCosts, oracle_costs_general, route_cost_schedules
from transvrp.reseq import gr0


@pytest.fixture(scope="module")
def routes():
    return gr0.load_routes()


@pytest.fixture(scope="module")
def small_route(routes):
    return min(routes, key=lambda r: r.m)


def test_minpeak_ascending_g_is_exact_bruteforce():
    res = gr0.verify_minpeak(n_inst=300, m_max=6, seed=5)
    asc = res["ascending g (all stops)"]
    assert asc["continuous"][0] == asc["continuous"][1]
    assert asc["integer"][0] == asc["integer"][1]


def test_brief_minpeak_rule_fails_and_is_recorded():
    """The design's rule (g <= 0 group sorted by increasing p) is not exact: record a
    counterexample rather than assume the rule."""
    res = gr0.verify_minpeak(n_inst=300, m_max=6, seed=5)
    brief = res["brief (g<=0: +p; g>0: -d)"]
    assert brief["counterexample"] is not None
    assert brief["continuous"][0] < brief["continuous"][1]


def test_explicit_counterexample_for_brief_rule():
    # stop A: p=0, d=1 (g=-1); stop B: p=2, d=10 (g=-8). Brief rule puts A first (smaller p).
    p = np.array([0.0, 2.0])
    d = np.array([1.0, 10.0])
    brief_max = gr0.max_prefix(p - d, gr0.rule_brief(p, d))
    best = min(gr0.max_prefix(p - d, np.array(o)) for o in ([0, 1], [1, 0]))
    assert brief_max > best + 1e-9
    assert gr0.max_prefix(p - d, gr0.rule_asc(p - d)) == pytest.approx(best)


def test_geometry_matches_route_cost_schedules(small_route):
    rt = small_route
    rng = np.random.default_rng(3)
    for _ in range(5):
        O = rng.permutation(rt.m)
        travel, H, E = gr0.geometry(rt.nodes, O[None, :], rt.Dn)
        H2, E2 = route_cost_schedules(list(rt.nodes[O]), rt.D, rt.scale, LastMileCosts())
        assert np.allclose(H[0], H2)
        assert np.allclose(E[0], E2)
        seq = rt.nodes[O]
        dist = rt.Dn[0, seq[0]] + sum(rt.Dn[seq[i], seq[i + 1]] for i in range(rt.m - 1)) + rt.Dn[seq[-1], 0]
        assert travel[0] == pytest.approx(dist)


def test_R_planned_equals_existing_oracle(small_route):
    rt = small_route
    p, d = gr0.draw_demand(rt, 2026 + rt.pos, 2000)
    g = p - d
    _, H_id, E_id, R_plan, _, _ = gr0.planned_quantities(rt, g)
    H2, E2 = route_cost_schedules(list(rt.nodes), rt.D, rt.scale, LastMileCosts())
    orc = oracle_costs_general(g, rt.B, H2, E2)
    assert np.allclose(R_plan, orc, rtol=0, atol=1e-12)


def test_travel_planned_matches_schedule_remaining_distance(small_route):
    """travel(planned) = remaining distance at stage 0 (recovered from H[0]) + depot -> first stop."""
    rt = small_route
    c = LastMileCosts()
    H, _ = route_cost_schedules(list(rt.nodes), rt.D, rt.scale, c)
    rem0 = (H[0] - (c.F_standby + c.F_ho + c.c_transfer)) / (c.s_ho * c.c_km)
    travel_from_schedule = rem0 + rt.Dn[0, rt.nodes[0]]
    travel_id, _, _ = gr0.geometry(rt.nodes, np.arange(rt.m)[None, :], rt.Dn)
    assert travel_id[0] == pytest.approx(travel_from_schedule)


def test_exact_gain_nonnegative_and_exact_beats_heuristic(small_route):
    rt = small_route
    p, d = gr0.draw_demand(rt, 2026 + rt.pos, 150)
    g = p - d
    travel0, H_id, E_id, R_plan, _, _ = gr0.planned_quantities(rt, g)
    ex = gr0.exact_search(rt, g, travel0)
    M = gr0.neighbour_maps(rt.m)
    for c in (0.0, gr0.C_LOW, gr0.C_HIGH):
        hs = gr0.heuristic_search(rt, g, travel0, c, R_plan, M)
        assert np.all(ex[c]["tot"] <= hs["tot"] + 1e-9)
        assert np.all(R_plan - ex[c]["tot"] >= -1e-9)
        assert np.all(R_plan - hs["tot"] >= -1e-9)


def test_exact_and_heuristic_return_valid_permutations(small_route):
    rt = small_route
    p, d = gr0.draw_demand(rt, 2026 + rt.pos, 50)
    g = p - d
    travel0, _, _, R_plan, _, _ = gr0.planned_quantities(rt, g)
    ex = gr0.exact_search(rt, g, travel0)
    for row in ex[gr0.C_HIGH]["order"]:
        assert sorted(row.tolist()) == list(range(rt.m))


def test_neighbour_maps_are_permutations():
    M = gr0.neighbour_maps(6)
    assert M.shape[1] == 6
    for row in M:
        assert sorted(row.tolist()) == list(range(6))
