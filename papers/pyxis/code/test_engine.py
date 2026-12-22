"""Tests for the PYXIS engine and policies (SPEC.md requirements).

Run from papers/pyxis/code:  python -m pytest test_engine.py -q -s
(-s prints the timing report: best_sortie timings and one mission per policy.)
"""

from __future__ import annotations

import time

import numpy as np
import pytest

from engine import (NR, Instance, eval_policy, found_mass, make_grid, make_instance,
                    lognormal_prior, marginal_gain, mc_route, mission, best_sortie,
                    rule_table, stop_dp, Params)
from policies import (Budget, ConstantPrice, FleetPrice, Greedy, RandomKey, RiskLevel,
                      Survival)


# --------------------------------------------------------------------------- #
# Fixtures and helpers
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def inst() -> Instance:
    grid = make_grid(Params())
    q = lognormal_prior(grid, median=1.6, sdlog=1.1)
    return make_instance(q, Params(), field_seed=7, grid=grid)


def with_true(inst: Instance, cell: int) -> Instance:
    return Instance(inst.grid, inst.params, inst.q, inst.h, cell)


def random_routes(inst: Instance, seed: int, n: int):
    """Random routes of 3..7 distinct cells within 3 km of the launch point whose nominal
    energy (round trip plus sweeps) is at most the full battery."""
    rng = np.random.default_rng(seed)
    p = inst.params
    pool = np.where((inst.grid.d0 > 0) & (inst.grid.d0 <= 3.0))[0]
    out = []
    while len(out) < n:
        L = int(rng.integers(3, 8))
        r = rng.choice(pool, L, replace=False).astype(np.int64)
        E = p.e_km * (inst.grid.d0[r[0]] + inst.grid.d0[r[-1]]
                      + sum(inst.grid.D[r[k], r[k + 1]] for k in range(L - 1))) + p.e_sweep * L
        if E <= p.battery:
            out.append(r)
    return out


def policies_for(inst: Instance):
    return {
        "FleetPrice": FleetPrice(inst, seed=1),
        "ConstantPrice(0.05)": ConstantPrice(inst, 0.05),
        "Budget": Budget(inst),
        "RiskLevel(0.1)": RiskLevel(inst, 0.1),
        "Survival(0.9)": Survival(inst, 0.9),
        "RandomKey(10)": RandomKey(inst, 10.0),
        "Greedy(10)": Greedy(inst, 10.0),
    }


# --------------------------------------------------------------------------- #
# Found mass
# --------------------------------------------------------------------------- #
def test_marginal_gains_match_F_differences(inst):
    rng = np.random.default_rng(5)
    for n in (np.zeros(inst.C),
              rng.integers(0, 6, inst.C).astype(float),
              rng.uniform(0, 3, inst.C)):
        g = marginal_gain(inst, n)
        for v in rng.choice(inst.C, 25, replace=False):
            n2 = n.copy()
            n2[v] += 1.0
            dF = found_mass(inst, n2) - found_mass(inst, n)
            assert dF == pytest.approx(g[v], rel=1e-9, abs=1e-15)


# --------------------------------------------------------------------------- #
# stop_dp against Monte Carlo from fly
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("w", [0.0, 0.05, 0.3])
def test_stop_dp_matches_monte_carlo(inst, w):
    N = 40000
    gm = marginal_gain(inst, np.zeros(inst.C))
    for idx, route in enumerate(random_routes(inst, seed=2026, n=5)):
        gain = gm[route]
        val, G, Lm, cont = stop_dp(inst, route, gain, w)
        gs, ls = mc_route(inst, route, gain, cont, N, seed=10_000 + 1000 * idx)
        se_g = max(gs.std(ddof=1) / np.sqrt(N), 1e-9)
        se_l = max(ls.std(ddof=1) / np.sqrt(N), 1e-9)
        assert abs(gs.mean() - G) <= 3 * se_g + 0.005 * abs(G), (  # grid error allowance 0.5%
            f"route {idx} w={w}: gain DP {G:.6f} vs MC {gs.mean():.6f} (se {se_g:.2e})")
        assert abs(ls.mean() - Lm) <= 3 * se_l + 0.005 * Lm + 5e-4, (
            f"route {idx} w={w}: loss DP {Lm:.6f} vs MC {ls.mean():.6f} (se {se_l:.2e})")


# --------------------------------------------------------------------------- #
# stop_dp against simple rules on the same route
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("w", [0.0, 0.05, 0.3])
def test_stop_dp_at_least_as_good_as_simple_rules(inst, w):
    gm = marginal_gain(inst, np.zeros(inst.C))
    for route in random_routes(inst, seed=77, n=5):
        L = route.size
        gain = gm[route]
        val, _, _, _ = stop_dp(inst, route, gain, w)
        finish = np.ones((L + 1, NR), dtype=bool)
        finish[L, :] = False
        tables = {"always-finish": finish}
        for R in range(0, 41, 5):
            tables[f"reserve-{R}"] = rule_table(inst, route, R)
        for name, tab in tables.items():
            v2, _, _ = eval_policy(inst, route, gain, w, tab)
            assert val >= v2 - 1e-9, f"w={w}: stop_dp {val:.6f} < {name} {v2:.6f}"


# --------------------------------------------------------------------------- #
# Policies run a K=2, T=6 mission
# --------------------------------------------------------------------------- #
def _check_result(res, inst, K, T):
    assert np.all(np.isfinite(res.looks)) and np.all(res.looks >= 0)
    assert 0 <= res.losses <= K
    assert 0.0 <= res.found <= inst.mass + 1e-12
    assert res.found_path.shape == (T,)
    assert np.all(np.diff(res.found_path) >= -1e-12)
    assert 0.0 <= res.hit <= 1.0
    assert res.lost_weighted >= 0.0


@pytest.fixture(scope="module")
def true_cell(inst):
    rng = np.random.default_rng(99)
    return int(rng.choice(inst.C, p=inst.q / inst.q.sum()))


POLICY_NAMES = ["FleetPrice", "ConstantPrice(0.05)", "Budget", "RiskLevel(0.1)",
                "Survival(0.9)", "RandomKey(10)", "Greedy(10)"]


@pytest.mark.parametrize("name", POLICY_NAMES)
def test_every_policy_runs_mission(inst, true_cell, name):
    ti = with_true(inst, true_cell)
    pol = policies_for(ti)[name]
    res = mission(pol, ti, K=2, T=6, seed=3)
    _check_result(res, ti, 2, 6)


# --------------------------------------------------------------------------- #
# Repeatability
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("name", ["FleetPrice", "Budget", "RandomKey(10)", "Survival(0.9)"])
def test_same_seed_repeats(inst, true_cell, name):
    ti = with_true(inst, true_cell)
    a = mission(policies_for(ti)[name], ti, K=2, T=6, seed=11)
    b = mission(policies_for(ti)[name], ti, K=2, T=6, seed=11)
    assert np.array_equal(a.looks, b.looks)
    assert a.losses == b.losses
    assert a.found == b.found
    assert np.array_equal(a.found_path, b.found_path)


def test_fly_repeats_with_same_rng_seed(inst):
    route = random_routes(inst, seed=1, n=1)[0]
    gain = marginal_gain(inst, np.zeros(inst.C))[route]
    _, _, _, cont = stop_dp(inst, route, gain, 0.05)
    from engine import fly
    c1, l1 = fly(inst, route, cont, np.random.default_rng([5, 6]))
    c2, l2 = fly(inst, route, cont, np.random.default_rng([5, 6]))
    assert np.array_equal(c1, c2) and l1 == l2


# --------------------------------------------------------------------------- #
# Timing report (printed with -s)
# --------------------------------------------------------------------------- #
def test_print_timings(inst, true_cell):
    n0 = np.zeros(inst.C)
    best_sortie(inst, n0, 0.05, 0)                        # compile
    reps = 30
    t0 = time.perf_counter()
    for k in range(reps):
        best_sortie(inst, n0, [0.0, 0.05, 0.3][k % 3], k)
    per = (time.perf_counter() - t0) / reps
    print(f"\n[timing] best_sortie on empty looks: {per * 1e3:.2f} ms per call "
          f"(mean over {reps} calls, w in 0/0.05/0.3)")

    ti = with_true(inst, true_cell)
    print("[timing] one mission per policy (K=2, T=6, seed=3):")
    for name, pol in policies_for(ti).items():
        t0 = time.perf_counter()
        res = mission(pol, ti, K=2, T=6, seed=3)
        dt = time.perf_counter() - t0
        print(f"  {name:22s} {dt:7.2f} s  losses={res.losses}  found={res.found:.4f}  "
              f"hit={res.hit:.4f}  flown={res.sorties}")
