"""Verify profile cuts and show compression on menus with repeated reward levels."""

from collections import defaultdict
from fractions import Fraction
from itertools import product
from math import isclose
from random import Random
from time import perf_counter

import numpy as np

from dispatch_benders import dispatch_cut
from dispatch_profiles import add_route, profile_cut


def example(routes, standbys, seed, *, fractional=False):
    rng = np.random.default_rng(seed)
    laws = []
    for i in range(routes):
        charges = rng.integers(0, 3, (2, standbys))
        reachable = rng.random((2, standbys)) > 0.35
        reachable[0, i % standbys] = True
        scores = (3 + i % 2, 5)
        states = [(0, 1, 0.25), (0, scores[1], 0.25), (scores[0], scores[1], 0.5)]
        law = []
        for first, alternate, mass in states:
            rewards = np.maximum(0, np.asarray([first, alternate])[:, None] - charges) * reachable
            if fractional:
                rewards = rewards * (0.63 + 0.013 * i)
            law.append((tuple(map(tuple, rewards)), mass))
        laws.append(tuple(law))
    return laws


def verify():
    for seed in range(12):
        standbys = 1 + seed % 4
        laws = example(5, standbys, seed, fractional=bool(seed % 2))
        plan = (0, 1, 1, 0, 0)
        intercept, coefficients, exact = dispatch_cut(laws, plan, scenario_limit=1000)
        actual = profile_cut(laws, plan)
        assert np.allclose((actual[0], *actual[1]), (intercept, *coefficients), atol=1e-11)
        assert isclose(actual[2], exact, abs_tol=1e-11)
        grid = 0.4
        cut, approx, lower, upper, _ = profile_cut(laws, plan, grid=grid)
        assert lower <= exact + 1e-11
        assert exact <= upper + 1e-11
        assert upper - lower <= standbys * grid + 1e-11
        for candidate in product((0, 1), repeat=len(laws)):
            saving = dispatch_cut(laws, candidate, scenario_limit=1000)[2]
            assert cut + sum(approx[2 * i + a] for i, a in enumerate(candidate)) >= saving - 1e-11
    mixed = example(8, 3, 25)
    mixed[-1] = tuple(
        (tuple(tuple(w + 0.375 if w > 0 else 0 for w in option) for option in state), mass)
        for state, mass in mixed[-1]
    )
    anchor = (0,) * len(mixed)
    _, _, expected = dispatch_cut(mixed, anchor, scenario_limit=256)
    assert isclose(profile_cut(mixed, anchor)[2], expected, abs_tol=1e-11)
    print("Exact cuts matched projected enumeration on 12 menus.")
    print("Rounded cuts bounded every feasible plan on the same 12 menus.")


def quantized_state(state, option, indices, step=None):
    masses = defaultdict(Fraction)
    for h, mass in state:
        for row, weight in option:
            masses[add_route(h, row, indices)] += mass * weight
    if step is not None:
        masses = {h: (mass // step) * step for h, mass in masses.items()}
    return tuple(sorted((h, mass) for h, mass in masses.items() if mass))


def floor(x, step):
    return (x // step) * step


def verify_menu_certificate():
    rng = Random(264)
    for case in range(60):
        b = 1 + case % 2
        n = 4
        eps = Fraction(1, 2 + case % 4)
        indices = tuple(tuple(j for j in range(b) if mask & (1 << j)) for mask in range(1 << b))
        empty = (((0,) * (1 << b), Fraction(1)),)
        data = [[(Fraction(rng.randrange(5), 8),
                  [(tuple(Fraction(rng.randrange(5), 4) for _ in range(b)), Fraction(1, 2)) for _ in range(2)])
                 for _ in range(2)] for _ in range(n)]
        grid = eps / (2 * b)
        p0 = 1
        for mask in indices:
            p0 *= 1 + len(mask) * (1 // grid)
        gamma = eps / (2 * b * n * p0)
        dynamic = {empty: (Fraction(0), ())}
        for options in data:
            new = {}
            for state, (cost, plan) in dynamic.items():
                for a, (c, law) in enumerate(options):
                    rounded = [(tuple(floor(x, grid) for x in row), mass) for row, mass in law]
                    h = quantized_state(state, rounded, indices, gamma)
                    incumbent = (cost + c, (*plan, a))
                    if h not in new or incumbent < new[h]:
                        new[h] = incumbent
            dynamic = new
        surrogate, result = min((c - sum(h[-1] * mass for h, mass in state), plan)
                                for state, (c, plan) in dynamic.items())

        def cost(plan):
            value = Fraction(0)
            state = empty
            for options, a in zip(data, plan):
                c, law = options[a]
                value += c
                state = quantized_state(state, law, indices)
            return value - sum(h[-1] * mass for h, mass in state)

        best = min(map(cost, product(range(2), repeat=n)))
        assert surrogate - eps <= best <= cost(result) <= surrogate
    print("Checked the global additive certificate with exact fractions on 60 exhaustive menus.")


def main():
    verify()
    verify_menu_certificate()
    print("Routes Standbys SelectedCombinations LargestProfileSupport ExpectedReward Seconds")
    for routes, standbys in ((12, 2), (48, 2), (96, 2), (12, 3), (48, 3), (96, 3)):
        laws = example(routes, standbys, 25)
        start = perf_counter()
        _, _, lower, upper, states = profile_cut(laws, (0,) * routes)
        assert isclose(lower, upper)
        print(routes, standbys, 2**routes, states, f"{upper:.6f}", f"{perf_counter() - start:.4f}")

    print("Heterogeneous reward benchmark: grid, largest profile support, lower and upper reward bounds")
    laws = example(12, 3, 25, fractional=True)
    plan = (0,) * len(laws)
    exact = dispatch_cut(laws, plan, scenario_limit=4096)[2]
    print(f"Exact enumerated reward: {exact:.6f}")
    for grid in (0.5, 0.25, 0.125):
        _, _, lower, upper, states = profile_cut(laws, plan, grid=grid)
        assert lower <= exact + 1e-11 <= upper + 2e-11
        assert upper - lower <= 3 * grid + 1e-11
        print(grid, states, f"{lower:.6f}", f"{upper:.6f}")


if __name__ == "__main__":
    main()
