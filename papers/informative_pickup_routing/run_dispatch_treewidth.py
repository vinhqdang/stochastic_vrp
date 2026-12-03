"""Verify sparse graph valuation and tight-cut separation."""

from fractions import Fraction as F
from itertools import product
from math import isclose
from random import Random
from time import perf_counter

import numpy as np
from scipy.optimize import linear_sum_assignment

from dispatch_benders import dispatch_cut
from dispatch_bounds import assignment_value
from dispatch_treewidth import all_cyclic, expected_rank, treewidth_cut


def brute_rank(vertices, edges):
    value = F()
    for active in product((False, True), repeat=len(edges)):
        mass = F(1)
        weights = np.zeros((len(edges), len(vertices)))
        columns = {v: i for i, v in enumerate(vertices)}
        for i, ((u, v, q), use) in enumerate(zip(edges, active)):
            mass *= q if use else 1 - q
            if use:
                weights[i, [columns[u], columns[v]]] = 1
        rows, cols = linear_sum_assignment(weights, maximize=True)
        value += mass * int(weights[rows, cols].sum())
    return value


def ladder(length):
    vertices = tuple(range(2 * length))
    edges = [(2*i, 2*i+1, F(1, 2)) for i in range(length)]
    for i in range(2 * length - 2):
        edges.append((i, i+2, F(1, 2)))
    bags = [(i, i+1, i+2) for i in range(2 * length - 2)]
    links = [(i, i+1) for i in range(len(bags) - 1)]
    return vertices, edges, bags, links


def verify_valuation():
    vertices = (0, 1, 2, 3, 4)
    bags = [(0, 2), (0, 1, 2), (0, 2, 3), (4,)]
    links = [(0, 1), (0, 2), (0, 3)]
    cycle = [(0, 1, F(1)), (1, 2, F(1)), (2, 3, F(1)), (3, 0, F(1))]
    assert expected_rank(vertices, cycle, bags, links) == 4
    assert all_cyclic(vertices, cycle, bags, links, (0, 2)) == 1
    assert all_cyclic(vertices, cycle, bags, links, (0, 4)) == 0
    assert expected_rank(vertices, cycle[:-1], bags, links) == 3

    rng = Random(91)
    vertices, edges, bags, links = ladder(3)
    for i in range(24):
        sampled = [(u, v, F(rng.randrange(4), 3)) for u, v, _ in edges]
        sampled.append((i % len(vertices), i % len(vertices), F(i % 3, 2)))
        assert expected_rank(vertices, sampled, bags, links) == brute_rank(vertices, sampled)
    print("Exact rank matched assignment enumeration on 24 instances and passed join/forget checks.")


def path_menu(size, seed):
    rng = Random(seed)
    vertices = tuple(range(size))
    bags = [(j, j+1) for j in range(size-1)]
    links = [(j, j+1) for j in range(size-2)]
    endpoints, laws = [], []
    for i in range(size-1):
        anchors = ((i, i+1), (i,), ())[i % 3] if size < 10 else (i, i+1)
        alternative = tuple(rng.sample(vertices, 2)) if i % 4 else (size-1,)
        endpoints.append((anchors, alternative))
        laws.append((((0, 3), F(1, 2)), ((1 + i % 2, 1), F(1, 2))))
    return vertices, endpoints, laws, (0,) * len(laws), bags, links


def ladder_menu(length, seed):
    rng = Random(seed)
    vertices, edges, bags, links = ladder(length)
    endpoints, laws = [], []
    for i, (u, v, _) in enumerate(edges):
        endpoints.append(((u, v), tuple(rng.sample(vertices, 2))))
        laws.append((((0, 3), F(1, 2)), ((1 + i % 2, 1), F(1, 2))))
    return vertices, endpoints, laws, (0,) * len(laws), bags, links



def verify_augmentation():
    rng = np.random.default_rng(127)
    for _ in range(60):
        anchor = np.maximum(0, rng.normal(4, 6, (6, 4)))
        option = np.maximum(0, rng.normal(4, 6, 4))
        value = assignment_value(anchor)
        prices = np.asarray([value - assignment_value(np.delete(anchor, b, axis=1))
                             for b in range(anchor.shape[1])])
        gain = assignment_value(np.vstack((anchor, option))) - value
        assert isclose(gain, max(0, max(option - prices)), abs_tol=1e-11)
    print("The augmentation identity matched direct assignment on 60 unequal-edge instances.")


def verify_cut():
    cases = [path_menu(6 + seed % 4, seed) for seed in range(11)]
    cases.append(ladder_menu(3, 12))
    for args in cases:
        vertices, endpoints, laws, plan, _, _ = args
        matrix_laws = [
            tuple((tuple(tuple(float(z) if b in option else 0.0 for b in vertices)
                         for option, z in zip(menu, state)), float(mass)) for state, mass in law)
            for menu, law in zip(endpoints, laws)
        ]
        expected = dispatch_cut(matrix_laws, plan, scenario_limit=1024)
        got = treewidth_cut(*args)
        assert isclose(got[0], expected[0], abs_tol=1e-11)
        assert isclose(got[2], expected[2], abs_tol=1e-11)
        assert np.allclose(np.asarray(got[1], dtype=float), expected[1], rtol=0, atol=1e-11)
    print("Exact treewidth cuts matched every projected-cut coefficient on 12 menus.")


def benchmark():
    verify_valuation()
    verify_augmentation()
    verify_cut()
    print("Ladder standbys rows probability_states expected_rank seconds")
    for n in (32, 128, 512):
        args = ladder(n)
        start = perf_counter()
        result = expected_rank(*args)
        print(2*n, len(args[1]), f"2^{len(args[1])}", f"{float(result):.8f}", f"{perf_counter()-start:.6f}")

    print("Ladder cut standbys rows selected_states expected_reward price_intercept seconds")
    for size in (12, 24, 48):
        args = ladder_menu(size // 2, 113)
        rows = len(args[1])
        start = perf_counter()
        intercept, coefficients, value = treewidth_cut(*args)
        assert len(coefficients) == 2 * rows
        assert intercept > 0 and any(x < 2 for x in coefficients[1::2])
        print(size, rows, f"2^{rows}", f"{float(value):.8f}", f"{float(intercept):.8f}",
              f"{perf_counter()-start:.6f}")


if __name__ == "__main__":
    benchmark()
