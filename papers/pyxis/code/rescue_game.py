"""python3 rescue_game.py : numerical check of the proposition on the rescue game with one target and m agents.
Hider: x_i proportional to z_i = (1-p_i)/p_i. Claim: value E[min(m,N)] / sum z, N = sum of independent geometric
numbers of failures; no searcher strategy does better (exact recursion), and the mixture of 'i first, then the others
in random order' gives this value for every hiding place (all permutations)."""
from functools import lru_cache
from itertools import permutations

import numpy as np


def value(p, m):
    z = (1 - p) / p
    d = np.zeros(m)                      # d[a] = P(N = a), a < m
    d[0] = 1.0
    for pi in p:
        geo = pi * (1 - pi) ** np.arange(m)
        d = np.convolve(d, geo)[:m]
    return (d @ np.arange(m) + m * (1 - d.sum())) / z.sum()


def best(p, x, m):
    @lru_cache(None)
    def V(done, k):
        if k == 0:
            return 0.0
        b = 0.0
        for i in range(len(p)):
            if not done >> i & 1:         # a failure leaves the location open, a success closes it
                b = max(b, p[i] * (x[i] + V(done | 1 << i, k)) + (1 - p[i]) * V(done, k - 1))
        return b
    return V(0, m)


def reach(p, order, j, m):
    """probability that m agents, one after another, get through `order` up to and including j"""
    d = np.zeros(m); d[0] = 1.0
    for i in order:
        d = np.convolve(d, p[i] * (1 - p[i]) ** np.arange(m))[:m]
        if i == j:
            return d.sum()


if __name__ == '__main__':
    rng = np.random.default_rng(3); e1 = e2 = 0.0; c = 0
    for _ in range(300):
        n = int(rng.integers(2, 6)); m = int(rng.integers(1, 5)); p = rng.uniform(0.05, 0.98, n)
        z = (1 - p) / p; x = z / z.sum(); v = value(p, m)
        e1 = max(e1, abs(best(p, x, m) - v))
        pay = np.zeros(n); cnt = 0
        for o in permutations(range(n)):  # first location with probability x, the rest uniform
            w = x[o[0]] / np.prod(np.arange(1, n))
            pay += w * np.array([reach(p, o, j, m) for j in range(n)])
        e2 = max(e2, np.abs(pay - v).max()); c += 1
    print(f'{c} games: largest |best reply - value| {e1:.1e}, largest |payoff of the mixture - value| {e2:.1e}')
