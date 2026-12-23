"""python3 rescue_game.py : numerical check of the proposition on the rescue game with h targets and m agents.
Hider: probability of an h-set proportional to the product of z_i = (1-p_i)/p_i. Checked by exact recursion over all
searcher strategies (repeated searches of seen locations and knowledge of the targets found so far allowed):
no strategy beats the exhaustive ones, all exhaustive ones are equal, and the mixture 'an h-set drawn like the hider's
first, then the others in random order' gives the same value against every hiding set. h = 1: value E[min(m,N)] / sum z."""
from functools import lru_cache
from itertools import combinations, permutations

import numpy as np


def sym(z, h):
    """elementary symmetric polynomial"""
    return sum(np.prod([z[i] for i in c]) for c in combinations(range(len(z)), h)) if 0 <= h <= len(z) else 0.0


def value1(p, m):
    z = (1 - p) / p
    d = np.zeros(m); d[0] = 1.0           # d[a] = P(N = a), a < m
    for pi in p:
        d = np.convolve(d, pi * (1 - pi) ** np.arange(m))[:m]
    return (d @ np.arange(m) + m * (1 - d.sum())) / z.sum()


def solve(p, h, m, pick, reuse):
    """best (pick=max) or worst (pick=min) probability of finding all targets"""
    z = (1 - p) / p; n = len(p)

    @lru_cache(None)
    def W(seen, left, k):
        if left == 0:
            return 1.0
        if k == 0:
            return 0.0
        U = [i for i in range(n) if not seen >> i & 1]
        if len(U) < left:
            return 0.0
        e = sym([z[i] for i in U], left); vals = []
        for i in U:
            hit = z[i] * sym([z[j] for j in U if j != i], left - 1) / e
            t = seen | 1 << i
            vals.append((1 - p[i]) * W(seen, left, k - 1) + p[i] * (hit * W(t, left - 1, k) + (1 - hit) * W(t, left, k)))
        if reuse:                         # a repeated search only risks the agent
            vals += [W(seen, left, k - 1) for i in range(n) if seen >> i & 1]
        return pick(vals)
    return W(0, h, m)


def reach(p, A, m):
    d = np.zeros(m); d[0] = 1.0
    for i in A:
        d = np.convolve(d, p[i] * (1 - p[i]) ** np.arange(m))[:m]
    return d.sum()


def mixture(p, h, m):
    z = (1 - p) / p; n = len(p); sets = list(combinations(range(n), h)); T = sym(z, h)
    pay = {H: 0.0 for H in sets}
    for A in sets:
        x = np.prod([z[i] for i in A]) / T
        rest = [i for i in range(n) if i not in A]; P = list(permutations(rest))
        for o in P:
            order = list(A) + list(o)
            for H in sets:
                last = max(h, max(order.index(i) for i in H) + 1)
                pay[H] += x / len(P) * reach(p, order[:last] if set(H) != set(A) else A, m)
    return min(pay.values()), max(pay.values())


if __name__ == '__main__':
    rng = np.random.default_rng(3); e = np.zeros(4); c = 0
    for _ in range(400):
        n = int(rng.integers(2, 6)); m = int(rng.integers(1, 5)); h = int(rng.integers(1, n + 1)); p = rng.uniform(0.05, 0.98, n)
        v = solve(p, h, m, max, False)
        lo, hi = mixture(p, h, m)
        e = np.maximum(e, [abs(solve(p, h, m, min, False) - v), abs(solve(p, h, m, max, True) - v), max(hi - v, v - lo),
                           abs(value1(p, m) - v) if h == 1 else 0.0]); c += 1
    print(f'{c} games, largest deviation: order of exhaustive strategies {e[0]:.1e}, all strategies {e[1]:.1e}, '
          f'mixture against every hiding set {e[2]:.1e}, formula for one target {e[3]:.1e}')
