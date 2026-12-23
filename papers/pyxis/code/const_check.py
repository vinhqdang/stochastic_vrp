"""python3 const_check.py : numerical check of the proposition on constant prices. (a) random instances with overlapping sorties and correlated looks and losses: value of the price rule with w = OPT/(2K) over OPT, c = 0, must be at least 1/4; (b) the instance of the proof, whose sorties overlap a little, with the most favourable breaking of ties; without the overlap a favourable order of ties at one price reaches the optimum."""
from functools import lru_cache
import sys
import numpy as np


def solve(q, S, K, T, w=None, ties=None):
    """S: list of sorties, each a list of (probability, bit mask of cells seen, lost); perfect detection. w None: optimum, else the price rule (ties: lowest index, or with ties = max the best choice in every state)"""
    mass = lambda A: sum(x for i, x in enumerate(q) if A >> i & 1)

    @lru_cache(None)
    def V(A, k, n):
        if k == 0 or n == 0:
            return 0.
        def val(s):
            return sum(p * (mass(A | B) - mass(A) + V(A | B, k - l, n - 1)) for p, B, l in s)
        if w is None:
            return max([V(A, k, n - 1)] + [val(s) for s in S])
        sc = [sum(p * (mass(A | B) - mass(A) - w * l) for p, B, l in s) for s in S]
        if ties:
            top = max(max(sc), 0.)
            return ties([val(s) for s, x in zip(S, sc) if x > top - 1e-12] + ([V(A, k, n - 1)] if top < 1e-12 else []))
        j = int(np.argmax(np.round(sc, 12)))
        return val(S[j]) if sc[j] > 0 else V(A, k, n - 1)
    return V(0, K, T)


if __name__ == '__main__':
    g = np.random.default_rng(5)
    out = []
    for _ in range(int(sys.argv[1]) if len(sys.argv) > 1 else 3000):
        c, m, T = int(g.integers(3, 7)), int(g.integers(2, 6)), int(g.integers(1, 7))
        K = int(g.integers(1, T + 1))
        q = g.dirichlet(np.full(c, .4))
        S = []
        for _ in range(m):
            l = float(g.choice([g.uniform(0, .1), g.uniform(0, 1), 1.]))
            S.append([(1 - l, int(g.integers(0, 2 ** c)), 0), (l, int(g.integers(0, 2 ** c)), 1)])
        o = solve(q, S, K, T)
        if o > 1e-9:
            out.append(solve(q, S, K, T, o / (2 * K)) / o)
    print('a: instances', len(out), 'smallest share %.3f' % min(out))
    for K, T in ((1, 2), (1, 4), (1, 6), (2, 4), (2, 5), (3, 5)):
        for d in (0., 1e-3 / T):                     # gamma = 1; every pair of a risky and a safe sortie shares a cell of mass d
            q = [1. - T * d] * K + [K / T - K * d] * T + [d] * (K * T)
            S = [[(1., 1 << i | sum(1 << K + T + i * T + j for j in range(T)), 1)] for i in range(K)]
            S += [[(1., 1 << K + j | sum(1 << K + T + i * T + j for i in range(K)), 0)] for j in range(T)]
            o, W = solve(tuple(q), S, K, T), sorted({*np.linspace(0, 1.2, 25), 1 - K / T})
            hi = max(solve(q, S, K, T, w, max) for w in W) / o
            print(f'b: K={K} T={T} overlap {d:.1e}: best constant {hi:.4f} with the best ties, bound {1 / (2 - K / T):.4f}')
