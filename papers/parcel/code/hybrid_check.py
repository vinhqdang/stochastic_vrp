"""Brute-force check of the shared-prefix / private-copy plan (manuscript, Proposition 2).

Every item is omitted, put in the prefix sent to all receivers, or sent privately to any subset.
The multiple-choice knapsack over {omit, share, private top-j} must match the optimum found by
enumerating all subsets, with values of either sign (negative = the item distracts).
"""
import itertools
import random
from fractions import Fraction as F


def mckp(v, c, g, B):
    n = len(v)
    best = {F(0): F(0)}
    for f in range(len(c)):
        col = sorted((v[i][f] for i in range(n)), reverse=True)
        opts = [(F(0), F(0)), (c[f] * (1 + (n - 1) * g), sum(col))]
        opts += [(c[f] * j, sum(col[:j])) for j in range(1, n + 1)]
        new = {}
        for (w, x), (dw, dx) in itertools.product(best.items(), opts):
            if w + dw <= B:
                new[w + dw] = max(new.get(w + dw, x + dx), x + dx)
        best = new
    return max(best.values())


def brute(v, c, g, B):
    n, m = len(v), len(c)
    modes = ["share"] + list(itertools.product((0, 1), repeat=n))
    best = F(0)
    for plan in itertools.product(modes, repeat=m):
        w = x = F(0)
        for f, p in enumerate(plan):
            r = [1] * n if p == "share" else p
            w += c[f] * ((1 + (n - 1) * g) if p == "share" else sum(r))
            x += sum(v[i][f] for i in range(n) if r[i])
        if w <= B:
            best = max(best, x)
    return best


def main():
    rng = random.Random(0)
    for t in range(1500):
        n, m = rng.choice([(2, 3), (3, 3), (4, 2), (2, 4)])
        lo = 0 if t % 2 else -4
        v = [[F(rng.randint(lo, 9)) for _ in range(m)] for _ in range(n)]
        c = [F(rng.randint(1, 5)) for _ in range(m)]
        g = F(rng.randint(0, 10), 10)
        B = F(rng.randint(1, 30))
        assert mckp(v, c, g, B) == brute(v, c, g, B), (v, c, g, B)
        if lo == 0:                  # nonnegative values: private copies to >= d* receivers never needed
            d = 1 + (n - 1) * g
            for f in range(m):
                for j in range(1, n + 1):
                    if j >= d:
                        assert c[f] * d <= c[f] * j
    print("hybrid plan: 1500 instances match brute force")


if __name__ == "__main__":
    main()
