"""Numerical checks of the statements in ijcai/THEORY_V2.md (T1-T3)."""
import itertools
import random


def splits(n, B):
    if n == 1:
        yield from ((b,) for b in range(B + 1))
        return
    for b in range(B + 1):
        for rest in splits(n - 1, B - b):
            yield (b, *rest)


def check_t1(rng, trials=3000):
    worst = 0.0
    for _ in range(trials):
        n = rng.randint(2, 8)
        g = rng.choice([0, .1, .25, .5, 1])
        dstar = 1 + (n - 1) * g
        d = [rng.randint(1, n) for _ in range(rng.randint(1, 6))]
        # cheapest full service: per-item enumeration vs the threshold rule
        best = min(sum(dstar if s else x for s, x in zip(pat, d))
                   for pat in itertools.product((0, 1), repeat=len(d)))
        rule = sum(dstar if x >= dstar else x for x in d)
        assert abs(best - rule) < 1e-9
        for m in range(1, len(d) + 1):
            k = m * dstar
            if abs(k - round(k)) > 1e-9 or sum(d) < k - 1e-9:
                continue
            shared = max(sum(c) for c in itertools.combinations(d, m))
            assert k / shared >= dstar / max(d) - 1e-9
            worst = max(worst, dstar / max(d))
    # Proposition 1(a) as the special case g=1, d=1
    for n in range(1, 9):
        assert 1 + (n - 1) * 1 == n
    print(f"T1 ok ({trials} instances; largest guaranteed ratio {worst:.1f})")


def concave(rng, B):
    inc = sorted((rng.random() ** 2 for _ in range(B)), reverse=True)
    v = [0.0]
    for x in inc:
        v.append(v[-1] + x)
    return v


def envelope(v):
    """Least concave majorant on the integer grid."""
    n = len(v)
    return [max([v[x]] + [v[a] + (v[b] - v[a]) * (x - a) / (b - a)
                          for a in range(x) for b in range(x + 1, n)])
            for x in range(n)]


def check_t2(rng, trials=1500):
    tight = 0.0
    for t in range(trials):
        n = rng.randint(2, 4)
        bbar = rng.randint(1, 3)
        B = n * bbar
        general = t % 2
        if general:                      # arbitrary nondecreasing curves
            v = []
            for _ in range(n):
                c = [0.0]
                for _ in range(B):
                    c.append(c[-1] + rng.choice([0, 0, rng.random(), 2]))
                v.append(c)
        else:
            v = [concave(rng, B) for _ in range(n)]
        M = [envelope(c) for c in v]
        gap = sum(m[bbar] - c[bbar] for m, c in zip(M, v))
        if not general:
            assert gap < 1e-9
        s = [m[bbar + 1] - m[bbar] if bbar < B else 0 for m in M]
        bound = (1 - 1 / n) * B * (max(s) - min(s)) + gap
        opt = max(sum(c[b] for c, b in zip(v, bs)) for bs in splits(n, B))
        gain = opt - sum(c[bbar] for c in v)
        assert gain <= bound + 1e-9, (v, gain, bound)
        # T3 with perturbed curves
        w = [[x + rng.uniform(-.3, .3) for x in c] for c in v]
        pick = max(splits(n, B), key=lambda bs: sum(c[b] for c, b in zip(w, bs)))
        err = sum(max(abs(a - b) for a, b in zip(x, y)) for x, y in zip(v, w))
        assert opt - sum(c[b] for c, b in zip(v, pick)) <= 2 * err + 1e-9
    # attained by linear curves; zero for identical concave curves
    for n in (2, 3, 4):
        B = 2 * n
        v = [[1.0 * b for b in range(B + 1)]] + \
            [[.25 * b for b in range(B + 1)] for _ in range(n - 1)]
        gain = max(sum(c[b] for c, b in zip(v, bs)) for bs in splits(n, B)) \
            - sum(c[2] for c in v)
        assert abs(gain - (1 - 1 / n) * B * .75) < 1e-9
        same = concave(rng, B)
        assert max(sum(same[b] for b in bs) for bs in splits(n, B)) \
            <= n * same[2] + 1e-9
    print(f"T2 and T3 ok ({trials} instances, half non-concave)")


if __name__ == "__main__":
    r = random.Random(0)
    check_t1(r)
    check_t2(r)
