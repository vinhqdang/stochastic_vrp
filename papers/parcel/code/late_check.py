"""Numerical check of the late-selection proposition on random instances (exact enumeration)."""
import itertools
import random

random.seed(0)
for _ in range(3000):                      # (b) bill of the growing context against private selection
    n, F, g = random.randint(1, 6), range(8), random.randint(0, 10) / 10
    c = [random.randint(1, 9) for _ in F]
    C = lambda s: sum(c[i] for i in s)
    U, grow, private, left, right = set(), 0, 0, 0, 0
    for _ in range(n):
        S = set(random.sample(F, random.randint(0, 4)))
        grow += C(S - U) + g * C(U)
        private += C(S)
        left += g * C(U)
        right += C(S & U)
        U |= S
    assert abs((grow - private) - (left - right)) < 1e-9
for _ in range(1000):                      # (a) joint law of prior information I, answers X and need J
    nI, nX, N = random.randint(1, 3), random.randint(1, 4), random.randint(2, 5)
    w = {k: random.random() for k in itertools.product(range(nI), range(nX), range(N))}
    m = random.randint(1, N)
    P = lambda i, f: sum(w[i, x, f] for x in range(nX))
    fixed = sum(max(sum(P(i, f) for f in M) for M in itertools.combinations(range(N), m)) for i in range(nI))
    bound = sum(sum(sorted((P(i, f) for f in range(N)), reverse=True)[:m]) for i in range(nI))
    late = sum(max(w[i, x, f] for f in range(N)) for i in range(nI) for x in range(nX))
    best1 = sum(max(P(i, f) for f in range(N)) for i in range(nI))
    assert abs(fixed - bound) < 1e-9 and late >= best1 - 1e-9
print("late-selection proposition: all checks passed")
