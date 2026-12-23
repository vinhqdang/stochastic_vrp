"""python3 strata_table.py OUT/tune OUT/test : conditional table against constant prices tuned at several levels of detail -> ../tables/strata.tex. The hindsight rows were added after the results were known."""
import glob
import json
import os
import sys
import numpy as np


def load(d):
    A, M = {}, {}
    for f in glob.glob(d + '/*.jsonl'):
        for l in open(f):
            r = json.loads(l)
            if r['m'][:5] in ('const', 'tcond'):
                A.setdefault(r['m'], {}).setdefault(r['i'], []).append((r['F'], r['lw']))
                M[r['i']] = (r['K'], r['T'], r['hbar'])
    I = sorted(M)
    return {m: np.array([np.mean(d[i], 0) for i in I]) for m, d in A.items() if len(d) == len(I)}, np.array([M[i] for i in I])


(U, a), (X, b) = load(sys.argv[1]), load(sys.argv[2])
print('tuning missions', len(a), 'test missions', len(b), 'constants', sorted(m for m in X if m[0] == 'c'))
cls = lambda m: m[:, 0] * 100 + (m[:, 1] > 8)
kt = lambda m: m[:, 0] * 100 + m[:, 1]
hz = lambda m: np.searchsorted(np.quantile(b[:, 2], [1 / 3, 2 / 3]), m[:, 2])
one = lambda m: np.zeros(len(m))
g = np.random.default_rng(1).integers(0, len(b), (5000, len(b)))
s = lambda x, n: f'{x:+.{n}f}'.replace('-', '$-$').replace('+', '$+$')
rows = [('Tuning missions, one constant', one, 0), ('Tuning missions, by fleet and horizon class (6)', cls, 0), ('Hindsight, one constant', one, 1),
        ('Hindsight, by fleet size and slots (12)', kt, 1), ('Hindsight, by hazard level (3)', hz, 1), ('Hindsight, by all three (36)', lambda m: kt(m) * 10 + hz(m), 1)]
with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), '../tables/strata.tex'), 'w') as o:
    for name, cell, hind in rows:
        out = []
        for c in (0, .02):
            v = lambda A, m: A[m][:, 0] - c * A[m][:, 1]
            B, z0, z1 = (X if hind else U), cell(b if hind else a), cell(b)
            y = np.zeros(len(b))
            for z in np.unique(z1):
                best = max((m for m in X if m[0] == 'c'), key=lambda m: v(B, m)[z0 == z].mean())
                y[z1 == z] = v(X, best)[z1 == z]
            d = 100 * (v(X, f'tcond@{c:g}') - y)
            lo, hi = np.percentile(d[g].mean(1), [2.5, 97.5])
            out.append(f'{s(d.mean(), 2)} [{s(lo, 2)}, {s(hi, 2)}] & {s(d.mean() / y.mean(), 1)}')
        print(name, out)
        o.write(name + ' & ' + ' & '.join(out) + '\\\\\n')
