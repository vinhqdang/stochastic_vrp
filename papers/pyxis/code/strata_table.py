"""python3 strata_table.py OUT/tune OUT/test : conditional table against constant prices tuned at several levels of detail -> ../tables/strata.tex. The hindsight rows were added after the results were known; the second part, with the constants scaled to each mission (rows of r1e.sh in the same directories), after the results of scaled_table.py. Cross-validated: the rule of a group is chosen on one half of its test missions and used on the other, average of 50 random splits."""
import glob
import json
import os
import sys
import numpy as np

RAW, SCALED = ('const',), ('constz', 'constzc', 'launch0', 'launch2')


def load(d):
    A, M = {}, {}
    for f in glob.glob(d + '/*.jsonl'):
        for l in open(f):
            r = json.loads(l)
            if r['m'].split('@')[0] in RAW + SCALED + ('tcond',):
                A.setdefault(r['m'], {}).setdefault(r['i'], []).append((r['F'], r['lw']))
                M[r['i']] = (r['K'], r['T'], r['hbar'])
    I = sorted(M)
    return {m: np.array([np.mean(d[i], 0) for i in I]) for m, d in A.items() if len(d) == len(I)}, np.array([M[i] for i in I])


(U, a), (X, b) = load(sys.argv[1]), load(sys.argv[2])
print('tuning missions', len(a), 'test missions', len(b), 'constants', len([m for m in X if m[:5] != 'tcond']))
cls = lambda m: m[:, 0] * 100 + (m[:, 1] > 8)
kt = lambda m: m[:, 0] * 100 + m[:, 1]
hz = lambda m: np.searchsorted(np.quantile(b[:, 2], [1 / 3, 2 / 3]), m[:, 2])
one = lambda m: np.zeros(len(m))
g = np.random.default_rng(1).integers(0, len(b), (5000, len(b)))
s = lambda x, n: f'{x:+.{n}f}'.replace('-', '$-$').replace('+', '$+$')
all3 = lambda m: kt(m) * 10 + hz(m)
rows = [('Tuning missions, one constant', one, 0, RAW), ('Tuning missions, by fleet and horizon class (6)', cls, 0, RAW), ('Hindsight, one constant', one, 1, RAW),
        ('Hindsight, by fleet size and slots (12)', kt, 1, RAW), ('Hindsight, by hazard level (3)', hz, 1, RAW), ('Hindsight, by all three (36)', all3, 1, RAW), None,
        ('Tuning missions, one rule', one, 0, RAW + SCALED), ('Hindsight, one rule', one, 1, RAW + SCALED), ('Hindsight, by fleet size and slots (12)', kt, 1, RAW + SCALED), ('Hindsight, by all three (36)', all3, 1, RAW + SCALED),
        ('Cross-validated, by fleet size and slots (12)', kt, 2, RAW + SCALED), ('Cross-validated, by all three (36)', all3, 2, RAW + SCALED)]
rng = np.random.default_rng(2)
SPLIT = [rng.permutation(len(b)) % 2 for _ in range(50)]


def chosen(cell, hind, fam, c):
    """net value on every test mission of the constant chosen for its group"""
    v = lambda A, m: A[m][:, 0] - c * A[m][:, 1]
    names = [m for m in X if m.split('@')[0] in fam]
    B, z0, z1, y = (X if hind else U), cell(b if hind else a), cell(b), np.zeros(len(b))
    P0, P1 = np.array([v(B, m) for m in names]), np.array([v(X, m) for m in names])
    for h in SPLIT if hind == 2 else [None]:
        for z in np.unique(z1):
            for k in (0, 1) if hind == 2 else (None,):
                fit, use = (z0 == z, z1 == z) if k is None else ((z0 == z) & (h != k), (z1 == z) & (h == k))
                if use.any():
                    y[use] += P1[P0[:, fit].mean(1).argmax() if fit.any() else 0][use]
    return y / (50 if hind == 2 else 1)


with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), '../tables/strata.tex'), 'w') as o:
    o.write('\\multicolumn{5}{@{}l}{\\emph{Constant price, the same number for all missions of a group}}\\\\\n')
    for r in rows:
        if r is None:
            o.write('\\addlinespace\n\\multicolumn{5}{@{}l}{\\emph{Any constant price, also scaled to each mission}}\\\\\n')
            continue
        name, cell, hind, fam = r
        out = []
        for c in (0, .02):
            y = chosen(cell, hind, fam, c)
            d = 100 * (X[f'tcond@{c:g}'][:, 0] - c * X[f'tcond@{c:g}'][:, 1] - y)
            lo, hi = np.percentile(d[g].mean(1), [2.5, 97.5])
            out.append(f'{s(d.mean(), 2)} [{s(lo, 2)}, {s(hi, 2)}] & {s(d.mean() / y.mean(), 1)}')
        print(name, len(fam), out)
        o.write(name + ' & ' + ' & '.join(out) + '\\\\\n')
