"""python3 abs_table.py DIR.. : absolute differences of the main comparison in percentage points, paired bootstrap over incidents -> ../tables/absolute.tex (same directories and same tuning as analyse.py)"""
import os
import sys
import numpy as np
from analyse import CS, NAME, PUB, TAB, TAG, load, net, ours, tuned
D = load(sys.argv[1:])
S = [(t, K, T) for t in TAG for T in (6, 12) for K in (1, 2, 4) if (t, K, T) in D]
ids = sorted(set.intersection(*[set(D[s][0]) for s in S]))
g = np.random.default_rng(1).integers(0, len(ids), (5000, len(ids)))
f1 = lambda x: f'{x:+.2f}'.replace('-', '$-$').replace('+', '$+$')
print('settings', len(S), 'incidents', len(ids))
with open(os.path.join(TAB, 'absolute.tex'), 'w') as o:
    for f in PUB + ['const', 'state']:
        cells = []
        for co in CS:
            d = []
            for s in S:
                I, X = D[s]
                d.append(net(ours(X, co) - tuned(I, X, f, co)[0], co)[[I.index(i) for i in ids]])
            d = 100 * np.mean(d, 0)
            lo, hi = np.percentile(d[g].mean(1), [2.5, 97.5])
            cells.append(f'{f1(d.mean())} [{f1(lo)}, {f1(hi)}]')
            print(f, co, f'{d.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]')
        o.write(NAME[f] + ' & ' + ' & '.join(cells) + '\\\\\n')
