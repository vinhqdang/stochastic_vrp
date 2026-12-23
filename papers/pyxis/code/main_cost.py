"""python3 main_cost.py DIR.. : per-setting comparison at c = 0.02 (net value), same directories, tuning and bootstrap as analyse.py -> ../tables/main_cost.tex"""
import sys
from analyse import *
D = load(sys.argv[1:])
co = .02
with open(TAB + '/main_cost.tex', 'w') as o:
    n = [0, 0]
    for t in TAG:
        first = True
        for T in (6, 12):
            for K in (1, 2, 4):
                ids, X = D[t, K, T]
                p = ours(X, co)
                r = [boot(net(p, co), net(tuned(ids, X, f, co)[0], co), ids) for f in PUB]
                n[0] += sum(b[1] > 0 for b in r)
                n[1] += sum(b[2] < 0 for b in r)
                o.write(f'{TN[t] if first else ""} & {T} & {K} & {net(p, co).mean():.3f} & {p[:, 3].mean():.2f} & ' + ' & '.join(star(b) for b in r) + '\\\\\n')
                first = False
        o.write('\\addlinespace\n')
print('intervals above zero, below zero:', n)
