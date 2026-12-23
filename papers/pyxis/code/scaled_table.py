"""python3 scaled_table.py R1DIR : conditional table against constant prices scaled to each mission (SPEC_R1.md, section E) -> ../tables/scaled.tex. Rule and kappa are chosen on the tuning missions (synthetic) or per setting on the other half of the years (Yosemite)."""
import glob
import json
import os
import sys
import numpy as np
from instances import INC

FAM = [('Constant price, one number', ('const',)), ('Scaled by the value, $\\kappa Z/K$', ('constz', 'constzc')), ('Scaled by the price at launch', ('launch0', 'launch2'))]
R = sys.argv[1]
s = lambda x, n: f'{x:+.{n}f}'.replace('-', '$-$').replace('+', '$+$')


def load(d, key):
    A = {}
    for f in glob.glob(f'{R}/{d}/*.jsonl'):
        for l in open(f):
            r = json.loads(l)
            if r['m'].split('@')[0] in ('tcond', 'const', 'constz', 'constzc', 'launch0', 'launch2'):
                A.setdefault(key(r), {}).setdefault(r['m'], {}).setdefault(r['i'], []).append((r['F'], r['lw'], r['K'], r['T']))
    return A


def arr(d, ids):
    return {m: np.array([np.mean(v[i], 0) for i in ids]) for m, v in d.items() if all(i in v for i in ids)}


def stat(ref, y):
    d = 100 * (ref - y)
    g = np.random.default_rng(1).integers(0, len(d), (5000, len(d)))
    lo, hi = np.percentile(d[g].mean(1), [2.5, 97.5])
    c = f'{s(d.mean(), 2)} [{s(lo, 2)}, {s(hi, 2)}]'
    return ('\\textbf{%s}' % c if lo > 0 else '\\underline{%s}' % c if hi < 0 else c) + f' & {s(d.mean() / y.mean(), 1)}'


net = lambda X, m, c: X[m][:, 0] - c * X[m][:, 1]
A, B = load('tune', lambda r: 0)[0], load('test', lambda r: 0)[0]
ia, ib = sorted(A['tcond@0']), sorted(B['tcond@0'])
A, B = arr(A, ia), arr(B, ib)
print('synthetic', len(ia), len(ib), {f: sorted(m for m in B if m.split('@')[0] in fs) for f, fs in FAM})
P = load('pool', lambda r: (r['tag'], r['K'], r['T']))
ip = sorted(set.intersection(*[set(v) for d in P.values() for v in d.values()]))
P = {k: arr(d, ip) for k, d in P.items()}
par = np.array([int(INC[i][0]) % 2 for i in ip])
print('yosemite', len(ip), 'settings', len(P))
with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), '../tables/scaled.tex'), 'w') as o:
    for title, cell in (('Synthetic, one parameter for all missions', lambda X: np.zeros(len(X))), ('Synthetic, by fleet and horizon class', lambda X: X[:, 2] * 100 + (X[:, 3] > 8)), ('Yosemite incidents, tuned for each setting', None)):
        o.write('\\multicolumn{5}{@{}l}{\\emph{%s}}\\\\\n' % title)
        for f, fs in FAM:
            out = []
            for c in (0, .02):
                pick = []
                if cell:
                    za, zb, y = cell(A['tcond@0']), cell(B['tcond@0']), np.zeros(len(ib))
                    for z in np.unique(zb):
                        b = max((m for m in A if m.split('@')[0] in fs), key=lambda m: net(A, m, c)[za == z].mean())
                        pick.append(b)
                        y[zb == z] = net(B, b, c)[zb == z]
                    ref = net(B, f'tcond@{c:g}', c)
                else:
                    y, ref = np.zeros(len(ip)), np.zeros(len(ip))
                    for X in P.values():
                        ref += net(X, f'tcond@{c:g}', c) / len(P)
                        for h in (0, 1):
                            b = max((m for m in X if m.split('@')[0] in fs), key=lambda m: net(X, m, c)[par != h].mean())
                            pick.append(b)
                            y[par == h] += net(X, b, c)[par == h] / len(P)
                out.append(stat(ref, y))
                print(title, '|', f, c, out[-1], sorted(set(pick)))
            o.write(f'{f} & ' + ' & '.join(out) + '\\\\\n')
        o.write('\\addlinespace\n')
