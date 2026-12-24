"""python3 wide_table.py R1DIR R2DIR : lead of the conditional table with the usual and with the wide candidates on the same 300 synthetic test missions, parameters tuned separately (SPEC_R1.md, section F) -> ../tables/wide.tex"""
import glob
import json
import os
import sys
import numpy as np

FAM = [('Risk level', ('cap',)), ('Risk level $k/n$', ('kn',)), ('Constant price', ('const',)), ('Scaled by the value', ('constz', 'constzc')), ('Scaled by the price at launch', ('launch0', 'launch2'))]
s = lambda x, n: f'{x:+.{n}f}'.replace('-', '$-$').replace('+', '$+$')


def load(d, last):
    A = {}
    for f in glob.glob(d + '/*.jsonl'):
        for l in open(f):
            r = json.loads(l)
            if r['i'] < last and r['m'].split('@')[0] in ('tcond', *(m for _, fs in FAM for m in fs)):
                A.setdefault(r['m'], {}).setdefault(r['i'], []).append((r['F'], r['lw']))
    ids = sorted(A['tcond@0'])
    assert all(sorted(v) == ids for v in A.values()), 'incomplete'
    return ids, {m: np.array([np.mean(v[i], 0) for i in ids]) for m, v in A.items()}


net = lambda X, c: X[:, 0] - c * X[:, 1]
R1, R2 = sys.argv[1:3]
out, ref = {f: [] for f, _ in FAM}, {}
for name, tu, te in (('usual', R1 + '/tune', R1 + '/test'), ('wide', R2 + '/wtune', R2 + '/wtest')):
    ia, A = load(tu, 10 ** 9)
    ib, B = load(te, 10300)
    print(name, len(ia), len(ib))
    for c in (0, .02):
        x = ref[name, c] = net(B[f'tcond@{c:g}'], c)
        print(f'  c={c}: conditional table {100 * x.mean():.2f} points, lost {B[f"tcond@{c:g}"][:, 1].mean():.2f}')
        g = np.random.default_rng(1).integers(0, len(ib), (5000, len(ib)))
        for f, fs in FAM:
            b = max((m for m in A if m.split('@')[0] in fs), key=lambda m: net(A[m], c).mean())
            y = net(B[b], c)
            d = 100 * (x - y)
            lo, hi = np.percentile(d[g].mean(1), [2.5, 97.5])
            t = f'{s(d.mean(), 2)} [{s(lo, 2)}, {s(hi, 2)}]'
            t = '\\textbf{%s}' % t if lo > 0 else '\\underline{%s}' % t if hi < 0 else t
            out[f].append(f'{t} & {s(d.mean() / y.mean(), 1)}')
            print('   ', f, b, out[f][-1])
for c in (0, .02):
    d = 100 * (ref['wide', c] - ref['usual', c])
    lo, hi = np.percentile(d[g].mean(1), [2.5, 97.5])
    print(f'conditional table, wide minus usual, c={c}: {d.mean():+.2f} [{lo:+.2f}, {hi:+.2f}] points')
with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), '../tables/wide.tex'), 'w') as o:
    for h, a in (('Usual candidates', 0), ('Wider set', 2)):
        o.write('\\addlinespace\n' * (a > 0) + f'\\emph{{{h}}}\\\\\n')
        for f, _ in FAM:
            o.write(f'{f} & ' + ' & '.join(out[f][a:a + 2]) + '\\\\\n')
