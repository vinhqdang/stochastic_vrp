"""python3 skip_check.py MAINDIR R2DIR : fleet pricing with and without the comparison with an unused slot (SPEC_R1.md, section F), mean over the 24 settings, bootstrap over incidents"""
import glob
import json
import sys
import numpy as np

D = {}
for d in (sys.argv[1], sys.argv[2] + '/skip'):
    for f in glob.glob(d + '/*.jsonl'):
        for l in open(f):
            r = json.loads(l)
            if r['m'] in ('price', 'pricec@0.02', 'prices@0', 'prices@0.02'):
                D.setdefault(r['m'], {})[r['tag'], r['K'], r['T'], r['i']] = (r['F'], r['lw'])
for a, b, c in (('price', 'prices@0', 0), ('pricec@0.02', 'prices@0.02', .02)):
    ks = sorted(set(D[a]) & set(D[b]))
    sets, ids = sorted({k[:3] for k in ks}), sorted({k[3] for k in ks})
    v = {m: np.array([[D[m][*z, i][0] - c * D[m][*z, i][1] for z in sets] for i in ids]) for m in (a, b)}
    ch = np.mean([D[a][k] != D[b][k] for k in ks])
    d = 100 * (v[b] - v[a])
    g = np.random.default_rng(1).integers(0, len(ids), (5000, len(ids)))
    lo, hi = np.percentile(d.mean(1)[g].mean(1), [2.5, 97.5])
    print(f'c={c}: {len(sets)} settings, {len(ids)} incidents; missions changed {100 * ch:.1f}%; with skipping minus without {d.mean():+.3f} [{lo:+.3f}, {hi:+.3f}] points, {100 * (v[b].mean() / v[a].mean() - 1):+.2f}%; settings from {d.mean(0).min():+.2f} to {d.mean(0).max():+.2f}')
