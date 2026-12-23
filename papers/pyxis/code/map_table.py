"""python3 map_table.py MAINDIR.. SENS4DIR : known against wrong hazard map on the same incidents, hazard fields, random numbers and parameter grids (uneven hazard, T=12) -> ../tables/map.tex;
then random keys with ten times the search budget against the same parameters with the normal budget (printed only). Tuning as in analyse.py, separately for the known and the wrong map."""
import sys
from analyse import *
D = load(sys.argv[1:])
F = ['rkopen', 'rkey', 'surv', 'level', 'reserve', 'const', 'state']
KS = (1, 2, 4)
with open(TAB + '/map.tex', 'w') as o:
    for co in (0, .02):
        for t, n in (('uneven', 'Known'), ('flat', 'Wrong')):
            S = [(t, K, 12) for K in KS]
            for s in S:
                ids, X = D[s]
                p = ours(X, co)
                r = [boot(net(p, co), net(tuned(ids, X, f, co)[0], co), ids) for f in F]
                print(co, s, len(ids), 'F %.4f lw %.2f' % tuple(p[:, [0, 3]].mean(0)), *(f'| {f} {b[0]:+.1f} [{b[1]:.1f},{b[2]:.1f}] {"/".join(tuned(ids, X, f, co)[1])}' for f, b in zip(F, r)))
                o.write(f'{n if s[1] == 1 else ""} & {co:g} & {s[1]} & {net(p, co).mean():.3f} & {p[:, 3].mean():.2f} & ' + ' & '.join(star(b) for b in r) + '\\\\\n')
            r = [pooled(D, S, f, co) for f in F]
            print('  pooled', co, t, *(f'| {f} {b[0]:+.1f} [{b[1]:.1f},{b[2]:.1f}]' for f, b in zip(F, r)))
            o.write(f' & {co:g} & all & & & ' + ' & '.join(star(b) for b in r) + '\\\\\n\\addlinespace\n')
print('what the wrong map costs each method, % of its own value with the known map')
for co in (0, .02):
    for f in ['price'] + F:
        v = [np.mean([net(ours(D[t, K, 12][1], co) if f == 'price' else tuned(*D[t, K, 12], f, co)[0], co) for K in KS], 0) for t in ('uneven', 'flat')]
        print(f'  {co:g} {f:8s} %+.1f [%.1f,%.1f]' % boot(v[1], v[0], D['uneven', 1, 12][0]))
if all(('budget', K, 12) in D for K in KS):
    print('ten times the budget')
    for co in (0, .02):
        for x, y in (('rkeyx', 'rkeyp'), ('rkopenx', 'rkopenp')):
            A, B, P, sec = [], [], [], []
            for K in KS:
                ids, X = D['budget', K, 12]
                I, Y = D['uneven', K, 12]
                ix = [I.index(i) for i in ids]
                ms = sorted(m.split('@')[1] for m in X if m.split('@')[0] == x)
                for a in ms:
                    print(f'  {co:g} K={K} {x}@{a} over {y}@{a} n={len(ids)} %+.1f [%.1f,%.1f]' % boot(net(X[f'{x}@{a}'], co), net(Y[f'{y}@{a}'][ix], co), ids), 'price over it %+.1f [%.1f,%.1f]' % boot(net(ours(Y, co)[ix], co), net(X[f'{x}@{a}'], co), ids))
                # tuned over the common parameter values, chosen on the other half of the years
                sub = lambda Z, pre, sel: {m: Z[m][sel] for m in (f'{pre}@{a}' for a in ms)}
                n = {k: v for k, v in sub(X, x, slice(None)).items()}
                q = {k: v for k, v in sub(Y, y, ix).items()}
                fx = lambda d, name: tuned(ids, {name + '@' + k.split('@')[1]: v for k, v in d.items()}, name, co)[0]
                A.append(net(fx(n, x), co)); B.append(net(fx(q, 'zz'), co)); P.append(net(ours(Y, co)[ix], co))
                sec.append((np.mean([v[:, 4].mean() for v in n.values()]), np.mean([v[:, 4].mean() for v in q.values()])))
            k = min(map(len, A))
            if len({len(a) for a in A}) == 1:
                A, B, P = (np.mean(v, 0) for v in (A, B, P))
                print(f'{co:g} {x} pooled, tuned: more budget %+.1f [%.1f,%.1f]' % boot(A, B, ids), 'price over it %+.1f [%.1f,%.1f]' % boot(P, A, ids), 'price over normal %+.1f [%.1f,%.1f]' % boot(P, B, ids), 'seconds', np.round(np.mean(sec, 0), 2))
