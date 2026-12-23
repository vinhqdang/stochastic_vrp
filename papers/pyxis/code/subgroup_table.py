"""python3 subgroup_table.py ANALYSIS.txt : ../tables/subgroups.tex from the output of analyse_r1.py synth"""
import re
import sys
t = open(sys.argv[1]).read().split('== Predeclared subgroups')[1].split('== All pool')[0]
d = {}
for c, g, n, a, lo, hi, r in re.findall(r'c=(\S+) (\S+)\s+n=(\d+) abs (\S+) pp \[(\S+), (\S+)\]\s+rel (\S+)%', t):
    d.setdefault(g, [n]).append((a, lo, hi, r))
f = lambda x: '$' + x + '$'
o = open('../tables/subgroups.tex', 'w'); last = None
for g, (n, *v) in d.items():
    k = g[0]
    name = g.replace('shape=', '').capitalize() if 'shape' in g else ('Hazard spread above median' if g[:2] == 'a>' else 'Hazard spread below median' if k == 'a' else 'Hazard and prior: $r=' + g[2:].lstrip('+') + '$' if k == 'r' and '=' in g else f'${g}$')
    if last and k != last:
        o.write('\\addlinespace\n')
    o.write(' & '.join([name, n] + [f'{f(a)} [{f(lo)}, {f(hi)}] & {f(r)}' for a, lo, hi, r in v]) + '\\\\\n'); last = k
