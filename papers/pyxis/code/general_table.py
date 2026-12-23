"""python general_table.py : ../tables/general.tex (c = 0) and ../tables/general_cost.tex (c = 0.05) from small_general.tex, with names for the dependence"""
N = dict(less='Less', more='More', none='Same')
for cost, name in (('0', 'general'), ('0.05', 'general_cost')):
    last = None
    with open(f'../tables/{name}.tex', 'w') as o:
        for l in open('../tables/small_general.tex'):
            a = [x.strip() for x in l.rstrip().rstrip('\\').split('&')]
            if a[3] != cost:
                continue
            if last and a[0] != last:
                o.write('\\addlinespace\n')
            o.write(' & '.join([N[a[0]] if a[0] != last else '', a[1], a[2]] + a[4:]) + '\\\\\n')
            last = a[0]
