"""python general_table.py : ../tables/general.tex (c = 0 part of small_general.tex, with names for the dependence)"""
N=dict(less='Lost sees less',more='Lost sees more',none='Same')
o=open('../tables/general.tex','w');last=None
for l in open('../tables/small_general.tex'):
    a=[x.strip() for x in l.rstrip().rstrip('\\').split('&')]
    if a[3]!='0':continue
    if last and a[0]!=last:o.write('\\addlinespace\n')
    o.write(' & '.join([N[a[0]] if a[0]!=last else '',a[1],a[2]]+a[4:])+'\\\\\n');last=a[0]
