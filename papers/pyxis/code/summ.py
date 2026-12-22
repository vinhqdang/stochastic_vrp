import sys,json,collections as c,numpy as np
R=c.defaultdict(dict)
for p in sys.argv[1:]:
    for l in open(p):r=json.loads(l);R[r['tag'],r['K'],r['T']].setdefault(r['m'],{})[r['i'],r['fo']]=r
for s,d in sorted(R.items()):
    ks=sorted(set.intersection(*[set(v) for v in d.values()]));print(s,'missions',len(ks));J=c.defaultdict(list);[J[k[0]].append(j) for j,k in enumerate(ks)];b=np.array([d['price'][k]['F'] for k in ks])
    for m,v in sorted(d.items(),key=lambda x:-np.mean([x[1][k]['F'] for k in ks])):
        a=np.array([[v[k][z] for z in('F','hit','lost','sec')] for k in ks]);e=b-a[:,0];M=a[:,0].mean();u=sorted({k[0] for k in ks});g=np.array([np.mean([e[j] for j in J[x]]) for x in u]);h=1.96*g.std(ddof=1)/len(g)**.5
        print(f"  {m:14s} F {M:.4f} hit {a[:,1].mean():.3f} lost {a[:,2].mean():.2f} sec {a[:,3].mean():.2f} | price ahead {100*e.mean()/M:+.1f}% [{100*(e.mean()-h)/M:+.1f}, {100*(e.mean()+h)/M:+.1f}]")
