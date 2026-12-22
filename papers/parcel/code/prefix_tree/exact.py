"""n=6 agents: all 945 hierarchies, so both optima are exact"""
import sys;sys.argv=[sys.argv[0]]+sys.argv[1:]+['0'];A=sys.argv
src=open('teams.py').read().split("A=[one(s)")[0];exec(src)
import itertools,functools
@functools.lru_cache(None)
def T(S):
    if pc(S)==1:return ((S,None),)
    o=[];a=(S-1)&S
    while a:
        if a>S^a:o+=[(S,(x,y)) for x in T(a) for y in T(S^a)]
        a=(a-1)&S
    return tuple(o)
tr=T((1<<n)-1);Z=[]
for seed in range(12):
    rng=random.Random(seed);t=team(rng);d={}
    for i,r in enumerate(t):
        for x in R[r]:d[x]=d.get(x,0)|1<<i
    D={}
    for x,s in d.items():D[s]=D.get(s,0)+w[x]
    D=list(D.items());g=.1
    Z.append((min(score(q,D,g,False)[0] for q in tr),sum(c*min(pc(s),1+(n-1)*g) for s,c in D),min(score(q,D,g,True)[0] for q in tr),one(seed)[g][2]))
s=[sum(x) for x in zip(*Z)];b=min(s[0],s[1]);print(name,n,k,len(tr),f"optimal padded saves {1-s[2]/b:.1%}; greedy padded {1-s[3]/b:.1%} vs optimal exact tree / one prefix")
