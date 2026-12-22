"""real need sets. usage: teams.py CORPUS N K KIND -> one line per price"""
import json,random,sys
name,n,k,kind=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),sys.argv[4];X=json.load(open(name+'.json'));w=X['w'];pc=int.bit_count
R=[r[:k] for r in X['R']];ok=[i for i,r in enumerate(R) if len(r)>=min(k,4)]
def team(rng):
    if kind=='random':return rng.sample(ok,n)
    s=rng.choice(ok);a=set(X['R'][s]);c=sorted(ok,key=lambda i:(-len(a&set(X['R'][i])),rng.random()));return c[:n]     # same subject: overlap with a seed query in the top 30
def score(T,D,g,pad):
    ex=[0]
    def f(v,d):
        S,ch=v;x=S&d
        if not x:return 0,0
        o=(1+(pc(S)-1)*g,pc(S)-pc(x)) if (pad or x==S) else (1e18,0)
        if ch:
            a,b=f(ch[0],d),f(ch[1],d);t=(a[0]+b[0],a[1]+b[1])
            if t<o:o=t
        return o
    t=e=0
    for d,c in D:
        a,b=f(T,d);t+=c*a;e+=c*b
    return t,e
def agg(n,sim):
    C={i:(1<<i,None) for i in range(n)};V={(i,j):sim(1<<i,1<<j) for i in range(n) for j in range(i)};nx=n
    while len(C)>1:
        i,j=max(V,key=V.get);A,B=C.pop(i),C.pop(j);V={q:v for q,v in V.items() if i not in q and j not in q}
        m=A[0]|B[0]
        for h in C:V[nx,h]=sim(m,C[h][0])
        C[nx]=(m,(A,B));nx+=1
    return next(iter(C.values()))
def one(seed):
    rng=random.Random(seed);t=team(rng);d={}
    for i,r in enumerate(t):
        for x in R[r]:d[x]=d.get(x,0)|1<<i
    D=[(s,w[x]) for x,s in d.items()];D2=[z for z in D if pc(z[0])>1];o={}
    ex=agg(n,lambda a,b:sum(c for s,c in D2 if s&(a|b)==(a|b)))
    for g in(.1,.25):
        def c1(S,s):
            x=pc(S&s);return min(x,1+(pc(S)-1)*g) if x else 0
        def sim(a,b):
            v=0;u=1+(pc(a|b)-1)*g
            for s,c in D2:
                if s&a and s&b:
                    y=c1(a,s)+c1(b,s)
                    if y>u:v+=c*(y-u)
            return v/(pc(a)*pc(b))**.5
        P=[ex,agg(n,sim)];dst=1+(n-1)*g
        trie=score(ex,D,g,False)[0];pad,e=min(score(T,D,g,True) for T in P);hyb=sum(c*min(pc(s),dst) for s,c in D);pr=sum(c*pc(s) for s,c in D)
        o[g]=(trie,hyb,pad,pr,e)
    return o
A=[one(s) for s in range(int(sys.argv[5]))]
for g in(.1,.25):
    z=[a[g] for a in A];s=[sum(x) for x in zip(*z)];r=lambda zz:1-sum(x[2] for x in zz)/min(sum(x[0] for x in zz),sum(x[1] for x in zz))
    b=sorted(r(random.choices(z,k=len(z))) for _ in range(500))
    print(f"{name:8s} n={n} k={k} {kind:6s} price={g}: trie {s[0]/s[3]:.3f} one-prefix {s[1]/s[3]:.3f} padded {s[2]/s[3]:.3f} of private | saves {r(z):.1%} [{b[12]:.1%},{b[487]:.1%}] extra text {s[4]/s[3]:.0%}",flush=True)
