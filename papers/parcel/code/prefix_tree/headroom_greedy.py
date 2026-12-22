"""Larger teams, greedy hierarchies. Every method picks its best of several trees; each tree is scored exactly for that method."""
import random,sys
random.seed(int(sys.argv[1]))
pc=int.bit_count
def score(T,D,g,pad):
    def f(v,d):
        S,ch=v
        x=S&d
        if not x:return 0
        o=1+(pc(S)-1)*g if (pad or x==S) else 1e18
        if ch:o=min(o,f(ch[0],d)+f(ch[1],d))
        return o
    return sum(f(T,d) for d in D)
def agg(n,D,sim):
    C=[(1<<i,None) for i in range(n)]
    while len(C)>1:
        b=max(((sim(C[i][0],C[j][0]),random.random(),i,j) for i in range(len(C)) for j in range(i)))
        i,j=b[2],b[3];m=(C[i][0]|C[j][0],(C[i],C[j]));C=[c for k,c in enumerate(C) if k not in(i,j)]+[m]
    return C[0]
def exact_sim(D):   # published greedy: common intersection
    return lambda a,b:sum((d&(a|b))==(a|b) for d in D)
def pad_sim(D,g):   # saving from allowing the merged node, padding included
    def c(S,d):
        x=pc(S&d);return min(x,1+(pc(S)-1)*g) if x else 0
    return lambda a,b:sum(c(a,d)+c(b,d)-min(c(a,d)+c(b,d),1+(pc(a|b)-1)*g) for d in D if d&(a|b))/(pc(a)*pc(b))**.5
def run(n,k,hi,lo,g,N):
    D=[sum(1<<i for i in range(n) if random.random()<(hi if i%k==q%k else lo)) for q in range(N)]
    D=[d for d in D if d];P=[agg(n,D,exact_sim(D)),agg(n,D,pad_sim(D,g))]
    dst=1+(n-1)*g
    trie=min(score(t,D,g,False) for t in P);pad=min(score(t,D,g,True) for t in P)
    return trie,sum(min(pc(d),dst) for d in D),pad,score(P[0],D,g,True)
for n,k in((6,2),(12,3),(24,4),(36,6)):
    for g in(.1,.25):
        for hi,lo in((1,0),(.85,.05),(.7,.1),(.5,.5)):
            s=[sum(x) for x in zip(*[run(n,k,hi,lo,g,30) for _ in range(5)])];b=min(s[:2])
            print(f"n={n} topics={k} price={g} need in/out={hi}/{lo}: trie {s[0]:.0f} hybrid {s[1]:.0f} padded {s[2]:.0f} saves {1-s[2]/b:.1%} | published tree + padding saves {1-s[3]/b:.1%}",flush=True)
