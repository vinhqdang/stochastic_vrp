"""Headroom without any model call. n agents, N equal documents, each with a set of agents that need it.
trie: best free-order prefix tree, exact deliveries. hybrid: one shared prefix + private. pad: best tree, extra deliveries allowed.
A tree node holding agents S bills a document 1+(|S|-1)g. All exact (n<=7)."""
import random,functools,sys
random.seed(0)
def solve(n,D,g):
    full=(1<<n)-1;pc=[bin(i).count('1') for i in range(1<<n)];cost=lambda S:1+(pc[S]-1)*g
    # exact trie: an item pays at every maximal tree node wholly inside its need set
    def best(pad):
        # search over all binary hierarchies: returns min cost; per-item cost vectors are not separable, so use local search + restarts
        def val(T):
            t=0
            for d in D:
                def f(v):
                    S,ch=v
                    if not S&d:return 0
                    o=float('inf')
                    if (S&d)==S or pad:o=cost(S)
                    if ch:o=min(o,f(ch[0])+f(ch[1]))
                    return o
                t+=f(T)
            return t
        def rnd(S):
            b=[i for i in range(n) if S>>i&1]
            if len(b)==1:return (S,None)
            while True:
                A=sum(1<<i for i in b if random.random()<.5)
                if A and A!=S:break
            return (S,(rnd(A),rnd(S^A)))
        return val,rnd
    @functools.lru_cache(None)
    def T(S):
        if pc[S]==1:return ((S,None),)
        o=[];A=(S-1)&S
        while A:
            if A>S^A:o+=[(S,(a,b)) for a in T(A) for b in T(S^A)]
            A=(A-1)&S
        return tuple(o)
    vt,_=best(False);vp,_=best(True);tr=T(full)
    dst=1+(n-1)*g
    return min(map(vt,tr)),min(map(vp,tr)),sum(min(pc[d],dst) for d in D),sum(pc[d] for d in D),len({i for i in range(len(D)) if D[i]})*dst
for n in(4,5,6):
    for g in(.1,.25,.5):
        for lab,gen in(('random p=.3',lambda:[sum(1<<i for i in range(n) if random.random()<.3) for _ in range(12)]),('random p=.6',lambda:[sum(1<<i for i in range(n) if random.random()<.6) for _ in range(12)]),('two topics + noise',lambda:[sum(1<<i for i in range(n) if random.random()<(.85 if (i%2)==(k%2) else .1)) for k in range(12)])):
            R=[solve(n,gen(),g) for _ in range(6 if n==6 else 20)];s=[sum(x) for x in zip(*R)]
            print(n,g,f"{lab:19s} trie {s[0]:6.1f} hybrid {s[2]:6.1f} private {s[3]:6.1f} all-shared {s[4]:6.1f} | padded tree {s[1]:6.1f} saves {1-s[1]/min(s[0],s[2],s[3],s[4]):.1%} vs best known",flush=True)
