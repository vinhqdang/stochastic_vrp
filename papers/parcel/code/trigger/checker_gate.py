"""checker says pass/fail; pay each call; solved task worth V. policies fitted on half, scored on the other half"""
import numpy as np,sys
z=np.load('rb.npz');S,C,e=z['S'],z['C'],np.array(['mmlu' if x.startswith('mmlu') else x for x in z['e']]);n,m=S.shape
bits=(S*(1<<np.arange(m))).sum(1)
def fit_dp(S,C,V,indep):
    # value of state = set already tried and failed
    full=1<<m;p=S.mean(0);c=C.mean(0);b=(S*(1<<np.arange(m))).sum(1)
    cnt=np.bincount(b,minlength=full).astype(float)
    # F[T]=# tasks with no success inside T = sum of cnt over subsets of complement
    g=cnt.copy()
    for i in range(m):
        k=np.arange(full);h=k[(k>>i)&1==1];g[h]+=g[h^(1<<i)]
    F=g[(full-1)^np.arange(full)]
    val=np.zeros(full);act=-np.ones(full,int)
    for T in range(full-1,-1,-1):
        for i in range(m):
            if T>>i&1:continue
            q=p[i] if indep else (1-(F[T|1<<i]+1-p[i])/(F[T]+1))   # one pseudo-count at the marginal
            v=-c[i]+q*V+(1-q)*val[T|1<<i]
            if v>val[T]:val[T]=v;act[T]=i
    return act
def run(act,S,C,V):
    u=k=0;s=0
    for r in range(len(S)):
        T=0
        while act[T]>=0:
            i=act[T];k+=C[r,i];T|=1<<i
            if S[r,i]:s+=1;break
    return s,k
def single(S,C,V,S2,C2):
    i=np.argmax(V*S.mean(0)-C.mean(0));return S2[:,i].sum(),C2[:,i].sum()
def clair(S,C,V):
    x=np.where(S,C,9e9).min(1);o=x<V;return o.sum(),x[o].sum()
rng=np.random.default_rng(0);fam=[f for f in np.unique(e) if (e==f).sum()>=300]
for V in(.001,.01,.1):
    R={}
    for f in fam:
        I=rng.permutation(np.where(e==f)[0])[:3000];a,b=I[::2],I[1::2];w=len(b)
        A=dict(single=single(S[a],C[a],V,S[b],C[b]),indep=run(fit_dp(S[a],C[a],V,1),S[b],C[b],V),joint=run(fit_dp(S[a],C[a],V,0),S[b],C[b],V),clair=clair(S[b],C[b],V))
        for k,(s,c) in A.items():R.setdefault(k,[]).append((s/w,1000*c/w))
        print(f'V={V} {f:22s}',' '.join(f'{k}: {s/w:.3f} ${1000*c/w:.3f}' for k,(s,c) in A.items()),flush=True)
    print(f'V={V} MEAN',{k:(round(np.mean(v,0)[0],3),round(np.mean(v,0)[1],3),'net',round(1000*V*np.mean(v,0)[0]-np.mean(v,0)[1],3)) for k,v in R.items()})
