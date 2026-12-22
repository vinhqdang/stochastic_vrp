"""Small models solved exactly: single-cell sorties, repeated looks, T slots, K drones. python small_exact.py
value table on the found mass (as in FleetPrice) against the optimum, the budget rule and the best common risk level"""
import numpy as np
from functools import lru_cache
from theory_check import rho
rng=np.random.default_rng(7);LV=np.r_[0,np.geomspace(.01,4,24)]
def one(n,T,K):
    q=rng.dirichlet(np.ones(n));p=rng.uniform(.3,.9,n);lam=np.exp(rng.uniform(np.log(.01),np.log(.6),n));Z=(0,)*n
    g=lambda c:q*(1-p)**np.array(c)*p
    up=lambda c,i:c[:i]+(c[i]+1,)+c[i+1:]
    @lru_cache(None)
    def V(c,k,t):
        if k==0 or t==0:return 0.
        G=g(c);return max(G[i]+(1-lam[i])*V(up(c,i),k,t-1)+lam[i]*V(up(c,i),k-1,t-1) for i in range(n))
    def run(rule):
        @lru_cache(None)
        def E(c,k,t):
            if k==0 or t==0:return 0.
            i=rule(c,k,t)
            if i is None:return E(c,k,t-1)
            if isinstance(i,tuple):a,b,x=i;return x*st(a,c,k,t)+(1-x)*st(b,c,k,t)
            return st(i,c,k,t)
        st=lambda i,c,k,t:E(c,k,t-1) if i is None else g(c)[i]+(1-lam[i])*E(up(c,i),k,t-1)+lam[i]*E(up(c,i),k-1,t-1)
        return E(Z,K,T)
    m=lambda c:float((q*(1-(1-p)**np.array(c))).sum())
    def best(c,w):
        s=g(c)-w*lam;i=int(s.argmax());return i if s[i]>0 else None
    M=np.linspace(0,1,61);P=[]
    for w in LV:
        c=Z;a=[]
        for _ in range(T):
            i=best(c,w)
            a.append((m(c),0,0) if i is None else (m(c),g(c)[i],lam[i]));c=c if i is None else up(c,i)
        a=np.array(a);P.append((np.interp(M,a[:,0],a[:,1]),np.interp(M,a[:,0],a[:,2])))
    U=np.zeros((K+1,T+1,61))
    for t in range(1,T+1):
        for k in range(1,K+1):U[k,t]=np.max([U[k,t-1]]+[G+(1-L)*np.interp(M+G,M,U[k,t-1])+L*np.interp(M+G,M,U[k-1,t-1]) for G,L in P],0)
    price=run(lambda c,k,t:best(c,max(0,np.interp(m(c),M,U[k,t-1])-np.interp(m(c),M,U[k-1,t-1]))))
    def after(c,k,t):   # price read after the gain of the sortie, as in FleetPrice
        a=m(c);G=g(c);up1=np.interp(a+G,M,U[k,t-1]);w=np.maximum(0,up1-np.interp(a+G,M,U[k-1,t-1]));s=G-w*lam+up1;i=int(s.argmax());return i if s[i]>np.interp(a,M,U[k,t-1]) else None
    def budget(c,k,t,b=None):
        b=min(1,k/t) if b is None else b;G=g(c);ok=[i for i in range(n) if lam[i]<=b];o=(max(((G[i],i) for i in ok),default=(0,None)));r=(o[0],o[1],o[1],1.)
        for i in range(n):
            for j in [None]+ok:
                lj=0 if j is None else lam[j];gj=0 if j is None else G[j]
                if lam[i]>b:
                    x=(b-lj)/(lam[i]-lj);v=x*G[i]+(1-x)*gj
                    if v>r[0]:r=(v,i,j,x)
        return r[1:]
    def level(d):
        def f(c,k,t):
            ok=np.where(lam<=d)[0];return int(ok[g(c)[ok].argmax()]) if len(ok) else None
        return run(f)
    A=np.zeros((K+1,T+1))
    for t in range(1,T+1):
        for k in range(1,K+1):A[k,t]=(1-K/T)*A[k,t-1]+K/T*A[k-1,t-1]+(1-1/T)**(t-1)/T
    state=lambda c,k,t:best(c,U[K,T,0]*(A[k,t-1]-A[k-1,t-1])/(1-1/T)**(t-1))   # price of the theorem, Z from the table
    o=V(Z,K,T);return run(after)/o,price/o,run(budget)/o,run(lambda c,k,t:budget(c,k,t,K/T))/o,max(level(d) for d in lam)/o,max(run(lambda c,k,t,w=w:best(c,w)) for w in LV)/o,run(lambda c,k,t:best(c,0.))/o,run(state)/o
if __name__=='__main__':
    o=open('../tables/small.tex','w')
    for K in(1,2,3):
        for T in(4,8):
            a=np.array([one(4,T,K) for _ in range(60)]);print(f'K={K} T={T} guarantee {rho(K,T):.3f} | mean and worst share of the optimum:',*(f'{n} {x:.3f}/{y:.3f}' for n,x,y in zip(('table price','price before gain','budget k/n','budget K/T','best level','best constant price','no price','state price'),a.mean(0),a.min(0))),sep='  ',flush=True)
            o.write(f'{K} & {T} & {rho(K,T):.3f} & '+' & '.join(f'{a[:,j].mean():.3f} ({a[:,j].min():.3f})' for j in(0,7,3,4,5,6))+'\\\\\n')
