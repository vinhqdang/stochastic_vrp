"""Numerical checks of the four results. python theory_check.py"""
import itertools,numpy as np
from functools import lru_cache
from scipy.stats import binom
from scipy.optimize import linprog
rng=np.random.default_rng(1)
def rho(K,T,al=1.):
    t=np.arange(1,T+1);return float(np.sum((1-al/T)**(T-t)*binom.cdf(K-1,t-1,min(1,K/T)))*al/T)
def index_rule(trials=400):
    """best adaptive order (dynamic programme over subsets) against the order by q/lam, with repeated looks"""
    worst=0
    for _ in range(trials):
        n=rng.integers(2,5);q=rng.dirichlet(np.ones(n));lam=rng.uniform(.02,.9,n);p=rng.uniform(.2,1,n);reps=2
        g=lambda i,c:q[i]*(1-p[i])**c*p[i]
        @lru_cache(None)
        def V(c,k):
            if k==0:return 0.
            return max([0.]+[g(i,c[i])+(1-lam[i])*V(c[:i]+(c[i]+1,)+c[i+1:],k)+lam[i]*V(c[:i]+(c[i]+1,)+c[i+1:],k-1) for i in range(n) if c[i]<reps])
        def I(c,k):
            a=[i for i in range(n) if c[i]<reps]
            if k==0 or not a:return 0.
            i=max(a,key=lambda i:g(i,c[i])/lam[i]);d=c[:i]+(c[i]+1,)+c[i+1:]
            return g(i,c[i])+(1-lam[i])*I(d,k)+lam[i]*I(d,k-1)
        for k in(1,2,3):worst=max(worst,V((0,)*n,k)-I((0,)*n,k))
    return worst
def budget_theorem(trials=300):
    """random coverage instances with correlated looks and losses: value of the budget policy / best adaptive value, against rho"""
    out=[]
    for _ in range(trials):
        n=rng.integers(3,7);M=rng.integers(2,6);T=int(rng.integers(2,6));K=int(rng.integers(1,min(T,3)+1));q=rng.dirichlet(np.ones(n)*.5)
        # sortie = list of outcomes (prob, set as bitmask, lost)
        so=[]
        for _ in range(M):
            a=rng.random(4);a/=a.sum();so.append([(a[0],int(rng.integers(0,2**n)),0),(a[1],int(rng.integers(0,2**n)),0),(a[2],int(rng.integers(0,2**n)),1),(a[3],0,1)])
            if rng.random()<.5:so[-1]=[(x*(.1 if l else 1),s,l) for x,s,l in so[-1]];z=sum(x for x,_,_ in so[-1]);so[-1]=[(x/z,s,l) for x,s,l in so[-1]]
        f=[sum(q[i] for i in range(n) if s>>i&1) for s in range(2**n)];lam=np.array([sum(x for x,_,l in s if l) for s in so])
        @lru_cache(None)
        def V(S,k,t):
            return f[S] if k==0 or t==0 else max([V(S,k,t-1)]+[sum(x*V(S|s,k-l,t-1) for x,s,l in o) for o in so])
        @lru_cache(None)
        def mix(S):
            g=np.array([sum(x*(f[S|s]-f[S]) for x,s,_ in o) for o in so]);r=linprog(-g,A_ub=[lam,np.ones(M)],b_ub=[K/T,1],bounds=(0,1));return r.x
        @lru_cache(None)
        def B(S,k,t):
            if k==0 or t==0:return f[S]
            y=mix(S);return (1-y.sum())*B(S,k,t-1)+sum(y[j]*sum(x*B(S|s,k-l,t-1) for x,s,l in o) for j,o in enumerate(so) if y[j]>1e-12)
        out.append((B(0,K,T)/V(0,K,T),rho(K,T)))
    out=np.array(out);return out[:,0].min(),out[:,0].mean(),(out[:,0]-out[:,1]).min()
def separation(m,B):
    n=[B**i for i in range(m)];phi=[1/(2*m*a) for a in n];q=[1/(m*a) for a in n]
    # K=1; cells of one scale in sequence, each with survival 1-r: value q*(1-(1-r)^n)/r
    def run(risks):
        v=0;s=1.
        for i in range(m):
            r=risks[i]
            if r is None:continue
            L=n[i]*np.log1p(-r);v-=s*q[i]*np.expm1(L)/r;s*=np.exp(L)
        return v
    lev=max(run([d if phi[i]<=d*(1+1e-12) else None for i in range(m)]) for d in np.unique(np.r_[phi,np.geomspace(min(phi),.5,400)]))
    return run(phi),lev,1/m+2/B
if __name__=='__main__':
    print('guarantee by fleet size, T=1000:',{K:round(rho(K,1000),3) for K in(1,2,3,5,10,50,1000)},' smallest over T=K..400:',{K:round(min(rho(K,T) for T in range(K,400)),3) for K in(1,2,3,5,10)})
    print('index rule: largest shortfall against the exact optimum %.1e'%index_rule())
    print('budget policy / optimum: min %.3f mean %.3f, smallest margin over the guarantee %.3f'%budget_theorem())
    for m in(2,4,8,16):print('scales',m,'one price %.3f  best common level %.3f  bound %.3f'%separation(m,m*m))
