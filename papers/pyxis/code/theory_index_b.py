"""Theorem 1, case (b): a lost drone has seen nothing. Index g(1-l)/l against the adaptive optimum on random instances."""
import numpy as np
from functools import lru_cache
r=np.random.default_rng(1);w=0;n=0
for _ in range(1500):
    C=r.integers(2,5);M=r.integers(1,3,C);K=r.integers(1,4);q=r.dirichlet(np.ones(C));p=r.uniform(.2,1,C);l=r.uniform(.02,.95,C)
    g=lambda c,v:q[v]*p[v]*(1-p[v])**c[v]
    up=lambda c,v:c[:v]+(c[v]+1,)+c[v+1:]
    @lru_cache(None)
    def V(c,k):
        if not k:return 0.
        return max([0.]+[(1-l[v])*(g(c,v)+V(up(c,v),k))+l[v]*V(c,k-1) for v in range(C) if c[v]<M[v]])
    @lru_cache(None)
    def I(c,k):
        a=[v for v in range(C) if c[v]<M[v]]
        if not k or not a:return 0.
        v=max(a,key=lambda v:g(c,v)*(1-l[v])/l[v]);return (1-l[v])*(g(c,v)+I(up(c,v),k))+l[v]*I(c,k-1)
    z=(0,)*C;w=max(w,V(z,K)-I(z,K));n+=1
print(n,'instances, largest shortfall of the index rule',w)
