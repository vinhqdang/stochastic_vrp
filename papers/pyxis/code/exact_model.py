"""Exact small model: K drones flown one after another, Z zones at distance d, one missing person.
Battery reading = true charge + unknown bias (fixed in a sortie); every step uses 1 or 2 units; empty battery = drone lost.
A look finds the person with probability p_v, visibility v unknown and common to the whole mission. Reports are sent live.
Return rules: opt = uses drones left, sorties left and the current map; reserve a = go home when reading - 1.5*distance < a (a tuned);
worth w = best trade-off with one constant worth w per drone (w tuned). All rules choose the zone optimally given their return rule."""
import numpy as np,numba as nb,sys,itertools
@nb.njit(cache=True)
def solve(q,d,pv,wv,bias,pb,p2,R,K,N,L,cost,mode,par):
    Z=len(q);nb_=len(bias);M=N+1;S=M**Z
    F=np.zeros(S)
    cnt=np.zeros((S,Z),nb.int64)
    for s in range(S):
        x=s
        for z in range(Z):cnt[s,z]=x%M;x//=M
        for v in range(len(pv)):
            t=1-q.sum()
            for z in range(Z):t+=q[z]*(1-pv[v])**cnt[s,z]
            F[s]+=wv[v]*t
    G=R+5
    H=np.zeros((R+9,13))                      # chance to fly t steps with true charge r left over >=0
    H[:,0]=1
    for t in range(1,13):
        for r in range(R+9):H[r,t]=(H[r-1,t-1]*(1-p2) if r>=1 else 0)+(H[r-2,t-1]*p2 if r>=2 else 0)
    def_pw=np.array([M**z for z in range(Z)])
    V=np.zeros((L+1,K+1,S));LO=np.zeros((L+1,K+1,S))      # V: objective (found mass - cost of losses); LO: expected losses (weighted by not found)
    J=np.zeros(R+9);A=np.zeros((N+2,R+9,nb_));B=np.zeros((N+2,R+9,nb_));X=np.zeros((N+2,R+9,nb_));U=np.zeros((N+2,R+9,nb_))
    for l in range(1,L+1):
        for k in range(1,K+1):
            for s in range(S):
                best=0.;bl=0.
                for z in range(Z):
                    left=N-cnt[s,z]
                    # work with joint weights over the bias: state (looks done m, reading g); per-bias values kept so that lost cases are removed exactly
                    for m in range(left,-1,-1):
                        s2=s+m*def_pw[z];up=V[l-1,k,s2];dn=V[l-1,k-1,s2]-cost*F[s2];lu=LO[l-1,k,s2];ld=LO[l-1,k-1,s2]+F[s2]
                        for g in range(R+1):
                            rr=0.;ll=0.;xr=0.;xl=0.;tot=0.
                            for b in range(nb_):
                                r=g-bias[b]
                                if r<0:continue
                                h=H[min(r,R+8),d[z]];A[m,g,b]=h*up+(1-h)*dn;B[m,g,b]=h*lu+(1-h)*ld;X[m,g,b]=h;U[m,g,b]=-(1-h)*par*F[s2]
                                tot+=pb[b];rr+=pb[b]*A[m,g,b];xr+=pb[b]*h
                            if tot==0 or m==left:continue
                            s3=s2+def_pw[z];gain=F[s2]-F[s3];lk=0.;xk=0.;uk=0.;uh=0.;Uk=np.zeros(nb_);Lk=np.zeros(nb_);Mk=np.zeros(nb_);Xk=np.zeros(nb_)
                            for b in range(nb_):
                                r=g-bias[b]
                                if r<0:continue
                                a=0.;e=0.;x=0.;y=0.
                                for u in (1,2):
                                    pu=p2 if u==2 else 1-p2
                                    if r-u<0 or g-u<0:a+=pu*(V[l-1,k-1,s2]-cost*F[s2]);e+=pu*(LO[l-1,k-1,s2]+F[s2]);y-=pu*par*F[s2]
                                    else:a+=pu*(gain+A[m+1,g-u,b]);e+=pu*B[m+1,g-u,b];x+=pu*X[m+1,g-u,b];y+=pu*(gain+U[m+1,g-u,b])
                                Lk[b]=a;Mk[b]=e;Xk[b]=x;Uk[b]=y;uk+=pb[b]*y;uh+=pb[b]*U[m,g,b];lk+=pb[b]*a;xk+=pb[b]*x
                            if mode==0:go=lk>rr+1e-12
                            elif mode==1:go=g-1.5*d[z]>=par
                            elif mode==3:go=uk>uh+1e-12
                            else:                       # constant worth: found chance gained now against chance of loss
                                go=False
                                # one-step rule on conditional survival with the same probabilities
                                go=gain*(xk/tot if False else 1.0)/F[s2]>par*(xr-xk)/tot
                            if go:
                                for b in range(nb_):
                                    if g-bias[b]>=0:A[m,g,b]=Lk[b];B[m,g,b]=Mk[b];X[m,g,b]=Xk[b];U[m,g,b]=Uk[b]
                    # outward flight: the same random use, dropped if empty on the way
                    val=0.;lo=0.
                    P=np.zeros(2*d[z]+1);P[0]=1
                    for t in range(d[z]):
                        Q=np.zeros(2*d[z]+1)
                        for u in range(2*d[z]+1):
                            if P[u]>0:Q[u+1]+=P[u]*(1-p2);Q[u+2]+=P[u]*p2
                        P=Q
                    for b in range(nb_):
                        for u in range(2*d[z]+1):
                            if P[u]==0:continue
                            g=R-u
                            if g<0 or g-bias[b]<0:val+=pb[b]*P[u]*(V[l-1,k-1,s]-cost*F[s]);lo+=pb[b]*P[u]*(LO[l-1,k-1,s]+F[s])
                            else:val+=pb[b]*P[u]*A[0,g,b];lo+=pb[b]*P[u]*B[0,g,b]
                    if val>best:best=val;bl=lo
                V[l,k,s]=best;LO[l,k,s]=bl
    return V[L,K,0],LO[L,K,0]
if __name__=='__main__':
    K,L=int(sys.argv[1]),int(sys.argv[2]);N=int(sys.argv[3]);bs=np.arange(-4,5)
    for sd in(.01,1.5,3.):
        pb=np.exp(-.5*(bs/sd)**2);pb/=pb.sum()
        for c in(0.,.1):
            f=lambda mode,par:solve(np.array([.35,.3,.25]),np.array([2,4,5]),np.array([.1,.4]),np.array([.5,.5]),bs,pb,.4,18,K,N,L,c,mode,par)
            o=f(0,0.);v={}
            v['reserve']=max((f(1,a)[0],a) for a in np.arange(-6,8,1.));v['worth']=max((f(3,a)[0],a) for a in(0,.01,.02,.04,.06,.08,.1,.13,.16,.2,.25,.3,.4,.5,.7,1.))
            b=max(v.values())[0];assert o[0]>=b-1e-9
            print(f'K={K} L={L} noise={sd} cost={c} opt {o[0]:.3f} losses {o[1]:.2f} | reserve {v["reserve"][0]:.3f} ({v["reserve"][1]:g}) | worth {v["worth"][0]:.3f} ({v["worth"][1]:g}) | gain over reserve {o[0]/v["reserve"][0]-1:.1%} over worth {o[0]/v["worth"][0]-1:.1%}',flush=True)
