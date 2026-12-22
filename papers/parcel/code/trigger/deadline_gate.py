"""deadline + cost, checker says pass/fail, unfinished calls are cancelled at first success or at the deadline.
policy: order of agents, each with a patience d: start next at min(previous finish, previous start + d). usage: dl.py FAMILY SEED"""
import numpy as np,sys
z=np.load('sp.npz');fam,seed=sys.argv[1],int(sys.argv[2]);k=np.char.startswith(z['E'],fam);S=z['S'][k]>=.99;I=z['I'][k];O=z['O'][k];m=S.shape[1]
pi=np.array([3,.5,2.5,.15,.1,.2,.9,.2,.06,.06,.9,3.5,.6])/1e3;po=np.array([15,1.5,10,.6,.1,.2,.9,.2,.06,.06,.9,3.5,.6])/1e3   # USD per 1000 tasks-token: x1000 tasks /1e6
v=np.array([60,50,90,90,150,120,60,130,200,170,70,30,90.])*np.random.default_rng(99).lognormal(0,.3,O.shape)+0   # ASSUMED tokens/s with noise
T=.6+O/v;rng=np.random.default_rng(seed);p=rng.permutation(len(S))[:900];a,b=p[::2],p[1::2]
def ev(pol,X,D,full=False):
    S,T,I,O=X;n=len(S);st=np.zeros(n);best=np.full(n,np.inf);L=[]
    for i,d in pol:
        L.append((i,st));f=st+T[:,i];best=np.minimum(best,np.where(S[:,i]&(f<=D),f,np.inf));st=np.minimum(f,st+d)
    tau=np.minimum(best,D);c=0
    for i,s in L:
        fr=np.clip((tau-s-.6)/(T[:,i]-.6+1e-9),0,1);c=c+np.where(s<tau,I[:,i]*pi[i]+fr*O[:,i]*po[i],0)
    return np.isfinite(best).mean(),np.mean(c)
def fit(X,D,V,G):
    net=lambda q:(lambda r:V*r[0]-r[1])(ev(q,X,D));P=[];cur=0
    for it in range(12):
        C=[P+[(i,d)] for i in range(m) for d in G]
        for j in range(len(P)):
            C+=[P[:j]+P[j+1:]]+[P[:j]+[(i,d)]+P[j+1:] for i in range(m) for d in G]+[P[:j]+[(i,d)]+P[j:] for i in range(m) for d in G]
        q=max(C,key=net);w=net(q)
        if w<=cur+1e-7:break
        P,cur=q,w
    return P
X=[z[a] for z in(S,T,I,O)];Y=[z[b] for z in(S,T,I,O)]
def indep(X):
    o=[x.copy() for x in X]
    for i in range(m):
        q=rng.permutation(len(X[0]))
        for x in o:x[:,i]=x[q,i]
    return o
Xi=indep(X);inf=np.inf

D=float(sys.argv[3]);G=[0,D/8,D/4,D/2,inf];R={}
for V in(1.5,4,10,25,60):
    for nm,A,g in(('sequential',X,[inf]),('parallel',X,[0]),('patience',X,G),('indep',Xi,G)):R.setdefault(nm,[]).append(ev(fit(A,D,V,g),Y,D))
def cost_at(R,s):
    P=sorted(R+[(0,0)]);b=np.inf
    for s1,c1 in P:
        for s2,c2 in P:
            if s1<=s<=s2:b=min(b,c1 if s1==s2 else c1+(c2-c1)*(s-s1)/(s2-s1))
    return b
for nm in('sequential','parallel','indep'):
    o=[]
    for s in(.8,.85,.9):
        x,y=cost_at(R['patience'],s),cost_at(R[nm],s);o.append(f"{s}: "+('neither' if x==y==np.inf else 'other cannot' if y==np.inf else 'patience cannot' if x==np.inf else f'{1-x/y:+.0%}'))
    print(fam,'D',D,'seed',seed,'saving vs',nm,o,flush=True)
