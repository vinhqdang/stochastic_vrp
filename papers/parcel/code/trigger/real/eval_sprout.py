"""usage: evalr.py REFUND(1/0) REP_FROM REP_TO OUT ; rep 0 = no resampling (one split), others bootstrap over tasks"""
import json,numpy as np,sys,time
INS=len(sys.argv)>5;ref,r0,r1,OUT=int(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]),sys.argv[4]
z=np.load('../trig/sp.npz');k=np.char.startswith(z['E'],sys.argv[4][1:]);k=np.where(k)[0][:900];S=z['S'][k]>=.99;o=z['O'][k];m=S.shape[1];Tk=k;M=range(m)
pi=np.array([3,.5,2.5,.15,.1,.2,.9,.2,.06,.06,.9,3.5,.6])/1e3;po=np.array([15,1.5,10,.6,.1,.2,.9,.2,.06,.06,.9,3.5,.6])/1e3
v=np.array([60,50,90,90,150,120,60,130,200,170,70,30,90.])*np.random.default_rng(99).lognormal(0,.3,o.shape);T=.6+o/v;IN=z['I'][k]*pi;O=o*po
def ev(pol,X,D):
    S,T,I,O=X;n=len(S);st=np.zeros(n);best=np.full(n,np.inf);L=[]
    for i,d in pol:
        L.append((i,st));f=st+T[:,i];best=np.minimum(best,np.where(S[:,i]&(f<=D),f,np.inf));st=np.minimum(f,st+d)
    tau=np.minimum(best,D);c=np.zeros(n)
    for i,s in L:c+=np.where(s<tau,I[:,i]+(np.clip((tau-s)/T[:,i],0,1) if ref else 1)*O[:,i],0)
    return np.isfinite(best).mean(),c.mean()
def fit(X,D,V,G,P0=()):
    def net(q):a,b=ev(q,X,D);return V*a-b
    P=list(P0);cur=net(P) if P else 0
    for it in range(12):
        C=[P+[(i,d)] for i in range(m) for d in G]
        for j in range(len(P)):C+=[P[:j]+P[j+1:]]+[P[:j]+[(i,d)]+P[j+1:] for i in range(m) for d in G]+[P[:j]+[(i,d)]+P[j:] for i in range(m) for d in G]
        C=[q for q in C if len({i for i,_ in q})==len(q)]+[[]]
        v=[net(q) if q else 0 for q in C];b=int(np.argmax(v))
        if v[b]<=cur+1e-7:break
        P,cur=C[b],v[b]
    return P,cur
def at(R,s):
    P=sorted(set(R+[(0.,0.)]));b=np.inf
    for i,(s1,c1) in enumerate(P):
        for s2,c2 in P[i:]:
            if s1<=s<=s2:b=min(b,c1 if s1==s2 else c1+(c2-c1)*(s-s1)/(s2-s1))
    return b
if __name__=='__main__':
    for rep in range(r0,r1):
        rng=np.random.default_rng(rep);n=len(Tk);p=rng.permutation(n);w=np.ones(n,int) if rep==0 else np.bincount(rng.integers(0,n,n),minlength=n)
        a,b=[np.repeat(q,w[q]) for q in(p[::2],p[1::2])];X=[z[a] for z in(S,T,IN,O)] if not INS else [np.repeat(z,w,0) for z in(S,T,IN,O)];Y=[z[b] for z in(S,T,IN,O)];res={}
        for D in(12,25):
            g=[0,D/8,D/4,D/2,np.inf];R={k:[] for k in('all','one','common','ours')}
            for V in(.5,2,4,8,20):
                f=[fit(X,D,V,[d]) for d in g];allp,one=f[0],f[-1];com=max(f,key=lambda z:z[1])
                our=max([fit(X,D,V,g,P0) for P0 in((),com[0])],key=lambda z:z[1])
                if INS:Y=X
                for k,z in(('all',allp),('one',one),('common',com),('ours',our)):R[k].append(ev(z[0],Y,D))
            top=(Y[0]&(Y[1]<=D)).any(1).mean()
            for f in(.8,.9,.95):res[f'{D}/{f}']={k:at(v,f*top) for k,v in R.items()}
        open(OUT,'a').write(json.dumps(dict(rep=rep,n=n,res=res))+'\n')
