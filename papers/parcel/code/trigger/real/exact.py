"""all schedules of up to 4 different agents, patience on the grid; scored on all tasks (optimistic). usage: exact.py D"""
import sys;D=float(sys.argv[1]);sys.argv=['x','1','0','0','/dev/null'];exec(open('eval_first.py').read().split("def fit(")[0])
g=[0,D/8,D/4,D/2,np.inf];n=len(Tk);R=[]   # solve, cost, common-class tag
def cost(L,best):
    tau=np.minimum(best,D);c=0.
    for i,s in L:c+=(np.where(s<tau,IN[:,i]+np.clip((tau-s)/T[:,i],0,1)*O[:,i],0)).sum()
    return c/n
def rec(L,ds,st,best):
    for i in range(m):
        if any(i==j for j,_ in L):continue
        f=st+T[:,i];b=np.minimum(best,np.where(S[:,i]&(f<=D),f,np.inf));L2=L+[(i,st)]
        R.append((np.isfinite(b).mean(),cost(L2,b),len(set(ds))<=1,tuple(ds),tuple(j for j,_ in L2)))
        if len(L2)<4:
            for d in g:rec(L2,ds+[d],np.minimum(f,st+d),b)
rec([],[],np.zeros(n),np.full(n,np.inf))
def low(P,s):                       # lower convex frontier at success s
    P=np.array([(0,0)]+P);P=P[np.lexsort((P[:,1],P[:,0]))];h=[]
    for p in P[::1]:
        while h and h[-1][0]==p[0]:
            if h[-1][1]<=p[1]:break
            h.pop()
        else:
            while len(h)>1 and (h[-1][1]-h[-2][1])*(p[0]-h[-2][0])>=(p[1]-h[-2][1])*(h[-1][0]-h[-2][0]):h.pop()
            h.append(tuple(p))
    x=[q[0] for q in h];return np.interp(s,x,[q[1] for q in h],right=np.nan)
top=(S&(T<=D)).any(1).mean()
for f in(.8,.9,.95):
    a=low([r[:2] for r in R],f*top);b=low([r[:2] for r in R if r[2]],f*top);print(f'D={D:g} target {f:.0%} schedules {len(R)}: best of all {a:.3f}, best with one common patience {b:.3f}, room {1-a/b:.1%}',flush=True)
