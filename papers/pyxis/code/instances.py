"""Yosemite instances: prior from the other years, true cell from the find location, one hazard field per incident."""
import os,numpy as np
from engine import Params,make_grid,make_hazard,Instance
H=os.path.dirname(os.path.abspath(__file__))
INC=np.genfromtxt(os.path.join(H,'../data/incidents.csv'),delimiter=',',skip_header=1)
FLOOR,BW=.1,.35
_g={}
def grid(p):
    if p.rmax not in _g:_g[p.rmax]=make_grid(p)
    return _g[p.rmax]
def prior(train_d,g,cell,sub=5):
    """kernel estimate of log distance (floor 0.1 km, bandwidth 0.35), uniform bearing, averaged over each cell"""
    c=np.log(np.maximum(train_d,FLOOR));o=((np.arange(sub)+.5)/sub-.5)*cell;q=np.zeros(g.C)
    for a in o:
        for b in o:
            r=np.maximum(np.hypot(g.x+a,g.y+b),.02);z=(np.log(r)[:,None]-c[None])/BW
            q+=(np.exp(-.5*z*z)/(BW*np.sqrt(2*np.pi))).mean(1)/r/(2*np.pi*r)
    q*=cell*cell/sub**2;return q*min(1,1/q.sum())
_q={}
def incident(i,p=Params(),planner=None,field=None):
    """instance i; with `planner` parameters given, returns (truth, planning instance)"""
    y,e,n=INC[i];g=grid(p)
    if (y,p.rmax) not in _q:
        d=np.hypot(INC[:,1],INC[:,2]);_q[y,p.rmax]=prior(d[INC[:,0]!=y],g,p.cell)
    dd=np.hypot(g.x-e,g.y-n);v=int(dd.argmin());v=v if dd[v]<=p.cell*.7072 else -1
    f=i if field is None else field
    return Instance(g,p,_q[y,p.rmax],make_hazard(g,p,f),v)
