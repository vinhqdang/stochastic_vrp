"""python figures.py DIR.. : found mass against expected drone losses (parameters fixed, no tuning), and the price of a drone in one mission table"""
import sys,os,numpy as np
import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
from analyse import load,fam,FIG,TAG
from instances import incident,Params
from policies import FleetPrice
plt.rcParams.update({'font.size':9,'font.family':'serif','axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
ST=dict(rkopen=('#0072B2','s','Random keys, open'),rkey=('#56B4E9','D','Random keys, closed'),surv=('#D55E00','^','Survival bound'),level=('#CC79A7','v','Risk level'),reserve=('#009E73','P','Reserve'))
D=load(sys.argv[1:]);fig,ax=plt.subplots(1,3,figsize=(6.8,3.3))
for a,K in zip(ax,(1,2,4)):
    S=[s for s in D if s[1]==K];ids=sorted(set.intersection(*[set(D[s][0]) for s in S]));P={}
    for m in D[S[0]][1]:P[m]=np.mean([D[s][1][m][[D[s][0].index(i) for i in ids]].mean(0) for s in S],0)
    for f,(col,mk,lab) in ST.items():
        x=np.array([P[m][[3,0]] for m in P if fam(m)==f]);a.scatter(x[:,0],x[:,1],s=30,c=col,marker=mk,label=lab,linewidths=0)
    for f,ls,lab in(('state','--','State price'),('const',':','Constant price')):
        x=np.array(sorted(P[m][[3,0]].tolist() for m in P if fam(m)==f and m!='const@0'));a.plot(x[:,0],x[:,1],ls,c='0.45',lw=1.6,label=lab)
    x=np.array([P[m][[3,0]] for m in('price','pricec@0.005','pricec@0.02','pricec@0.05')]);a.plot(x[:,0],x[:,1],'-o',c='k',ms=5,lw=1.4,label='Fleet pricing');a.set_title(f'$K={K}$',fontsize=9);a.set_xlabel('expected drones lost')
    lo=min(v[0] for v in P.values());print(K,{m:np.round(v[[3,0]],4).tolist() for m,v in P.items()})
    a.set_ylim(np.percentile([v[0] for m,v in P.items() if fam(m) in ST],12)-.004,None)
ax[0].set_ylabel('found mass');fig.legend(*ax[0].get_legend_handles_labels(),loc='lower center',ncol=4,frameon=False,fontsize=8);fig.tight_layout(rect=(0,.13,1,1));os.makedirs(FIG,exist_ok=True);fig.savefig(FIG+'/frontier.pdf')
I=incident(0,Params(hz=.012));fig,ax=plt.subplots(1,2,figsize=(6.4,2.6),sharey=True)
p=FleetPrice(I);p._recompute(np.zeros(I.C),4,12)
for a,m in zip(ax,(.1,.25)):
    for k,c in zip((1,2,3,4),('#000000','#0072B2','#D55E00','#009E73')):a.plot(range(1,13),[float(p._price(k,n,m,0.)) for n in range(1,13)],'-o',ms=3.5,lw=1.2,c=c,label=f'{k} drone'+'s'*(k>1))
    a.set_xticks(range(2,13,2));a.set_xlabel('flights left');a.set_title(f'found mass {m:g}',fontsize=8)
ax[0].set_ylabel('price of a drone');ax[0].legend(frameon=False,fontsize=8);fig.tight_layout();fig.savefig(FIG+'/price.pdf')
