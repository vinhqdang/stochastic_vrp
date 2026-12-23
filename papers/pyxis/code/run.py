"""python run.py OUT.jsonl INCIDENTS(a:b[:step]) K,.. T,.. METHOD,.. [KEY=VAL ...]   METHOD = name or name@parameter; appends one line per mission"""
import sys,json,time
from dataclasses import replace
from instances import incident,Params
from engine import mission
import policies as P
C=dict(price=P.FleetPrice,const=P.ConstantPrice,budget=P.Budget,level=P.RiskLevel,surv=P.Survival,rkey=P.RandomKey,reserve=P.Greedy,rkopen=P.OpenRandomKey,rkmix=P.Mixed,mix=P.MixedGreedy,replan=P.ReplanPrice,scaled=P.ScaledPrice,pricec=P.CostPrice,old=P.OldPrice,surv5=P.Survival5,surv2=P.Survival2,surv0=P.Survival0,surv15=P.Survival15,closed=P.ClosedPrice,sres=P.SearchedReserve,even=P.EvenBudget,rkeyp=P.RandomKeyPlus,rkopenp=P.OpenRandomKeyPlus,smix=P.MixedSearched,state=P.StatePrice,prices=P.SkipPrice,
    rkeyx=lambda I,r:P.RandomKeyPlus(I,r,n_ga=4000,n_sa=3000),rkopenx=lambda I,r:P.OpenRandomKeyPlus(I,r,n_ga=4000,n_sa=3000))  # ten times the budget
if __name__=='__main__':
    out,sl,Ks,Ts,ms=sys.argv[1:6];kv=dict(a.split('=') for a in sys.argv[6:]);tag=kv.pop('tag','base');reps=int(kv.pop('reps',1));off=int(kv.pop('off',0));kp={k[5:]:float(kv.pop(k)) for k in list(kv) if k.startswith('plan_')};p=replace(Params(),**{k:float(v) for k,v in kv.items()})
    with open(out,'a') as f:
        for i in range(*map(int,sl.split(':'))):
            I=incident(i,p,field=i+1000*off);J=incident(i,replace(p,**kp),field=i+1000*off) if kp else I   # J: what the planner believes
            for K in map(int,Ks.split(',')):
                for T in map(int,Ts.split(',')):
                    for m,fo in ((m,fo) for m in ms.split(',') for fo in range(off,off+reps)):
                        n,_,a=m.partition('@');t=time.time();r=mission(C[n](J,*([float(a)] if a else [])),I,K,T,i+1000*fo)
                        f.write(json.dumps(dict(tag=tag,i=i,fo=fo,K=K,T=T,m=m,F=round(r.found,5),hit=round(r.hit,5),lost=r.losses,lw=round(r.lost_weighted,4),sec=round(time.time()-t,3)))+'\n');f.flush()
