"""python sens_table.py SENSDIR [MAINDIR]: sensitivity, K=2, T=12, high hazard, and the wrong hazard map also for K=1 and 4; writes ../tables/sens.tex. Tuning as in analyse.py."""
import sys
from analyse import *
D=load(sys.argv[1:]);R=[('high','Reference'),('bias0','No capacity error'),('bias10','Capacity error 10\\%'),('leg20','Leg noise 0.20'),('severe','Hazard three times higher'),('planflat','Uneven hazard, planned as constant'),('planhalf','Hazard believed at half its value'),('plandouble','Hazard believed at twice its value')]
F=['rkopen','rkey','surv','level','reserve','state']
with open(TAB+'/sens.tex','w') as o:
    for t,n,K in [(t,n,2) for t,n in R]+[('uneven','Uneven hazard, known',1),('planflat','Uneven, planned as constant',1),('uneven','Uneven hazard, known',4),('planflat','Uneven, planned as constant',4)]:
        if (t,K,12) not in D:continue
        if (t,K)==('uneven',1):o.write('\\midrule\n')
        if K!=2:n=n+f', $K={K}$'
        ids,X=D[t,K,12];p=X['price'];r=[boot(p[:,0],tuned(ids,X,f,0)[0][:,0],ids) for f in F];print(t,K,len(ids),'F %.4f lost %.2f'%tuple(p[:,[0,2]].mean(0)),*(f'| {f} {b[0]:+.1f} [{b[1]:.1f},{b[2]:.1f}]' for f,b in zip(F,r)))
        c=[f"{m} {boot(p[:,0],X[m][:,0],ids)[0]:+.1f} [{boot(p[:,0],X[m][:,0],ids)[1]:.1f},{boot(p[:,0],X[m][:,0],ids)[2]:.1f}]" for m in('closed','scaled@0.5','scaled@2') if m in X];print('   price against',*c)
        q='pricec@0.02'
        print('   c=.02',*(f'| {f} %+.1f [%.1f,%.1f]'%boot(net(X[q],.02),net(tuned(ids,X,f,.02)[0],.02),ids) for f in F))
        o.write(f'{n} & {p[:,0].mean():.3f} & {p[:,3].mean():.2f} & '+' & '.join(star(b) for b in r)+'\\\\\n')
