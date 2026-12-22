"""Shape of the exact turn-back rule: readings at which the drone flies on, stage by stage (base setting, first incident)."""
import numpy as np
from instances import incident
from engine import best_sortie,READINGS
I=incident(0);z=np.zeros(I.C);two=tot=0
for w in(.02,.05,.1):
    for s in range(6):
        r=best_sortie(I,z+(I.q>.0005)*(s%3),w,s)
        for i in range(1,len(r.route)):
            c=r.cont[i][READINGS>=-10];R=READINGS[READINGS>=-10];ch=np.flatnonzero(np.diff(c.astype(int)));tot+=1;two+=(len(ch)>=2 and c[1] or (len(ch)>=2))
            if w==.05 and s==0:print('price',w,'stage',i,'distance home %.2f km'%I.grid.d0[r.route[i-1]],'fly on at low readings up to',R[ch[0]] if c[ch[0]] else None if len(ch) else None,'turn back in',(R[ch[0]]+.5,R[ch[1]]) if len(ch)>1 else (None if not len(ch) else R[ch[-1]]))
print('stages with a turn-back interval bounded on both sides:',two,'of',tot)
