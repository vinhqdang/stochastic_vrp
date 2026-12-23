"""Shape of the exact turn-back rule over 20 incidents, high hazard, six prices: number of route stages whose turn-back readings are an interval bounded on both sides (fly on below it and above it)."""
import numpy as np
from instances import incident,Params
from engine import best_sortie,READINGS
two=tot=0;P=Params(hz=.012);ok=READINGS>=0
for q in range(0,213,11):
    I=incident(q,P,field=q);z=np.zeros(I.C)
    for w in(0,.001,.005,.02,.05,.1):
        for s in range(2):
            r=best_sortie(I,z+(I.q>.0005)*s,w,s)
            for i in range(1,len(r.route)):
                c=r.cont[i][ok].astype(int);d=np.flatnonzero(np.diff(c));tot+=1;two+=len(d)>=2 or (len(d)==1 and c[0]==1)
print('stages with more than one switch, or with flying on only at low readings:',two,'of',tot,'incidents',len(range(0,213,11)))
