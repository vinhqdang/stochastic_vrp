"""python3 run_table.py OUT.jsonl a:b:step : fleet pricing with other discretisations of the price table (uneven hazard, T = 12).
One change at a time from 7 price levels, 60 grid points, 200 simulated flights per step; paired random numbers."""
import json
import sys
from dataclasses import replace

import numpy as np

import policies as P
from engine import mission
from instances import Params, incident

L7 = P.LEVELS.copy()
L4 = L7[[0, 2, 4, 6]]
L13 = np.sort(np.concatenate([L7, [0.005], np.sqrt(L7[1:-1] * L7[2:])]))
VAR = dict(ref=(L7, 60, 200), levels4=(L4, 60, 200), levels13=(L13, 60, 200), grid15=(L7, 15, 200), grid30=(L7, 30, 200),
           grid240=(L7, 240, 200), sim50=(L7, 60, 50), sim800=(L7, 60, 800))
if __name__ == '__main__':
    out, sl = sys.argv[1:3]
    p = replace(Params(), hz=0.012, hz_a=1.5, hz_b=-1.125)
    with open(out, 'a') as f:
        for i in range(*map(int, sl.split(':'))):
            I = incident(i, p, field=i + 700000)
            for v, (lev, ng, ns) in VAR.items():
                P.LEVELS = lev
                I.__dict__.pop('_vcache', None)         # the cache key does not contain the discretisation
                for K in (1, 2, 4):
                    r = mission(P.FleetPrice(I, nsim=ns, ngrid=ng), I, K, 12, i + 700000)
                    f.write(json.dumps(dict(tag='table', i=i, fo=700, K=K, T=12, m=v, F=round(r.found, 5), hit=round(r.hit, 5),
                                            lost=r.losses, lw=round(r.lost_weighted, 4))) + '\n')
                    f.flush()
