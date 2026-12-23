"""python run_pool.py OUT.jsonl INCIDENTS(a:b[:step]) K,.. T,.. METHOD,.. [KEY=VAL ...]

Same command line, output keys, seeds and mission() as run.py, for the pool policies of pool.py.
METHOD = gain | cap@d | kn | const@w | state@c | tmean@c | tcond@c | tsamp@c.
Missions with the same planning instance share one Pool (and its value tables).
"""
import sys, json, time
from dataclasses import replace
from instances import incident, Params
from engine import mission
from pool import Pool, make_policy

if __name__ == '__main__':
    out, sl, Ks, Ts, ms = sys.argv[1:6]
    kv = dict(a.split('=') for a in sys.argv[6:])
    tag = kv.pop('tag', 'base')
    reps = int(kv.pop('reps', 1))
    off = int(kv.pop('off', 0))
    kp = {k[5:]: float(kv.pop(k)) for k in list(kv) if k.startswith('plan_')}
    p = replace(Params(), **{k: float(v) for k, v in kv.items()})
    with open(out, 'a') as f:
        for i in range(*map(int, sl.split(':'))):
            I = incident(i, p, field=i + 1000 * off)
            J = incident(i, replace(p, **kp), field=i + 1000 * off) if kp else I   # J: what the planner believes
            pool = Pool(J)
            for K in map(int, Ks.split(',')):
                for T in map(int, Ts.split(',')):
                    for m, fo in ((m, fo) for m in ms.split(',') for fo in range(off, off + reps)):
                        n, _, a = m.partition('@')
                        t = time.time()
                        r = mission(make_policy(pool, n, a or None), I, K, T, i + 1000 * fo)
                        f.write(json.dumps(dict(tag=tag, i=i, fo=fo, K=K, T=T, m=m, F=round(r.found, 5),
                                                hit=round(r.hit, 5), lost=r.losses, lw=round(r.lost_weighted, 4),
                                                sec=round(time.time() - t, 3))) + '\n')
                        f.flush()
