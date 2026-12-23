"""python3 run_synth.py OUT.jsonl a:b[:step] METHOD,.. [reps=R] [pool=wide]

PYXIS Revision 1, section D: synthetic missions (synth.py). One shared Pool per instance for the
pool policies (pool.py), class table C of run.py for the whole methods. Mission seed of
replication r is seed + 1_000_000*(r+1). Output keys as in run.py (tag, i, fo, K, T, m, F, hit,
lost, lw, sec) plus shape, hbar, a, r, rep; i is the synthetic seed and fo = rep.
METHOD = name or name@parameter, e.g. gain,kn,cap@0.1,const@0.05,tcond@0,price,pricec@.02.
"""
import json
import sys
import time

from engine import mission
from pool import POLICY_NAMES, Pool, WidePool, make_policy
from run import C as WHOLE
from synth import synth


def policy_for(name, arg, inst, pool):
    """pool policy for the names of pool.py, else the whole method of run.py (same arguments as run.py)"""
    if name in POLICY_NAMES:
        return make_policy(pool, name, arg)
    return WHOLE[name](inst, *([float(arg)] if arg else []))


def seeds_of(spec):
    return range(*map(int, spec.split(':')))


def rows(seed, methods, reps=1, wide=False):
    """yields one output dict per (method, replication) of the synthetic mission with this seed"""
    inst, K, T, meta = synth(seed)
    pool = (WidePool if wide else Pool)(inst)
    for m in methods:
        name, _, arg = m.partition('@')
        for rep in range(reps):
            pol = policy_for(name, arg or None, inst, pool)
            t = time.time()
            r = mission(pol, inst, K, T, seed + 1_000_000 * (rep + 1))
            yield dict(tag='synth', i=int(seed), fo=rep, K=K, T=T, m=m, F=round(r.found, 5),
                       hit=round(r.hit, 5), lost=r.losses, lw=round(r.lost_weighted, 4),
                       sec=round(time.time() - t, 3), shape=meta['shape'], hbar=meta['hbar'],
                       a=meta['a'], r=meta['r'], rep=rep)


if __name__ == '__main__':
    out, sl, ms = sys.argv[1:4]
    kv = dict(a.split('=') for a in sys.argv[4:])
    reps = int(kv.pop('reps', 1))
    wide = kv.pop('pool', '') == 'wide'
    if kv:
        raise SystemExit(f'unknown options: {sorted(kv)}')
    methods = ms.split(',')
    with open(out, 'a') as f:
        for seed in seeds_of(sl):
            for row in rows(seed, methods, reps, wide):
                f.write(json.dumps(row) + '\n')
                f.flush()
