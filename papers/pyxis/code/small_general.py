"""Revision 1, section B: exact optimum for general sorties and the policies of section A on the same state space.

python small_general.py [--n 40] [--procs 2]

Model: 8 cells, six sorties (four in the oracle check of theory_r1.py). Cell v has prior mass q_v ~ Dirichlet(0.7).
With look counts n_v the found mass is F = sum_v q_v sum_s P_s (1-(1-p_s)^{n_v}), p=(.80,.59,.33), P=(.5,.3,.2),
as engine.found_mass. A sortie is a route of 2 to 4 distinct cells with loss probability lam (log-uniform in [.02,.6]).
Outcomes: not lost (prob 1-lam); lost at one of two distinct random stages a, b (prob lam/2 each). Stage j means that the
first j cells of the route are completed before the loss.
Dependence modes fix which cells are completed in each outcome:
  less: not lost -> whole route; lost at stage a or b -> prefix of length a or b
  more: lost (either stage) -> whole route; not lost -> prefix of length s (drawn once per sortie)
  none: whole route in every outcome
The base instances (q, routes, lam, a, b, s) are drawn from the same seed in every mode, so the three modes are paired.

Reward of flying at S: E[F(S+R)-F(S)] - c (1-F(S)) lam; skipping allowed; V(0,.,.)=0.
"""
import argparse
import os
import time
from multiprocessing import Pool

import numpy as np

from theory_check import rho

NCELL = 8
PV = np.array([.80, .59, .33])
PS = np.array([.5, .3, .2])
LV = np.r_[0., np.geomspace(.01, 4, 24)]     # price levels of the tables and of the constant-price search
NGRID = 60
NMISS = 16                                    # sampled missions per price (samp tables)
MAXLOOK = 64
MODES = ('less', 'more', 'none')
KS = (1, 2)
TS = (3, 5)
COSTS = (0., .05)
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.normpath(os.path.join(HERE, '..', 'tables', 'small_general.tex'))

# found mass of one cell with n looks, as a function of the integer look count
FCELL = (1 - (1 - PV)[None, :] ** np.arange(MAXLOOK + 1)[:, None]) @ PS


def F_int(q, c):
    return float(sum(q[v] * FCELL[c[v]] for v in range(NCELL)))


def F_float(q, cv):
    return float(q @ ((1 - (1 - PV)[None, :] ** cv[:, None]) @ PS))


# --------------------------------------------------------------------------- #
# instances
# --------------------------------------------------------------------------- #
def make_instance(seed, mode, nsort=6):
    rng = np.random.default_rng(seed)
    q = rng.dirichlet(0.7 * np.ones(NCELL))
    raw = []
    for _ in range(nsort):
        L = int(rng.integers(2, 5))
        route = tuple(int(v) for v in rng.choice(NCELL, size=L, replace=False))
        lam = float(np.exp(rng.uniform(np.log(.02), np.log(.6))))
        a, b = (int(x) for x in rng.choice(L, size=2, replace=False))
        s = int(rng.integers(0, L))
        raw.append((route, lam, a, b, s))
    sorties = []
    for route, lam, a, b, s in raw:
        if mode == 'less':
            outs = [(1 - lam, route, False), (lam / 2, route[:a], True), (lam / 2, route[:b], True)]
        elif mode == 'more':
            outs = [(1 - lam, route[:s], False), (lam / 2, route, True), (lam / 2, route, True)]
        elif mode == 'none':
            outs = [(1 - lam, route, False), (lam / 2, route, True), (lam / 2, route, True)]
        else:
            raise ValueError(mode)
        sorties.append({'route': route, 'lam': lam, 'outs': outs})
    return {'seed': seed, 'mode': mode, 'q': q, 'sorties': sorties, 'cache': {}, 'paths': {}, 'tab': {}}


def _g_split(g, lg, lam):
    g1 = min(max(lg / lam, 0.), g / lam)
    g0 = g if lam > 1 - 1e-9 else (g - lam * g1) / (1 - lam)
    return g0, g1


def stats(inst, c):
    """exact one-step quantities at integer look counts c (tuple); cached per instance"""
    st = inst['cache'].get(c)
    if st is not None:
        return st
    q = inst['q']
    f = F_int(q, c)
    rows = []
    for s in inst['sorties']:
        g = 0.
        lg = 0.
        outs = []
        for p, cells, lost in s['outs']:
            cn = list(c)
            for v in cells:
                cn[v] += 1
            cn = tuple(cn)
            d = F_int(q, cn) - f
            outs.append((p, d, cn, lost))
            g += p * d
            if lost:
                lg += p * d
        lam = s['lam']
        g0, g1 = _g_split(g, lg, lam)
        rows.append({'g': g, 'lam': lam, 'g0': g0, 'g1': g1, 'outs': outs})
    st = {'f': f, 's': rows}
    inst['cache'][c] = st
    return st


def stats_float(inst, cv):
    """the same quantities at fractional looks (mean-field paths); expected increments returned too"""
    q = inst['q']
    f = F_float(q, cv)
    rows = []
    for s in inst['sorties']:
        g = 0.
        lg = 0.
        inc = np.zeros(NCELL)
        for p, cells, lost in s['outs']:
            idx = np.asarray(cells, dtype=int)
            cn = cv.copy()
            cn[idx] += 1.
            d = F_float(q, cn) - f
            g += p * d
            if lost:
                lg += p * d
            inc[idx] += p
        lam = s['lam']
        g0, g1 = _g_split(g, lg, lam)
        rows.append((g, lam, g0, g1, inc))
    return f, rows


# --------------------------------------------------------------------------- #
# paths and tables (same grids and interpolation as FleetPrice._recompute)
# --------------------------------------------------------------------------- #
def mfield_path(inst, w, T):
    """mean-field path at price w: expected looks, best sortie by score g - w lam among the six"""
    cv = np.zeros(NCELL)
    out = np.zeros((5, T))
    for t in range(T):
        f, rows = stats_float(inst, cv)
        sc = np.array([r[0] - w * r[1] for r in rows])
        i = int(np.argmax(sc))
        out[0, t] = f
        if sc[i] > 0:
            g, lam, g0, g1, inc = rows[i]
            out[1:, t] = (g, lam, g0, g1)
            cv = cv + inc
    return out


def samp_path(inst, w, T, j):
    """NMISS sampled missions at price w (no fleet limit); slot-by-slot averages of m, g, lam, g0, g1"""
    acc = np.zeros((5, T))
    for mi in range(NMISS):
        rng = np.random.default_rng([inst['seed'], j, mi, T])
        c = (0,) * NCELL
        for t in range(T):
            st = stats(inst, c)
            sc = [r['g'] - w * r['lam'] for r in st['s']]
            i = int(np.argmax(sc))
            acc[0, t] += st['f']
            if sc[i] > 0:
                r = st['s'][i]
                acc[1, t] += r['g']
                acc[2, t] += r['lam']
                acc[3, t] += r['g0']
                acc[4, t] += r['g1']
                outs = r['outs']
                k = int(rng.choice(len(outs), p=[o[0] for o in outs]))
                c = outs[k][2]
    return acc / NMISS


def get_paths(inst, T, fam):
    key = (T, fam)
    if key not in inst['paths']:
        if fam == 'mf':
            inst['paths'][key] = [mfield_path(inst, w, T) for w in LV]
        else:
            inst['paths'][key] = [samp_path(inst, w, T, j) for j, w in enumerate(LV)]
    return inst['paths'][key]


def _path_eval(ms, vals, Fmax, M):
    og = np.interp(M, ms, vals)
    den = Fmax - ms[-1]
    if den > 1e-12:
        scale = np.clip((Fmax - M) / den, 0., 1.)
    else:
        scale = np.zeros_like(M)
    return np.where(M > ms[-1], vals[-1] * scale, og)


def build_table(inst, T, K, cost, kind):
    """value table V(k,n,m) for k<=K, n<=T; kind in mean (gain only), cond (conditional gains), samp (sampled paths)"""
    key = (T, K, cost, kind)
    if key in inst['tab']:
        return inst['tab'][key]
    paths = get_paths(inst, T, 'samp' if kind == 'samp' else 'mf')
    Qtot = float(inst['q'].sum())
    M = np.linspace(0., Qtot, NGRID)
    NL = len(paths)
    G = np.zeros((NL, NGRID))
    G0 = np.zeros((NL, NGRID))
    G1 = np.zeros((NL, NGRID))
    L = np.zeros((NL, NGRID))
    for j, arr in enumerate(paths):
        ms = arr[0]
        G[j] = _path_eval(ms, arr[1], Qtot, M)
        L[j] = _path_eval(ms, arr[2], Qtot, M)
        if kind == 'mean':
            G0[j] = G[j]
            G1[j] = G[j]
        else:
            G0[j] = _path_eval(ms, arr[3], Qtot, M)
            G1[j] = _path_eval(ms, arr[4], Qtot, M)
    V = np.zeros((K + 1, T + 1, NGRID))
    for n in range(1, T + 1):
        for k in range(1, K + 1):
            prev = V[k, n - 1]
            prevk = V[k - 1, n - 1]
            best = prev.copy()
            for j in range(NL):
                m0 = np.minimum(M + G0[j], Qtot)
                m1 = np.minimum(M + G1[j], Qtot)
                cand = G[j] - cost * (1 - M) * L[j] + (1 - L[j]) * np.interp(m0, M, prev) + L[j] * np.interp(m1, M, prevk)
                best = np.maximum(best, cand)
            V[k, n] = best
    tab = {'M': M, 'V': V, 'Qtot': Qtot}
    inst['tab'][key] = tab
    return tab


def state_a(K, T):
    """the certificate sequence of StatePrice (policies.py)"""
    a = np.zeros((K + 1, T + 1))
    for t in range(1, T + 1):
        for j in range(1, K + 1):
            a[j, t] = (1 - K / T) * a[j, t - 1] + K / T * a[j - 1, t - 1] + (1 - 1 / T) ** (t - 1) / T
    return a


# --------------------------------------------------------------------------- #
# exact dynamic programme and policy evaluation on the same state space
# --------------------------------------------------------------------------- #
def run_value(inst, cost, K, T, choose=None):
    """choose None: exact optimum. Otherwise choose(c,k,n,st) -> sortie index or None (skip): exact value of that policy."""
    memo = {}

    def V(c, k, n):
        if k <= 0 or n <= 0:
            return 0.
        key = (c, k, n)
        if key in memo:
            return memo[key]
        st = stats(inst, c)

        def fly(r):
            tot = 0.
            for p, d, cn, lost in r['outs']:
                if lost:
                    tot += p * (d - cost * (1 - st['f']) + V(cn, k - 1, n - 1))
                else:
                    tot += p * (d + V(cn, k, n - 1))
            return tot

        if choose is None:
            best = V(c, k, n - 1)
            for r in st['s']:
                best = max(best, fly(r))
        else:
            i = choose(c, k, n, st)
            best = V(c, k, n - 1) if i is None else fly(st['s'][i])
        memo[key] = best
        return best

    return V((0,) * NCELL, K, T)


def argbest(scores):
    i = int(np.argmax(scores))
    return i if scores[i] > 0 else None


def ch_gain(c, k, n, st):
    return argbest([r['g'] for r in st['s']])


def ch_cap(d):
    def ch(c, k, n, st):
        return argbest([r['g'] if r['lam'] <= d + 1e-12 else -np.inf for r in st['s']])
    return ch


def ch_const(w):
    def ch(c, k, n, st):
        return argbest([r['g'] - w * r['lam'] for r in st['s']])
    return ch


def ch_state(Z, a, cost, T):
    def ch(c, k, n, st):
        m = st['f']
        w = (Z * (a[k, n - 1] - a[k - 1, n - 1]) + cost * (1 - m)) / (1 - 1 / T) ** (n - 1)
        return argbest([r['g'] - w * r['lam'] for r in st['s']])
    return ch


def ch_t(tab, exact, cost):
    """one-step value Q against skipping, using the table tab; exact=False uses g0 = g1 = g (tmean)"""
    M, V, Qtot = tab['M'], tab['V'], tab['Qtot']

    def ch(c, k, n, st):
        m = st['f']
        Vn = V[k, n - 1]
        Vk = V[k - 1, n - 1]
        skip = np.interp(m, M, Vn)
        best, bq = None, -np.inf
        for i, r in enumerate(st['s']):
            g, lam = r['g'], r['lam']
            g0, g1 = (r['g0'], r['g1']) if exact else (g, g)
            q = g - cost * (1 - m) * lam + (1 - lam) * np.interp(min(m + g0, Qtot), M, Vn) \
                + lam * np.interp(min(m + g1, Qtot), M, Vk)
            if q > bq:
                bq, best = q, i
        return best if (best is not None and bq > skip) else None
    return ch


def upper_bound(inst, K, T):
    """UB = min over w in LV and S on the greedy path of F(S) + T max(0, max_s[g_s(S) - w lam_s]) + w K, at cost 0"""
    path = [(0,) * NCELL]
    c = path[0]
    for _ in range(T):
        st = stats(inst, c)
        i = int(np.argmax([r['g'] for r in st['s']]))
        cn = list(c)
        for v in inst['sorties'][i]['route']:
            cn[v] += 1
        c = tuple(cn)
        path.append(c)
    ub = np.inf
    for w in LV:
        for S in path:
            st = stats(inst, S)
            sc = max(0., max(r['g'] - w * r['lam'] for r in st['s']))
            ub = min(ub, st['f'] + T * sc + w * K)
    return float(ub)


# --------------------------------------------------------------------------- #
# one instance: all K, T, cost; returns records and any failed assertion
# --------------------------------------------------------------------------- #
def work(task):
    mode, seed = task
    t0 = time.time()
    inst = make_instance(seed, mode)
    recs, fails = [], []

    def check(cond, msg):
        if not cond:
            fails.append(f'mode={mode} seed={seed}: {msg}')

    lams = sorted(set(s['lam'] for s in inst['sorties']))
    for T in TS:
        for K in KS:
            opt0 = run_value(inst, 0., K, T)
            ub = upper_bound(inst, K, T)
            check(ub >= opt0 - 1e-9, f'K={K} T={T}: UB {ub:.6f} < OPT {opt0:.6f}')
            a = state_a(K, T)
            for cost in COSTS:
                opt = opt0 if cost == 0 else run_value(inst, cost, K, T)
                tabM = build_table(inst, T, K, cost, 'mean')
                tabC = build_table(inst, T, K, cost, 'cond')
                tabS = build_table(inst, T, K, cost, 'samp')
                Zt = float(tabM['V'][K, T, 0])
                vals = {}
                vals['gain'] = run_value(inst, cost, K, T, ch_gain)
                vals['tmean'] = run_value(inst, cost, K, T, ch_t(tabM, False, cost))
                vals['tcond'] = run_value(inst, cost, K, T, ch_t(tabC, True, cost))
                vals['tsamp'] = run_value(inst, cost, K, T, ch_t(tabS, True, cost))
                Zs = {'state Z=table': Zt, 'state Z=OPT': opt0, 'state Z=1.5OPT': 1.5 * opt0}
                for nm, Z in Zs.items():
                    vals[nm] = run_value(inst, cost, K, T, ch_state(Z, a, cost, T))
                caps = {}
                for d in lams:
                    caps[f'cap {d:.4f}'] = run_value(inst, cost, K, T, ch_cap(d))
                consts = {}
                for w in LV:
                    consts[f'const {w:.4f}'] = run_value(inst, cost, K, T, ch_const(w))
                vals['best cap'] = max(caps.values())
                vals['best constant'] = max(consts.values())
                for nm, v in vals.items():
                    check(v <= opt + 1e-9, f'K={K} T={T} c={cost}: {nm} = {v:.6f} exceeds OPT {opt:.6f}')
                for nm, v in caps.items():
                    check(v <= opt + 1e-9, f'K={K} T={T} c={cost}: {nm} exceeds OPT')
                for nm, v in consts.items():
                    check(v <= opt + 1e-9, f'K={K} T={T} c={cost}: {nm} exceeds OPT')
                if cost == 0:
                    r = rho(K, T)
                    for nm, Z in Zs.items():
                        pen = (1 - (1 - 1 / T) ** T) * max(0., Z - opt0)
                        bound = r * Z - pen - 1e-9
                        check(vals[nm] >= bound, f'K={K} T={T}: {nm} value {vals[nm]:.6f} below rho bound {bound:.6f}')
                recs.append({'mode': mode, 'seed': seed, 'K': K, 'T': T, 'cost': cost, 'opt': opt,
                             'ub': ub if cost == 0 else None, 'Zs': Zs, 'vals': vals,
                             'caps': caps, 'consts': consts})
    return recs, fails, time.time() - t0, seed, mode


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=40, help='instances per mode')
    ap.add_argument('--procs', type=int, default=2)
    ap.add_argument('--base', type=int, default=1000, help='first seed; instance i uses seed base+i in every mode')
    args = ap.parse_args()
    tasks = [(m, args.base + i) for m in MODES for i in range(args.n)]
    t0 = time.time()
    allrecs, allfails = [], []
    with Pool(processes=args.procs) as pool:
        for recs, fails, dt, seed, mode in pool.imap_unordered(work, tasks):
            allrecs += recs
            allfails += fails
            print(f'  done mode={mode} seed={seed} {dt:.1f}s', flush=True)
    print(f'all instances: {time.time() - t0:.1f}s, failed assertions: {len(allfails)}', flush=True)
    for f in allfails:
        print('ASSERTION FAILED', f, flush=True)

    rows = []
    cols = ['state Z=table', 'tmean', 'tcond', 'tsamp', 'best cap', 'best constant', 'gain']
    extra = ['state Z=OPT', 'state Z=1.5OPT']
    for mode in MODES:
        for K in KS:
            for T in TS:
                for cost in COSTS:
                    R = [r for r in allrecs if r['mode'] == mode and r['K'] == K and r['T'] == T and r['cost'] == cost]
                    if not R:
                        continue
                    opt = np.array([r['opt'] for r in R])
                    ratio = {nm: np.array([r['vals'][nm] / r['opt'] for r in R]) for nm in cols + extra}
                    print(f'{mode} K={K} T={T} c={cost} (n={len(R)}): OPT mean {opt.mean():.4f}'
                          + (f', UB mean {np.mean([r["ub"] for r in R]):.4f}' if cost == 0 else ''))
                    print('   share of OPT, mean (worst):  ' + ' | '.join(
                        f'{nm} {ratio[nm].mean():.3f} ({ratio[nm].min():.3f})' for nm in cols))
                    print('   state absolute values, mean: ' + ' | '.join(
                        f'{nm} {np.mean([r["vals"][nm] for r in R]):.4f}' for nm in extra)
                          + f' | rho {rho(K, T):.3f}')
                    rows.append(f'{mode} & {K} & {T} & {cost:g} & ' + ' & '.join(
                        f'{ratio[nm].mean():.3f} ({ratio[nm].min():.3f})' for nm in cols) + '\\\\\n')
    with open(OUT, 'w') as fh:
        fh.writelines(rows)
    print('wrote', OUT, 'rows', len(rows), flush=True)
    if allfails:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
