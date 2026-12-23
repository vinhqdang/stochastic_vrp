"""Revision 1, section C: numerical checks of the index rule with repeated looks and of the state price under an erring oracle.

python theory_r1.py

1. Index rule. Three cells, at most two completed looks per cell, K = 1..4 drones, 1000 random instances.
   A look at cell v with m completed looks has conditional gain g[v,m] (nonincreasing in m) on completion and a joint law
   of completion A and loss L: P(A=0,L=1)=x_v, P(A=1,L=1)=y_v, P(A=1,L=0)=1-x_v-y_v, P(A=0,L=0)=0 (the law is fixed per cell).
   Expected gain of a look: g(1-x); loss probability lam = x+y; index g(1-x)/lam. A lost look that did not complete changes
   nothing but the drone count. The index rule flies the look with the largest index among the cells with m < 2.
   Shortfall = exact optimum minus index-rule value.

2. State price with an oracle that errs. General instances as in section B with four sorties, T=4, K in {1,2}, 200 instances
   (modes cycle over instances). Cost 0. Z = u * OPT with u in [.5,2]; eps in [0,.05] per instance. In every state the
   candidate set is {sorties and skip with score >= best - eps}, best = max(0, max score); the rule picks one uniformly
   at random. Expected value and expected sum of b_{n-1} * realised error are computed exactly by recursion over the
   randomised choices. Check: value >= rho Z - (1-(1-1/T)^T) max(0, Z-OPT) - E[sum b_{n-1} e].
"""
import numpy as np

import small_general as sg
from theory_check import rho


# --------------------------------------------------------------------------- #
# 1. index rule with repeated looks
# --------------------------------------------------------------------------- #
def index_instance(rng):
    C, reps = 3, 2
    g0 = rng.uniform(.05, 1., C)
    g1 = g0 * rng.uniform(0., 1., C)                # gains nonincreasing in the number of completed looks
    G = np.stack([g0, g1], axis=1)
    lam = rng.uniform(.02, .9, C)
    x = lam * rng.uniform(0., 1., C)                # P(A=0, L=1)
    y = lam - x                                     # P(A=1, L=1)
    return C, reps, G, x, y


def index_values(C, reps, G, x, y, K):
    """exact optimum and index-rule value from the state (0,...,0) with K drones"""
    lam = x + y
    P1 = 1 - x                                      # P(A=1)

    def step(c, v):
        cn = c[:v] + (c[v] + 1,) + c[v + 1:]
        return cn, G[v, c[v]] * P1[v]

    def opt(c, k, memo):
        if k == 0:
            return 0.
        key = (c, k)
        if key in memo:
            return memo[key]
        best = 0.
        for v in range(C):
            if c[v] < reps:
                cn, gain = step(c, v)
                val = gain + (1 - lam[v]) * opt(cn, k, memo) + y[v] * opt(cn, k - 1, memo) + x[v] * opt(c, k - 1, memo)
                best = max(best, val)
        memo[key] = best
        return best

    def idx(c, k, memo):
        if k == 0:
            return 0.
        key = (c, k)
        if key in memo:
            return memo[key]
        cand = [v for v in range(C) if c[v] < reps]
        if not cand:
            memo[key] = 0.
            return 0.
        v = max(cand, key=lambda v: G[v, c[v]] * P1[v] / lam[v])
        cn, gain = step(c, v)
        val = gain + (1 - lam[v]) * idx(cn, k, memo) + y[v] * idx(cn, k - 1, memo) + x[v] * idx(c, k - 1, memo)
        memo[key] = val
        return val

    c0 = (0,) * C
    return opt(c0, K, {}), idx(c0, K, {})


def index_check(n_inst=1000, seed=20261223):
    rng = np.random.default_rng(seed)
    worst, worst_at, worst_neg = -np.inf, None, np.inf
    count = 0
    for it in range(n_inst):
        C, reps, G, x, y = index_instance(rng)
        for K in range(1, 5):
            o, i = index_values(C, reps, G, x, y, K)
            count += 1
            if o - i > worst:
                worst, worst_at = o - i, (it, K)
            worst_neg = min(worst_neg, o - i)
    return worst, worst_at, worst_neg, count


# --------------------------------------------------------------------------- #
# 2. state price with an erring oracle
# --------------------------------------------------------------------------- #
def rule_value(inst, K, T, Z, eps, a):
    """exact expected value of the erring rule and E[sum_n b_{n-1} realised error], cost 0"""
    memo = {}

    def R(c, k, n):
        if k <= 0 or n <= 0:
            return 0., 0.
        key = (c, k, n)
        if key in memo:
            return memo[key]
        st = sg.stats(inst, c)
        b = (1 - 1 / T) ** (n - 1)
        w = Z * (a[k, n - 1] - a[k - 1, n - 1]) / (1 - 1 / T) ** (n - 1)
        scores = [r['g'] - w * r['lam'] for r in st['s']]
        best = max(0., max(scores))
        options = [None] + list(range(len(scores)))
        sc = {None: 0.}
        for i, s in enumerate(scores):
            sc[i] = s
        cand = [o for o in options if sc[o] >= best - eps - 1e-15]
        tot_v, tot_e = 0., 0.
        for o in cand:
            if o is None:
                v, e = R(c, k, n - 1)
                err = best - 0.
                tot_v += v
                tot_e += b * err + e
            else:
                r = st['s'][o]
                v, e = 0., 0.
                for p, d, cn, lost in r['outs']:
                    vv, ee = R(cn, k - int(lost), n - 1)
                    v += p * (d + vv)
                    e += p * ee
                err = best - scores[o]
                tot_v += v
                tot_e += b * err + e
        out = (tot_v / len(cand), tot_e / len(cand))
        memo[key] = out
        return out

    return R((0,) * sg.NCELL, K, T)


def oracle_check(n_inst=200, T=4, seed=20261224):
    rng = np.random.default_rng(seed)
    margins = []
    worst = (np.inf, None)
    eps0_gap = 0.
    for i in range(n_inst):
        mode = sg.MODES[(i // 2) % 3]
        K = 1 + (i % 2)
        inst = sg.make_instance(2000 + i, mode, nsort=4)
        opt = sg.run_value(inst, 0., K, T)
        Z = float(rng.uniform(.5, 2.) * opt)
        eps = float(rng.uniform(0., .05))
        a = sg.state_a(K, T)
        val, err = rule_value(inst, K, T, Z, eps, a)
        pen = (1 - (1 - 1 / T) ** T) * max(0., Z - opt)
        rhs = rho(K, T) * Z - pen - err
        margin = val - rhs
        margins.append(margin)
        if margin < worst[0]:
            worst = (margin, (i, mode, K, round(eps, 4), round(Z, 4), round(opt, 4)))
        # consistency: with eps = 0 the erring rule is the state price rule of section B
        v0, e0 = rule_value(inst, K, T, Z, 0., a)
        ref = sg.run_value(inst, 0., K, T, sg.ch_state(Z, a, 0., T))
        eps0_gap = max(eps0_gap, abs(v0 - ref))
    margins = np.array(margins)
    return worst, margins, eps0_gap


if __name__ == '__main__':
    w, at, neg, cnt = index_check()
    print('1. index rule, 1000 random instances, 3 cells, <= 2 completed looks per cell, K = 1..4')
    print('   comparisons %d; largest shortfall (optimum - index rule) %.3e at (instance, K) = %s' % (cnt, w, at))
    print('   smallest difference (optimum - index rule) %.3e (negative would mean the index rule beats the optimum)' % neg)
    assert w <= 1e-9 and neg >= -1e-9, 'index rule check failed'
    worst, margins, gap = oracle_check()
    print('2. state price with an erring oracle: 200 instances, T=4, K in {1,2}, cost 0')
    print('   smallest margin over the guarantee %.6f at (instance, mode, K, eps, Z, OPT) = %s' % (worst[0], worst[1]))
    print('   mean margin %.6f, median margin %.6f, instances with margin < 0: %d' % (
        margins.mean(), np.median(margins), int((margins < -1e-9).sum())))
    print('   consistency with eps = 0 (section B state rule): largest difference %.3e' % gap)
    assert worst[0] >= -1e-9, 'oracle guarantee failed'
    assert gap <= 1e-9, 'erring rule with eps = 0 does not reproduce the state rule'
    print('all assertions hold')
