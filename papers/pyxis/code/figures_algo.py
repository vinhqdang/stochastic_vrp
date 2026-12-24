"""python figures_algo.py : figures that illustrate fleet pricing on one incident with an uneven hazard -> ../figures/sortie.pdf, ../figures/mission.pdf (prints the numbers used in the captions)"""
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
from engine import READINGS, fly, found_mass, marginal_gain, stop_dp
from instances import Params, incident
from policies import FleetPrice

FIG = os.path.join(os.path.dirname(os.path.abspath(__file__)), '../figures')
INC, SEED, K, T, FLOWN = 0, 4, 2, 12, 4      # incident, random numbers and launch shown; chosen because the first drone is lost early
P = Params(hz=.012, hz_a=1.5, hz_b=-1.125)
BLUE, ORANGE, AQUA, INK, GREY = '#257de0', '#f47230', '#00b894', '#191919', '#666666'
plt.rcParams.update({'font.size': 9, 'font.family': 'serif', 'axes.spines.top': False, 'axes.spines.right': False, 'pdf.fonttype': 42, 'axes.edgecolor': GREY, 'xtick.color': GREY, 'ytick.color': GREY, 'axes.labelcolor': INK})


def readings(I, r):
    """range of gauge readings that can occur after 1, 2, .. cells of route r"""
    g = I.grid
    use = np.cumsum([P.e_km * (g.d0[v] if i == 0 else g.D[r[i - 1], v]) + P.e_sweep for i, v in enumerate(r)])
    return np.maximum(0, 100 - use * (1 + 2.5 * P.cv_leg)), 100 - use * (1 - 2.5 * P.cv_leg)


def sortie_figure(I):
    pol = FleetPrice(I)
    z = np.zeros(I.C)
    pol._recompute(z, K, T)
    for r in run(I, SEED, FLOWN):
        z = r[-1]
    m = found_mass(I, z)
    cases = []
    for k, n, col, mk in ((1, T - FLOWN, BLUE, 'o'), (2, T - FLOWN, ORANGE, 's'), (2, 2, AQUA, 'D')):
        s = pol.plan(z, k, n)
        w = float(pol._price(k, n, m, s.gain))
        cases.append((k, n, col, mk, s, w))
        print(f'found mass {m:.3f} k={k} n={n} price {w:.4f} gain {s.gain:.4f} loss {s.loss:.3f} cells {len(s.route)}')
    g = I.grid
    N = int(g.i.max())
    H = np.full((2 * N + 1, 2 * N + 1), np.nan)
    H[g.j + N, g.i + N] = 100 * I.h
    cmap = LinearSegmentedColormap.from_list('g', ['#fafafa', '#5a5a5a'])
    fig, ax = plt.subplots(1, 4, figsize=(6.9, 2.55), gridspec_kw=dict(width_ratios=(1, 1, 1, 1.15)), constrained_layout=True)
    R = max(np.abs(np.r_[g.x[s.route], g.y[s.route]]).max() for *_, s, _ in cases) + .4
    e = (N + .5) * P.cell
    near = np.abs(np.arange(-N, N + 1)) * P.cell <= R
    vmax = np.nanpercentile(H[near][:, near], 98)
    for i, (a, (k, n, col, mk, s, w)) in enumerate(zip(ax, cases)):
        im = a.imshow(H, origin='lower', extent=(-e, e, -e, e), cmap=cmap, vmin=0, vmax=vmax, interpolation='nearest')
        x, y = np.r_[0, g.x[s.route]], np.r_[0, g.y[s.route]]
        a.plot(x, y, '-', c='w', lw=3)
        a.plot(x, y, '-', c=col, lw=1.6)
        home = np.hypot(np.diff(np.r_[x, 0]), np.diff(np.r_[y, 0])).sum() * P.e_km + len(s.route) * P.e_sweep
        print(f'mean energy of the whole route and the way home {home:.1f}')
        if home <= P.battery:
            a.plot([x[-1], 0], [y[-1], 0], ls=(0, (3, 2)), c=col, lw=1.1)
        a.scatter(x[1:], y[1:], s=17, c=col, marker=mk, edgecolors='w', linewidths=.7, zorder=3)
        a.plot(0, 0, '^', c=INK, ms=7, mec='w', zorder=4)
        a.set(xlim=(-R, R), ylim=(-R, R), xlabel='km')
        a.set_title(f'({"abc"[i]}) {k} drone{"s" * (k > 1)}, {n} flights\nleft: price {w:.3f}', fontsize=8.5)
        a.xaxis.set_major_locator(MaxNLocator(3, integer=True))
        a.yaxis.set_major_locator(MaxNLocator(3, integer=True))
        if i:
            a.set_yticklabels([])
    ax[0].set_ylabel('km')
    cb = fig.colorbar(im, ax=list(ax[:3]), location='bottom', fraction=.05, aspect=50, extend='max')
    cb.set_label('hazard of a cell (%)', fontsize=8)
    cb.outline.set_visible(False)
    r = cases[0][4].route
    lo, hi = readings(I, r)
    i = np.arange(1, len(r))
    a = ax[3]
    a.fill_between(i, lo[:-1], hi[:-1], color='#e4e4e4', lw=0, label='possible readings')
    for *_, col, mk, s, w in cases:
        cont = stop_dp(I, r, marginal_gain(I, z)[r], w)[3]
        t = np.full(len(i), np.nan)
        for j in i:
            ok = (READINGS >= lo[j - 1]) & (READINGS <= hi[j - 1])
            c = READINGS[ok & cont[j]]
            if c.size and c[0] <= READINGS[ok][0] + 1:       # flies on at every possible reading
                continue
            t[j - 1] = c[0] if c.size else hi[j - 1]
        print(f'price {w:.4f} turn back below', t.tolist(), 'range', np.round(lo[:-1]).tolist(), np.round(hi[:-1]).tolist())
        if np.isfinite(t).any():
            a.plot(i, t, '-', c=col, marker=mk, ms=4.5, lw=1.6, mec='w', mew=.6, label=f'price {w:.3f}')
    a.set(xlabel='cells searched', ylim=(0, 128), yticks=range(0, 101, 25))
    a.set_ylabel('gauge reading (%)', labelpad=1)
    a.xaxis.set_major_locator(MaxNLocator(5, integer=True))
    a.set_title('(d) route of (a): turn\nback below the line', fontsize=8.5)
    a.legend(frameon=False, fontsize=7.5, loc='upper right', borderaxespad=0)
    fig.savefig(FIG + '/sortie.pdf')


def run(I, seed, last=T):
    """one mission of fleet pricing, with the random numbers of engine.mission"""
    pol, looks, k, out = FleetPrice(I), np.zeros(I.C), K, []
    for t in range(1, last + 1):
        if not k:
            break
        n, m = T - t + 1, found_mass(I, looks)
        s = pol.plan(looks, k, n)
        w = float(pol._price(k, n, m, s.gain))
        comp, lost = fly(I, s.route, s.cont, np.random.default_rng([seed, t]))
        looks[comp] += 1
        out.append((t, k, w, s.loss, found_mass(I, looks), lost, looks.copy()))
        k -= lost
    return out


def mission_figure(I):
    o = run(I, SEED)
    for r in o:
        print('t=%d k=%d price %.3f loss prob %.3f found %.3f lost %d' % r[:6])
    t, k, w, l, f, lost = map(np.array, zip(*[r[:6] for r in o]))
    fig, ax = plt.subplots(1, 3, figsize=(6.8, 2.3), constrained_layout=True)
    for a, y, title in zip(ax, (w, 100 * l, f), ('(a) price of a drone', '(b) loss probability (%)', '(c) found mass after the flight')):
        a.plot(t, y, '-', c='#bbbbbb', lw=1.2, zorder=1)
        for kk, col, mk in ((2, ORANGE, 's'), (1, BLUE, 'o')):
            a.scatter(t[k == kk], y[k == kk], s=34, c=col, marker=mk, edgecolors='w', linewidths=.8, zorder=3)
        for u in t[lost == 1]:
            a.axvline(u + .5, c=GREY, lw=1, ls=(0, (5, 3)), zorder=0)
        a.set_title(title, fontsize=9)
        a.set(xlabel='flight', xlim=(.4, T + .7), ylim=(0, None))
        a.set_xticks(range(2, T + 1, 2))
    fig.legend(handles=[Line2D([], [], ls='', marker='s', c=ORANGE, ms=6, label='two drones at launch'), Line2D([], [], ls='', marker='o', c=BLUE, ms=6, label='last drone'), Line2D([], [], ls=(0, (5, 3)), c=GREY, lw=1, label='a drone is lost')], loc='outside lower center', ncol=3, frameon=False, fontsize=8)
    fig.savefig(FIG + '/mission.pdf')


if __name__ == '__main__':
    I = incident(INC, P)
    sortie_figure(I)
    mission_figure(I)
