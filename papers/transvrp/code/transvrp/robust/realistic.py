"""Scale check on the 62 benchmark routes (costs H_k, E_f from route_specs; NOT Q4).

Demand model for the advice law (illustrative only, product law as the theory
requires): p_k ~ N(pbar_k, (cv pbar_k)^2), d_k ~ N(dbar_k, (cv dbar_k)^2) independent,
g_k = p_k - d_k discretised to a unit u so that the load grid has about `grid` points,
support truncated at +-3 sd.  Run:
    PYTHONPATH=. python -m transvrp.robust.realistic
"""
from __future__ import annotations

import time

import numpy as np
from scipy.stats import norm

from .fast2 import StageGrid


def route_grid(route, spec, cv=0.3, grid=400):
    m = len(route.nodes)
    mu = route.pbar - route.dbar
    sd = cv * np.sqrt(route.pbar ** 2 + route.dbar ** 2)
    lo_tot = float(np.sum(np.minimum(mu - 3 * sd, 0)))
    u = (route.B - lo_tot) / grid
    gmin = int(np.floor((mu - 3 * sd).min() / u))
    gmax = int(np.ceil((mu + 3 * sd).max() / u))
    gv = np.arange(gmin, gmax + 1)
    P = []
    for k in range(m):
        edges = (np.concatenate([[-np.inf], gv[:-1] + 0.5, [np.inf]])) * u
        p = np.diff(norm.cdf(edges, mu[k], max(sd[k], 1e-9)))
        P.append(p / p.sum())
    B = int(np.floor(route.B / u))
    H = np.concatenate([[0.0], spec.H[: m - 1]])          # H[k], k = 1..m-1
    E = np.concatenate([[0.0], spec.E[:m]])               # E[f], f = 1..m
    return StageGrid(m, gv, P, B, H, E, int(np.floor(lo_tot / u)) - 1)


def main(n_mc=20000):
    from ..expa.paths import route_specs
    from ..reseq.gr0 import load_routes
    routes = load_routes()
    specs = {}
    rows = []
    for rt in routes:
        if rt.inst not in specs:
            specs[rt.inst] = {s.route_id: s for s in route_specs(rt.inst)}
        sp = specs[rt.inst][rt.route_id]
        sg = route_grid(rt, sp)
        t0 = time.perf_counter()
        rs = sg.rstar()
        t1 = time.perf_counter()
        Hbar = float(sg.H[1:sg.m].mean())
        r = rs + 0.1 * Hbar
        t2 = time.perf_counter()
        mean, se, vstar = sg.simulate_greedy(r, n=n_mc, seed=1)
        t3 = time.perf_counter()
        lb = sg.lower_bound(r, bins=40)
        t4 = time.perf_counter()
        rows.append(dict(m=sg.m, nW=sg.nW, nG=len(sg.g), rstar=rs / Hbar,
                         greedy=(mean - vstar) / Hbar, se=se / Hbar, lb=lb / Hbar,
                         t_rstar=t1 - t0, t_greedy=t3 - t2, t_lb=t4 - t3))
    a = {k: np.array([r_[k] for r_ in rows]) for k in rows[0]}
    print(f"routes {len(rows)}: m {a['m'].min()}..{a['m'].max()}, load grid {a['nW'].min()}.."
          f"{a['nW'].max()}, |G| {a['nG'].min()}..{a['nG'].max()}")
    print(f"r*/Hbar: median {np.median(a['rstar']):.3f}, range {a['rstar'].min():.3f}.."
          f"{a['rstar'].max():.3f}")
    print(f"at r = r* + 0.1 Hbar: consistency/Hbar greedy median {np.median(a['greedy']):.4f}"
          f" (MC se <= {a['se'].max():.4f}), certified LB median {np.median(a['lb']):.4f};"
          f" median gap {np.median(a['greedy'] - a['lb']):.4f}, max gap "
          f"{np.max(a['greedy'] - a['lb']):.4f}")
    print(f"time per route: r* median {np.median(a['t_rstar']):.3f}s max {a['t_rstar'].max():.3f}s;"
          f" greedy MC({n_mc}) median {np.median(a['t_greedy']):.3f}s; LB(40 bins) median "
          f"{np.median(a['t_lb']):.3f}s max {a['t_lb'].max():.3f}s")
    return rows


def ddp_demo(which=(0, 31, 61), iters=10, n_fwd=20, n_eval=4000, rel=0.1):
    """Budget-state DDP on a few benchmark routes (sorted by length): certified LB of the
    DDP cut model and of the box relaxation, Monte Carlo UB (common random numbers) of
    the DDP policy and of the greedy budget policy, at r = r* + rel * Hbar."""
    from ..expa.paths import route_specs
    from ..reseq.gr0 import load_routes
    from .sddp_grid import GridDDP, run
    routes = sorted(load_routes(), key=lambda x: len(x.nodes))
    for i in which:
        rt = routes[i]
        sp = {s.route_id: s for s in route_specs(rt.inst)}[rt.route_id]
        sg = route_grid(rt, sp)
        Hbar = float(sg.H[1:sg.m].mean())
        r = sg.rstar() + rel * Hbar
        t0 = time.perf_counter()
        hist, ub, se, ev = run(sg, r, iters=iters, n_fwd=n_fwd, n_eval=n_eval, seed=3)
        t1 = time.perf_counter()
        d = GridDDP(sg, r)
        bc = d.bayes_cost(ev)
        # pathwise greedy cost on the same paths
        gcost = _greedy_pathwise(sg, r, ev)
        gd = gcost - bc
        lb_box = sg.lower_bound(r, bins=40)
        print(f"route m={sg.m} |G|={len(sg.g)} grid={sg.nW}: r*/Hbar={(r / Hbar - rel):.3f}; "
              f"consistency/Hbar: DDP LB {hist[-1] / Hbar:.4f} (iters {[round(h / Hbar, 4) for h in hist]}), "
              f"box LB {lb_box / Hbar:.4f}, DDP policy UB {ub / Hbar:.4f}+-{se / Hbar:.4f}, "
              f"greedy UB {gd.mean() / Hbar:.4f}+-{gd.std() / np.sqrt(len(gd)) / Hbar:.4f}; "
              f"DDP time {t1 - t0:.0f}s", flush=True)


def _greedy_pathwise(sg, r, g_paths):
    """Pathwise cost of the greedy budget policy (same logic as simulate_greedy)."""
    from .fast2 import MaxAffine
    req = sg.requirements()
    _, act = sg.bayes()
    n, m = len(g_paths), sg.m
    w = np.zeros(n, int); c = np.ones(n); phi = np.zeros(n); cost = np.zeros(n)
    alive = np.ones(n, bool)
    for k in range(1, m + 1):
        w = w + g_paths[:, k - 1]
        br = alive & (w > sg.B)
        cost[br] += c[br] * sg.E[k]
        alive &= ~br
        if k == m:
            break
        wi = np.clip(w - sg.wlo, 0, sg.nW - 1)
        if k > 1:
            phi = phi + (sg.H[k - 1] - sg.H[k]) * c
        f = MaxAffine(req[k].S, req[k].b[wi])
        lo, hi = f.interval(phi + r, c)
        tgt = np.where(act[k][wi], 0.0, c)
        cn = np.where(alive, np.minimum(np.maximum(tgt, lo), hi), c)
        cost[alive] += (c - cn)[alive] * sg.H[k]
        c = cn
    return cost


if __name__ == "__main__":
    import sys
    ddp_demo() if "ddp" in sys.argv[1:] else main()
