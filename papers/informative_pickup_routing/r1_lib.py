"""Shared helpers for the R1 revision experiments (see R1_RESULTS.md).

* joint_regret / joint_cost: expected dispatch cost under the day-aligned empirical joint law of the fitted
  scores (every route's score on training day d), by exact day-by-day matching, versus the independent
  (product-of-marginals) law that DispatchMenus and all theorems assume.
* paired_certificate: the paper's paired-sample certificate (Theorem 7 range W(a), Hoeffding radius) for a
  single proposed plan against the reference plan.  It samples the *fitted* laws (a simulation).
* summary statistics used by R1-b/c.
"""

from itertools import product
from math import log, sqrt

import numpy as np

from dispatch_bounds import matching_components, matching_values
from dispatch_milp import option_rows
from dispatch_screening import matching_envelope, potential_edge_rewards
from fleet_batches import Signal
from route_menus import RouteOption

TOL = 1e-9
ENUM_CAP = 4000


# ---------------------------------------------------------------- aligned joint law
def joint_tensor(scores, charges):
    """scores[i]: (options, days); charges[i]: (options, standbys) -> list of (options, days, standbys) rewards."""
    out = []
    for s, c in zip(scores, charges):
        s = np.asarray(s, float)
        c = np.asarray(c, float)
        w = s[:, :, None] - c[:, None, :]
        w = np.where(np.isfinite(c)[:, None, :], w, 0.0)
        out.append(np.maximum(w, 0.0))
    return out


def joint_cost(menus, rewards, plan, routes=None, standbys=None):
    """Expected cost under the aligned law of the sub-fleet `routes` using only standbys `standbys`."""
    routes = list(range(len(menus))) if routes is None else list(routes)
    prim = sum(menus[i][plan[i]].cost for i in routes)
    if not routes:
        return prim
    w = np.stack([rewards[i][plan[i]] for i in routes], axis=1)  # days, routes, standbys
    if standbys is not None:
        w = w[:, :, list(standbys)]
    return prim - float(matching_values(w).mean())


def joint_regret(menus, scores, charges, prior, cap=ENUM_CAP):
    """Regret of `prior` under the aligned joint law: cost(prior) - min over plans.

    Exact when every matching component has at most `cap` plans (decomposition: positive-edge components of the
    option-maximal rewards do not interact under any plan, so costs add across components for every day).
    Otherwise a coordinate-descent value (a lower bound on regret), flagged by exact=False.
    Returns (regret, exact, best_plan).
    """
    rewards = joint_tensor(scores, charges)
    maxima = np.array([r.max(axis=(0, 1)) for r in rewards])
    comps = matching_components(maxima)
    in_comp = {i for rows, _ in comps for i in rows}
    best = list(prior)
    regret, exact = 0.0, True
    for i, menu in enumerate(menus):
        if i not in in_comp:
            j = min(range(len(menu)), key=lambda a: menu[a].cost)
            regret += menu[prior[i]].cost - menu[j].cost
            best[i] = j
    for rows, standbys in comps:
        sizes = [len(menus[i]) for i in rows]
        total = int(np.prod(sizes))
        base = joint_cost(menus, rewards, prior, rows, standbys)
        if total <= cap:
            opt, arg = base, tuple(prior[i] for i in rows)
            for combo in product(*(range(s) for s in sizes)):
                trial = list(prior)
                for i, a in zip(rows, combo):
                    trial[i] = a
                v = joint_cost(menus, rewards, trial, rows, standbys)
                if v < opt - 1e-12:
                    opt, arg = v, combo
            for i, a in zip(rows, arg):
                best[i] = a
        else:
            exact = False
            trial, opt = list(prior), base
            improved = True
            while improved:
                improved = False
                for i in rows:
                    for a in range(len(menus[i])):
                        cand = list(trial)
                        cand[i] = a
                        v = joint_cost(menus, rewards, cand, rows, standbys)
                        if v < opt - 1e-12:
                            trial, opt, improved = cand, v, True
            for i in rows:
                best[i] = trial[i]
        regret += base - opt
    return max(regret, 0.0), exact, tuple(best)


# ---------------------------------------------------------------- paired certificate (single proposed plan)
def paired_certificate(model, reference, candidate, samples=2000, delta=0.05, seed=0):
    """Return (estimate, span, lower, upper) for the improvement of `candidate` over `reference`.

    Same construction as dispatch_paired_search.solve restricted to the two-plan set {reference, candidate}:
    deterministic primary-cost difference + paired sample mean of matching values, drawn independently across
    routes from the fitted laws; radius = W * sqrt(log(2/delta)/(2 m)), W = sum over changing routes of the
    one-row envelope widths.  `lower = estimate - radius` must be positive to adopt the change.
    """
    changing = [i for i, (a, b) in enumerate(zip(reference, candidate)) if a != b]
    if not changing:
        return 0.0, 0.0, 0.0, 0.0
    retained = [(reference[i], candidate[i]) if i in changing else (reference[i],) for i in range(len(reference))]
    fixed = [option_rows([model.menus[i][a] for a in sel], model.charges[i][list(sel)])
             for i, sel in enumerate(retained)]
    extrema = np.array([np.asarray([s for s, _ in law]).max(axis=(0, 1)) for law in fixed])
    components = matching_components(extrema)
    gain = -sum(model.menus[i][candidate[i]].cost - model.menus[i][reference[i]].cost for i in changing)
    rivals_all = potential_edge_rewards(model)
    deterministic = RouteOption(0, Signal(((0, 1),), 0))
    span = 0.0
    for i in changing:
        rivals = np.delete(rivals_all, i, axis=0)
        up = down = 0.0
        for state, _ in fixed[i]:
            before = np.where(np.asarray(state[0]) > 0, -np.asarray(state[0]), np.inf)
            after = np.where(np.asarray(state[1]) > 0, -np.asarray(state[1]), np.inf)
            up = max(up, matching_envelope(deterministic, deterministic, after, before, rivals))
            down = max(down, matching_envelope(deterministic, deterministic, before, after, rivals))
        span += up + down
    rng = np.random.default_rng(seed)
    cases = []
    for rows, standbys in components:
        if any(i in changing for i in rows):
            local = tuple(np.asarray([s for s, _ in fixed[i]])[:, :, standbys] for i in rows)
            cdfs = tuple(np.cumsum([p for _, p in fixed[i]])[:-1] for i in rows)
            cases.append((rows, local, cdfs))
    est = gain
    for start in range(0, samples, 512):
        m = min(512, samples - start)
        draws = rng.random((m, len(model.menus)))
        for rows, local, cdfs in cases:
            states = [np.searchsorted(cdf, draws[:, i]) for i, cdf in zip(rows, cdfs)]
            mats = [v[s] for v, s in zip(local, states)]
            def value(pick):
                w = np.stack([mat[:, pick(i)] for i, mat in zip(rows, mats)], axis=1)
                return matching_values(w)
            ref = value(lambda i: 0)
            new = value(lambda i: 1 if i in changing else 0)
            est += float((new - ref).sum() / samples)
    radius = span * sqrt(log(2.0 / delta) / (2 * samples))
    return est, span, est - radius, est + radius


# ---------------------------------------------------------------- statistics
def trimmed_mean(x, p=0.10):
    x = np.sort(np.asarray(x, float))
    k = int(np.floor(p * len(x)))
    return float(x[k:len(x) - k].mean()) if len(x) - 2 * k > 0 else float(x.mean())


def top_share(x, frac):
    """Share of the total sum carried by the top `frac` of cells (ranked by value); ceil(frac*n) cells."""
    x = np.sort(np.asarray(x, float))[::-1]
    k = max(1, int(np.ceil(frac * len(x))))
    tot = x.sum()
    return float(x[:k].sum() / tot) if tot != 0 else float("nan")


def mean_excluding_top(x, frac):
    """Mean of the cells outside the top `frac` (ceil(frac*n) cells, ranked by value)."""
    x = np.sort(np.asarray(x, float))[::-1]
    k = max(1, int(np.ceil(frac * len(x))))
    return float(x[k:].mean()) if len(x) > k else float("nan")


def day_bootstrap(days, values, B=2000, seed=0):
    """Day-cluster bootstrap: resample days with replacement, take all cells of drawn days.
    Returns (ci_mean, ci_trimmed) percentile 95% intervals."""
    values = np.asarray(values, float)
    days = np.asarray(days)
    uniq, inv = np.unique(days, return_inverse=True)
    groups = [values[inv == k] for k in range(len(uniq))]
    rng = np.random.default_rng(seed)
    sums = np.array([g.sum() for g in groups])
    cnts = np.array([len(g) for g in groups])
    idx = rng.integers(0, len(uniq), size=(B, len(uniq)))
    means = sums[idx].sum(1) / cnts[idx].sum(1)
    tms = np.empty(B)
    for b in range(B):
        tms[b] = trimmed_mean(np.concatenate([groups[k] for k in idx[b]]))
    return (tuple(np.percentile(means, [2.5, 97.5])), tuple(np.percentile(tms, [2.5, 97.5])))


def describe(days, values, B=2000, seed=0):
    v = np.asarray(values, float)
    if len(v) == 0:
        return {"n": 0}
    (ml, mh), (tl, th) = day_bootstrap(days, v, B, seed)
    return {"n": len(v), "share_pos": float((v > TOL).mean()), "share_neg": float((v < -TOL).mean()),
            "share_zero": float((np.abs(v) <= TOL).mean()), "median": float(np.median(v)),
            "trim10": trimmed_mean(v), "mean": float(v.mean()), "mean_lo": ml, "mean_hi": mh,
            "trim_lo": tl, "trim_hi": th, "top1_share": top_share(v, 0.01), "top5_share": top_share(v, 0.05),
            "mean_excl_top5": mean_excluding_top(v, 0.05)}


# ---------------------------------------------------------------- load de-duplication (R1-a)
def split_divisor(area, mode, route_areas, region_areas):
    """Number of pending tasks that share `area`'s count series.

    mode 'none'   -> 1 (submitted E4: every task carries the full area series);
    mode 'route'  -> tasks of the same area within the route (`route_areas`, a Counter);
    mode 'region' -> tasks of that area over all couriers pending at the snapshot (`region_areas`, a Counter).
    The series of each task is the area series divided by this number, so loads of an area sum to the area count.
    """
    if area is None or mode == "none":
        return 1.0
    counter = route_areas if mode == "route" else region_areas
    return float(max(1, counter[area]))
