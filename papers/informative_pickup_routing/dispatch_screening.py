"""Price-robust certificates for early-visit changes before stochastic search."""

from collections import defaultdict
from math import fsum, inf, prod

import numpy as np
from scipy.optimize import linear_sum_assignment

from dispatch_milp import option_rows


def opportunity_threshold_bound(new, current, new_fees, current_fees, caps):
    """Maximum expected reward gain under the componentwise standby price caps."""
    new_sites = np.flatnonzero(np.isfinite(new_fees))
    old_sites = np.flatnonzero(np.isfinite(current_fees))
    current_ceilings = current_fees + caps
    new_ceilings = new_fees + caps

    def surplus(option, threshold):
        return fsum(p * max(0.0, z - threshold) for z, p in option.signal.outcomes)

    if not len(new_sites):
        return -surplus(current, min(current_ceilings, default=inf)), np.array(caps)
    if not len(old_sites):
        return surplus(new, min(new_fees, default=inf)), np.zeros_like(caps)

    best, prices = -inf, None
    cap_threshold = min(new_ceilings)
    for b in new_sites:
        limit = min(caps[b], cap_threshold - new_fees[b])
        if limit < 0:
            continue
        competitor = min((current_ceilings[k] for k in old_sites if k != b), default=inf)
        breakpoints = {0.0, limit}
        breakpoints.update(z - new_fees[b] for z, _ in new.signal.outcomes)
        if np.isfinite(current_fees[b]):
            breakpoints.add(competitor - current_fees[b])
            breakpoints.update(z - current_fees[b] for z, _ in current.signal.outcomes)
        for q in breakpoints:
            if not 0 <= q <= limit:
                continue
            old_threshold = min(current_fees[b] + q, competitor)
            gain = surplus(new, new_fees[b] + q) - surplus(current, old_threshold)
            if gain > best:
                best = gain
                prices = np.array(caps)
                prices[b] = q
    return best, prices


def matching_envelope(new, current, new_fees, current_fees, rivals):
    """Exact price envelope when a rival matching must support all positive prices."""
    new_sites = np.flatnonzero(np.isfinite(new_fees))
    old_sites = np.flatnonzero(np.isfinite(current_fees))
    caps = rivals.max(axis=0, initial=0)
    if not len(old_sites):
        return opportunity_threshold_bound(new, current, new_fees, current_fees, caps)[0]

    def fits(required):
        positive = required > 0
        size = np.count_nonzero(positive)
        if size > len(rivals):
            return False
        compatible = rivals[:, positive] >= required[positive]
        x, y = linear_sum_assignment(compatible, maximize=True)
        return np.count_nonzero(compatible[x, y]) == size

    def surplus(option, threshold):
        return fsum(p * max(0, z - threshold) for z, p in option.signal.outcomes)

    old_min, old_max = min(current_fees), min(current_fees + caps)
    heights = {old_min, old_max, *(z for z, _ in current.signal.outcomes)}
    for k in old_sites:
        heights.add(current_fees[k])
        heights.update(current_fees[k] + rivals[:, k])
    heights = [t for t in heights if old_min <= t <= old_max]
    if not len(new_sites):
        threshold = max(t for t in heights if fits(np.maximum(0, t - current_fees)))
        return -surplus(current, threshold)

    best = -inf
    for b in new_sites:
        q_max = min(caps[b], min(new_fees + caps) - new_fees[b])
        if q_max < 0:
            continue
        depths = {0.0, q_max, *(z - new_fees[b] for z, _ in new.signal.outcomes)}
        for k in new_sites:
            shift = new_fees[k] - new_fees[b]
            depths.add(shift)
            depths.update(rivals[:, k] + shift)
        depths = [q for q in depths if 0 <= q <= q_max]
        points = set((q, t) for q in depths for t in heights)
        if np.isfinite(current_fees[b]):
            points.update((q, current_fees[b] + q) for q in depths)
            points.update((t - current_fees[b], t) for t in heights)
        for q, t in points:
            if not (0 <= q <= q_max and old_min <= t <= old_max and t <= current_fees[b] + q + 1e-10):
                continue
            required = np.maximum(0, np.maximum(new_fees[b] + q - new_fees, t - current_fees))
            required[b] = q
            # Matching feasibility at breakpoint arithmetic uses a one-sided tolerance.
            if fits(np.maximum(0, required - 1e-10)):
                best = max(best, surplus(new, new_fees[b] + q) - surplus(current, t))
    return best


def potential_edge_rewards(model):
    """Maximum attainable reward for each route and standby over its menu."""
    return np.array([np.maximum(0, np.max(
        np.array([max(z for z, _ in a.signal.outcomes) for a in menu])[:, None] - fee, axis=0))
        for menu, fee in zip(model.menus, model.charges)])


def price_caps(model):
    """Largest potential reward at each standby after omitting the focal route."""
    potential = potential_edge_rewards(model)
    zeros = np.zeros((1, model.standbys))
    before = np.maximum.accumulate(np.vstack((zeros, potential)), axis=0)[:-1]
    after = np.maximum.accumulate(np.vstack((zeros, potential[::-1])), axis=0)[-2::-1]
    return np.maximum(before, after)


def _tiered_bound(laws, focal, new, current, fees, baseline_fees, caps, rivals):
    relevant = np.isfinite(fees) | np.isfinite(baseline_fees)
    if not relevant.any():
        return 0.0
    events = defaultdict(list)
    for j, law in enumerate(laws):
        if j != focal:
            for state, mass in law:
                max_reward = float(np.asarray(state)[:, relevant].max())
                events[max_reward].append((j, mass))
    if not events:
        return opportunity_threshold_bound(new, current, fees, baseline_fees, np.zeros_like(caps))[0]
    cdf = [0.0] * len(laws)
    cdf[focal] = 1.0
    previous = 0.0
    contributions = []
    levels = sorted(events)
    for t in levels:
        for j, p in events[t]:
            cdf[j] += p
        mass = 1.0 if t == levels[-1] else min(1.0, prod(cdf))
        if mass > previous:
            if rivals is None:
                value, _ = opportunity_threshold_bound(new, current, fees, baseline_fees, np.minimum(caps, t))
            else:
                value = matching_envelope(new, current, fees, baseline_fees, np.minimum(rivals, t))
            contributions.append((mass - previous) * value)
            previous = mass
    return fsum(contributions)


def plan_gains(model, plan, *, probabilistic=False, compatible=False):
    """Per-route robust net upper gains and total certified improvement room."""
    if len(plan) != len(model.menus) or any(a not in allowed for a, allowed in zip(plan, model.options)):
        raise ValueError("Select one feasible option per route")
    laws = [option_rows(menu, fees) for menu, fees in zip(model.menus, model.charges)] if probabilistic else None
    potential = potential_edge_rewards(model) if compatible else None
    bounds = []
    for i, (menu, fees, c, caps) in enumerate(zip(model.menus, model.charges, plan, price_caps(model))):
        rivals = None if potential is None else np.delete(potential, i, axis=0)
        alternatives = []
        for a, option in enumerate(menu):
            if a == c:
                alternatives.append(0.0)
                continue
            value, _ = opportunity_threshold_bound(option, menu[c], fees[a], fees[c], caps)
            if rivals is not None:
                value = min(value, matching_envelope(option, menu[c], fees[a], fees[c],
                                                     rivals))
            if laws is not None:
                value = min(value, _tiered_bound(laws, i, option, menu[c], fees[a], fees[c], caps, rivals))
            alternatives.append(value - (option.cost - menu[c].cost))
        bounds.append(tuple(alternatives))
    return tuple(bounds), fsum(max(row) for row in bounds)
