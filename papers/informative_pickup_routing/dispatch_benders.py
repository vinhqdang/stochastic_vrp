"""Exact integer Benders search using the selected plan's score states."""

from math import fsum, prod
from time import perf_counter

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

from dispatch_bounds import assignment_value, matching_components, matching_values
from dispatch_milp import option_rows
from dispatch_profiles import profile_cut


def dispatch_cut(laws, plan, scenario_limit, deadline=np.inf, *, projected=True):
    """Return a tight affine upper bound on expected recourse at plan."""
    groups = []
    for law, a in zip(laws, plan):
        by_selected = {}
        for state, probability in law:
            key = state[a] if projected else state
            by_selected.setdefault(key, []).append((np.asarray(state), probability))
        groups.append(tuple((tuple(support[0][0][a]), fsum(p for _, p in support), support)
                            for support in by_selected.values()))
    size = prod(map(len, groups))
    if size > scenario_limit:
        return None

    intercept = 0.0
    coefficients = [np.zeros(len(law[0][0])) for law in laws]
    expected = 0.0
    spans = [prod(map(len, groups[i + 1:])) for i in range(len(groups))]
    for start in range(0, size, 1024):
        if perf_counter() >= deadline:
            return None
        scenarios = np.arange(start, min(start + 1024, size))
        # Large products can have strides beyond NumPy's integer range.
        last = int(scenarios[-1])
        indices = [scenarios // span % len(group) if span <= last else np.zeros_like(scenarios)
                   for group, span in zip(groups, spans)]
        chosen = np.stack([np.asarray([w for w, _, _ in group])[index]
                           for group, index in zip(groups, indices)], axis=1)
        masses = np.prod([np.asarray([p for _, p, _ in group])[index]
                          for group, index in zip(groups, indices)], axis=0)
        saving = matching_values(chosen)
        prices = np.empty((len(saving), chosen.shape[-1]))
        for b in range(chosen.shape[-1]):
            removed = chosen.copy()
            removed[:, :, b] = 0
            prices[:, b] = np.maximum(0, saving - matching_values(removed))
        intercept += masses @ prices.sum(axis=1)
        expected += masses @ saving
        for i, (group, index) in enumerate(zip(groups, indices)):
            for g, (_, mass, support) in enumerate(group):
                mask = index == g
                if not mask.any():
                    continue
                local_prices, local_masses = prices[mask], masses[mask] / mass
                for state, probability in support:
                    gains = np.maximum(0, (state - local_prices[:, None, :]).max(axis=2))
                    coefficients[i] += probability * (local_masses @ gains)
    assert np.isclose(intercept + sum(row[a] for row, a in zip(coefficients, plan)), expected,
                      rtol=0, atol=1e-8 * max(1, abs(expected)))
    return intercept, np.concatenate(coefficients), expected


def separate(laws, plan, deadline, scenario_limit, projected, separator, grid):
    if separator == "projected":
        return dispatch_cut(laws, plan, scenario_limit, deadline, projected=projected)

    selected_states = prod(len({state[a] for state, _ in law}) for law, a in zip(laws, plan))
    standbys = len(laws[0][0][0][0])
    if separator in ("profile", "rounded") or (
        standbys <= 4 and selected_states > min(2048, scenario_limit)
    ):
        result = profile_cut(laws, plan, grid=grid, deadline=deadline, state_limit=8192, cell_limit=2_000_000)
        if result is not None:
            intercept, coefficients, lower_recourse, _, _ = result
            return intercept, coefficients, lower_recourse
        if separator in ("profile", "rounded"):
            return None
    return dispatch_cut(laws, plan, scenario_limit, deadline, projected=projected)


def solve_component(menus, laws, initial, deadline, scenario_limit, tolerance, projected, separator, grid):
    lengths = [len(menu) for menu in menus]
    costs = [np.asarray([option.cost for option in menu]) for menu in menus]
    offsets = np.cumsum([0, *lengths])
    n_options = offsets[-1]
    equations = np.zeros((len(menus), n_options + 1))
    for i, (lo, hi) in enumerate(zip(offsets, offsets[1:])):
        equations[i, lo:hi] = 1
    objective = np.append(np.concatenate(costs), -1)
    maxima = np.asarray([np.max([state for state, _ in law], axis=(0, 1)) for law in laws])
    theta_limit = assignment_value(maxima)
    bounds = Bounds(0, np.append(np.ones(n_options), theta_limit))
    integral = np.arange(n_options + 1) < n_options
    cuts = [equations]
    lower_rows = [np.ones(len(menus))]
    upper_rows = [np.ones(len(menus))]
    best, lower, evaluations = np.inf, sum(min(row) for row in costs) - theta_limit, 0
    plan = initial
    incumbent = None
    evaluated = set()
    while perf_counter() < deadline and plan not in evaluated:
        cut = separate(laws, plan, deadline, scenario_limit, projected, separator, grid)
        if cut is None:
            break
        intercept, coefficients, lower_recourse = cut
        evaluated.add(plan)
        evaluations += 1
        value = fsum(row[a] for row, a in zip(costs, plan)) - lower_recourse
        if value < best:
            best, incumbent = value, plan
        if best <= lower + tolerance:
            break
        cuts.append(np.append(-coefficients, 1)[None, :])
        lower_rows.append(np.asarray([-np.inf]))
        upper_rows.append(np.asarray([intercept]))

        time_left = deadline - perf_counter()
        if time_left <= 0:
            break
        settings = {"mip_rel_gap": 0.0}
        if np.isfinite(time_left):
            settings["time_limit"] = time_left
        constraint = LinearConstraint(np.concatenate(cuts), np.concatenate(lower_rows),
                                      np.concatenate(upper_rows))
        master = milp(objective, integrality=integral, bounds=bounds,
                      constraints=constraint, options=settings)
        if master.status not in (0, 1):
            raise RuntimeError(master.message)
        dual = master.get("mip_dual_bound")
        if master.status == 0:
            lower = max(lower, master.fun)
        elif dual is not None:
            lower = max(lower, dual)
        if master.x is None or best <= lower + tolerance:
            break
        plan = tuple(int(master.x[lo:hi].argmax()) for lo, hi in zip(offsets, offsets[1:]))
    return best, min(best, lower), evaluations, incumbent


def solve(model, *, time_limit=np.inf, scenario_limit=65_536, tolerance=1e-7,
          projected=True, separator="projected", grid=None, return_plan=False):
    """Return cost bounds and cut count. Optionally append the incumbent choices."""
    if separator not in ("projected", "profile", "hybrid", "rounded"):
        raise ValueError("Unknown Benders separator")
    if separator == "rounded" and (grid is None or not np.isfinite(grid) or grid <= 0):
        raise ValueError("The rounded separator requires a positive finite grid")
    if separator != "rounded" and grid is not None:
        raise ValueError("A grid is available only with the rounded separator")
    if separator != "projected" and not projected:
        raise ValueError("Full-state enumeration applies only to the projected separator")
    deadline = perf_counter() + time_limit
    laws = [option_rows(menu, charge) for menu, charge in zip(model.menus, model.charges)]
    maxima = np.asarray([np.max([state for state, _ in law], axis=(0, 1)) for law in laws])
    components = matching_components(maxima)
    active = {i for routes, _ in components for i in routes}
    best = lower = fsum(min(option.cost for option in menu)
                       for i, menu in enumerate(model.menus) if i not in active)
    primary = model.prior_plan()
    cuts = 0
    incumbent = list(primary)
    complete_incumbent = True
    for routes, standbys in components:
        local_laws = [
            [(tuple(tuple(weights[b] for b in standbys) for weights in state), p)
             for state, p in laws[i]]
            for i in routes
        ]
        cost, bound, count, local_plan = solve_component(
            [model.menus[i] for i in routes], local_laws, tuple(primary[i] for i in routes),
            deadline, scenario_limit, tolerance / max(len(components), 1), projected, separator, grid,
        )
        best += cost
        lower += bound
        cuts += count
        if return_plan:
            if local_plan is None:
                complete_incumbent = False
            else:
                for i, a in zip(routes, local_plan):
                    incumbent[i] = a
    if return_plan:
        return best, lower, cuts, tuple(incumbent) if complete_incumbent else None
    return best, lower, cuts
