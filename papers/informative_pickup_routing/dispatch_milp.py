"""Scenario-expanded exact reference for independent, finite dispatch menus."""

from itertools import accumulate, product
from math import prod
from time import perf_counter

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix

from dispatch_bounds import matching_components


def option_rows(menu, charges):
    """Merge joint option states with identical positive recourse weights."""
    distributions = [tuple(sorted(option.signal.outcomes)) for option in menu]
    cdfs = [tuple(accumulate(p for _, p in outcomes))[:-1] + (1.0,)
            for outcomes in distributions]
    endpoints = sorted({0.0, *(p for cdf in cdfs for p in cdf if 0 < p <= 1)})
    law = {}
    for lo, hi in zip(endpoints, endpoints[1:]):
        weights = []
        for cdf, outcomes, charge in zip(cdfs, distributions, charges):
            index = np.searchsorted(cdf, hi, side="left")
            weights.append(tuple(np.maximum(0, outcomes[index][0] - charge)))
        state = tuple(weights)
        law[state] = law.get(state, 0.0) + hi - lo
    return tuple(law.items())


def solve_component(menus, laws, deadline):
    costs = [option.cost for menu in menus for option in menu]
    n_options = len(costs)
    offsets = list(accumulate([0] + [len(menu) for menu in menus]))
    rows, columns, coefficients = [], [], []
    lower, upper = [], []

    for i in range(len(menus)):
        rows.extend([i] * len(menus[i]))
        columns.extend(range(offsets[i], offsets[i + 1]))
        coefficients.extend([1] * len(menus[i]))
        lower.append(1)
        upper.append(1)

    for scenario in product(*laws):
        if perf_counter() >= deadline:
            return None
        probability = prod(p for _, p in scenario)
        edges = [(offsets[i] + a, b, w)
                 for i, (state, _) in enumerate(scenario)
                 for a, weights in enumerate(state)
                 for b, w in enumerate(weights) if w > 0]
        option_constraints = {}
        station_constraints = {}
        for a, b, w in edges:
            if a not in option_constraints:
                option_constraints[a] = len(lower)
                rows.append(len(lower))
                columns.append(a)
                coefficients.append(-1)
                lower.append(-np.inf)
                upper.append(0)
            if b not in station_constraints:
                station_constraints[b] = len(lower)
                lower.append(-np.inf)
                upper.append(1)
            rows.extend((option_constraints[a], station_constraints[b]))
            columns.extend((len(costs), len(costs)))
            coefficients.extend((1, 1))
            costs.append(-probability * w)

    matrix = coo_matrix((coefficients, (rows, columns)),
                        shape=(len(lower), len(costs))).tocsc()
    time_left = deadline - perf_counter()
    if time_left <= 0:
        return None
    settings = {"mip_rel_gap": 0.0}
    if np.isfinite(time_left):
        settings["time_limit"] = time_left
    return milp(
        costs, integrality=np.arange(len(costs)) < n_options,
        bounds=Bounds(0, 1), constraints=LinearConstraint(matrix, lower, upper),
        options=settings,
    )


def solve(model, *, scenario_limit=4096, edge_limit=500_000, time_limit=np.inf):
    """Solve each positive-edge component with shared build and solve budgets.

    Return status, sum of component scenario counts, objective, and lower bound.
    An out-of-budget reference has no reported certificate.
    """
    deadline = perf_counter() + time_limit
    laws = [option_rows(menu, charge) for menu, charge in zip(model.menus, model.charges)]
    maxima = np.asarray([np.max([state for state, _ in law], axis=(0, 1)) for law in laws])
    components = matching_components(maxima)
    active = {i for routes, _ in components for i in routes}
    cost = lower = sum(min(option.cost for option in menu)
                       for i, menu in enumerate(model.menus) if i not in active)
    counts = [prod(len(laws[i]) for i in routes) for routes, _ in components]
    if any(count > scenario_limit for count in counts):
        return "scenario-cap", sum(counts), None, None

    edge_total = 0
    for (routes, _), count in zip(components, counts):
        # Count positive columns exactly without constructing the Cartesian product.
        for i in routes:
            edge_total += (count // len(laws[i])) * sum(
                np.count_nonzero(state) for state, _ in laws[i]
            )
    if edge_total > edge_limit:
        return "edge-cap", sum(counts), None, None

    status = "optimal"
    for routes, standbys in components:
        local_laws = [
            [(tuple(tuple(weights[b] for b in standbys) for weights in state), p)
             for state, p in laws[i]]
            for i in routes
        ]
        result = solve_component([model.menus[i] for i in routes], local_laws, deadline)
        if result is None:
            return "build-time", sum(counts), None, None
        if result.status not in (0, 1):
            raise RuntimeError(result.message)
        if result.fun is None:
            return "time-no-solution", sum(counts), None, None
        if result.status:
            status = "time-limit"
        cost += result.fun
        dual = result.get("mip_dual_bound")
        lower += result.fun if result.status == 0 else (dual if dual is not None else -np.inf)
    return status, sum(counts), cost, lower
