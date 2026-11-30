"""Branch-and-bound for fixed early-visit menus and heterogeneous standbys."""

from bisect import bisect_left
from dataclasses import dataclass
from functools import cache
from heapq import heappop, heappush
from itertools import count
from math import fsum, isfinite, prod
from time import perf_counter

import numpy as np
from scipy.optimize import linear_sum_assignment

from fleet_batches import expected_standby_savings


def assignment_value(weights):
    rows, columns = linear_sum_assignment(weights, maximize=True)
    return float(weights[rows, columns].sum())


@cache
def standby_masks(standbys):
    masks = np.arange(1 << standbys)
    return tuple((masks[masks & (1 << b) == 0], masks[masks & (1 << b) != 0])
                 for b in range(standbys))


def matching_values(weights):
    """Value nonnegative, optionally unmatched assignments for a batch of outcomes."""
    scenarios, routes, standbys = weights.shape
    if standbys > 5:
        return np.asarray([assignment_value(matrix) for matrix in weights])
    dp = np.full((scenarios, 1 << standbys), -np.inf)
    dp[:, 0] = 0
    masks = standby_masks(standbys)
    for i in range(routes):
        next_dp = dp.copy()
        for b, (before, after) in enumerate(masks):
            reward = weights[:, i, b]
            if np.any(reward > 0):
                next_dp[:, after] = np.maximum(next_dp[:, after], dp[:, before] + reward[:, None])
        dp = next_dp
    return dp.max(axis=1)


def route_envelope(options, charges):
    """Return a common-quantile row law and its minimum primary cost."""
    cheapest = min(option.cost for option in options)
    cdfs, endpoints = [], {1.0}
    for option, row in zip(options, charges):
        probabilities = []
        scores = []
        mass = 0.0
        for score, probability in sorted(option.signal.outcomes):
            mass += probability
            probabilities.append(min(mass, 1.0))
            scores.append(score + cheapest - option.cost - row)
        probabilities[-1] = 1.0
        cdfs.append((probabilities, scores))
        endpoints.update(probabilities)

    law = {}
    previous = 0.0
    for endpoint in sorted(endpoints):
        if endpoint > previous:
            gains = [scores[bisect_left(cdf, endpoint)] for cdf, scores in cdfs]
            row = tuple(np.maximum(0, np.maximum.reduce(gains)))
            law[row] = law.get(row, 0.0) + endpoint - previous
        previous = endpoint
    return cheapest, tuple(law.items())


def matching_components(maxima):
    """Partition positive edges into independent matching subproblems."""
    parents = list(range(maxima.shape[1]))

    def root(b):
        while parents[b] != b:
            parents[b] = parents[parents[b]]
            b = parents[b]
        return b

    eligible = [np.flatnonzero(weights > 0) for weights in maxima]
    for sites in eligible:
        if len(sites):
            for b in sites[1:]:
                parents[root(b)] = root(sites[0])
    grouped_rows, grouped_standbys = {}, {}
    for i, sites in enumerate(eligible):
        if len(sites):
            grouped_rows.setdefault(root(sites[0]), []).append(i)
    for b in range(len(parents)):
        grouped_standbys.setdefault(root(b), []).append(b)
    return [(rows, grouped_standbys[group]) for group, rows in grouped_rows.items()]


def component_expectation(laws, limit):
    """Integrate row laws, optionally replacing some rows by optimistic maxima."""
    if len(laws[0][0][0]) == 1:
        return expected_standby_savings(
            [tuple((row[0], p) for row, p in law) for law in laws], 1
        ), False

    weights = [np.asarray([row for row, _ in law]) for law in laws]
    probabilities = [np.asarray([p for _, p in law]) for law in laws]
    truncated = False
    if limit is not None:
        remaining = limit
        ranked = sorted(range(len(laws)), key=lambda i: np.ptp(weights[i], axis=0).sum(), reverse=True)
        for i in ranked:
            size = len(weights[i])
            if size <= remaining:
                remaining //= size
            else:
                weights[i] = weights[i].max(axis=0, keepdims=True)
                probabilities[i] = np.ones(1)
                truncated = True

    sizes = [len(rows) for rows in weights]
    total = prod(sizes)
    if total == 1:
        return assignment_value(np.vstack(weights)), truncated

    strides = [prod(sizes[i+1:]) for i in range(len(sizes))]
    partial = []
    for start in range(0, total, 2048):
        states = np.arange(start, min(start + 2048, total))
        choices = [states // stride % size for stride, size in zip(strides, sizes)]
        batch = np.stack([values[ids] for values, ids in zip(weights, choices)], axis=1)
        mass = np.prod([values[ids] for values, ids in zip(probabilities, choices)], axis=0)
        partial.append(np.dot(mass, matching_values(batch)))
    return fsum(partial), truncated


def expected_matching(laws, components, limit=None):
    total = 0.0
    used_truncation = False
    for routes, standbys in components:
        local = [
            [(tuple(row[b] for b in standbys), p) for row, p in laws[i]]
            for i in routes
        ]
        value, truncated = component_expectation(local, limit)
        total += value
        used_truncation |= truncated
    return total, used_truncation


@dataclass(frozen=True)
class SearchResult:
    choices: tuple[int, ...]
    cost: float
    lower_bound: float
    expanded_nodes: int
    quantile_calls: int
    truncated_calls: int
    root_bound: float


class DispatchMenus:
    """Choose one menu option per route before seeing independent scores."""

    def __init__(self, menus, charges):
        self.menus = tuple(tuple(menu) for menu in menus)
        self.charges = tuple(np.asarray(row, dtype=float) for row in charges)
        if not self.menus or any(not menu for menu in self.menus):
            raise ValueError("Provide at least one option for every route")
        if len(self.charges) != len(self.menus) or any(row.ndim != 2 for row in self.charges):
            raise ValueError("Provide a matrix of charges for each route")
        self.standbys = self.charges[0].shape[-1]
        if self.standbys == 0 or any(
            row.shape != (len(menu), self.standbys) or np.isnan(row).any() or np.isneginf(row).any()
            for row, menu in zip(self.charges, self.menus)
        ):
            raise ValueError("Charges must be option by standby; use positive infinity for blocked edges")
        self.options = tuple(tuple(range(len(menu))) for menu in self.menus)

    def row(self, i, indices):
        return route_envelope(
            [self.menus[i][j] for j in indices], self.charges[i][list(indices)]
        )

    def cost(self, plan):
        if len(plan) != len(self.options) or any(j not in modes for j, modes in zip(plan, self.options)):
            raise ValueError("Select one feasible option per route")
        rows = [self.row(i, (j,)) for i, j in enumerate(plan)]
        laws = [law for _, law in rows]
        maxima = np.asarray([np.max([weight for weight, _ in law], axis=0) for law in laws])
        return fsum(cost for cost, _ in rows) - expected_matching(
            laws, matching_components(maxima)
        )[0]

    def prior_plan(self):
        cheapest = [min(indices, key=lambda j: self.menus[i][j].cost)
                    for i, indices in enumerate(self.options)]
        weights = []
        for i, menu in enumerate(self.menus):
            advantages = [option.signal.mean - option.cost + menu[cheapest[i]].cost for option in menu]
            weights.append(np.asarray(advantages)[:, None] - self.charges[i])
        rewards = np.asarray([np.maximum(0, row.max(axis=0)) for row in weights])
        rows, standbys = linear_sum_assignment(rewards, maximize=True)
        for i, b in zip(rows, standbys):
            if rewards[i, b] > 0:
                cheapest[i] = int(weights[i][:, b].argmax())
        return tuple(cheapest)

    def solve(self, *, quantile, node_limit=None, scenario_limit=1024, time_limit=None):
        """Search exactly over plans and preserve a certificate if stopped early."""
        if node_limit is not None and node_limit < 0:
            raise ValueError("Node limit must be nonnegative")
        if scenario_limit is not None and scenario_limit < 1:
            raise ValueError("Scenario limit must be positive")
        if time_limit is not None and (not isfinite(time_limit) or time_limit < 0):
            raise ValueError("Time limit must be finite and nonnegative")
        start = perf_counter()

        @cache
        def row(i, indices):
            primary, law = self.row(i, indices)
            maximum = np.max([weights for weights, _ in law], axis=0)
            pooled = tuple((max(weights), p) for weights, p in law)
            return primary, law, maximum, pooled

        @cache
        def cost(plan):
            return self.cost(plan)

        initial = ((0,) * len(self.menus), self.prior_plan())
        best = min(initial, key=cost)
        best_cost = cost(best)
        quantile_calls = truncated_calls = 0

        def cheap_bound(node):
            rows = [row(i, modes) for i, modes in enumerate(node)]
            primary = fsum(data[0] for data in rows)
            laws = [data[1] for data in rows]
            maxima = np.asarray([data[2] for data in rows])
            components = matching_components(maxima)
            gains = []
            for routes, standbys in components:
                pooled = expected_standby_savings([rows[i][3] for i in routes], len(standbys))
                supported = assignment_value(maxima[np.ix_(routes, standbys)])
                gains.append(min(supported, pooled))
            lower = primary - fsum(gains)
            # One-standby components and deterministic components need no refinement.
            uncertain = any(
                len(standbys) > 1 and any(len(laws[i]) > 1 for i in routes)
                for routes, standbys in components
            )
            pending = (primary, laws, components) if quantile and uncertain else None
            return lower, pending

        def refine(lower, pending):
            nonlocal quantile_calls, truncated_calls
            primary, laws, components = pending
            value, truncated = expected_matching(laws, components, scenario_limit)
            quantile_calls += 1
            truncated_calls += int(truncated)
            return max(lower, primary - value)

        root_bound, pending = cheap_bound(self.options)
        if pending is not None and root_bound < best_cost - 1e-9:
            root_bound = refine(root_bound, pending)
        order = count()
        queue = [(root_bound, next(order), self.options, None)]
        expanded = 0
        while queue and queue[0][0] < best_cost - 1e-9:
            if node_limit is not None and expanded >= node_limit:
                break
            if time_limit is not None and perf_counter() - start >= time_limit:
                break
            node_bound, ticket, node, pending = heappop(queue)
            if pending is not None:
                improved = refine(node_bound, pending)
                if improved < best_cost:
                    heappush(queue, (improved, ticket, node, None))
                continue
            branch = max(range(len(node)), key=lambda i: len(node[i]))
            if len(node[branch]) == 1:
                plan = tuple(options[0] for options in node)
                candidate = cost(plan)
                if candidate < best_cost:
                    best, best_cost = plan, candidate
                continue
            expanded += 1
            for j in node[branch]:
                child = node[:branch] + ((j,),) + node[branch+1:]
                if all(len(modes) == 1 for modes in child):
                    plan = tuple(modes[0] for modes in child)
                    candidate = cost(plan)
                    if candidate < best_cost:
                        best, best_cost = plan, candidate
                else:
                    lower, pending = cheap_bound(child)
                    lower = max(lower, node_bound)
                    if lower < best_cost:
                        heappush(queue, (lower, next(order), child, pending))
        final = min(best_cost, queue[0][0]) if queue else best_cost
        return SearchResult(best, best_cost, final, expanded, quantile_calls, truncated_calls, root_bound)
