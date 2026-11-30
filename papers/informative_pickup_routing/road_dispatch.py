"""Exact evaluation of two heterogeneous standby assignments on road networks."""

from itertools import combinations, product
from math import fsum, prod

import numpy as np


def standby_start_sites(distances, first_stops, count=2):
    """Stage standbys to minimize total nearest-site distance to original stops."""
    return min(
        combinations(sorted(set(first_stops)), count),
        key=lambda pair: fsum(min(distances[b, stop] for b in pair) for stop in first_stops),
    )


def match_two(scores, charges):
    """Return the route assigned to each standby for every row of scores.

    Scores are indexed by scenario and route, and charges by route and standby.
    An infinite charge blocks an edge. Indices past the last real route idle
    one of the two standbys.
    """
    route_count = scores.shape[1]
    weights = scores[:, :, None] - charges
    weights = np.where(weights > 0, weights, -np.inf)
    dummy_weights = np.broadcast_to([[0, -np.inf], [-np.inf, 0]], (len(scores), 2, 2))
    weights = np.concatenate((weights, dummy_weights), axis=1)
    rows = np.arange(len(scores))
    columns = np.arange(route_count + 2)
    left, right = weights[:, :, 0], weights[:, :, 1]
    best_left = left.argmax(axis=1)
    best_right = right.argmax(axis=1)

    next_right = np.where(columns != best_left[:, None], right, -np.inf).argmax(axis=1)
    next_left = np.where(columns != best_right[:, None], left, -np.inf).argmax(axis=1)
    left_first = left[rows, best_left] + right[rows, next_right]
    right_first = left[rows, next_left] + right[rows, best_right]
    choose_left = left_first >= right_first
    assigned = np.column_stack((
        np.where(choose_left, best_left, next_left),
        np.where(choose_left, next_right, best_right),
    ))
    return assigned, np.maximum(left_first, right_first)


def expected_cost(options, charges, *, prior_only=False):
    """Evaluate exact trained-law costs for a fixed choice of early visits."""
    if prior_only:
        scores = np.asarray([[option.signal.mean for option in options]])
        probabilities = (1.0,)
    else:
        support = list(product(*(option.signal.outcomes for option in options)))
        scores = np.asarray([[score for score, _ in state] for state in support])
        probabilities = np.asarray([prod(prob for _, prob in state) for state in support])
    _, gain = match_two(scores, charges)
    return sum(option.cost for option in options) - np.dot(gain, probabilities)


def optimize_visits(menus, charges, *, prior_only=False):
    """Enumerate complete visit plans for the small road benchmark."""
    best = None
    for plan in product(*(range(len(menu)) for menu in menus)):
        options = [menu[index] for menu, index in zip(menus, plan)]
        transfer = np.asarray([row[index] for row, index in zip(charges, plan)])
        value = expected_cost(options, transfer, prior_only=prior_only)
        if best is None or value < best[1] - 1e-10:
            best = plan, value
    return best


def fixed_backups(options, charges):
    """Optimize a fixed backup map, retaining score-based dispatch within the map."""
    alternatives = [tuple(np.flatnonzero(np.isfinite(row))) or (-1,) for row in charges]
    best = None
    for allocation in product(*alternatives):
        allowed = np.arange(2) == np.asarray(allocation)[:, None]
        transfer = np.where(allowed, charges, np.inf)
        value = expected_cost(options, transfer)
        if best is None or value < best[1] - 1e-10:
            best = transfer, value
    return best


def replay_cost(routes, charges):
    """Dispatch with the trained scores, then charge realized route and standby costs."""
    priors = np.column_stack([route.predicted_saving for route in routes])
    realized = np.column_stack([route.standby_saving for route in routes])
    assigned, _ = match_two(priors, charges)
    available_savings = np.concatenate((
        realized[:, :, None] - charges,
        np.zeros((len(priors), 2, 2)),
    ), axis=1)
    actual_savings = available_savings[np.arange(len(priors))[:, None], assigned, np.arange(2)]
    return np.sum([route.primary for route in routes], axis=0) - actual_savings.sum(axis=1)
