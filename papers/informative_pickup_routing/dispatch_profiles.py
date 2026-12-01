"""Compute standby-price cuts by integrating matching profiles."""

from itertools import accumulate
from math import ceil, isfinite
from time import perf_counter

import numpy as np


def add_route(profile, weights, indices):
    """Update matching values for all usable sets of standbys."""
    return tuple(max(value, max((weights[b] + profile[mask ^ (1 << b)]
                                for b in indices[mask]), default=0))
                 for mask, value in enumerate(profile))


def profile_cut(laws, plan, *, grid=None, deadline=np.inf, state_limit=None, cell_limit=None):
    """Return a globally valid cut and lower/upper recourse bounds at its anchor.

    Each independent route law contains (option-by-standby rewards, probability)
    pairs. A grid rounds the anchor rewards upwards when determining prices.
    Cut coefficients always use original rewards. Return None on a resource limit.
    """
    if not laws or len(laws) != len(plan):
        raise ValueError("Select one option for each nonempty route law")
    if any(not law or a < 0 or a >= len(law[0][0]) for law, a in zip(laws, plan)):
        raise ValueError("Select a valid option from every route")
    if grid is not None and (not isfinite(grid) or grid <= 0):
        raise ValueError("Grid width must be finite and positive")
    standbys = len(laws[0][0][0][0])
    if cell_limit is not None and (1 << standbys) > cell_limit:
        return None
    indices = tuple(tuple(b for b in range(standbys) if mask & (1 << b))
                    for mask in range(1 << standbys))
    masks = np.arange(len(indices))
    standby_masks = tuple((masks[masks & (1 << b) != 0], masks[masks & (1 << b) == 0])
                          for b in range(standbys))
    profiles = [(0,) * len(indices)]
    probability = np.ones(1)
    layers = []
    max_states = 1
    transition_cells = 0
    for law, option in zip(laws, plan):
        rows = {}
        row_mass = []
        local = []
        for rewards, mass in law:
            weights = rewards[option]
            if grid is not None:
                weights = tuple(ceil(w / grid) for w in weights)
            if weights not in rows:
                rows[weights] = len(row_mass)
                row_mass.append(0.0)
            selected = rows[weights]
            row_mass[selected] += mass
            local.append((selected, np.asarray(rewards), mass))

        transition_cells += len(rows) * len(profiles)
        if cell_limit is not None and transition_cells > cell_limit:
            return None
        successors = {}
        transitions = []
        for weights in rows:
            destinations = []
            for start in range(0, len(profiles), 256):
                if perf_counter() >= deadline:
                    return None
                batch = profiles[start:start + 256]
                if len(batch) < 16:
                    updated = [add_route(profile, weights, indices) for profile in batch]
                else:
                    before = np.asarray(batch, dtype=float if grid is None else None)
                    after = before.copy()
                    for w, (present, absent) in zip(weights, standby_masks):
                        after[:, present] = np.maximum(after[:, present], w + before[:, absent])
                    updated = map(tuple, after.tolist())
                for successor in updated:
                    destinations.append(successors.setdefault(successor, len(successors)))
                if state_limit is not None and len(successors) > state_limit:
                    return None
                if cell_limit is not None and len(successors) * len(indices) > cell_limit:
                    return None
            transitions.append(np.asarray(destinations))
        layers.append((probability, transitions, row_mass, local))
        probability = sum(np.bincount(destination, weights=probability * mass,
                                      minlength=len(successors))
                          for destination, mass in zip(transitions, row_mass))
        profiles = list(successors)
        max_states = max(max_states, len(profiles))

    scale = 1 if grid is None else grid
    price_classes = {}
    destinations = []
    full = len(indices) - 1
    for profile in profiles:
        beta = tuple((profile[full] - profile[full ^ (1 << b)]) * scale for b in range(standbys))
        destinations.append(price_classes.setdefault(beta, len(price_classes)))
    prices = np.asarray(list(price_classes))
    if cell_limit is not None and max_states * len(prices) > cell_limit:
        return None
    future = np.zeros((len(profiles), len(prices)))
    future[np.arange(len(profiles)), destinations] = 1
    intercept = probability @ future @ prices.sum(axis=1)
    rounded_value = probability @ np.asarray([profile[-1] for profile in profiles]) * scale

    coefficients = []
    for prefix_mass, transitions, row_mass, local in reversed(layers):
        if perf_counter() >= deadline:
            return None
        previous = np.zeros((len(prefix_mass), len(prices)))
        conditional_prices = []
        for destination, mass in zip(transitions, row_mass):
            if perf_counter() >= deadline:
                return None
            following = future[destination]
            conditional_prices.append(prefix_mass @ following)
            previous += mass * following
        row = np.zeros(len(local[0][1]))
        for selected, rewards, mass in local:
            gain = np.maximum(0, (rewards - prices[:, None, :]).max(axis=2))
            row += mass * (conditional_prices[selected] @ gain)
        coefficients.append(row)
        future = previous
    coefficients.reverse()

    offsets = list(accumulate((len(row) for row in coefficients), initial=0))
    flattened = np.concatenate(coefficients)
    upper = intercept + sum(flattened[offsets[i] + option] for i, option in enumerate(plan))
    lower = upper if grid is None else max(0, rounded_value - standbys * grid)
    if perf_counter() >= deadline:
        return None
    return intercept, flattened, lower, upper, max_states
