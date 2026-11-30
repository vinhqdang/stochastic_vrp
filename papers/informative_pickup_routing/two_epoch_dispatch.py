"""Exact two-epoch standby dispatch on a fitted independent route model."""

from dataclasses import dataclass
from itertools import product
from math import prod

import numpy as np


@dataclass
class WavePlan:
    visits: tuple
    primary: float
    scores: np.ndarray
    probabilities: np.ndarray
    charges: np.ndarray
    routes: np.ndarray
    occupied: np.ndarray
    standby_use: np.ndarray


def make_plan(menus, charges, busy, visits):
    """List feasible matchings for this wave, with idle standing for no dispatch."""
    selected = [menu[a] for menu, a in zip(menus, visits)]
    transfer = np.asarray([row[a] for row, a in zip(charges, visits)])
    occupation = np.asarray([row[a] for row, a in zip(busy, visits)])
    n, b = transfer.shape
    edges = [(-1, *np.flatnonzero(np.isfinite(transfer[:, j]))) for j in range(b)]
    matchings = sorted(
        (match for match in product(*edges) if len(set(i for i in match if i >= 0))
         == sum(i >= 0 for i in match)),
        key=lambda match: (sum(i >= 0 for i in match), match),
    )
    routes = np.asarray(matchings)
    uses = np.zeros(len(routes), dtype=int)
    busy_masks = np.zeros(len(routes), dtype=int)
    for j in range(b):
        used = routes[:, j] >= 0
        uses[used] |= 1 << j
        busy_masks[used] |= occupation[routes[used, j], j].astype(int) << j
    support = tuple(product(*(option.signal.outcomes for option in selected)))
    scores = np.asarray([[z for z, _ in state] for state in support])
    probabilities = np.asarray([prod(p for _, p in state) for state in support])
    return WavePlan(visits, sum(option.cost for option in selected), scores, probabilities,
                    transfer, routes, busy_masks, uses)


def matching_rewards(plan, scores):
    """Return immediate reward by day and feasible matching."""
    n, b = plan.charges.shape
    rewards = np.concatenate(
        (scores[:, :, None] - plan.charges, np.zeros((len(scores), 1, b))), axis=1,
    )
    routes = np.where(plan.routes < 0, n, plan.routes)
    return rewards[:, routes, np.arange(b)].sum(axis=2)


def late_choice(plan, immediate, available):
    blocked = (plan.standby_use & ~np.asarray(available)[..., None]) != 0
    return np.where(blocked, -np.inf, immediate).argmax(axis=1)


def continuation(plan):
    """Fitted expected terminal reward for every set of available standbys."""
    immediate = matching_rewards(plan, plan.scores)
    return np.asarray([
        plan.probabilities @ np.where((plan.standby_use & ~mask) == 0, immediate, -np.inf).max(axis=1)
        for mask in range(1 << plan.charges.shape[1])
    ])


def early_choice(plan, immediate, future, policy):
    full = len(future) - 1
    if policy == "myopic":
        return immediate.argmax(axis=1)
    if policy == "optimal":
        return (immediate + future[full ^ plan.occupied]).argmax(axis=1)
    if policy == "marginal":
        single = np.asarray([future[full] - future[full ^ (1 << b)]
                             for b in range(plan.charges.shape[1])])
        used = (plan.occupied[:, None] & (1 << np.arange(len(single)))) != 0
        return (immediate - used @ single).argmax(axis=1)
    raise ValueError(f"Unknown early policy: {policy}")


def paired_plans(early, late):
    """Enumerate first visits for each policy, with exact fitted expectations."""
    late_values = [(plan, continuation(plan)) for plan in late]
    standby_full = len(late_values[0][1]) - 1
    greedy_early = None
    immediate_early = None
    best = {}
    for plan in early:
        immediate = matching_rewards(plan, plan.scores)
        days = np.arange(len(immediate))
        greedy = immediate.argmax(axis=1)
        greedy_now = plan.probabilities @ immediate[days, greedy]
        if immediate_early is None or plan.primary - greedy_now < immediate_early - 1e-9:
            immediate_early = plan.primary - greedy_now
            greedy_early = plan
        for second, future in late_values:
            available = standby_full ^ plan.occupied
            combined = immediate + future[available]
            for name, choices in (("optimal", combined.argmax(axis=1)), ("myopic", greedy)):
                value = plan.primary + second.primary - plan.probabilities @ combined[days, choices]
                if name not in best or value < best[name][0] - 1e-9:
                    best[name] = value, plan, second, future

    second, future = min(late_values, key=lambda pair: pair[0].primary - pair[1][-1])
    reward = matching_rewards(greedy_early, greedy_early.scores)
    picks = reward.argmax(axis=1)
    separate = (greedy_early.primary + second.primary - greedy_early.probabilities
                @ (reward[np.arange(len(picks)), picks]
                   + future[standby_full ^ greedy_early.occupied[picks]]))
    best["separate"] = separate, greedy_early, second, future
    return best


def replay(early, late, future, early_runs, late_runs, policy):
    """Use only current scores at each wave and charge realized outcomes."""
    n = len(early_runs[0].primary)
    day = np.arange(n)
    pairs = [(early, early_runs), (late, late_runs)]
    scores = [np.column_stack([row.predicted_saving for row in runs]) for _, runs in pairs]
    replays = [np.column_stack([row.standby_saving for row in runs]) for _, runs in pairs]
    primary = np.sum([row.primary for runs in (early_runs, late_runs) for row in runs], axis=0)
    value_now = matching_rewards(early, scores[0])
    picked = early_choice(early, value_now, future, policy)
    full = len(future) - 1
    available = full ^ early.occupied[picked]
    value_late = matching_rewards(late, scores[1])
    picked_late = late_choice(late, value_late, available)
    actual = (matching_rewards(early, replays[0])[day, picked]
              + matching_rewards(late, replays[1])[day, picked_late])
    serves_early = (early.routes[picked] >= 0).sum(axis=1)
    serves_late = (late.routes[picked_late] >= 0).sum(axis=1)
    # Capacity loss in fitted monetary reward, evaluated at the observed second scores.
    full_late = value_late.max(axis=1)
    late_loss = full_late - value_late[day, picked_late]
    return np.vstack((primary - actual, serves_early, serves_late, late_loss))
