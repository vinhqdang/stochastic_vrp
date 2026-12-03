"""Local-state relaxation and deterministic first-visit rounding."""

from dataclasses import dataclass
from itertools import accumulate
from math import fsum

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix


@dataclass(frozen=True)
class ExAnteResult:
    choices: tuple[int, ...]
    lower_bound: float
    policy_cost: float
    fractional_primary: float
    fractional_reward: float
    columns: int


def option_laws(model):
    return [tuple(model.row(i, (a,))[1] for a in model.options[i])
            for i in range(len(model.menus))]


def _forms(model, laws, costs, offsets):
    states, offers = [], []
    for i, menu in enumerate(laws):
        for a, law in enumerate(menu):
            option = offsets[i] + a
            for weights, probability in law:
                if not any(w > 0 for w in weights):
                    continue
                state = len(states)
                states.append((option, probability))
                offers.extend((i, a, state, b, reward) for b, reward in enumerate(weights)
                              if reward > 0)
    rows, columns, data = [], [], []
    total = len(costs) + len(offers)
    for s, (a, q) in enumerate(states):
        rows.append(s)
        columns.append(a)
        data.append(-q)
    for column, (_, _, s, b, _) in enumerate(offers, len(costs)):
        rows.extend((s, len(states) + b))
        columns.extend((column, column))
        data.extend((1, 1))
    inequalities = coo_matrix((data, (rows, columns)), shape=(len(states) + model.standbys, total))
    equalities = coo_matrix((np.ones(len(costs)), (np.repeat(np.arange(len(laws)), np.diff(offsets)),
                                                 np.arange(len(costs)))), shape=(len(laws), total))
    bounds = np.r_[np.zeros(len(states)), np.ones(model.standbys)]
    return states, offers, inequalities.tocsc(), equalities.tocsc(), bounds


def _deterministic_plan(laws, offers, option_mass, offer_mass, offsets, costs, standbys):
    # Each band's CDF is constant between consecutive positive offer values.
    levels = [[] for _ in range(standbys)]
    for (_, _, _, b, reward), mass in zip(offers, offer_mass):
        if mass > 0:
            levels[b].append(reward)
    levels = [np.asarray(sorted(set(values))) for values in levels]
    widths = [np.diff(values, prepend=0) for values in levels]
    targets = {}
    for (i, a, _, b, reward), mass in zip(offers, offer_mass):
        if mass <= 0:
            continue
        if (i, b) not in targets:
            targets[i, b] = np.zeros((len(laws[i]), len(levels[b])))
        targets[i, b][a, np.searchsorted(levels[b], reward)] += mass

    neighbors = [[] for _ in laws]
    for i, b in targets:
        neighbors[i].append(b)
    # Retain separate zero counts so that removing a row factor never divides by zero.
    log_products = [np.zeros(len(values)) for values in levels]
    zeros = [np.zeros(len(values), dtype=int) for values in levels]
    mixtures = {}
    for (i, b), masses in targets.items():
        tails = np.cumsum(masses[:, ::-1], axis=1)[:, ::-1]
        weights = option_mass[offsets[i]:offsets[i + 1]]
        conditional = np.divide(tails, weights[:, None], out=np.zeros_like(tails),
                                where=weights[:, None] > 0)
        cdf = np.clip(1 - conditional, 0, 1)
        mixed = np.clip(weights @ cdf, 0, 1)
        targets[i, b] = cdf
        logs = np.log(np.where(mixed == 0, 1, mixed))
        mixtures[i, b] = mixed == 0, logs
        zeros[b] += mixed == 0
        log_products[b] += logs

    plan = []
    for i in range(len(laws)):
        start, end = offsets[i:i + 2]
        weights = option_mass[start:end]
        scores = costs[start:end].copy()
        for b in neighbors[i]:
            mixed_zero, mixed_logs = mixtures.pop((i, b))
            zeros[b] -= mixed_zero
            log_products[b] -= mixed_logs
            excluded = np.where(zeros[b] == 0, np.exp(log_products[b]), 0)
            # Maximizing the reward is equivalent to minimizing the CDF integral.
            scores += targets[i, b] @ (widths[b] * excluded)
        choice = int(np.argmin(np.where(weights > 0, scores, np.inf)))
        plan.append(choice)
        for b in neighbors[i]:
            selected = targets.pop((i, b))[choice]
            zeros[b] += selected == 0
            log_products[b] += np.log(np.where(selected == 0, 1, selected))
    reward = fsum(float(np.dot(width, np.where(zero == 0, -np.expm1(values), 1)))
                  for width, zero, values in zip(widths, zeros, log_products))
    return tuple(plan), reward


def solve(model):
    """Return a deterministic menu and bounds using only individual option laws.

    The upper cost uses independent one-standby proposals and highest-offer
    acceptance. Maximum-weight matching after observing the same rows can
    only reduce the selected plan's expected cost.
    """
    laws = option_laws(model)
    costs = np.asarray([option.cost for menu in model.menus for option in menu])
    offsets = tuple(accumulate([0] + [len(menu) for menu in laws]))
    states, offers, inequalities, equalities, bounds = _forms(model, laws, costs, offsets)
    rewards = np.asarray([offer[-1] for offer in offers])
    result = linprog(np.r_[costs, -rewards], A_ub=inequalities, b_ub=bounds,
                     A_eq=equalities, b_eq=np.ones(len(laws)), method="highs")
    if not result.success:
        raise RuntimeError(result.message)
    option_mass = np.maximum(result.x[:len(costs)], 0)
    for start, end in zip(offsets, offsets[1:]):
        option_mass[start:end] /= option_mass[start:end].sum()
    offer_mass = np.maximum(result.x[len(costs):], 0)
    if offers:
        state_ids = np.asarray([offer[2] for offer in offers])
        assigned = np.bincount(state_ids, weights=offer_mass, minlength=len(states))
        caps = np.asarray([option_mass[a] * q for a, q in states])
        scales = np.minimum(1, np.divide(caps, assigned, out=np.ones_like(caps), where=assigned > 0))
        offer_mass *= scales[state_ids]
        standby_ids = np.asarray([offer[3] for offer in offers])
        load = np.bincount(standby_ids, weights=offer_mass, minlength=model.standbys)
        offer_mass /= np.maximum(1, load[standby_ids])
    plan, reward = _deterministic_plan(laws, offers, option_mass, offer_mass,
                                       offsets, costs, model.standbys)
    prices = np.maximum(-result.ineqlin.marginals[-model.standbys:], 0)
    # Evaluate a feasible dual from prices, independently of the reported LP objective.
    lower = fsum(min(option.cost - fsum(q * max(0, np.max(weights - prices))
                                       for weights, q in law)
                     for option, law in zip(menu, local))
                 for menu, local in zip(model.menus, laws)) - fsum(prices)
    primary = fsum(model.menus[i][a].cost for i, a in enumerate(plan))
    return ExAnteResult(plan, lower, primary - reward,
                        float(costs @ option_mass), float(rewards @ offer_mass), len(result.x))
