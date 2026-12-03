"""Verify and time the end-to-end stochastic visit selection algorithms."""

from fractions import Fraction as F
from itertools import product
from math import isclose, log, prod, sqrt
from random import Random
from time import perf_counter

import numpy as np

from dispatch_benders import solve as benders
from dispatch_bounds import DispatchMenus, assignment_value
from dispatch_ex_ante import option_laws, solve as ex_ante
from dispatch_milp import solve as expanded
from dispatch_selection_width import Bag, score_grid, select
from fleet_batches import Signal
from route_menus import RouteOption
from run_dispatch_bounds import synthetic


def joined_star():
    bags = []
    for standby in (1, 2):
        start = len(bags)
        bags.extend((Bag(()), Bag((0,), (start,)), Bag((0, standby), (start + 1,)),
                     Bag((0, standby), (start + 2,), (0, standby)), Bag((0,), (start + 3,))))
    bags.extend((Bag((0,), (4, 9)), Bag((), (10,))))
    result = select(((0,),), (((((0, 0), F(1, 2)), ((1, 1), F(1, 2))),),), bags,
                    denominator=4)
    assert result.surrogate_profit == F(1, 2)


def diamond_chain(segments, seed):
    rng = Random(seed)
    n = 2 * segments
    costs, charges = [], []
    menus, laws = [], []
    bags = [Bag(()), Bag((n,), (0,))]
    for j in range(segments):
        left, right = n + j, n + j + 1
        bags.append(Bag((left, right), (len(bags) - 1,)))
        for i in (2 * j, 2 * j + 1):
            fixed = rng.randrange(2)
            a = [np.inf] * (segments + 1)
            b = a.copy()
            a[j + fixed] = rng.randrange(2)
            b[j], b[j + 1] = rng.sample(range(3), 2)
            primary = rng.randrange(2, 5)
            cost = (primary, primary + F(rng.randrange(1, 4), 3))
            # The informative option changes both the probability and magnitudes of rewards.
            p = F(rng.randrange(1, 4), 4)
            q = F(rng.randrange(1, 4), 4)
            signal = (((1, p), (3, 1 - p)), ((0, q), (4, 1 - q)))
            costs.append(cost)
            charges.append((a, b))
            menus.append(tuple(RouteOption(float(c), Signal(tuple((z, float(mass)) for z, mass in law), 0))
                               for c, law in zip(cost, signal)))
            laws.append(tuple(tuple((tuple(max(0, z - x) if np.isfinite(x) else 0 for x in row), mass)
                                    for z, mass in law) for law, row in zip(signal, (a, b))))
            vertices = (i, left, right)
            bags.append(Bag(vertices, (len(bags) - 1,)))
            bags.append(Bag(vertices, (len(bags) - 1,), (i, left)))
            bags.append(Bag(vertices, (len(bags) - 1,), (i, right)))
            bags.append(Bag((left, right), (len(bags) - 1,)))
        bags.append(Bag((right,), (len(bags) - 1,)))
    bags.append(Bag((), (len(bags) - 1,)))
    return tuple(costs), tuple(laws), bags, DispatchMenus(menus, charges)


def exhaustive_value(costs, laws, plan):
    profit = -sum(row[a] for row, a in zip(costs, plan))
    for scenario in product(*(law[a] for law, a in zip(laws, plan))):
        weights, probabilities = zip(*scenario)
        value = int(assignment_value(np.asarray(weights, dtype=float)))
        profit += prod(probabilities) * value
    return profit


def fixed_cost(costs, laws, bags, plan):
    return -select(tuple((row[a],) for row, a in zip(costs, plan)),
                   tuple((row[a],) for row, a in zip(laws, plan)), bags).surrogate_profit


def rematch_sample(model, plans, seed, days=4096):
    """Estimate the cost of fixed plans under central dispatch on shared draws."""
    laws = option_laws(model)
    rng = np.random.default_rng(seed)
    days_by_route = rng.random((days, len(laws)))
    sample_costs = []
    ceilings = []
    for plan in plans:
        rows = [tuple(zip(*laws[i][a])) for i, a in enumerate(plan)]
        support = [np.asarray(weights) for weights, _ in rows]
        cdfs = [np.cumsum(probabilities)[:-1] for _, probabilities in rows]
        primary = sum(model.menus[i][a].cost for i, a in enumerate(plan))
        rewards = []
        for start in range(0, days, 256):
            block = days_by_route[start:start + 256]
            batch = [weights[np.searchsorted(cdf, block[:, i])]
                     for i, (weights, cdf) in enumerate(zip(support, cdfs))]
            rewards.extend(assignment_value(matrix) for matrix in np.stack(batch, axis=1))
        sample_costs.append(primary - np.asarray(rewards))
        ceilings.append(float(min(len(plan), model.standbys) * max(w.max() for w in support)))
    # Union bound over the cost upper bound and both one-sided comparison bounds.
    tail = sqrt(log(3 / 0.05) / (2 * days))
    chosen, first, prior = sample_costs
    return (float(chosen.mean()), float(chosen.mean() + ceilings[0] * tail),
            float((first - chosen).mean() - (ceilings[1] + ceilings[0]) * tail),
            float((prior - chosen).mean() - (ceilings[2] + ceilings[0]) * tail))


def verify():
    joined_star()
    for seed in range(10):
        costs, laws, bags, model = diamond_chain(2 + seed % 2, seed)
        expected = {plan: exhaustive_value(costs, laws, plan) for plan in product(*model.options)}
        optimum = max(expected.values())
        exact = select(costs, laws, bags)
        assert exact.surrogate_profit == optimum == expected[exact.plan]
        grid_exact = select(costs, score_grid(model, 1), bags, denominator=4**len(laws))
        assert grid_exact.surrogate_profit == optimum == expected[grid_exact.plan]
        for denominator in (3, 9):
            rounded = select(costs, laws, bags, denominator=denominator)
            assert abs(rounded.surrogate_profit - expected[rounded.plan]) <= rounded.rounding_error
            assert optimum <= rounded.surrogate_profit + rounded.rounding_error
            if seed == 0:
                rounded_values = [select(tuple((row[a],) for row, a in zip(costs, plan)),
                                         tuple((row[a],) for row, a in zip(laws, plan)), bags,
                                         denominator=denominator).surrogate_profit for plan in expected]
                assert rounded.surrogate_profit == max(rounded_values)
        proposal = ex_ante(model)
        assert proposal.lower_bound <= -float(optimum) + 1e-8
        assert proposal.policy_cost >= -float(expected[proposal.choices]) - 1e-8
        bound = proposal.fractional_primary - (1 - np.exp(-1)) * proposal.fractional_reward
        assert proposal.policy_cost <= bound + 1e-8
    for seed in range(12):
        model = synthetic(4, 3, seed + 110, heterogeneous=True)
        optimum = min(model.cost(plan) for plan in product(*model.options))
        result = ex_ante(model)
        assert result.lower_bound <= optimum + 1e-8
        assert result.policy_cost >= model.cost(result.choices) - 1e-8
        assert isclose(result.lower_bound, result.fractional_primary - result.fractional_reward, abs_tol=1e-8)
    routes = 16
    p = 1 / routes
    fee = (1 - (1 - p)**routes) / routes
    menu = (RouteOption(0, Signal(((0, 1),), 0)),
            RouteOption(fee, Signal(((0, 1 - p), (1, p)), 0)))
    model = DispatchMenus([menu] * routes, [np.zeros((2, 1))] * routes)
    plan = ex_ante(model).choices
    assert plan == (1,) * routes and isclose(model.cost(plan), 0, abs_tol=1e-8)
    assert min(k * fee - (1 - (1 - p)**k) for k in range(routes + 1)) < -0.07
    print('Exact selection matched enumeration on 10 competitive menus, including unequal edge rewards.')
    print('A branching test verified shared boundary signals; proposal bounds passed 22 exhaustive checks.')
    print('The one-standby cost example has zero rounded net savings but positive optimal savings.')


def benchmark():
    verify()
    print('Chain routes,standbys,plans,changed,denominator,peak_records,seconds,cost,fixed_first,dp_lower,lp_lower')
    for segments in (4, 8, 12, 20):
        costs, laws, bags, model = diamond_chain(segments, 302)
        start = perf_counter()
        selection = select(costs, laws, bags, denominator=12)
        seconds = perf_counter() - start
        cost = fixed_cost(costs, laws, bags, selection.plan)
        baseline = fixed_cost(costs, laws, bags, (0,) * len(laws))
        dp_lower = -selection.surrogate_profit - selection.rounding_error
        print(f'{2*segments},{segments+1},2^{2*segments},{sum(selection.plan)},12,{selection.peak_records},'
              f'{seconds:.6f},{float(cost):.8f},{float(baseline):.8f},'
              f'{float(dp_lower):.8f},{ex_ante(model).lower_bound:.8f}', flush=True)
    print('Geometric routes,standbys,plans,columns,changed,seconds,lower,one_proposal_cost,'
          'central_mean,central_upper,first_minus_chosen_lower,prior_minus_chosen_lower')
    for size, standbys in ((24, 6), (48, 12), (96, 24), (160, 40)):
        model = synthetic(size, standbys, 312, heterogeneous=True)
        start = perf_counter()
        result = ex_ante(model)
        seconds = perf_counter() - start
        changes = sum(a != 0 for a in result.choices)
        sampled = rematch_sample(model, (result.choices, (0,) * size, model.prior_plan()), 501)
        print(f'{size},{standbys},3^{size},{result.columns},{changes},'
              f'{seconds:.6f},{result.lower_bound:.8f},{result.policy_cost:.8f},'
              + ','.join(f'{v:.8f}' for v in sampled), flush=True)
    print('Matched chain routes,seed,method,seconds,status,lower,upper')
    for segments, seed, method in product((4, 8, 12, 20), (11, 49, 302),
                                           ('width', 'proposal', 'benders', 'expanded')):
        costs, laws, bags, model = diamond_chain(segments, seed)
        start = perf_counter()
        if method == 'width':
            selection = select(costs, laws, bags, denominator=12)
            upper = float(fixed_cost(costs, laws, bags, selection.plan))
            lower = max(ex_ante(model).lower_bound, float(-selection.surrogate_profit - selection.rounding_error))
            status = 'bounded'
        elif method == 'proposal':
            proposal = ex_ante(model)
            lower, upper = proposal.lower_bound, float(fixed_cost(costs, laws, bags, proposal.choices))
            status = 'bounded'
        elif method == 'benders':
            upper, lower, count = benders(model, time_limit=2, separator='hybrid', scenario_limit=np.inf)
            status = 'optimal' if upper - lower <= 1e-6 else 'out-of-time' if count else 'no-cut'
        else:
            status, _, upper, lower = expanded(model, time_limit=2)
        print(f'{2*segments},{seed},{method},{perf_counter()-start:.6f},{status},{lower},{upper}', flush=True)


if __name__ == '__main__':
    benchmark()
