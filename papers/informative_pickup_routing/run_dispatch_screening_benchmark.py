"""Time presolve on connected menus with mutually substitutable standby pairs."""

from itertools import product
from time import perf_counter

import numpy as np

from dispatch_benders import solve as benders
from dispatch_bounds import DispatchMenus
from dispatch_ex_ante import solve as proposal
from dispatch_screening import plan_gains
from fleet_batches import Signal
from route_menus import RouteOption


def benchmark_model(groups, seed, ambiguous=0):
    random = np.random.default_rng(seed)
    standbys = 2 * groups + 1
    menus, charges = [], []

    def add(options):
        menu, row = [], []
        for cost, outcomes, sites in options:
            menu.append(RouteOption(cost, Signal(outcomes, 0)))
            fees = np.full(standbys, np.inf)
            fees[sites] = 0
            row.append(fees)
        menus.append(menu)
        charges.append(row)

    for g in range(groups):
        pair = [2 * g + 1, 2 * g + 2]
        if g < ambiguous:
            add(((0, ((5, 1),), pair), (0.25, ((0, 0.5), (24, 0.5)), [0])))
        else:
            reward = ((10, 1),)
            add(((0, reward, pair), (0.25, reward, [0])))
        add(((0, ((0, 0.5), (int(random.integers(4, 10)), 0.5)), pair),))
        add(((0, ((0, 0.75), (int(random.integers(3, 7)), 0.25)), [0]),))
    if ambiguous:
        add(((0, ((8, 1),), [0]),))
    return DispatchMenus(menus, charges)


def benchmark():
    print("groups,seed,standbys,routes,options,box_bound,matching_bound,lp_gap,price_seconds,"
          "benders_seconds,benders_cuts,benders_gap,search_seconds,search_nodes,search_gap")
    for groups, seed in product((4, 8, 16, 32), (110, 220, 330)):
        model = benchmark_model(groups, seed)
        plan = (0,) * len(model.menus)
        costs = model.cost(plan)
        start = perf_counter()
        stronger_legality, matching = plan_gains(model, plan, compatible=True)
        price_time = perf_counter() - start
        assert matching < 1e-9 and all(row[1] < 0 for row in stronger_legality[::3])
        _, box = plan_gains(model, plan)
        assert box > 0
        lpgap = costs - proposal(model).lower_bound
        start = perf_counter()
        upper, lower, cuts = benders(model, time_limit=2, scenario_limit=np.inf, separator="hybrid")
        elapsed = perf_counter() - start
        assert lower <= costs + 1e-6 and upper >= costs - 1e-6
        start = perf_counter()
        direct = model.solve(quantile=True, scenario_limit=1024, time_limit=2)
        search_time = perf_counter() - start
        assert direct.lower_bound <= costs + 1e-6 and direct.cost >= costs - 1e-6
        print(f"{groups},{seed},{model.standbys},{len(model.menus)},2^{groups},{box:.8f},{matching:.8f},"
              f"{lpgap:.8f},{price_time:.6f},{elapsed:.6f},{cuts},{min(upper,costs)-lower:.8f},"
              f"{search_time:.6f},{direct.expanded_nodes},{direct.cost-direct.lower_bound:.8f}", flush=True)


if __name__ == "__main__":
    benchmark()
