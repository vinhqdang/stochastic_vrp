"""Check and time the exact scenario-expanded dispatch reference."""

import argparse
from itertools import chain, product
from math import isclose, prod
from time import perf_counter

from dispatch_milp import solve
from run_dispatch_bounds import roads, synthetic


def verify():
    for seed in range(24):
        model = synthetic(3 + seed % 3, 2 + seed % 2, seed % 12 + 81,
                          heterogeneous=seed >= 12)
        optimum = min(map(model.cost, product(*model.options)))
        status, _, cost, lower = solve(model)
        assert status == "optimal"
        assert isclose(cost, optimum, abs_tol=1e-8)
        assert isclose(lower, optimum, abs_tol=1e-8)
    model = synthetic(16, 4, 2)
    assert solve(model, scenario_limit=1)[0] == "scenario-cap"
    print("Scenario MILP agrees with 24 exhaustive optima.")


def main(seconds):
    verify()
    print("Case Plans ComponentScenarios Status Cost Gap Seconds")
    generated = ((f"mixed-{size}-{seed}", synthetic(size, standby, seed))
                 for size, standby in ((8, 3), (12, 4), (16, 4)) for seed in (2, 5))
    clustered = ((f"cluster-{size}", synthetic(size, 4, 23, clustered=True))
                 for size in (12, 18))
    for name, model in chain(generated, clustered, roads()):
        start = perf_counter()
        status, scenarios, cost, lower = solve(model, time_limit=seconds)
        elapsed = perf_counter() - start
        objective = "-" if cost is None else f"{cost:.6f}"
        gap = "-" if lower is None else f"{cost - lower:.6f}"
        print(f"{name} {prod(map(len, model.menus))} {scenarios} {status} "
              f"{objective} {gap} {elapsed:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seconds", default=5, type=float)
    main(parser.parse_args().seconds)
