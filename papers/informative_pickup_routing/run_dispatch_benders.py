"""Verify selected-plan Benders cuts and compare exact dispatch methods."""

import argparse
from itertools import chain, product
from math import isclose, prod
from time import perf_counter
from unittest.mock import patch

import numpy as np

from dispatch_benders import dispatch_cut, solve
from dispatch_milp import option_rows
from dispatch_profiles import profile_cut
from run_dispatch_bounds import roads, synthetic


def verify():
    binary = (((((0.0,),), 0.5), (((1.0,),), 0.5)),) * 66
    # Enter one bounded batch even though the mixed-radix product exceeds int64.
    with patch("dispatch_benders.perf_counter", side_effect=(0.0, 2.0)):
        assert dispatch_cut(binary, (0,) * 66, scenario_limit=np.inf, deadline=1) is None
    for seed in range(24):
        model = synthetic(3 + seed % 3, 2 + seed % 2, seed % 12 + 81,
                          heterogeneous=seed >= 12)
        laws = [option_rows(menu, charge) for menu, charge in zip(model.menus, model.charges)]
        plan = model.prior_plan()
        intercept, coefficients, recourse = dispatch_cut(laws, plan, scenario_limit=1024)
        full_cut = dispatch_cut(laws, plan, scenario_limit=1024, projected=False)
        assert isclose(intercept, full_cut[0], abs_tol=1e-8)
        assert np.allclose(coefficients, full_cut[1], rtol=0, atol=1e-8)
        assert isclose(recourse, full_cut[2], abs_tol=1e-8)
        offsets = np.cumsum([0, *[len(menu) for menu in model.menus[:-1]]])
        values = []
        for candidate in product(*model.options):
            primary = sum(menu[a].cost for menu, a in zip(model.menus, candidate))
            actual = model.cost(candidate)
            assert actual >= primary - intercept - coefficients[offsets + candidate].sum() - 1e-8
            if candidate == plan:
                assert isclose(primary - actual, recourse, abs_tol=1e-8)
            values.append(actual)
        for method in ("projected", "profile", "hybrid"):
            best, lower, _ = solve(model, separator=method)
            assert isclose(best, min(values), abs_tol=1e-7)
            assert lower <= min(values) + 1e-7
            assert best - lower <= 2e-6
        grid = 0.25
        upper, lower, _, incumbent = solve(model, separator="rounded", grid=grid, return_plan=True)
        assert lower <= min(values) + 1e-7 <= upper + 2e-7
        assert model.cost(incumbent) <= upper + 1e-7
        assert upper - lower <= model.standbys * grid + 2e-6
        assert profile_cut(laws, plan, deadline=0) is None
        assert profile_cut(laws, plan, cell_limit=0) is None
    print("Selected-plan cuts are tight and valid on 24 exhaustive menus, with identical optima.")


def main(seconds):
    verify()
    print("Case Plans Cost Gap Cuts Seconds")
    generated = ((f"mixed-{size}-{seed}", synthetic(size, standby, seed))
                 for size, standby in ((8, 3), (12, 4), (16, 4)) for seed in (2, 5))
    clustered = ((f"cluster-{size}", synthetic(size, 4, 23, clustered=True))
                 for size in (12, 18))
    for name, model in chain(generated, clustered, roads()):
        start = perf_counter()
        cost, lower, cuts = solve(model, time_limit=seconds)
        elapsed = perf_counter() - start
        print(f"{name} {prod(map(len, model.menus))} {cost:.6f} {cost - lower:.6f} {cuts} {elapsed:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seconds", default=5, type=float)
    main(parser.parse_args().seconds)
