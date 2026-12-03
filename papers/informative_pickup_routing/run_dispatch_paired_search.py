"""Verify paired gain bounds and illustrate search with profitable changes."""

from itertools import product
from math import prod
from time import perf_counter

import numpy as np

from dispatch_bounds import assignment_value
from dispatch_paired_search import solve
from run_dispatch_bounds import synthetic
from run_dispatch_screening_benchmark import benchmark_model


def verify():
    for seed in range(12):
        model = synthetic(4, 3, seed + 72, heterogeneous=True)
        base = model.prior_plan()
        fitted = solve(model, base, samples=2048, seed=seed)
        reference = model.cost(base)
        result = model.cost(fitted.choices)
        optimum = min(model.cost(a) for a in product(*model.options))
        assert -1e-8 <= fitted.lower_gain <= reference - result + 1e-8
        assert reference - optimum <= fitted.upper_optimal_gain + 1e-8
    for seed in range(18):
        model = synthetic(3, 3, seed + 311, heterogeneous=True)
        c = (0, 0, 0)
        a = (1, 1, 1)

        def paired_law(i, reversed_pair):
            law_a, law_c = (model.row(i, (j,))[1] for j in (a[i], c[i]))
            wa, pa = zip(*law_a)
            wc, pc = zip(*law_c)
            qa, qc = np.cumsum(pa)[:-1], np.cumsum(pc)[:-1]
            flips = 1 - qc if reversed_pair else qc
            ticks = sorted({0.0, 1.0, *qa, *flips})
            local = []
            for left, right in zip(ticks, ticks[1:]):
                u = (left + right) / 2
                w = 1 - u if reversed_pair else u
                local.append((wa[np.searchsorted(qa, u)], wc[np.searchsorted(qc, w)], right - left))
            return local

        risks = []
        for switches in product((False, True), repeat=len(model.menus)):
            law = []
            for scenario in product(*(paired_law(i, flip) for i, flip in enumerate(switches))):
                x, y, p = zip(*scenario)
                law.append((assignment_value(np.array(x)) - assignment_value(np.array(y)), prod(p)))
            risks.append(law)
        g = risks[0]
        for alternate in risks[1:]:
            assert abs(sum(x*p for x, p in g) - sum(x*p for x, p in alternate)) < 1e-9
            for t in {x for x, _ in g + alternate}:
                assert sum(p*max(0, x-t) for x, p in g) <= sum(p*max(0, x-t) for x, p in alternate) + 1e-9


def main():
    verify()
    print("Paired gain bands covered all 12 enumerated menus.")
    print("Convex-order dominance matched 126 crossed independent couplings on 18 menus.")
    print("routes,standbys,total_plans,retained_plans,changing_routes,actual_gain,lower,upper,seconds")
    for groups in (8, 16, 32):
        model = benchmark_model(groups, 220, ambiguous=4)
        reference = model.prior_plan()
        assert reference == (0,) * len(reference)
        start = perf_counter()
        result = solve(model, reference, samples=4096, seed=306)
        actual = model.cost(reference) - model.cost(result.choices)
        assert result.lower_gain > 0 and abs(actual - 2.75) < 1e-8
        assert result.upper_optimal_gain >= 2.75
        print(f"{len(model.menus)},{model.standbys},2^{groups},{result.plans},{result.changing_routes},"
              f"{actual:.8f},{result.lower_gain:.8f},{result.upper_optimal_gain:.8f},{perf_counter()-start:.6f}",
              flush=True)


if __name__ == "__main__":
    main()
