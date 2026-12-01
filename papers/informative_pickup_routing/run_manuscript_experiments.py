"""Reproduce matched-budget computational tables for the standby manuscript."""

import argparse
import csv
from itertools import chain, product
from math import isfinite, prod
from statistics import median
from sys import stdout
from time import perf_counter

import numpy as np

from dispatch_bounds import DispatchMenus
from fleet_batches import Signal
from route_menus import RouteOption
from dispatch_benders import solve as benders
from dispatch_milp import solve as expanded
from run_dispatch_bounds import roads, synthetic


METHODS = ("cheap", "quantile", "benders", "expanded")


def cases(suite):
    if suite == "matched":
        mixed = ((f"mixed-{size}-{seed}", synthetic(size, standby, seed))
                 for size, standby in ((8, 3), (12, 4), (16, 4)) for seed in (2, 5))
        grouped = ((f"cluster-{size}", synthetic(size, 4, 23, clustered=True))
                   for size in (12, 18))
        yield from chain(mixed, grouped, roads())
    elif suite == "breakpoints":
        for size in (8, 12, 16):
            for seed in (11, 22, 33, 44):
                for heterogeneous in (False, True):
                    shape = "staggered" if heterogeneous else "aligned"
                    yield (f"{shape}-{size}-{seed}",
                           synthetic(size, 4, seed, heterogeneous=heterogeneous))

    elif suite == "profiles":
        shapes = ((12, 2), (24, 2), (48, 2), (24, 3), (48, 3))
        for (size, standby), seed, grid in product(shapes, (21, 58, 97), (4, 8)):
            model = synthetic(size, standby, seed, heterogeneous=True)
            menus = [
                [RouteOption(option.primary_cost, Signal(
                    tuple((grid * round(z / grid), p) for z, p in option.signal.outcomes),
                    option.signal.cost,
                )) for option in menu]
                for menu in model.menus
            ]
            charges = [np.where(np.isfinite(row), grid * np.rint(row / grid), np.inf)
                       for row in model.charges]
            yield f"grid{grid}-{size}-{standby}-{seed}", DispatchMenus(menus, charges)
    else:
        for (size, standby), seed in product(((24, 2), (24, 3), (48, 2), (48, 3)), (21, 58, 97)):
            yield f"continuous-{size}-{standby}-{seed}", synthetic(
                size, standby, seed, heterogeneous=True,
            )


def trial(model, method, seconds):
    start = perf_counter()
    scenarios = ""
    if method == "expanded":
        status, scenarios, cost, lower = expanded(model, time_limit=seconds)
    elif method in ("benders", "benders-full", "benders-profile", "benders-hybrid",
                    "benders-stream", "benders-rounded"):
        separator = {"benders-profile": "profile", "benders-hybrid": "hybrid",
                     "benders-rounded": "rounded"}.get(method, "projected")
        grid = 1.0 if method == "benders-rounded" else None
        limit = 1 << 62 if method == "benders-stream" else 65_536
        cost, lower, _ = benders(model, time_limit=seconds, projected=method != "benders-full",
                                 separator=separator, scenario_limit=limit, grid=grid)
        status = "complete" if cost - lower <= 1e-6 else "unfinished"
    else:
        result = model.solve(quantile=method == "quantile", time_limit=seconds)
        cost, lower = result.cost, result.lower_bound
        status = "complete" if cost - lower <= 1e-6 else "unfinished"
    return perf_counter() - start, status, cost, lower, scenarios


def run(suite, seconds, repeats, methods, prefix, output):
    with open(output, "w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("case", "routes", "standbys", "plans", "method", "status",
                         "cost", "lower", "seconds", "scenario_count"))
        for name, model in cases(suite):
            if not name.startswith(prefix):
                continue
            results = {method: [] for method in methods}
            for repeat in range(repeats):
                offset = repeat % len(methods)
                for method in methods[offset:] + methods[:offset]:
                    results[method].append(trial(model, method, seconds))
            representative = {}
            for method, runs in results.items():
                elapsed = median(row[0] for row in runs)
                _, status, cost, lower, scenarios = min(runs, key=lambda row: abs(row[0] - elapsed))
                writer.writerow((name, len(model.menus), model.standbys, prod(map(len, model.menus)),
                                 method, status, cost, lower, f"{elapsed:.6f}", scenarios))
                representative[method] = cost, lower
            costs = [cost for cost, _ in representative.values()
                     if cost is not None and isfinite(cost)]
            bounds = [lower for _, lower in representative.values()
                      if lower is not None and isfinite(lower)]
            if costs and bounds:
                assert max(bounds) <= min(costs) + 1e-6, (name, representative)
            stream.flush()
            print(name, ", ".join(
                f"{method} {cost - lower:.4g}" if cost is not None and isfinite(cost)
                else f"{method} unreported" for method, (cost, lower) in representative.items()
            ), file=stdout, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=("matched", "breakpoints", "profiles", "continuous"), default="matched")
    parser.add_argument("--case", default="")
    parser.add_argument("--seconds", type=float, default=2)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--methods", choices=(*METHODS, "benders-full", "benders-profile", "benders-hybrid",
                                               "benders-stream", "benders-rounded"), nargs="+", default=METHODS)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    if args.seconds <= 0 or args.repeats < 1:
        parser.error("Provide a positive budget and at least one repeat.")
    run(args.suite, args.seconds, args.repeats, tuple(args.methods), args.case, args.output)
