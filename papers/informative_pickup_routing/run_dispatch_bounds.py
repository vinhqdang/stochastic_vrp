"""Check certificates and compare search bounds on larger dispatch menus."""

import argparse
import sys
from itertools import chain, product
from math import fsum, isclose, prod, sqrt
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np

from dispatch_bounds import DispatchMenus, assignment_value, matching_values, route_envelope
from fleet_batches import Signal
from road_dispatch import standby_start_sites
from route_menus import RouteOption
from run_road_dispatch import transfer_charges
from run_route_menus import build_menus, early_candidates, load_saved_plan


def independent_cost(options, charges):
    expected = 0.0
    for scenario in product(*(option.signal.outcomes for option in options)):
        scores = np.asarray([score for score, _ in scenario])
        weights = np.maximum(0, scores[:, None] - charges)
        expected += prod(prob for _, prob in scenario) * assignment_value(weights)
    return fsum(option.cost for option in options) - expected


def synthetic(size, standby, seed, *, clustered=False, heterogeneous=False):
    """Generate menus from points, response radius, and independent scores."""
    rng = np.random.default_rng(seed)
    if clustered:
        sites = np.column_stack((np.linspace(0.08, 0.92, standby), np.full(standby, 0.5)))
        bases = sites[np.arange(size) % standby] + rng.normal(0, 0.07, (size, 2))
        radius = 0.20
    else:
        sites = rng.uniform(0.10, 0.90, (standby, 2))
        bases = rng.uniform(0.05, 0.95, (size, 2))
        radius = 0.44
    menus, charges = [], []
    for base in bases:
        positions = np.vstack((base, base + rng.normal(0, 0.14, (2, 2))))
        distances = np.linalg.norm(positions[:, None, :] - sites[None, :, :], axis=2)
        primary = rng.uniform(8, 15)
        score = rng.uniform(4, 24)
        probabilities = (0.25, 0.5, 0.75) if heterogeneous else (0.5,) * len(positions)
        options = []
        for point, spread, p in zip(positions, rng.uniform(1, 17, len(positions)), probabilities):
            low = score - spread * sqrt((1 - p) / p)
            high = score + spread * sqrt(p / (1 - p))
            options.append(RouteOption(
                primary + np.linalg.norm(point - base) * 8 + rng.uniform(0, 2),
                Signal(((low, p), (high, 1 - p)), 0),
            ))
        menus.append(tuple(options))
        charges.append(np.where(distances <= radius, 4 + 8 * distances, np.inf))
    return DispatchMenus(menus, charges)


def verify():
    rng = np.random.default_rng(197)
    for standbys in (1, 2, 4, 6):
        matrices = np.maximum(0, rng.normal(1, 3, (50, 7, standbys)))
        expected = [assignment_value(matrix) for matrix in matrices]
        assert np.allclose(matching_values(matrices), expected)

    unequal = (
        RouteOption(2, Signal(((-1, 0.25), (9, 0.75)), 0)),
        RouteOption(1, Signal(((3, 0.75), (12, 0.25)), 0)),
    )
    base, law = route_envelope(unequal, np.asarray([[1, 0], [0, np.inf]]))
    assert base == 1 and dict(law) == {(3, 0): 0.25, (7, 8): 0.5, (12, 8): 0.25}

    for seed in range(12):
        model = synthetic(3 + seed % 3, 2 + seed % 2, seed + 81)
        values = []
        for plan in product(*model.options):
            options = [menu[j] for menu, j in zip(model.menus, plan)]
            costs = np.asarray([row[j] for row, j in zip(model.charges, plan)])
            expected = independent_cost(options, costs)
            assert isclose(model.cost(plan), expected, abs_tol=1e-9)
            values.append(expected)
        optimum = min(values)
        baseline = model.solve(quantile=False)
        exact = model.solve(quantile=True, scenario_limit=None)
        partial = model.solve(quantile=True, node_limit=1, scenario_limit=1)
        timeout = model.solve(quantile=True, time_limit=0)
        for result in (baseline, exact):
            assert isclose(result.cost, optimum, abs_tol=1e-8)
            assert isclose(result.lower_bound, optimum, abs_tol=1e-8)
        assert partial.lower_bound <= optimum + 1e-8 <= partial.cost + 2e-8
        assert timeout.lower_bound <= optimum + 1e-8 <= timeout.cost + 2e-8
        assert baseline.root_bound <= partial.root_bound + 1e-8 <= exact.root_bound + 2e-8
    print("Checked assignment on 200 draws and costs, bounds, and exact searches on 12 exhaustive cases.")


def roads():
    engine = Path(__file__).resolve().parents[2] / "svrpspd_wdro"
    sys.path.insert(0, str(engine))
    sys.path.insert(0, str(engine / "scripts"))
    from core.costs import LastMileCosts

    for index, name in enumerate(("HANOI-200-1", "HCMC-200-1", "HANOI-400-1", "HCMC-400-1")):
        plan, distances, _ = load_saved_plan(name, "City", engine)
        routes = plan["res"]["Det"]["plan"]
        first = [route[0] for route in routes]
        cutoff = max(distances[0, stop] / 25 * 60 + 2 for stop in first)
        choices = [early_candidates(route, distances, cutoff, alternatives=2) for route in routes]
        menus, _ = build_menus(
            name, "City", engine, np.random.default_rng(3915 + index), 1.8, 0, alternatives=2,
        )
        standby = 3 if "200" in name else 4
        sites = standby_start_sites(distances, first, standby)
        for minutes in (5, 10):
            charge = transfer_charges(
                routes, choices, distances, sites, minutes, 5, LastMileCosts().c_km,
            )
            yield f"{name}/{minutes}", DispatchMenus(menus, charge)


def main(nodes, scenarios, seconds, repeats, prefix):
    if repeats < 1:
        raise ValueError("At least one repeat is required")
    verify()
    print(f"Node budget {nodes}; time budget {seconds}; scenario budget {scenarios} per component; "
          f"{repeats} repeat(s).")
    print("Case Routes Standby Plans Method RootLB Cost Gap Nodes QuantileCalls Truncated Seconds")
    generated = (
        (f"mixed-{size}-{seed}", synthetic(size, standby, seed))
        for size, standby in ((8, 3), (12, 4), (16, 4)) for seed in (2, 5)
    )
    clustered = (
        (f"cluster-{size}", synthetic(size, 4, 23, clustered=True)) for size in (12, 18)
    )
    for name, model in chain(generated, clustered, roads()):
        if not name.startswith(prefix):
            continue
        trials = {False: [], True: []}
        for trial in range(repeats):
            for quantile in (bool(trial % 2), not bool(trial % 2)):
                start = perf_counter()
                result = model.solve(
                    quantile=quantile, node_limit=nodes, scenario_limit=scenarios, time_limit=seconds,
                )
                trials[quantile].append((perf_counter() - start, result))
        results = []
        for quantile, runs in trials.items():
            elapsed = median(t for t, _ in runs)
            # Fixed-time trials need not stop at the same node. Report the
            # representative run at the median wall time.
            _, result = min(runs, key=lambda run: abs(run[0] - elapsed))
            results.append(result)
            label = "quantile" if quantile else "baseline"
            print(
                f"{name} {len(model.menus)} {model.standbys} {prod(map(len, model.menus))} {label} "
                f"{result.root_bound:.6f} {result.cost:.6f} {result.cost-result.lower_bound:.6f} "
                f"{result.expanded_nodes} {result.quantile_calls} {result.truncated_calls} {elapsed:.4f}"
            )
        base, quant = results
        assert base.root_bound <= quant.root_bound + 1e-8
        assert max(base.lower_bound, quant.lower_bound) <= min(base.cost, quant.cost) + 1e-8
        if max(base.cost-base.lower_bound, quant.cost-quant.lower_bound) <= 1e-8:
            assert isclose(base.cost, quant.cost, abs_tol=1e-8)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nodes", default=200, type=int)
    parser.add_argument("--scenarios", default=1024, type=int)
    parser.add_argument("--seconds", type=float)
    parser.add_argument("--repeats", default=1, type=int)
    parser.add_argument("--case", default="", help="Only compare case names with this prefix")
    args = parser.parse_args()
    main(args.nodes, args.scenarios, args.seconds, args.repeats, args.case)
