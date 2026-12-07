"""Phase 2 (E1 screen on LaDe-P menus, E2 sensitivity): operational replay with the price-envelope screen.

For every LaDe-P setting (city, region, split, capacity factor, response deadline) of
run_operational_replay.py, evaluates the same fitted staging policy with the same appointment
profile, then applies the paper's screen to the fitted dispatch model: the prior-mean plan, the
row-state, price-box and combined (matching-compatible) regret bounds, and an exact search
(quantile bound, 4096 scenarios, 2 s) for the best fitted plan. One row per setting and variant.
Sensitivity variants change one quantity at a time: standby speed, standby placement (depot, k-means
centres of the original first stops, uniform random points in the region's bounding box), and the
transfer charge scale (fee and per-km cost). The number of standbys is fixed at two by the evaluator.
"""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

import run_road_dispatch
from dispatch_bounds import DispatchMenus
from run_lade_replay import CITIES
from run_operational_replay import evaluate, historical_instances
from run_phase2_audit import kmeans_xy
from run_vrptw_policy_panel import reference_certificates

PROFILES = {"tight": (None, 0), "wide": (120, 0), "buffered": (120, 30)}
DEADLINES = (3, 5, 10)
TOL = 1e-9
FIELDS = (
    "city", "profile", "axis", "value", "region", "split", "load", "capacity", "deadline", "days",
    "multioption_routes", "has_new_edge", "has_positive_new_edge", "new_edge_days", "sites_moved",
    "full_cost", "staging_gain", "prior_gain", "access_gain", "prior_changed",
    "row_bound", "box_bound", "combined_bound", "exact_regret", "exact_gap",
)


def with_points(instance, points):
    """Append standby points (projected km, same frame as instance.points) to the distance matrix."""
    n = len(instance.distances)
    stacked = np.vstack((instance.points, np.asarray(points)))
    full = np.linalg.norm(stacked[:, None] - stacked[None], axis=2)
    full[:n, :n] = instance.distances
    from dataclasses import replace
    return replace(instance, distances=full), tuple(range(n, n + len(points)))


def placement_for(kind, instance):
    if kind == "depot":
        return instance, (0, 0)
    first = np.asarray([instance.points[route[0]] for route in instance.routes])
    if kind == "kmeans":
        return with_points(instance, kmeans_xy(first, 2))
    seed = int(kind[-1])
    area = instance.points[1:]
    rng = np.random.default_rng([seed, int(instance.name), 2])
    lo, hi = area.min(axis=0), area.max(axis=0)
    return with_points(instance, [lo + rng.random(2) * (hi - lo) for _ in range(2)])


def run_setting(instance, costs, deadline, profile, variant, case_seed=0):
    width, buffer = PROFILES[profile]
    axis, value = variant
    kwargs = {"placement": None, "cost_scale": 1.0}
    inst = instance
    pace = 60 / 25
    if axis == "speed":
        pace = 60 / float(value)
    elif axis == "fee":
        kwargs["cost_scale"] = float(value)
    elif axis == "placement":
        inst, kwargs["placement"] = placement_for(value, instance)
    run_road_dispatch.STANDBY_PACE = pace
    extras = {}
    try:
        values, used, geo_used, edge_gain, moved, reachable, positive = evaluate(
            inst, costs, deadline, aligned=True, width=width, buffer=buffer, dwell=0, extras=extras, **kwargs)
    finally:
        run_road_dispatch.STANDBY_PACE = 60 / 25
    model, prior = extras["model"], extras["prior"]
    old, box, combined = reference_certificates(model, prior)
    fitted = model.solve(quantile=True, scenario_limit=4096, time_limit=2)
    regret = model.cost(prior) - fitted.cost
    delta = values[:3] - values[3]
    return (
        len(values[0, 0]), sum(len(menu) > 1 for menu in model.menus), int(reachable), int(positive),
        int(np.sum(used)), int(moved), values[3, 0].mean(), delta[0, 0].mean(), delta[1, 0].mean(),
        delta[2, 0].mean(), sum(a != b for a, b in zip(extras["plan"], prior)),
        old, box, combined, regret, fitted.cost - fitted.lower_bound,
    )


SENSITIVITY = ([("speed", v) for v in (15, 20, 30, 40)] + [("fee", v) for v in (0.5, 2)]
               + [("placement", v) for v in ("depot", "kmeans", "random0", "random1", "random2")])


def main(path, city, profile, output, regions, sensitivity, case):
    engine = Path(__file__).resolve().parents[2] / "svrpspd_wdro"
    sys.path.insert(0, str(engine))
    from core.costs import LastMileCosts

    costs = LastMileCosts(F_standby=0)
    grid = [("base", "-")] + (SENSITIVITY if sensitivity else [])
    with output.open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(FIELDS)
        for instance in historical_instances(path, regions, city, with_points=True):
            if case and instance.name != case:
                continue
            for deadline in DEADLINES:
                for variant in grid:
                    row = run_setting(instance, costs, deadline, profile, variant)
                    writer.writerow((city, profile, *variant, instance.name, instance.split, instance.load,
                                     instance.capacity, deadline, *(f"{x:.9g}" if isinstance(x, float) else x
                                                                    for x in row)))
            stream.flush()
            print(city, profile, instance.name, instance.split, instance.load, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", required=True, type=Path)
    parser.add_argument("--city", choices=sorted(CITIES), default="jl")
    parser.add_argument("--profile", choices=sorted(PROFILES), default="tight")
    parser.add_argument("--regions", type=int, default=10)
    parser.add_argument("--sensitivity", action="store_true", help="add the one-at-a-time variants")
    parser.add_argument("--case", help="one region id")
    parser.add_argument("--output", required=True, type=Path)
    arguments = parser.parse_args()
    main(arguments.csv, arguments.city, arguments.profile, arguments.output, arguments.regions,
         arguments.sensitivity, arguments.case)
