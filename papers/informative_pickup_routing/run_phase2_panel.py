"""Phase 2, E2 (published-tour panel): sensitivity of the screen to the assumed standby quantities.

Rebuilds the Gehring-Homberger appointment panel designs of run_vrptw_policy_panel.py (epoch, bay hub and
enrolled routes are fixed by the unchanged design rule) and varies, one at a time: standby speed (ratio to the
base speed, response allowance and handoff duration unchanged in time units), standby placement (depot,
k-means centres of the original first stops, uniform random points in the customer bounding box with 3
seeds), the number of standbys (1 and 8 added to 2 and 4), and the scale of the transfer charge (fee and
per-distance cost). Reports the price-envelope certificates and the exact fitted regret per setting; the
holdout replay is not rerun. The base variant must reproduce the archived certificate columns.
"""

import argparse
import csv
import sys
from itertools import product
from pathlib import Path

import numpy as np

from dispatch_bounds import DispatchMenus
from run_external_vrptw import FAMILIES, SIZES, fetch, source_files, load
from run_phase2_audit import kmeans_xy
from run_route_menus import build_route_options
from run_vrptw_policy_panel import (
    DWELL, RESPONSE, audit, geometry, reference_certificates,
)

LOADS = (1.15, 1.45)
FEES = (0, 5)
FIELDS = (
    "case", "target", "replicate", "axis", "value", "standbys", "load", "fee", "routes", "multioption",
    "reach_change", "positive_new_edge", "row_bound", "box_bound", "combined_bound", "exact_regret",
    "exact_gap", "exact_status",
)


def read_coordinates(instance_file):
    rows, section = [], None
    for line in instance_file.read_text().splitlines():
        line = line.strip()
        if line.endswith("_SECTION"):
            section = line
        elif section == "NODE_COORD_SECTION" and line and line not in ("EOF", "-1"):
            rows.append([float(v) for v in line.split()])
    return np.asarray(sorted(rows))[:, 1:]


def extend(distance, coordinates, points):
    """Append standby points to the one-decimal-truncated Euclidean distance matrix."""
    n = len(distance)
    full = np.zeros((n + len(points), n + len(points)))
    full[:n, :n] = distance
    for k, point in enumerate(points):
        d = np.floor(10 * np.linalg.norm(coordinates - point, axis=1) + 1e-9) / 10
        full[n + k, :n] = full[:n, n + k] = d
    return full, list(range(n, n + len(points)))


def variants():
    grid = [("base", "-", "current", c, 1.0, 1.0) for c in (2, 4)]
    grid += [("speed", v, "current", c, 25 / v, 1.0) for v, c in product((15, 20, 30, 40), (2, 4))]
    grid += [("fee", s, "current", c, 1.0, s) for s, c in product((0.5, 2), (2, 4))]
    grid += [("placement", k, k, c, 1.0, 1.0) for k, c in product(("depot", "kmeans", "random0", "random1", "random2"), (2, 4))]
    grid += [("count", c, "current", c, 1.0, 1.0) for c in (1, 8)]
    return grid


def sites_for(kind, count, raw, design, coordinates):
    _, distance, *_ = raw
    epoch, bays, included = design
    if kind == "current":
        return distance, bays[:count]
    if kind == "depot":
        return distance, [0] * count
    if kind == "kmeans":
        first = coordinates[[record.tail[0] for record, _ in included]]
        return extend(distance, coordinates, kmeans_xy(first, count))
    rng = np.random.default_rng([int(kind[-1]), len(distance), count])
    lo, hi = coordinates[1:].min(axis=0), coordinates[1:].max(axis=0)
    return extend(distance, coordinates, [lo + rng.random(2) * (hi - lo) for _ in range(count)])


def fit_model(raw, design, distance, sites, factor, fee, seed, samples, costs, pace, scale, cache):
    from dethloff_runner import sample_demands

    _, _, demands, windows, service, capacity = raw
    base_distance = raw[1]
    epoch, _, included = design
    menus, charges = [], []
    for record, opts in included:
        key = (record.index, factor)
        if key not in cache:
            tail = record.tail
            local = [0, *tail]
            random = np.random.default_rng([seed, record.index])
            scenario = sample_demands(demands[local], len(local), 2 * samples, 0.30, "gamma", random, rho=0.6)
            pickups = {stop: np.minimum(factor * scenario[:, j], max(0, capacity - record.load))
                       for j, stop in enumerate(tail, 1)}
            menu, _, _ = build_route_options(tail, [opt.first for opt in opts], pickups, base_distance, capacity,
                                             costs, samples, start=record.origin, initial_load=record.load)
            cache[key] = menu
        transfer = []
        for opt in opts:
            delays = distance[sites, opt.first] * pace + DWELL
            available = (delays <= RESPONSE + 1e-8) & (epoch + delays <= opt.deadline + 1e-8) & (
                epoch + delays + distance[opt.first, 0] <= windows[0, 1] + 1e-8)
            price = scale * (fee + costs.c_km * (distance[sites, opt.first] +
                                                 distance[opt.first, opt.next_stop] - distance[0, opt.next_stop]))
            transfer.append(np.where(available, price, np.inf))
        menus.append(cache[key])
        charges.append(transfer)
    return DispatchMenus(menus, charges)


def main(cache_dir, output, samples, case, target, replicate, quick):
    engine = Path(__file__).resolve().parents[2] / "svrpspd_wdro"
    sys.path[:0] = [str(engine), str(engine / "scripts")]
    from core.costs import LastMileCosts

    costs = LastMileCosts(F_standby=0)
    cases = [(size, f"{family}_{size // 100}_{replicate}") for size, family in product(SIZES, FAMILIES)]
    grid = variants()[:2] if quick else variants()
    with output.open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(FIELDS)
        for size, name in cases:
            if case and name != case:
                continue
            files = source_files(size, name)
            raw = load(*(fetch(cache_dir, remote) for remote in files))
            coordinates = read_coordinates(fetch(cache_dir, files[0]))
            design = geometry(raw, target, bays=7)
            if design is None:
                continue
            seed = 10019 + size * 7 + FAMILIES.index(name.split("_")[0]) + 199 * (replicate - 1)
            cache = {}
            for (axis, value, kind, count, pace, scale), factor, fee in product(grid, LOADS, FEES):
                if kind == "current" and len(design[1]) < count:
                    continue
                distance, sites = sites_for(kind, count, raw, design, coordinates)
                model = fit_model(raw, design, distance, sites, factor, fee, seed, samples, costs, pace, scale, cache)
                prior = model.prior_plan()
                changed, active, graph = audit(model)
                old, box, combined = reference_certificates(model, prior)
                if graph[2] > 16384:
                    regret = gap = None
                    status = "skipped"
                else:
                    fitted = model.solve(quantile=True, scenario_limit=4096, time_limit=2)
                    regret = model.cost(prior) - fitted.cost
                    gap = fitted.cost - fitted.lower_bound
                    status = "complete" if gap <= 1e-6 else "unfinished"
                writer.writerow((name, target, replicate, axis, value, count, factor, fee, len(model.menus),
                                 sum(len(m) > 1 for m in model.menus), changed, active, old, box, combined,
                                 regret, gap, status))
            stream.flush()
            print(name, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--samples", type=int, default=2048)
    parser.add_argument("--case")
    parser.add_argument("--target", choices=("flexibility", "new-edge"), default="flexibility")
    parser.add_argument("--replicate", type=int, choices=(1, 2), default=1)
    parser.add_argument("--quick", action="store_true", help="base variant only (reproduction check)")
    arguments = parser.parse_args()
    main(arguments.cache, arguments.output, arguments.samples, arguments.case, arguments.target,
         arguments.replicate, arguments.quick)
