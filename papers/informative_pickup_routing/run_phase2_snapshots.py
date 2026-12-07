"""Phase 2, E4: the price-envelope screen on visit menus built from LaDe appointment snapshots.

Menus, eligibility (nominal feasibility, closing/opening, response and slack) and staging follow
run_lade_appointment_audit.py exactly (same regions, snapshots, 20-minute epoch). Added modelling choices
(minimal, none tuned):
 * each pending task is a stop; its pickup count law is the empirical distribution of the daily morning
   (06-12) pickup count of its LaDe area (aoi_id) over the training days 05-01..07-31 (the E3 estimator),
   the days kept aligned across stops; the area is looked up from the task's coordinates;
 * route capacity = round(median training-day route load), at least 1, pickups clipped at capacity (as in
   run_operational_replay at capacity factor 1.0);
 * distances: straight-line km (111.2 km/degree, cos-latitude), depot = median of the region's training-window
   order coordinates; costs from LastMileCosts(F_standby=0), transfer fee 5 + c_km * extra distance;
 * score laws: build_route_options (binary high/low signal at the training median, as in the replays);
 * holdout: the realised morning counts of the snapshot day replace the training draws (one holdout day per
   snapshot); dispatch uses the predicted scores, cost uses the realised standby savings.
Screen: DispatchMenus.prior_plan, row/box/combined regret bounds, exact search (quantile bound, 4096
scenarios, 2 s). Settings: response 8 minutes, standbys 2 and 4, both closing-only and both-ends designs.
"""

import argparse
import csv
import sys
from collections import Counter, defaultdict
from datetime import date, timedelta
from itertools import product
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

import run_lade_appointment_audit as A
from dispatch_bounds import DispatchMenus
from run_external_vrptw import graph_audit
from run_lade_replay import CITIES, YEAR
from run_phase2_audit import region_geometry
from run_route_menus import build_route_options
from run_vrptw_policy_panel import reference_certificates

TOL = 1e-9
RESPONSE = 8
FIELDS = ("city", "strict_open", "standbys", "date", "region", "plan_hour", "routes", "multioption", "components",
          "row_bound", "box_bound", "combined_bound", "exact_status", "exact_regret", "exact_gap", "plan_changed",
          "holdout_gain")


def reorder_menu_idx(jobs, start, planning, epoch, strict_open):
    """Copy of audit.reorder_menu that also returns the EDF index of each first stop."""
    order = sorted(jobs, key=lambda job: (job.due, A.minutes(start, job.stop), job.accepted))
    if len(order) < 2:
        return order, ()
    menu = []
    for i, first in enumerate(order[:3]):
        opening = first.opened if strict_open else planning
        served = max(opening, planning + A.minutes(start, first.stop))
        following = order[:i] + order[i + 1:]
        if served > first.due or served + A.SERVE > epoch:
            if i == 0:
                return order, ()
            continue
        limit = float("inf")
        next_stop = None
        for job in reversed(following):
            if next_stop is not None:
                limit -= A.SERVE + A.minutes(job.stop, next_stop)
            limit = min(limit, job.due)
            if strict_open and limit < job.opened:
                break
            next_stop = job.stop
        else:
            slack = limit - A.minutes(first.stop, following[0].stop) - epoch
            if slack >= 0:
                menu.append((i, first.stop, slack))
                continue
        if i == 0:
            return order, ()
    return order, tuple(menu)


def read_counts(path, city):
    """Daily morning pickup counts per (day label, region, aoi) and coordinate -> aoi."""
    import csv as _csv
    counts, area_of = Counter(), {}
    with path.open(newline="", encoding="utf-8-sig") as stream:
        for row in _csv.DictReader(stream):
            time, region, aoi = row["pickup_time"], row["region_id"], row["aoi_id"]
            if not (region and aoi.isdigit() and "06" <= time[6:8] < "12"):
                continue
            if row["lat"] and row["lng"]:
                try:
                    area_of.setdefault((region, float(row["lng"]), float(row["lat"])), aoi)
                except ValueError:
                    pass
            counts[time[:5], region, aoi] += 1
    return counts, area_of


def project(points, origin):
    return (np.asarray(points) - origin) * (111.2 * np.cos(np.deg2rad(origin[1])), 111.2)


def run(path, city, output, limit, costs, day_from="00-00", day_to="99-99"):
    jobs, positions, train = A.read_logs(path, city)
    counts, area_of = read_counts(path, city)
    regions = [r for r, _ in train.most_common(limit)]
    start = int(A.timestamp("08-01 00:00:00") // A.MINUTES_PER_DAY)
    end = int(A.timestamp("10-31 00:00:00") // A.MINUTES_PER_DAY)
    geo = region_geometry(jobs, set(regions), start)
    labels = [(date(YEAR, 5, 1) + timedelta(days=i)).strftime("%m-%d") for i in range(92)]
    data = defaultdict(list)
    for (day, region, courier), pending in jobs.items():
        if start <= day <= end and region in regions:
            data[day, region].append((courier, pending, positions[day, region, courier]))
    series = {}

    def train_series(region, aoi):
        if (region, aoi) not in series:
            series[region, aoi] = np.array([counts.get((d, region, aoi), 0) for d in labels], dtype=float)
        return series[region, aoi]

    with output.open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(FIELDS)
        for (day, region), records in sorted(data.items()):
            label = (date(2000, 1, 1) + timedelta(days=day)).strftime("%m-%d")
            if not day_from <= label <= day_to:
                continue
            origin = np.asarray(geo[region]["centre"])
            for hour, strict in product((8, 10), (False, True)):
                planning = day * A.MINUTES_PER_DAY + hour * 60
                epoch = planning + 20
                entries = []
                for _, options, fixes in records:
                    pending = [job for job in options if job.accepted <= planning < min(job.picked, job.due)]
                    if len(pending) < 2:
                        continue
                    recent = [(seen, point) for observed, seen, point in fixes
                              if planning - A.STALE_LIMIT <= seen <= observed <= planning]
                    if not recent:
                        continue
                    order, menu = reorder_menu_idx(pending, max(recent)[1], planning, epoch, strict)
                    if menu:
                        assert [(s, sl) for _, s, sl in menu] == A.reorder_menu(pending, max(recent)[1], planning, epoch, strict)
                        entries.append((order, menu))
                if not entries:
                    continue
                menus_plain = [tuple((s, sl) for _, s, sl in menu) for _, menu in entries]
                for fleet in (2, 4):
                    sites = A.staging(menus_plain, fleet)
                    models, holdouts, charges, price_rows = [], [], [], []
                    for order, menu in entries:
                        m = len(order)
                        pts = np.vstack((origin[None], np.asarray([job.stop for job in order]), np.asarray(sites)))
                        xy = project(pts, origin)
                        dist = np.linalg.norm(xy[:, None] - xy[None], axis=2)
                        route = list(range(1, m + 1))
                        areas = [area_of.get((region, *job.stop)) for job in order]
                        train_loads = [train_series(region, a) if a is not None else np.zeros(92) for a in areas]
                        realised = [counts.get((label, region, a), 0) if a is not None else 0 for a in areas]
                        total = np.sum(train_loads, axis=0)
                        capacity = max(1, round(float(np.median(total))))
                        pickups = {k + 1: np.minimum(np.append(train_loads[k], realised[k]), capacity) for k in range(m)}
                        candidates = [route[i] for i, _, _ in menu]
                        opts, _, valid = build_route_options(route, candidates, pickups, dist, capacity, costs, 92)
                        price = []
                        for (i, stop, slack) in menu:
                            first = i + 1
                            rest = [k for k in route if k != first]
                            row = []
                            for b, site in enumerate(sites):
                                node = m + 1 + b
                                if A.minutes(site, stop) + A.DWELL <= min(RESPONSE, slack):
                                    row.append(5.0 + costs.c_km * (dist[node, first] + dist[first, rest[0]] - dist[0, rest[0]]))
                                else:
                                    row.append(np.inf)
                            price.append(row)
                        models.append(opts)
                        holdouts.append(valid)
                        charges.append(np.asarray(price))
                    model = DispatchMenus(models, charges)
                    prior = model.prior_plan()
                    old, box, combined = reference_certificates(model, prior)
                    graph = graph_audit(model)
                    regret = gap = holdout = None
                    changed = 0
                    status = "certified" if combined <= TOL else "uncertified"
                    if combined > TOL:
                        if graph[2] > 16384:
                            status = "skipped"
                        else:
                            fitted = model.solve(quantile=True, scenario_limit=4096, time_limit=2)
                            regret = model.cost(prior) - fitted.cost
                            gap = fitted.cost - fitted.lower_bound
                            status = "exact_complete" if gap <= 1e-6 else "exact_unfinished"
                            changed = int(tuple(fitted.choices) != tuple(prior))
                            if changed:
                                holdout = replay(holdouts, charges, prior) - replay(holdouts, charges, fitted.choices)
                    writer.writerow((city, int(strict), fleet, label, region, hour, len(models),
                                     sum(len(o) > 1 for o in models), graph[0], old, box, combined, status,
                                     regret, gap, changed, holdout))
        stream.flush()


def replay(holdouts, charges, plan):
    """Realised cost on the single holdout day: dispatch on predicted scores, pay realised savings."""
    chosen = [h[a] for h, a in zip(holdouts, plan)]
    price = np.asarray([c[a] for c, a in zip(charges, plan)])
    predicted = np.array([run.predicted_saving[0] for run in chosen])
    realised = np.array([run.standby_saving[0] for run in chosen])
    weights = np.where(np.isfinite(price), predicted[:, None] - price, -np.inf)
    weights = np.where(weights > 0, weights, 0.0)
    cost = sum(run.primary[0] for run in chosen)
    rows, cols = linear_sum_assignment(weights, maximize=True)
    for i, b in zip(rows, cols):
        if weights[i, b] > 0:
            cost -= realised[i] - price[i, b]
    return cost


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", required=True, type=Path)
    parser.add_argument("--city", choices=sorted(CITIES), default="jl")
    parser.add_argument("--regions", type=int, default=6)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--first", default="00-00", help="first snapshot day MM-DD (to split a city over processes)")
    parser.add_argument("--last", default="99-99", help="last snapshot day MM-DD")
    arguments = parser.parse_args()
    engine = Path(__file__).resolve().parents[2] / "svrpspd_wdro"
    sys.path.insert(0, str(engine))
    from core.costs import LastMileCosts
    run(arguments.csv, arguments.city, arguments.output, arguments.regions, LastMileCosts(F_standby=0),
        arguments.first, arguments.last)
