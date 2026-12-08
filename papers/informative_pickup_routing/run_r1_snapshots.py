"""R1-a/c/d on the E4 snapshot cells: de-duplicated loads, decision rule, aligned-joint-law regret.

Same menus, eligibility, staging, costs, capacity rule, replay and exact search as run_phase2_snapshots.py
(imported, not copied).  Variants (one per process, `--variant`):
  orig    : submitted E4 law (area series per pending task, no de-duplication), training days 05-01..07-31.
  dedup   : each area's count series (training days and the realised day) is split EQUALLY among the pending
            tasks of that area at the snapshot, counted over all couriers of the region (`--dedup region`).
            Merging tasks into one stop would change the menus (and eligibility), so splitting is used: it
            keeps every other E4 choice and makes the load of an area sum to the area's recorded count.
  recent  : dedup, and the law (and the median-load capacity) refitted on the 28 days before the snapshot day.
Extra columns versus E4: prior_cost / exact_cost (realised cost of both plans on the snapshot day), plans,
the paired-sample certificate (--rule), and the aligned-joint-law regret of the prior plan (--joint).
Time limit per exact search: --time-limit (2 s as in E4).
"""

import argparse
import csv
import sys
from collections import Counter, defaultdict
from datetime import date, timedelta
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np

import run_lade_appointment_audit as A
from dispatch_bounds import DispatchMenus
from r1_lib import joint_regret, paired_certificate, split_divisor
from run_external_vrptw import graph_audit
from run_lade_replay import CITIES, YEAR
from run_phase2_audit import region_geometry
from run_phase2_snapshots import RESPONSE, TOL, project, read_counts, reorder_menu_idx, replay
from run_route_menus import build_route_options
from run_vrptw_policy_panel import reference_certificates

FIELDS = ("city", "variant", "strict_open", "standbys", "date", "region", "plan_hour", "routes", "multioption",
          "components", "row_bound", "box_bound", "combined_bound", "exact_status", "exact_regret", "exact_gap",
          "plan_changed", "holdout_gain", "prior_cost", "exact_cost", "n_changed_routes", "exact_seconds",
          "cert_est", "cert_span", "cert_lower", "cert_upper",
          "joint_regret", "joint_exact", "prior_plan", "exact_plan")
SAMPLES_CERT = 2000
RECENT = 28


def run(path, city, output, limit, costs, variant, dedup, time_limit, rule, joint, day_from, day_to, day_step=1, light=None):
    jobs, positions, train = A.read_logs(path, city)
    counts, area_of = read_counts(path, city)
    regions = [r for r, _ in train.most_common(limit)]
    start = int(A.timestamp("08-01 00:00:00") // A.MINUTES_PER_DAY)
    end = int(A.timestamp("10-31 00:00:00") // A.MINUTES_PER_DAY)
    geo = region_geometry(jobs, set(regions), start)
    labels = [(date(YEAR, 5, 1) + timedelta(days=i)).strftime("%m-%d") for i in range(184)]
    index = {lab: i for i, lab in enumerate(labels)}
    data = defaultdict(list)
    for (day, region, courier), pending in jobs.items():
        if start <= day <= end and region in regions:
            data[day, region].append((courier, pending, positions[day, region, courier]))
    series = {}

    def area_series(region, aoi):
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
            di = index[label]
            if di % day_step:
                continue
            lo, hi = (0, 92) if variant != "recent" else (di - RECENT, di)
            samples = hi - lo
            origin = np.asarray(geo[region]["centre"])
            for hour, strict in product((8, 10), (False, True)):
                planning = day * A.MINUTES_PER_DAY + hour * 60
                epoch = planning + 20
                area_tasks = Counter()
                if dedup == "region":
                    for _, options, _ in records:
                        for job in options:
                            if job.accepted <= planning < min(job.picked, job.due):
                                a = area_of.get((region, *job.stop))
                                if a is not None:
                                    area_tasks[a] += 1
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
                        entries.append((order, menu))
                if not entries:
                    continue
                menus_plain = [tuple((s, sl) for _, s, sl in menu) for _, menu in entries]
                for fleet in (2, 4):
                    sites = A.staging(menus_plain, fleet)
                    models, holdouts, trainings, charges = [], [], [], []
                    for order, menu in entries:
                        m = len(order)
                        pts = np.vstack((origin[None], np.asarray([job.stop for job in order]),
                                         np.asarray(sites)))
                        xy = project(pts, origin)
                        dist = np.linalg.norm(xy[:, None] - xy[None], axis=2)
                        route = list(range(1, m + 1))
                        areas = [area_of.get((region, *job.stop)) for job in order]
                        in_route = Counter(a for a in areas if a is not None)
                        loads, realised = [], []
                        for a in areas:
                            if a is None:
                                loads.append(np.zeros(samples))
                                realised.append(0.0)
                                continue
                            s = area_series(region, a)
                            f = split_divisor(a, dedup, in_route, area_tasks)
                            loads.append(s[lo:hi] / f)
                            realised.append(s[di] / f)
                        total = np.sum(loads, axis=0)
                        capacity = max(1, round(float(np.median(total))))
                        pickups = {k + 1: np.minimum(np.append(loads[k], realised[k]), capacity) for k in range(m)}
                        candidates = [route[i] for i, _, _ in menu]
                        opts, train_h, valid = build_route_options(route, candidates, pickups, dist, capacity,
                                                                    costs, samples)
                        price = []
                        for (i, stop, slack) in menu:
                            first = i + 1
                            rest = [k for k in route if k != first]
                            row = []
                            for b, site in enumerate(sites):
                                node = m + 1 + b
                                if A.minutes(site, stop) + A.DWELL <= min(RESPONSE, slack):
                                    row.append(5.0 + costs.c_km * (dist[node, first] + dist[first, rest[0]]
                                                                   - dist[0, rest[0]]))
                                else:
                                    row.append(np.inf)
                            price.append(row)
                        models.append(opts)
                        holdouts.append(valid)
                        trainings.append(train_h)
                        charges.append(np.asarray(price))
                    model = DispatchMenus(models, charges)
                    prior = model.prior_plan()
                    if light is not None:
                        # light mode: only the realised cost of the prior plan on archived changed cells
                        if (int(strict), fleet, label, region, hour) in light:
                            pcost = replay(holdouts, charges, prior)
                            writer.writerow((city, variant, int(strict), fleet, label, region, hour, len(models),
                                             sum(len(o) > 1 for o in models), None, None, None, None, "light",
                                             None, None, 1, None, pcost, None, None, None, None, None, None,
                                             None, None, None, "-".join(map(str, prior)), ""))
                        continue
                    old, box, combined = reference_certificates(model, prior)
                    graph = graph_audit(model)
                    regret = gap = holdout = None
                    changed = 0
                    status = "certified" if combined <= TOL else "uncertified"
                    prior_cost = exact_cost = secs = None
                    est = span = lower = upper = None
                    exact_plan = None
                    nchg = 0
                    if combined > TOL:
                        if graph[2] > 16384:
                            status = "skipped"
                        else:
                            t0 = perf_counter()
                            fitted = model.solve(quantile=True, scenario_limit=4096, time_limit=time_limit)
                            secs = perf_counter() - t0
                            regret = model.cost(prior) - fitted.cost
                            gap = fitted.cost - fitted.lower_bound
                            status = "exact_complete" if gap <= 1e-6 else "exact_unfinished"
                            changed = int(tuple(fitted.choices) != tuple(prior))
                            exact_plan = tuple(fitted.choices)
                            nchg = sum(a != b for a, b in zip(prior, exact_plan))
                            if changed:
                                prior_cost = replay(holdouts, charges, prior)
                                exact_cost = replay(holdouts, charges, fitted.choices)
                                holdout = prior_cost - exact_cost
                                if rule and regret > TOL:
                                    est, span, lower, upper = paired_certificate(
                                        model, prior, exact_plan, samples=SAMPLES_CERT, seed=0)
                    jr = jexact = None
                    if joint and model.standbys:
                        scores = [np.vstack([t.predicted_saving for t in tr]) for tr in trainings]
                        jr, jexact, _ = joint_regret(model.menus, scores, model.charges, prior)
                    writer.writerow((city, variant, int(strict), fleet, label, region, hour, len(models),
                                     sum(len(o) > 1 for o in models), graph[0], old, box, combined, status,
                                     regret, gap, changed, holdout, prior_cost, exact_cost, nchg, secs,
                                     est, span, lower, upper, jr, jexact,
                                     "-".join(map(str, prior)), "-".join(map(str, exact_plan)) if exact_plan else ""))
        stream.flush()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", required=True, type=Path)
    parser.add_argument("--city", choices=sorted(CITIES), default="jl")
    parser.add_argument("--variant", choices=("orig", "dedup", "recent"), required=True)
    parser.add_argument("--dedup", choices=("none", "region", "route"), default=None)
    parser.add_argument("--time-limit", type=float, default=2.0)
    parser.add_argument("--regions", type=int, default=6)
    parser.add_argument("--rule", action="store_true")
    parser.add_argument("--joint", action="store_true")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--day-step", type=int, default=1, help="keep snapshot days with index (from 05-01) divisible by this")
    parser.add_argument("--light", type=Path, help="archived E4 snapshots CSV: only compute prior_cost on its changed cells")
    parser.add_argument("--first", default="00-00")
    parser.add_argument("--last", default="99-99")
    a = parser.parse_args()
    dd = a.dedup or ("none" if a.variant == "orig" else "region")
    engine = Path(__file__).resolve().parents[2] / "svrpspd_wdro"
    sys.path.insert(0, str(engine))
    from core.costs import LastMileCosts
    light = None
    if a.light:
        import pandas as pd
        arch = pd.concat([pd.read_csv(f, on_bad_lines="skip") for f in sorted(a.light.parent.glob(f"snapshots_{a.city}*.csv"))])
        arch = arch[arch.plan_changed == 1].dropna(subset=["holdout_gain"])
        light = set(zip(arch.strict_open, arch.standbys, arch.date, arch.region.astype(str), arch.plan_hour))
    run(a.csv, a.city, a.output, a.regions, LastMileCosts(F_standby=0), a.variant, dd, a.time_limit, a.rule,
        a.joint, a.first, a.last, a.day_step, light)
