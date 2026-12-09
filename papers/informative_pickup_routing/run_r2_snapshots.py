"""R2/R3: snapshot screen and realised replay with the R2-a construct (new bookings in [t, t+H), H = --horizon minutes).

The default H = 60 min reproduces R2.  The route is dispatched at epoch = t + 20 min, so only the first 20 minutes of that
window can be observed at dispatch: --horizon 20 (R3) counts new bookings in [t, t+20), i.e. up to the dispatch epoch.
With H = 60 the last 40 minutes of the window are future information (an oracle for the next hour's bookings).

Same menus, eligibility, staging, costs, replay, response 8 min, 2 s exact budget and de-duplicated (region split)
loads as run_r1_snapshots.py (imported, not copied).  Changes:
  * stop volume = 1 (the pending task's own parcel, known at t) + share of the area's NEW bookings in [t, t+H);
    the law is the empirical distribution of that count over training days (same clock window, aligned across areas),
    the realised value is the count in that window on the snapshot day (r2_lib; the leakage guard asserts that nothing
    accepted at or after t+H, and no day on or after the snapshot day, is used);
  * --capacity {p30,p40,p50,p75,p90,uncap}: quantile of the FIXED-window (05-01..07-31) training route loads (R2-b);
  * --window {fixed,roll92,win28}: training days of the law (R2-e); capacity is always taken from the fixed window
    unless --cap-source window (then it is re-derived from the law's own window, as in R1 'recent');
  * extra columns for R2-c/d: realised cost of the prior plan, of the exact plan, of the courier's recorded first
    pickups (rec_*), and of the plan minimising the expected cost under the aligned empirical joint law (joint_*).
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
from r1_lib import joint_regret, split_divisor
from r2_lib import (FIXED_DAYS, HORIZON, capacity_rule, day_labels, edd_choice, read_new_bookings,
                    recorded_choice, training_range)
from run_external_vrptw import graph_audit
from run_lade_replay import CITIES, YEAR
from run_phase2_audit import region_geometry
from run_phase2_snapshots import RESPONSE, TOL, project, reorder_menu_idx, replay
from run_route_menus import build_route_options
from run_vrptw_policy_panel import reference_certificates

FIELDS = ("city", "variant", "strict_open", "standbys", "date", "region", "plan_hour", "routes", "multioption",
          "components", "row_bound", "box_bound", "combined_bound", "exact_status", "exact_regret", "exact_gap",
          "plan_changed", "holdout_gain", "prior_cost", "exact_cost", "n_changed_routes", "exact_seconds",
          "joint_regret", "joint_exact", "joint_cost", "joint_changed", "rec_cost", "rec_known", "rec_missing",
          "rec_differs", "prior_plan", "exact_plan", "joint_plan", "rec_plan", "capacity", "mean_overflow", "edd_cost", "edd_differs", "edd_plan", "horizon")


def run(path, city, output, limit, costs, variant, window, cap_mode, cap_source, time_limit, day_from, day_to,
        day_step, horizon=HORIZON, day_offset=0):
    jobs, positions, train = A.read_logs(path, city)
    nb, area_of = read_new_bookings(path, horizon=horizon)
    regions = [r for r, _ in train.most_common(limit)]
    start = int(A.timestamp("08-01 00:00:00") // A.MINUTES_PER_DAY)
    end = int(A.timestamp("10-31 00:00:00") // A.MINUTES_PER_DAY)
    geo = region_geometry(jobs, set(regions), start)
    labels = day_labels()
    index = {lab: i for i, lab in enumerate(labels)}
    data = defaultdict(list)
    for (day, region, courier), pending in jobs.items():
        if start <= day <= end and region in regions:
            data[day, region].append((courier, pending, positions[day, region, courier]))
    series = {}

    def area_series(hour, region, aoi):
        if (hour, region, aoi) not in series:
            series[hour, region, aoi] = nb.series(hour, region, aoi, labels)
        return series[hour, region, aoi]

    with output.open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(FIELDS)
        for (day, region), records in sorted(data.items()):
            label = (date(2000, 1, 1) + timedelta(days=day)).strftime("%m-%d")
            if not day_from <= label <= day_to:
                continue
            di = index[label]
            if (di - day_offset) % day_step:
                continue
            lo, hi = training_range(window, di)
            samples = hi - lo
            origin = np.asarray(geo[region]["centre"])
            for hour, strict in product((8, 10), (False, True)):
                planning = day * A.MINUTES_PER_DAY + hour * 60
                epoch = planning + 20
                area_tasks = Counter()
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
                    models, holdouts, trainings, charges, rec_idx, edd_idx, caps, ovf = [], [], [], [], [], [], [], []
                    for order, menu in entries:
                        m = len(order)
                        pts = np.vstack((origin[None], np.asarray([job.stop for job in order]),
                                         np.asarray(sites)))
                        xy = project(pts, origin)
                        dist = np.linalg.norm(xy[:, None] - xy[None], axis=2)
                        route = list(range(1, m + 1))
                        areas = [area_of.get((region, *job.stop)) for job in order]
                        in_route = Counter(a for a in areas if a is not None)
                        full = []  # per stop: load over ALL day indices; only [lo,hi) and di are ever used
                        for a in areas:
                            if a is None:
                                full.append(np.ones(len(labels)))
                            else:
                                f = split_divisor(a, "region", in_route, area_tasks)
                                full.append(1.0 + area_series(hour, region, a) / f)
                        fixed_total = np.sum([x[:FIXED_DAYS] for x in full], axis=0)
                        win_total = np.sum([x[lo:hi] for x in full], axis=0)
                        capacity = capacity_rule(fixed_total if cap_source == "fixed" else win_total, cap_mode)
                        pickups = {k + 1: np.minimum(np.append(full[k][lo:hi], full[k][di]), capacity)
                                   for k in range(m)}
                        caps.append(capacity)
                        ovf.append(float((win_total > capacity).mean()))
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
                        rec_idx.append(recorded_choice(order, menu))
                        edd_idx.append(edd_choice(menu))
                    model = DispatchMenus(models, charges)
                    prior = model.prior_plan()
                    multi = sum(len(o) > 1 for o in models)
                    old, box, combined = reference_certificates(model, prior)
                    graph = graph_audit(model)
                    regret = gap = holdout = None
                    changed = 0
                    status = "certified" if combined <= TOL else "uncertified"
                    prior_cost = exact_cost = secs = None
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
                    jr = jexact = jcost = None
                    jplan = None
                    jchanged = 0
                    rec_cost = rec_plan = None
                    edd_cost = edd_plan = edd_diff = None
                    rknown = rmissing = rdiff = None
                    if multi:
                        prior_cost = replay(holdouts, charges, prior)
                        exact_cost = replay(holdouts, charges, exact_plan) if changed else prior_cost
                        if changed:
                            holdout = prior_cost - exact_cost
                        if model.standbys:
                            scores = [np.vstack([t.predicted_saving for t in tr]) for tr in trainings]
                            jr, jexact, jplan = joint_regret(model.menus, scores, model.charges, prior)
                            jchanged = int(tuple(jplan) != tuple(prior))
                            jcost = replay(holdouts, charges, jplan) if jchanged else prior_cost
                        multi_rows = [i for i, o in enumerate(models) if len(o) > 1]
                        rknown = sum(rec_idx[i] is not None for i in multi_rows)
                        rmissing = len(multi_rows) - rknown
                        rec = tuple(rec_idx[i] if rec_idx[i] is not None else prior[i] for i in range(len(models)))
                        rdiff = int(rec != tuple(prior))
                        rec_cost = replay(holdouts, charges, rec) if rdiff else prior_cost
                        rec_plan = "-".join("x" if r is None else str(r) for r in rec_idx)
                        edd = tuple(edd_idx)
                        edd_diff = int(edd != tuple(prior))
                        edd_cost = replay(holdouts, charges, edd) if edd_diff else prior_cost
                        edd_plan = "-".join(map(str, edd))
                    writer.writerow((city, variant, int(strict), fleet, label, region, hour, len(models), multi,
                                     graph[0], old, box, combined, status, regret, gap, changed, holdout,
                                     prior_cost, exact_cost, nchg, secs, jr, jexact, jcost, jchanged, rec_cost,
                                     rknown, rmissing, rdiff, "-".join(map(str, prior)),
                                     "-".join(map(str, exact_plan)) if exact_plan else "",
                                     "-".join(map(str, jplan)) if jplan is not None else "", rec_plan,
                                     float(np.mean(caps)), float(np.mean(ovf)), edd_cost, edd_diff, edd_plan, horizon))
            stream.flush()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", required=True, type=Path)
    parser.add_argument("--city", choices=sorted(CITIES), default="jl")
    parser.add_argument("--variant", required=True, help="label written to the CSV")
    parser.add_argument("--window", choices=("fixed", "roll92", "win28"), default="fixed")
    parser.add_argument("--capacity", choices=("p30", "p40", "p50", "p75", "p90", "uncap"), default="p50")
    parser.add_argument("--horizon", type=int, default=HORIZON,
                        help="booking window [t, t+horizon) in minutes (default 60 = R2; 20 = up to dispatch)")
    parser.add_argument("--cap-source", choices=("fixed", "window"), default="fixed")
    parser.add_argument("--time-limit", type=float, default=2.0)
    parser.add_argument("--regions", type=int, default=6)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--day-step", type=int, default=1)
    parser.add_argument("--day-offset", type=int, default=0, help="keep days whose index minus this is a multiple of --day-step")
    parser.add_argument("--first", default="00-00")
    parser.add_argument("--last", default="99-99")
    a = parser.parse_args()
    engine = Path(__file__).resolve().parents[2] / "svrpspd_wdro"
    sys.path.insert(0, str(engine))
    from core.costs import LastMileCosts
    run(a.csv, a.city, a.output, a.regions, LastMileCosts(F_standby=0), a.variant, a.window, a.capacity,
        a.cap_source, a.time_limit, a.first, a.last, a.day_step, a.horizon, a.day_offset)
