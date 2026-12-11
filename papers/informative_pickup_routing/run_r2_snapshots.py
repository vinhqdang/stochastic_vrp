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
  * R5 (appended columns only; defaults reproduce every earlier column exactly): assumed-input options --transfer-fee,
    --speed, --response, --dwell, --bays, --c-km, --f-emg (sensitivity, M3); --skipped-methods (LP proposal, sample
    certificate on uncertified/skipped cells, S2); --rows / --no-exact / --no-joint / --time-certified (S1/S2 compute
    savers and timing of the exact search on certified cells).  See run_r5_chain.sh.
  * extra columns for R2-c/d: realised cost of the prior plan, of the exact plan, of the courier's recorded first
    pickups (rec_*), and of the plan minimising the expected cost under the aligned empirical joint law (joint_*).
"""

import argparse
import csv
import sys
from collections import Counter, defaultdict
from datetime import date, timedelta
from itertools import product
from math import prod
from pathlib import Path
from time import perf_counter

import numpy as np

import run_lade_appointment_audit as A
from dispatch_bounds import DispatchMenus
from r1_lib import joint_regret, paired_certificate, split_divisor
from r2_lib import (FIXED_DAYS, HORIZON, capacity_rule, day_labels, edd_choice, read_new_bookings,
                    recorded_choice, training_range)
from run_external_vrptw import graph_audit
from run_lade_replay import CITIES, YEAR
from run_phase2_audit import region_geometry
from run_phase2_audit import fixed_sites
from run_phase2_snapshots import RESPONSE, TOL, project, reorder_menu_idx, replay
from run_route_menus import build_route_options
from run_vrptw_policy_panel import reference_certificates

FIELDS = ("city", "variant", "strict_open", "standbys", "date", "region", "plan_hour", "routes", "multioption",
          "components", "row_bound", "box_bound", "combined_bound", "exact_status", "exact_regret", "exact_gap",
          "plan_changed", "holdout_gain", "prior_cost", "exact_cost", "n_changed_routes", "exact_seconds",
          "joint_regret", "joint_exact", "joint_cost", "joint_changed", "rec_cost", "rec_known", "rec_missing",
          "rec_differs", "prior_plan", "exact_plan", "joint_plan", "rec_plan", "capacity", "mean_overflow", "edd_cost", "edd_differs", "edd_plan", "horizon")
# ---- R5 appended columns (never reorder or insert before the block above)
PARAM_FIELDS = ("transfer_fee", "speed", "response", "dwell", "bays", "c_km", "f_emg")
SCREEN_FIELDS = ("screen_seconds", "graph_product", "graph_flexible", "graph_competitive", "exact_lower",
                 "cert_exact_seconds", "cert_exact_regret")
METHOD_FIELDS = ("sk_lp_status", "sk_lp_seconds", "sk_lp_plan", "sk_lp_changed", "sk_lp_bound", "sk_lp_rounded_cost",
                 "sk_lp_cert_gap", "sk_lp_frac_primary", "sk_lp_frac_reward", "sk_lp_holdout_gain",
                 "sk_pc_status", "sk_pc_seconds", "sk_pc_est", "sk_pc_span", "sk_pc_lower", "sk_pc_upper",
                 "sk_pc_adopt", "sk_pc_holdout_gain",
                 "sk_ps_status", "sk_ps_plans", "sk_ps_seconds", "sk_ps_lower", "sk_ps_upper", "sk_ps_prior_certified")
# ---- R7 appended columns: per-part screen timing (--timing-split; empty otherwise)
TIMING_FIELDS = ("t_row_bound", "t_box_bound", "t_combined_bound", "t_graph_audit")
ALL_FIELDS = FIELDS + PARAM_FIELDS + SCREEN_FIELDS + METHOD_FIELDS + TIMING_FIELDS
BAYS = ("adjacent", "depot", "random")
ROWS = ("all", "uncertified", "skipped", "certified")
MAX_PRODUCT = 16384


def skipped_methods(model, prior, holdouts, charges, prior_cost, samples, seed=0, simultaneous=False):
    """Section 5-6 methods that scale to cells the exact search skips.

    LP proposal: dispatch_ex_ante.solve (Theorem 6 rounding; lower bound V^LP, rounded policy cost V_rd).
    Sample certificate for the LP plan against the prior-mean plan: r1_lib.paired_certificate (Theorem 7 range W, single
    candidate, delta = 0.05).  Simultaneous certificate over all retained plans: dispatch_paired_search.solve, which
    needs at most 256 retained plans (its own max_plans); it is run only with simultaneous=True (a second screening pass,
    ~15 s on a large cell) and then the retained-plan count is recorded.
    Returns a dict of METHOD_FIELDS; a failure is recorded in the status column, not raised.
    """
    import dispatch_ex_ante
    import dispatch_paired_search
    from dispatch_screening import plan_gains
    out = dict.fromkeys(METHOD_FIELDS)
    lp_plan = None
    t0 = perf_counter()
    try:
        res = dispatch_ex_ante.solve(model)
        out["sk_lp_seconds"] = perf_counter() - t0
        lp_plan = tuple(int(c) for c in res.choices)
        out.update(sk_lp_status="ok", sk_lp_plan="-".join(map(str, lp_plan)),
                   sk_lp_changed=int(lp_plan != tuple(prior)), sk_lp_bound=res.lower_bound,
                   sk_lp_rounded_cost=res.policy_cost, sk_lp_cert_gap=res.policy_cost - res.lower_bound,
                   sk_lp_frac_primary=res.fractional_primary, sk_lp_frac_reward=res.fractional_reward)
        out["sk_lp_holdout_gain"] = (prior_cost - replay(holdouts, charges, lp_plan)) if out["sk_lp_changed"] else 0.0
    except Exception as err:  # keep the chain alive; the status column says what happened
        out["sk_lp_seconds"] = perf_counter() - t0
        out["sk_lp_status"] = f"error:{type(err).__name__}"
    if lp_plan is not None:
        t0 = perf_counter()
        try:
            est, span, lower, upper = paired_certificate(model, tuple(prior), lp_plan, samples=samples, seed=seed)
            out.update(sk_pc_status="ok", sk_pc_est=est, sk_pc_span=span, sk_pc_lower=lower, sk_pc_upper=upper,
                       sk_pc_adopt=int(lower > 0))
            out["sk_pc_holdout_gain"] = ((prior_cost - replay(holdouts, charges, lp_plan))
                                         if out["sk_pc_adopt"] else 0.0)
        except Exception as err:
            out["sk_pc_status"] = f"error:{type(err).__name__}"
        out["sk_pc_seconds"] = perf_counter() - t0
    t0 = perf_counter()
    if not simultaneous:
        return out
    try:
        bounds, _ = plan_gains(model, tuple(prior), compatible=True, probabilistic=True)
        plans = prod(sum(g >= -1e-9 for g in row) for row in bounds)
        out["sk_ps_plans"] = plans
        if plans > 256:
            out["sk_ps_status"] = "too_many_plans"
        else:
            r = dispatch_paired_search.solve(model, tuple(prior), samples=samples, seed=seed)
            out.update(sk_ps_status="ok", sk_ps_lower=r.lower_gain, sk_ps_upper=r.upper_optimal_gain,
                       sk_ps_prior_certified=int(r.upper_optimal_gain <= TOL))
    except Exception as err:
        out["sk_ps_status"] = f"error:{type(err).__name__}"
    out["sk_ps_seconds"] = perf_counter() - t0
    return out


def _run(path, city, output, limit, costs, variant, window, cap_mode, cap_source, time_limit, day_from, day_to,
        day_step, horizon=HORIZON, day_offset=0, transfer_fee=5.0, speed=None, response=RESPONSE, dwell=None,
        bays="adjacent", rows="all", skipped_methods_on=False, method_samples=2000, no_exact=False, no_joint=False,
        time_certified=False, simultaneous=False, timing_split=False, lp_certified=False):
    if speed is not None:
        A.VEHICLE_SPEED = speed   # A.minutes reads this module global at call time
    if dwell is not None:
        A.DWELL = dwell
    speed, dwell = A.VEHICLE_SPEED, A.DWELL
    assert bays in BAYS and rows in ROWS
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
        writer.writerow(ALL_FIELDS)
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
                    if bays == "adjacent":
                        sites = A.staging(menus_plain, fleet)
                    elif bays == "depot":
                        sites = [tuple(geo[region]["centre"])] * fleet
                    else:
                        sites = fixed_sites("random0", fleet, geo, region)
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
                                if A.minutes(site, stop) + A.DWELL <= min(response, slack):
                                    row.append(transfer_fee + costs.c_km * (dist[node, first] + dist[first, rest[0]]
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
                    t_screen = perf_counter()
                    tparts = (None,) * len(TIMING_FIELDS)
                    if timing_split:
                        # same computation as reference_certificates + graph_audit, each part timed on its own
                        from dispatch_milp import option_rows
                        from dispatch_screening import plan_gains
                        t0 = perf_counter()
                        old = 0.0
                        for menu_, fees_, c_ in zip(model.menus, model.charges, prior):
                            law_ = option_rows(menu_, fees_)
                            old += max(sum(p_ * max(0, max(x - y for x, y in zip(r_[a_], r_[c_]))) for r_, p_ in law_)
                                       - (o_.cost - menu_[c_].cost) for a_, o_ in enumerate(menu_))
                        t1 = perf_counter()
                        box = plan_gains(model, prior)[1]
                        t2 = perf_counter()
                        combined = plan_gains(model, prior, probabilistic=True, compatible=True)[1]
                        t3 = perf_counter()
                        graph = graph_audit(model)
                        t4 = perf_counter()
                        tparts = (t1 - t0, t2 - t1, t3 - t2, t4 - t3)
                    else:
                        old, box, combined = reference_certificates(model, prior)
                        graph = graph_audit(model)
                    screen_secs = perf_counter() - t_screen
                    status = "certified" if combined <= TOL else ("skipped" if graph[2] > MAX_PRODUCT else "uncertified")
                    if rows != "all" and status != rows and not (rows == "uncertified" and status == "skipped"):
                        continue
                    regret = gap = holdout = None
                    changed = 0
                    prior_cost = exact_cost = secs = None
                    exact_plan = None
                    exact_lower = cert_secs = cert_regret = None
                    nchg = 0
                    if status == "uncertified":
                        if no_exact:
                            status = "exact_not_run"
                        else:
                            t0 = perf_counter()
                            fitted = model.solve(quantile=True, scenario_limit=4096, time_limit=time_limit)
                            secs = perf_counter() - t0
                            regret = model.cost(prior) - fitted.cost
                            gap = fitted.cost - fitted.lower_bound
                            exact_lower = fitted.lower_bound
                            status = "exact_complete" if gap <= 1e-6 else "exact_unfinished"
                            changed = int(tuple(fitted.choices) != tuple(prior))
                            exact_plan = tuple(fitted.choices)
                            nchg = sum(a != b for a, b in zip(prior, exact_plan))
                    elif status == "certified" and time_certified:
                        t0 = perf_counter()
                        fitted = model.solve(quantile=True, scenario_limit=4096, time_limit=time_limit)
                        cert_secs = perf_counter() - t0
                        cert_regret = model.cost(prior) - fitted.cost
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
                        if model.standbys and not no_joint:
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
                    sk = dict.fromkeys(METHOD_FIELDS)
                    if multi and ((skipped_methods_on and status != "certified")
                                  or (lp_certified and status == "certified")):
                        sk = skipped_methods(model, prior, holdouts, charges, prior_cost, method_samples,
                                             simultaneous=simultaneous)
                    writer.writerow((city, variant, int(strict), fleet, label, region, hour, len(models), multi,
                                     graph[0], old, box, combined, status, regret, gap, changed, holdout,
                                     prior_cost, exact_cost, nchg, secs, jr, jexact, jcost, jchanged, rec_cost,
                                     rknown, rmissing, rdiff, "-".join(map(str, prior)),
                                     "-".join(map(str, exact_plan)) if exact_plan else "",
                                     "-".join(map(str, jplan)) if jplan is not None else "", rec_plan,
                                     float(np.mean(caps)), float(np.mean(ovf)), edd_cost, edd_diff, edd_plan, horizon)
                                    + (transfer_fee, speed, response, dwell, bays, costs.c_km, costs.F_emg,
                                       screen_secs, graph[2], graph[3], graph[4], exact_lower, cert_secs, cert_regret)
                                    + tuple(sk[k] for k in METHOD_FIELDS) + tparts)
            stream.flush()


def run(*args, **kwargs):
    """Run the snapshot loop; the audit-module speed and dwell overrides are restored afterwards."""
    saved = A.VEHICLE_SPEED, A.DWELL
    try:
        return _run(*args, **kwargs)
    finally:
        A.VEHICLE_SPEED, A.DWELL = saved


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
    parser.add_argument("--transfer-fee", type=float, default=5.0,
                        help="fixed charge of a standby intervention in cost units (the constant 5.0 of the paper)")
    parser.add_argument("--speed", type=float, default=None, help="vehicle speed km/h (default: audit VEHICLE_SPEED = 25)")
    parser.add_argument("--response", type=float, default=RESPONSE, help="response allowance in minutes (default 8)")
    parser.add_argument("--dwell", type=float, default=None, help="handoff dwell minutes (default: audit DWELL = 2)")
    parser.add_argument("--bays", choices=BAYS, default="adjacent",
                        help="standby bay placement: adjacent (default, greedy next to first stops), depot (region centre; "
                             "no new edges, gain ~0 by construction) or random (seed-0 uniform points in the region box)")
    parser.add_argument("--c-km", type=float, default=None, help="running cost per km (LastMileCosts.c_km, default 0.10)")
    parser.add_argument("--f-emg", type=float, default=None, help="emergency callout fee (LastMileCosts.F_emg, default 40)")
    parser.add_argument("--rows", choices=ROWS, default="all",
                        help="write (and compute beyond the screen) only cells of this screen status (uncertified = searchable + skipped); keys unchanged")
    parser.add_argument("--no-exact", action="store_true", help="do not run the exact search (status exact_not_run)")
    parser.add_argument("--no-joint", action="store_true", help="do not compute the aligned joint-law columns")
    parser.add_argument("--time-certified", action="store_true",
                        help="also run the exact search on certified cells (columns cert_exact_seconds/regret)")
    parser.add_argument("--skipped-methods", action="store_true",
                        help="LP proposal + sample certificate on every written cell that is not certified (sk_* columns)")
    parser.add_argument("--simultaneous", action="store_true",
                        help="with --skipped-methods also run the simultaneous paired search (dispatch_paired_search, "
                             "<= 256 retained plans; slow on large cells)")
    parser.add_argument("--timing-split", action="store_true",
                        help="time the row, box and combined bounds and the graph audit separately (t_* columns)")
    parser.add_argument("--lp-certified", action="store_true",
                        help="run the LP proposal + sample certificate (sk_* columns) on certified cells as well")
    parser.add_argument("--method-samples", type=int, default=2000, help="paired draws of the sample certificate")
    parser.add_argument("--first", default="00-00")
    parser.add_argument("--last", default="99-99")
    a = parser.parse_args()
    engine = Path(__file__).resolve().parents[2] / "svrpspd_wdro"
    sys.path.insert(0, str(engine))
    from core.costs import LastMileCosts
    extra = {k: v for k, v in (("c_km", a.c_km), ("F_emg", a.f_emg)) if v is not None}
    run(a.csv, a.city, a.output, a.regions, LastMileCosts(F_standby=0, **extra), a.variant, a.window, a.capacity,
        a.cap_source, a.time_limit, a.first, a.last, a.day_step, a.horizon, a.day_offset,
        transfer_fee=a.transfer_fee, speed=a.speed, response=a.response, dwell=a.dwell, bays=a.bays, rows=a.rows,
        skipped_methods_on=a.skipped_methods, method_samples=a.method_samples, no_exact=a.no_exact,
        no_joint=a.no_joint, time_certified=a.time_certified, simultaneous=a.simultaneous,
        timing_split=a.timing_split, lp_certified=a.lp_certified)
