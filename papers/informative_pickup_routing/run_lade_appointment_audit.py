"""Audit counterfactual standby reach using recorded appointment and courier snapshots."""

import argparse
import csv
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import date as calendar_date, timedelta
from hashlib import file_digest
from itertools import product
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from run_lade_replay import CITIES, SHA256


MINUTES_PER_DAY = 24 * 60
STALE_LIMIT = 60
VEHICLE_SPEED = 25
SERVE = 2
DWELL = 2


def timestamp(text):
    if len(text) != 14:
        raise ValueError("Require a month-day and time")
    day = calendar_date(2000, int(text[:2]), int(text[3:5])).timetuple().tm_yday - 1
    return day * MINUTES_PER_DAY + (
        int(text[6:8]) * 60 + int(text[9:11]) + int(text[12:14]) / 60
    )


def coordinate(lng, lat, box=CITIES["jl"]["box"]):
    x, y = float(lng), float(lat)
    if not (box[0] <= x <= box[1] and box[2] <= y <= box[3]):
        raise ValueError("Coordinate outside the city footprint")
    return x, y


@dataclass(frozen=True)
class Job:
    accepted: float
    picked: float
    opened: float
    due: float
    stop: tuple


def read_logs(path, city="jl"):
    box = CITIES[city]["box"]
    with path.open("rb") as source:
        if file_digest(source, "sha256").hexdigest() != CITIES[city]["sha256"]:
            raise ValueError("Unexpected pickup archive checksum")
    jobs, positions = defaultdict(list), defaultdict(list)
    train = Counter()
    with path.open(newline="", encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            region, courier = row["region_id"], row["courier_id"]
            if not region or not courier:
                continue
            try:
                picked = timestamp(row["pickup_time"])
            except (TypeError, ValueError):
                continue
            try:
                seen = timestamp(row["pickup_gps_time"])
                point = coordinate(row["pickup_gps_lng"], row["pickup_gps_lat"], box)
                # The GPS fix must exist and the pickup must have closed before the snapshot.
                observed = max(seen, picked)
                positions[int(observed // MINUTES_PER_DAY), region, courier].append((observed, seen, point))
            except (TypeError, ValueError):
                pass
            try:
                accepted = timestamp(row["accept_time"])
                opened = timestamp(row["time_window_start"])
                due = timestamp(row["time_window_end"])
                stop = coordinate(row["lng"], row["lat"], box)
            except (TypeError, ValueError):
                continue
            if accepted <= picked and opened <= due:
                job = Job(accepted, picked, opened, due, stop)
                for day in range(int(accepted // MINUTES_PER_DAY), int(min(picked, due) // MINUTES_PER_DAY) + 1):
                    jobs[day, region, courier].append(job)
                if timestamp("05-01 00:00:00") <= accepted < timestamp("08-01 00:00:00"):
                    train[region] += 1
    return jobs, positions, train


def minutes(a, b):
    x = (a[0] - b[0]) * np.cos(np.deg2rad((a[1] + b[1]) / 2))
    y = a[1] - b[1]
    return float(np.hypot(x, y) * 111.2 * 60 / VEHICLE_SPEED)


def reorder_menu(jobs, start, planning, epoch, strict_open):
    # EDF uses only task records available at planning. An open time is optional
    # because in the logs some completed pickups precede the requested window.
    order = sorted(jobs, key=lambda job: (job.due, minutes(start, job.stop), job.accepted))
    if len(order) < 2:
        return ()
    menu = []
    for i, first in enumerate(order[:3]):
        opening = first.opened if strict_open else planning
        served = max(opening, planning + minutes(start, first.stop))
        following = order[:i] + order[i+1:]
        if served > first.due or served + SERVE > epoch:
            if i == 0:
                return ()
            continue
        limit = float("inf")
        next_stop = None
        for job in reversed(following):
            if next_stop is not None:
                limit -= SERVE + minutes(job.stop, next_stop)
            limit = min(limit, job.due)
            if strict_open and limit < job.opened:
                break
            next_stop = job.stop
        else:
            slack = limit - minutes(first.stop, following[0].stop) - epoch
            if slack >= 0:
                menu.append((first.stop, slack))
                continue
        if i == 0:
            return ()
    return menu


def staging(menus, fleet):
    originals = [menu[0][0] for menu in menus]
    candidates = sorted(set(stop for menu in menus for stop, _ in menu))
    nearest = np.full(len(originals), np.inf)
    sites = []
    while candidates and len(sites) < fleet:
        site = min(candidates, key=lambda point: (np.minimum(nearest, [minutes(point, o) for o in originals]).sum(),
                                                  point))
        sites.append(site)
        nearest = np.minimum(nearest, [minutes(site, o) for o in originals])
        # Treat nearby positions as one bay, not as independent staging locations.
        candidates = [point for point in candidates if minutes(site, point) >= 0.6]
    return sites


def deficiency(allowed):
    if not allowed.size:
        return 0
    i, j = linear_sum_assignment(allowed, maximize=True)
    return int(np.count_nonzero(allowed.any(axis=1)) - np.count_nonzero(allowed[i, j]))


def audit(path, output, limit, city="jl"):
    jobs, positions, train = read_logs(path, city)
    regions = [region for region, _ in train.most_common(limit)]
    data = defaultdict(list)
    start = int(timestamp("08-01 00:00:00") // MINUTES_PER_DAY)
    end = int(timestamp("10-31 00:00:00") // MINUTES_PER_DAY)
    for (day, region, courier), pending in jobs.items():
        if start <= day <= end and region in regions:
            data[day, region].append((courier, pending, positions[day, region, courier]))
    with output.open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("date", "region", "plan_hour", "strict_open", "response", "standbys", "couriers_with_pending",
                         "pending_tasks", "early_observed", "missing_recent_position", "nominal_menus",
                         "nominal_flexible", "distinct_sites", "reach_routes", "flexible_reach", "adds_edge",
                         "original_deficiency", "union_deficiency", "distinct_original_neighborhoods"))
        for (day, region), records in sorted(data.items()):
            for hour, strict in product((8, 10), (False, True)):
                planning = day * MINUTES_PER_DAY + hour * 60
                epoch = planning + 20
                menus = []
                missing = pending_tasks = early = busy = 0
                for _, options, fixes in records:
                    pending = [job for job in options if job.accepted <= planning < min(job.picked, job.due)]
                    if len(pending) < 2:
                        continue
                    busy += 1
                    pending_tasks += len(pending)
                    early += sum(job.picked < job.opened for job in pending)
                    recent = [(seen, point) for observed, seen, point in fixes
                              if planning - STALE_LIMIT <= seen <= observed <= planning]
                    if not recent:
                        missing += 1
                        continue
                    menu = reorder_menu(pending, max(recent)[1], planning, epoch, strict)
                    if menu:
                        menus.append(menu)
                for response, fleet in product((8, 15), (2, 4)):
                    sites = staging(menus, fleet)
                    edges = [np.asarray([[minutes(site, stop) + DWELL <= min(response, slack)
                                          for site in sites] for stop, slack in menu], dtype=bool) for menu in menus]
                    base = np.asarray([row[0] for row in edges], dtype=bool)
                    union = np.asarray([row.any(axis=0) for row in edges], dtype=bool)
                    label = (calendar_date(2000, 1, 1) + timedelta(days=day)).strftime("%m-%d")
                    writer.writerow((label, region, hour, int(strict), response, fleet,
                                     busy, pending_tasks, early, missing, len(menus), sum(len(m) > 1 for m in menus),
                                     len(sites), sum(row.any() for row in edges),
                                     sum(len(row) > 1 and row.any() for row in edges),
                                     sum(np.any(row[1:] & ~row[0]) for row in edges),
                                     deficiency(base), deficiency(union),
                                     len({tuple(row) for row in base if row.any()})))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--regions", type=int, default=6)
    parser.add_argument("--city", choices=sorted(CITIES), default="jl")
    args = parser.parse_args()
    audit(args.csv, args.output, args.regions, args.city)
