"""Phase 2, E2 (appointment audit): sensitivity of reach and contention to the assumed standby quantities.

Reuses the menus of run_lade_appointment_audit.py unchanged and varies, one at a time around the
audited base (current rule, 25 km/h, two or four standbys): standby speed; standby placement
(current greedy rule, a single depot-like site at the region centre, k-means centres of the
original first stops, uniform random points in the region's bounding box with 3 seeds); number of
standbys (1, 2, 4, 8). Courier speed, menus, service and transfer minutes are never changed.
Writes only aggregated counts per variant.
"""

import argparse
import csv
from collections import defaultdict
from itertools import product
from pathlib import Path

import numpy as np

import run_lade_appointment_audit as base
from run_lade_appointment_audit import (
    DWELL, MINUTES_PER_DAY, STALE_LIMIT, deficiency, read_logs, reorder_menu, staging, timestamp,
)
from run_lade_replay import CITIES

SPEEDS = (15, 20, 25, 30, 40)
PLACEMENTS = ("current", "depot", "kmeans", "random0", "random1", "random2")
FLEETS = (1, 2, 4, 8)
RESPONSES = (8, 15)


def minutes_at(a, b, speed):
    x = (a[0] - b[0]) * np.cos(np.deg2rad((a[1] + b[1]) / 2))
    y = a[1] - b[1]
    return float(np.hypot(x, y) * 111.2 * 60 / speed)


def kmeans_xy(xy, k):
    """Lloyd k-means in plane coordinates with a deterministic farthest-point start."""
    xy = np.asarray(xy, dtype=float)
    k = min(k, len({tuple(p) for p in xy}))
    centres = [xy[np.argmax(np.linalg.norm(xy - xy.mean(axis=0), axis=1))]]
    while len(centres) < k:
        d = np.min([np.linalg.norm(xy - c, axis=1) for c in centres], axis=0)
        centres.append(xy[np.argmax(d)])
    centres = np.asarray(centres)
    for _ in range(50):
        label = np.argmin(np.linalg.norm(xy[:, None] - centres[None], axis=2), axis=1)
        new = np.asarray([xy[label == i].mean(axis=0) if np.any(label == i) else centres[i] for i in range(k)])
        if np.allclose(new, centres):
            break
        centres = new
    return centres


def kmeans(points, k):
    """k-means centres of (lng, lat) points, computed in local kilometres."""
    pts = np.asarray(points, dtype=float)
    scale = np.array([111.2 * np.cos(np.deg2rad(pts[:, 1].mean())), 111.2])
    return [tuple(c / scale) for c in kmeans_xy(pts * scale, k)]


def region_geometry(jobs, regions, train_end_day):
    stops = defaultdict(list)
    for (day, region, _), pending in jobs.items():
        if region in regions and day < train_end_day:
            stops[region].extend(job.stop for job in pending)
    geometry = {}
    for region, points in stops.items():
        arr = np.unique(np.asarray(points), axis=0)
        geometry[region] = {"centre": tuple(np.median(arr, axis=0)), "lo": arr.min(axis=0), "hi": arr.max(axis=0)}
    return geometry


def fixed_sites(kind, fleet, geo, region):
    if kind == "depot":
        return [geo[region]["centre"]] * fleet
    seed = int(kind[-1])
    rng = np.random.default_rng([seed, int(region), fleet])
    g = geo[region]
    return [tuple(g["lo"] + rng.random(2) * (g["hi"] - g["lo"])) for _ in range(fleet)]


def measures(menus, sites, response, speed):
    edges = [np.asarray([[minutes_at(site, stop, speed) + DWELL <= min(response, slack) for site in sites]
                         for stop, slack in menu], dtype=bool) for menu in menus]
    original = np.asarray([row[0] for row in edges], dtype=bool)
    union = np.asarray([row.any(axis=0) for row in edges], dtype=bool)
    new_edge = sum(np.any(row[1:] & ~row[0]) for row in edges)
    neighborhoods = len({tuple(row) for row in original if row.any()})
    joint = new_edge > 0 and neighborhoods >= 2 and deficiency(union) > 0
    return {"reach": sum(row.any() for row in edges), "new": new_edge > 0, "joint": joint,
            "flex_reach": sum(len(row) > 1 and row.any() for row in edges) > 0}


def variants():
    seen = []
    for speed, fleet in product(SPEEDS, (2, 4)):
        seen.append(("speed", speed, "current", fleet, speed))
    for kind, fleet in product(PLACEMENTS, (2, 4)):
        seen.append(("placement", kind, kind, fleet, 25))
    for fleet in FLEETS:
        seen.append(("fleet", fleet, "current", fleet, 25))
    return seen


def run(path, city, output, limit):
    jobs, positions, train = read_logs(path, city)
    regions = [region for region, _ in train.most_common(limit)]
    start = int(timestamp("08-01 00:00:00") // MINUTES_PER_DAY)
    end = int(timestamp("10-31 00:00:00") // MINUTES_PER_DAY)
    geo = region_geometry(jobs, set(regions), start)
    data = defaultdict(list)
    for (day, region, courier), pending in jobs.items():
        if start <= day <= end and region in regions:
            data[day, region].append((courier, pending, positions[day, region, courier]))
    grid = variants()
    totals = defaultdict(lambda: defaultdict(int))
    joint_days = defaultdict(set)
    for (day, region), records in sorted(data.items()):
        for hour, strict in product((8, 10), (False, True)):
            planning = day * MINUTES_PER_DAY + hour * 60
            epoch = planning + 20
            menus, busy = [], 0
            for _, options, fixes in records:
                pending = [job for job in options if job.accepted <= planning < min(job.picked, job.due)]
                if len(pending) < 2:
                    continue
                busy += 1
                recent = [(seen, point) for observed, seen, point in fixes
                          if planning - STALE_LIMIT <= seen <= observed <= planning]
                if not recent:
                    continue
                menu = reorder_menu(pending, max(recent)[1], planning, epoch, strict)
                if menu:
                    menus.append(menu)
            cache = {}
            for axis, value, kind, fleet, speed in grid:
                if kind == "current":
                    sites = cache.setdefault(("current", fleet), staging(menus, fleet))
                elif kind == "kmeans":
                    originals = [menu[0][0] for menu in menus]
                    sites = cache.setdefault(("kmeans", fleet), kmeans(originals, fleet) if originals else [])
                else:
                    sites = fixed_sites(kind, fleet, geo, region)
                for response in RESPONSES:
                    m = measures(menus, sites, response, speed)
                    key = (axis, value, int(strict), response, fleet)
                    t = totals[key]
                    t["snapshots"] += 1
                    t["flexible"] += int(any(len(menu) > 1 for menu in menus))
                    for name in ("new", "joint", "flex_reach"):
                        t[name] += int(m[name])
                    t["reach_routes"] += m["reach"]
                    t["any_reach"] += int(m["reach"] > 0)
                    if m["joint"]:
                        joint_days[key].add((day, region))
    with output.open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("city", "axis", "value", "strict_open", "response", "standbys", "snapshots", "flexible",
                         "any_reach", "reach_routes", "flexible_reach", "new_edge", "joint", "joint_region_days"))
        for key in sorted(totals, key=str):
            t = totals[key]
            writer.writerow((city, *key, t["snapshots"], t["flexible"], t["any_reach"], t["reach_routes"],
                             t["flex_reach"], t["new"], t["joint"], len(joint_days[key])))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", required=True, type=Path)
    parser.add_argument("--city", choices=sorted(CITIES), default="jl")
    parser.add_argument("--regions", type=int, default=6)
    parser.add_argument("--output", required=True, type=Path)
    arguments = parser.parse_args()
    run(arguments.csv, arguments.city, arguments.output, arguments.regions)
