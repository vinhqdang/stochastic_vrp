"""Benchmark exact standby solvers on independently published VRPTW tours."""

import argparse
import csv
import hashlib
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from math import isfinite, prod
from pathlib import Path
from statistics import median
from time import perf_counter
from urllib.request import urlopen

import numpy as np

from dispatch_benders import solve as benders
from dispatch_bounds import DispatchMenus, matching_components
from dispatch_milp import option_rows, solve as expanded
from run_route_menus import build_route_options, travel_cost


PYVRP_COMMIT = "7474b068a8effa7f39448b241314b615c9271525"
MIRROR = f"https://raw.githubusercontent.com/PyVRP/Instances/{PYVRP_COMMIT}/VRPTW"
METHODS = ("projected", "profile", "hybrid", "expanded")
FAMILIES = ("C1", "C2", "R1", "R2", "RC1", "RC2")
SIZES = (200, 400, 800, 1000)


def source_files(size, name):
    return tuple(f"{'GH' + str(size) + '/' if size < 1000 else ''}{name}.{extension}"
                 for extension in ("vrp", "sol"))


def fetch(directory, remote):
    cached = directory / remote
    if not cached.exists():
        cached.parent.mkdir(parents=True, exist_ok=True)
        with urlopen(f"{MIRROR}/{remote}", timeout=30) as response:
            data = response.read()
        temporary = cached.with_suffix(cached.suffix + ".partial")
        temporary.write_bytes(data)
        temporary.replace(cached)
    return cached


def load(instance_file, solution_file):
    header, sections = {}, {}
    section = None
    for line in instance_file.read_text().splitlines():
        line = line.strip()
        if line.endswith("_SECTION"):
            section = line
            sections[section] = []
        elif ":" in line:
            key, value = line.split(":", 1)
            header[key.strip()] = value.strip()
        elif line and line not in ("EOF", "-1") and section is not None:
            sections[section].append([float(value) for value in line.split()])
    if header["EDGE_WEIGHT_TYPE"] != "EUC_2D" or sections["DEPOT_SECTION"] != [[1.0]]:
        raise ValueError("Require a Euclidean instance with depot ID 1")

    def ordered(key):
        rows = np.asarray(sorted(sections[key]))
        assert np.array_equal(rows[:, 0], np.arange(1, len(rows) + 1))
        return rows[:, 1:]

    coordinates = ordered("NODE_COORD_SECTION")
    deltas = coordinates[:, None, :] - coordinates[None, :, :]
    distance = np.floor(10 * np.linalg.norm(deltas, axis=2) + 1e-9) / 10
    demands = ordered("DEMAND_SECTION")[:, 0]
    windows = ordered("TIME_WINDOW_SECTION")
    service = (ordered("SERVICE_TIME_SECTION")[:, 0] if "SERVICE_TIME_SECTION" in sections
               else np.full(len(windows), float(header["SERVICE_TIME"])))
    service[0] = 0
    capacity = float(header["CAPACITY"])
    text = solution_file.read_text()
    routes = [tuple(map(int, part.split())) for part in re.findall(r"^Route #\d+:([^\n]+)", text, re.M)]
    assert sorted(i for route in routes for i in route) == list(range(1, len(coordinates)))
    published = float(re.search(r"^Cost ([\d.]+)", text, re.M)[1])
    assert abs(sum(travel_cost([0, *route, 0], distance, 1) for route in routes) - published) < 1e-5
    for route in routes:
        assert demands[list(route)].sum() <= capacity
        current = windows[0, 0]
        for i, j in zip((0, *route), (*route, 0)):
            current = max(windows[j, 0], current + distance[i, j])
            assert current <= windows[j, 1] + 1e-8
            current += service[j]
    return routes, distance, demands, windows, service, capacity


def interval(route, first, distance, windows, service, *, origin=0, ready=None):
    """Return the epoch interval compatible with serving first and waiting there."""
    start = windows[0, 0] if ready is None else ready
    arrival = max(windows[first, 0], start + distance[origin, first])
    if arrival > windows[first, 1] + 1e-8:
        return np.inf, -np.inf
    departure = windows[0, 1]
    successor = 0
    for j in reversed([stop for stop in route if stop != first]):
        departure = min(windows[j, 1], departure - distance[j, successor] - service[j])
        if departure < windows[j, 0] - 1e-8:
            return np.inf, -np.inf
        successor = j
    return arrival + service[first], departure - distance[first, successor]


def stage(anchors, standbys, distance):
    """Greedily minimize the total nearest-staging distance to original first stops."""
    candidates = sorted(set(anchors))
    nearest = np.full(len(anchors), np.inf)
    sites = []
    for _ in range(min(standbys, len(candidates))):
        site = min(candidates, key=lambda j: np.minimum(nearest, distance[j, anchors]).sum())
        sites.append(site)
        candidates.remove(site)
        nearest = np.minimum(nearest, distance[site, anchors])
    return sites


def route_anchors(routes, distance, demands, windows, service, protocol):
    """List feasible anchors after fixed prefixes of the published routes."""
    menu = []
    for route in routes:
        records = []
        origin, ready, load = 0, windows[0, 0], 0.0
        for k, first in enumerate(route[:-1]):
            if protocol == "departure" or k > 0:
                tail = route[k:]
                lo, hi = interval(tail, first, distance, windows, service, origin=origin, ready=ready)
                if lo <= hi + 1e-8:
                    records.append((tail, origin, ready, load, lo, hi))
            if protocol == "departure":
                break
            ready = max(ready + distance[origin, first], windows[first, 0]) + service[first]
            origin = first
            load += demands[first]
        menu.append(records)
    return menu


def shared_epoch(anchors, distance, depot_close, radius):
    """Maximize distinct routes that a common hub can reach at their anchor."""
    hubs = sorted({record[0][0] for choices in anchors for record in choices} | {0})
    best = None
    for hub in hubs:
        events = []
        for choices in anchors:
            intervals = []
            for route, _, _, _, lo, hi in choices:
                first = route[0]
                transfer = distance[hub, first] + 2.0
                end = min(hi, depot_close - distance[first, 0]) - transfer
                if transfer <= radius + 1e-8 and lo <= end + 1e-8:
                    intervals.append((lo, max(lo, end)))
            merged = []
            for lo, hi in sorted(intervals):
                if merged and lo <= merged[-1][1] + 1e-8:
                    merged[-1] = merged[-1][0], max(hi, merged[-1][1])
                else:
                    merged.append((lo, hi))
            events.extend((t, direction) for lo, hi in merged
                          for t, direction in ((lo, -1), (hi, 1)))
        overlap = 0
        for t, direction in sorted(events):
            overlap -= direction
            key = -overlap, t, hub
            if best is None or key < best:
                best = key
    if best is None:
        raise ValueError("No feasible timed standby at any candidate hub")
    return best[1:]


def build(raw, load_factor, seed, costs, samples, protocol):
    from dethloff_runner import sample_demands

    routes, distance, demands, windows, service, capacity = raw
    anchors = route_anchors(routes, distance, demands, windows, service, protocol)
    breaks = sorted({record[-2] for choices in anchors for record in choices})

    radius = 80 if protocol in ("shared", "aligned") else 40
    hub = None
    if protocol == "shared":
        epoch, hub = shared_epoch(anchors, distance, windows[0, 1], radius)

    def eligible(record, t):
        lo, hi = record[-2:]
        if hub is not None:
            first = record[0][0]
            transfer = distance[hub, first] + 2
            if transfer > radius + 1e-8:
                return False
            hi = min(hi, windows[0, 1] - distance[first, 0]) - transfer
        return lo - 1e-8 <= t <= hi + 1e-8

    if protocol == "aligned":
        # Translate each route's entire calendar so its local epoch is simultaneous.
        included = [(i, choices[0], (choices[0][-2] + choices[0][-1]) / 2)
                    for i, choices in enumerate(anchors) if choices]
        epoch = max(t for _, _, t in included)
    else:
        if hub is None:
            epoch = max(breaks, key=lambda t: sum(any(eligible(record, t) for record in choices)
                                                  for choices in anchors))
        included = [(i, record, epoch) for i, choices in enumerate(anchors)
                    if (record := next((r for r in choices if eligible(r, epoch)), None)) is not None]
    menus, handoffs, flags = [], [], []
    for i, (route, origin, ready, initial_load, _, _), local_epoch in included:
        # The route-specific seed gives common samples across standby layouts.
        rng = np.random.default_rng([seed, i])
        local = [0, *route]
        loads = load_factor * sample_demands(
            demands[local], len(local), 2 * samples, 0.30, "gamma", rng, rho=0.6,
        )
        pickups = {stop: np.minimum(loads[:, offset], max(0, capacity - initial_load))
                   for offset, stop in enumerate(route, 1)}
        scored = []
        for first in route:
            begin, end = interval(route, first, distance, windows, service, origin=origin, ready=ready)
            if begin - 1e-8 <= local_epoch <= end + 1e-8:
                suffix = tuple(j for j in route if j != first)
                total = travel_cost([origin, first, *suffix, 0], distance, 1)
                slack = min(end, windows[0, 1] - distance[first, 0]) - local_epoch
                scored.append((first, suffix[0], slack, total))
                clock = local_epoch
                for j, k in zip((first, *suffix), (*suffix, 0)):
                    clock = max(windows[k, 0], clock + distance[j, k])
                    assert clock <= windows[k, 1] + 1e-8
                    clock += service[k]
        original = next(row for row in scored if row[0] == route[0])
        alternatives = sorted((row for row in scored if row[0] != route[0]),
                              key=lambda row: (row[-1], row[0]))
        choices = (original, *alternatives[:2])
        fitted, _, _ = build_route_options(
            route, [row[0] for row in choices], pickups, distance, capacity, costs, samples,
            start=origin, initial_load=initial_load,
        )
        menus.append(fitted)
        handoffs.append(choices)
        flags.append(route[0])
    if protocol == "aligned":
        candidates = sorted(set(flags) | {0})
        hub = max(candidates, key=lambda b: sum(
            distance[b, first] + 2 <= min(radius, slack) + 1e-8
            for (first, _, slack, _), *_ in handoffs
        ))
    return epoch, menus, handoffs, flags, hub, radius


def model_for(menus, handoffs, anchors, distance, standbys, costs, hub, radius):
    if hub is None:
        sites = stage(anchors, standbys, distance)
    else:
        # Neighboring feasible bays share the reference hub's reachable workload.
        candidates = sorted(set(anchors) - {hub})

        def covered(site):
            return sum(any(distance[site, first] + 2 <= min(radius, slack) + 1e-8
                           for first, _, slack, _ in menu) for menu in handoffs)

        sites = [hub, *sorted(candidates, key=lambda site: (-covered(site), distance[hub, site], site))[:standbys-1]]
    if len(sites) < standbys:
        sites.extend([sites[0]] * (standbys - len(sites)))
    charges = []
    for menu in handoffs:
        rows = []
        for first, next_stop, slack, _ in menu:
            rows.append([
                5 + costs.c_km * (distance[b, first] + distance[first, next_stop] - distance[0, next_stop])
                if distance[b, first] + 2 <= min(radius, slack) + 1e-8 else np.inf
                for b in sites
            ])
        charges.append(np.asarray(rows))
    return DispatchMenus(menus, charges)


def graph_audit(model):
    laws = [option_rows(menu, row) for menu, row in zip(model.menus, model.charges)]
    maxima = np.asarray([np.max([state for state, _ in law], axis=(0, 1)) for law in laws])
    components = matching_components(maxima)
    active = {i for routes, _ in components for i in routes}
    flexible = {i for i in active if len(model.menus[i]) > 1}
    competitive = {i for routes, _ in components if len(routes) > 1 for i in routes}
    undominated = 0
    for i in flexible:
        menu, law = model.menus[i], laws[i]
        weights = np.asarray([state for state, _ in law])
        probabilities = np.asarray([p for _, p in law])
        retained = 0
        for a in range(len(menu)):
            # Bound the maximum loss from replacing option a by option c
            # by comparing their recourse rewards at common local states.
            gain = np.maximum(0, (weights[:, a:a + 1, :] - weights).max(axis=2))
            advantage = probabilities @ gain
            if all(menu[a].cost - option.cost <= advantage[c] + 1e-8
                   for c, option in enumerate(menu)):
                retained += 1
        undominated += retained > 1
    return (len(active), max((len(routes) for routes, _ in components), default=0),
            max((prod(len(laws[i]) for i in routes) for routes, _ in components), default=1),
            len(flexible), len(flexible & competitive), undominated)



def trial(model, method, seconds):
    start = perf_counter()
    work = ""
    if method == "expanded":
        result, work, cost, lower = expanded(
            model, time_limit=seconds, scenario_limit=262_144, edge_limit=500_000,
        )
    else:
        # Do not make the baseline's scenario cap the source of a timing win.
        cost, lower, work = benders(
            model, time_limit=seconds, scenario_limit=np.inf,
            separator=method,
        )
        result = "certified" if cost - lower <= 1e-6 else "unfinished"
    return perf_counter() - start, result, cost, lower, work


def main(cache, output, seconds, repeats, case, protocol):
    engine = Path(__file__).resolve().parents[2] / "svrpspd_wdro"
    sys.path[:0] = [str(engine), str(engine / "scripts")]
    from core.costs import LastMileCosts

    # Freeze the panel before inspecting solver outcomes.
    instances = [(size, f"{family}_{size // 100}_1")
                 for size, family in product(SIZES, FAMILIES)]
    instances = [(size, name) for size, name in instances if not case or name == case]
    if not instances:
        raise ValueError("Case is outside the fixed panel")
    with ThreadPoolExecutor(max_workers=8) as pool:
        remotes = [part for size, name in instances for part in source_files(size, name)]
        tuple(pool.map(lambda path: fetch(cache, path), remotes))

    costs = LastMileCosts(F_standby=0)
    with output.open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("case", "customers", "routes", "eligible", "multioption", "standbys", "epoch",
                         "active_routes", "largest_component", "largest_scenario_product",
                         "active_multioption", "competitive_multioption", "undominated_active_multioption",
                         "visit_vectors", "method", "status", "seconds", "upper", "lower", "work",
                         "instance_sha256", "solution_sha256"))
        for size, name in instances:
            paths = [cache / part for part in source_files(size, name)]
            raw = load(*paths)
            digests = [hashlib.sha256(path.read_bytes()).hexdigest() for path in paths]
            epoch, menus, handoffs, anchors, hub, radius = build(
                raw, load_factor=1.45 if protocol in ("shared", "aligned") else 1.15, seed=9007 + SIZES.index(size) * 10 + FAMILIES.index(name.split("_")[0]),
                costs=costs, samples=2048, protocol=protocol,
            )
            for standbys in (2, 4):
                model = model_for(menus, handoffs, anchors, raw[1], standbys, costs, hub, radius)
                if model.standbys != standbys:
                    raise ValueError(f"Too few distinct stage candidates for {name}")
                stats = graph_audit(model)
                runs = {key: [] for key in METHODS}
                for repeat in range(repeats):
                    offset = repeat % len(METHODS)
                    for method in METHODS[offset:] + METHODS[:offset]:
                        runs[method].append(trial(model, method, seconds))
                bounds, statuses = [], []
                for method, times in runs.items():
                    elapsed = median(x[0] for x in times)
                    _, result, cost, lower, work = min(times, key=lambda x: abs(x[0] - elapsed))
                    writer.writerow((name, size, len(raw[0]), len(menus), sum(len(row) > 1 for row in menus),
                                     standbys, f"{epoch:.3f}", *stats, prod(map(len, menus)),
                                     method, result, f"{elapsed:.6f}", cost, lower, work, *digests))
                    bounds.append((cost, lower))
                    statuses.append(result)
                usable = [a for a, _ in bounds if a is not None and isfinite(a)]
                lowers = [b for _, b in bounds if b is not None and isfinite(b)]
                if usable and lowers:
                    assert max(lowers) <= min(usable) + 2e-6, (name, standbys, bounds)
                stream.flush()
                print(name, standbys, len(menus), stats, statuses, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--case")
    parser.add_argument("--protocol", choices=("departure", "checkpoint", "shared", "aligned"), default="departure")
    parser.add_argument("--seconds", type=float, default=3.0)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if args.seconds <= 0 or args.repeats < 1:
        parser.error("Use a positive time limit and at least one repeat")
    main(args.cache, args.output, args.seconds, args.repeats, args.case, args.protocol)
