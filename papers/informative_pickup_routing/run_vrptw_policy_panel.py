"""Chronological policy replay on public time-window tours with unshifted calendars."""

import argparse
import csv
import sys
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.optimize import linear_sum_assignment

from dispatch_bounds import DispatchMenus, matching_values
from dispatch_ex_ante import solve as proposal
from dispatch_milp import option_rows
from dispatch_screening import plan_gains
from run_external_vrptw import FAMILIES, SIZES, fetch, graph_audit, interval, load, source_files
from run_route_menus import build_route_options, overloads, travel_cost


RESPONSE = 80
DWELL = 2
EPOCHS = 41


@dataclass(frozen=True)
class TourOption:
    first: int
    next_stop: int
    ready: float
    deadline: float
    travel: float


@dataclass(frozen=True)
class Prefix:
    index: int
    tail: tuple
    origin: int
    load: float
    options: tuple


def enumerate_prefixes(raw):
    routes, distance, demands, windows, service, _ = raw
    records = []
    for i, route in enumerate(routes):
        origin, ready, pickup = 0, windows[0, 0], 0.0
        for k in range(min(5, len(route) - 1)):
            tail = route[k:]
            opts = []
            for first in tail[:3]:
                lo, hi = interval(tail, first, distance, windows, service, origin=origin, ready=ready)
                if lo <= hi + 1e-8:
                    suffix = tuple(v for v in tail if v != first)
                    opts.append(TourOption(first, suffix[0], lo, hi,
                                           travel_cost([origin, first, *suffix, 0], distance, 1)))
            assert opts and opts[0].first == tail[0]
            records.append(Prefix(i, tail, origin, pickup, tuple(opts)))
            original = tail[0]
            ready = max(windows[original, 0], ready + distance[origin, original]) + service[original]
            pickup += demands[original]
            origin = original
    return records


def geometry(raw, target, bays=3):
    """Plan epoch and bay using only appointments, nominal routes and distances."""
    routes, distance, _, windows, _, _ = raw
    records = enumerate_prefixes(raw)
    if not records:
        return None
    day_start, day_end = windows[0]
    epochs = np.linspace(day_start, day_end, EPOCHS)[1:-1]
    nodes = np.zeros((len(records), 3), dtype=int)
    opening = np.full(nodes.shape, np.inf)
    closing = np.full(nodes.shape, -np.inf)
    for r, prefix in enumerate(records):
        for a, opt in enumerate(prefix.options):
            nodes[r, a] = opt.first
            opening[r, a] = opt.ready
            closing[r, a] = opt.deadline
    with_primary = (opening[:, :, None] <= epochs) & (epochs <= closing[:, :, None])
    candidates = sorted({0, *(record.tail[0] for record in records)})
    by_route = np.asarray([record.index for record in records])
    expected_end = np.minimum(closing, day_end - distance[nodes, 0])
    best = None
    for hub in candidates:
        gap = distance[hub, nodes] + DWELL
        reachable = with_primary & (gap[:, :, None] <= RESPONSE) & (epochs <= (expected_end-gap)[:, :, None])
        covered = with_primary[:, 0] & reachable.any(axis=1)
        flexible = covered & with_primary[:, 1:].any(axis=1)
        changing = flexible & np.any(with_primary[:, 1:] &
                                     (reachable[:, 1:] != reachable[:, :1]), axis=1)
        adds = flexible & ~reachable[:, 0] & reachable[:, 1:].any(axis=1)
        metrics = []
        order = (adds, flexible, covered) if target == "new-edge" else (flexible, covered, changing)
        prefer = adds if target == "new-edge" else changing
        for mask in order:
            unique = np.zeros((len(routes), len(epochs)), dtype=bool)
            np.logical_or.at(unique, by_route, mask)
            metrics.append(unique.sum(axis=0))
        for j, epoch in enumerate(epochs):
            key = (-metrics[0][j], -metrics[1][j], -metrics[2][j], epoch, hub)
            if best is None or key < best[0]:
                best = (key, j, hub, covered[:, j].copy(), flexible[:, j].copy(), prefer[:, j].copy())
    _, j, hub, covered, flexible, changing = best
    chosen = {}
    for r, record in enumerate(records):
        if not covered[r]:
            continue
        key = ((not changing[r], not flexible[r]) if target == "new-edge" else
               (not flexible[r], not changing[r])) + (-len(record.tail),)
        if record.index not in chosen or key < chosen[record.index][0]:
            options = tuple(opt for a, opt in enumerate(record.options) if with_primary[r, a, j])
            chosen[record.index] = (key, record, options)
    included = [(record, options) for _, record, options in chosen.values()]
    if not included:
        return None
    # Retain the hub. Add distinct bays by coverage with deterministic distance ties.
    options = [opt for _, menu in included for opt in menu]
    first = np.asarray([opt.first for opt in options])
    slack = np.asarray([min(opt.deadline, day_end - distance[opt.first, 0]) - epochs[j] for opt in options])
    possible = [site for site in candidates if site != hub]
    possible.sort(key=lambda b: (-np.count_nonzero(distance[b, first] + DWELL <= np.minimum(RESPONSE, slack) + 1e-8),
                                 distance[hub, b], b))
    return float(epochs[j]), [hub, *possible[:bays]], included


def forward(order, start, current, distance, windows, service):
    for stop in (*order, 0):
        current = max(windows[stop, 0], current + distance[start, stop])
        assert current <= windows[stop, 1] + 1e-7
        current += service[stop]
        start = stop


def fit(raw, design, count, factor, fee, seed, samples, costs):
    from dethloff_runner import sample_demands

    _, distance, demands, windows, service, capacity = raw
    epoch, sites, included = design
    if len(sites) < count:
        raise ValueError("Insufficient distinct candidate staging sites")
    sites = sites[:count]
    menus, charges, heldout, physical = [], [], [], []
    for record, opts in included:
        tail = record.tail
        local = [0, *tail]
        random = np.random.default_rng([seed, record.index])
        scenario = sample_demands(demands[local], len(local), 2*samples, 0.30, "gamma", random, rho=0.6)
        pickups = {stop: np.minimum(factor * scenario[:, j], max(0, capacity - record.load))
                   for j, stop in enumerate(tail, 1)}
        choices = [opt.first for opt in opts]
        menu, _, validation = build_route_options(tail, choices, pickups, distance, capacity, costs, samples,
                                                  start=record.origin, initial_load=record.load)
        transfer, route_physical = [], []
        validation_pickups = {stop: values[samples:] for stop, values in pickups.items()}
        for opt in opts:
            suffix = tuple(j for j in tail if j != opt.first)
            forward(suffix, opt.first, epoch, distance, windows, service)
            delays = distance[sites, opt.first] + DWELL
            available = (delays <= RESPONSE + 1e-8) & (epoch + delays <= opt.deadline + 1e-8) & (
                epoch + delays + distance[opt.first, 0] <= windows[0, 1] + 1e-8)
            price = fee + costs.c_km * (distance[sites, opt.first] +
                                        distance[opt.first, opt.next_stop] - distance[0, opt.next_stop])
            transfer.append(np.where(available, price, np.inf))
            initial = record.load + validation_pickups[opt.first]
            actions = [exceptions(suffix, opt.first, epoch, initial, validation_pickups,
                                  distance, windows, service, capacity)]
            for delay, use in zip(delays, available):
                if use:
                    forward(suffix, opt.first, epoch + delay, distance, windows, service)
                    actions.append(exceptions(suffix, opt.first, epoch + delay, np.zeros_like(initial), validation_pickups,
                                              distance, windows, service, capacity))
                else:
                    actions.append(actions[0])
            route_physical.append(actions)
        menus.append(menu)
        charges.append(transfer)
        heldout.append(validation)
        physical.append(route_physical)
    return DispatchMenus(menus, charges), heldout, physical


def exceptions(suffix, first, epoch, loads, pickups, distance, windows, service, capacity):
    """Count emergency unloads and late service under the actual replayed loads."""
    clock = np.full(len(loads), epoch)
    late, unloads = np.zeros(len(loads)), np.zeros(len(loads))
    previous = first
    for stop, overflow in overloads(suffix, loads, pickups, capacity):
        clock = np.maximum(windows[stop, 0], clock + distance[previous, stop] +
                           overflow * (distance[stop, 0] + distance[0, stop]))
        late += clock > windows[stop, 1] + 1e-8
        unloads += overflow
        clock += service[stop]
        previous = stop
    return np.stack((unloads, late))


def evaluate(model, heldout, physical, plan, *, original_edges=False):
    chosen = [menu[a] for menu, a in zip(heldout, plan)]
    price = np.asarray([row[a] for row, a in zip(model.charges, plan)])
    if original_edges:
        price = np.where(np.isfinite([row[0] for row in model.charges]), price, np.inf)
    scores = np.column_stack([run.predicted_saving for run in chosen])
    weights = np.maximum(0, scores[:, :, None] - price)
    outcomes = np.zeros((3, len(scores)))
    outcomes[0] = np.sum([run.primary for run in chosen], axis=0)
    measures = np.array([table[a] for table, a in zip(physical, plan)])
    outcomes[1:] = measures[:, 0].sum(axis=0)
    assignments = np.zeros(len(scores))
    displacement = np.zeros(len(scores))
    new = np.zeros(len(scores), dtype=bool)
    for d, matrix in enumerate(weights):
        rows, columns = linear_sum_assignment(matrix, maximize=True)
        displacement[d] = matrix.max(axis=1).sum() - matrix[rows, columns].sum()
        for i, b in zip(rows, columns):
            if matrix[i, b] > 0:
                outcomes[0, d] -= chosen[i].standby_saving[d] - price[i, b]
                outcomes[1:, d] += measures[i, b + 1, :, d] - measures[i, 0, :, d]
                assignments[d] += 1
                new[d] |= not np.isfinite(model.charges[i][0, b])
    positive = (weights > 0).any(axis=2).sum(axis=1)
    shortage = positive - matching_values((weights > 0).astype(float))
    return (outcomes, float((shortage > 0).mean()), float(shortage.mean()), float(new.mean()),
            float(assignments.mean()), float(displacement.mean()))


def audit(model):
    changed = sum(any(np.any(np.isfinite(row[a]) != np.isfinite(row[0])) for a in range(1, len(row)))
                  for row in model.charges)
    active_changed = sum(any(np.any((np.isfinite(row[a]) != np.isfinite(row[0])) &
                                   (max(z for z, _ in menu[a].signal.outcomes) > row[a]))
                             for a in range(1, len(row))) for menu, row in zip(model.menus, model.charges))
    return changed, active_changed, graph_audit(model)


def reference_certificates(model, prior):
    old_cap = 0.0
    for menu, fees, c in zip(model.menus, model.charges, prior):
        law = option_rows(menu, fees)
        old_cap += max(sum(p * max(0, max(x - y for x, y in zip(r[a], r[c]))) for r, p in law)
                       - (option.cost - menu[c].cost) for a, option in enumerate(menu))
    return (old_cap, plan_gains(model, prior)[1],
            plan_gains(model, prior, probabilistic=True, compatible=True)[1])


def main(cache, output, samples, case, target, replicate):
    engine = Path(__file__).resolve().parents[2] / "svrpspd_wdro"
    sys.path[:0] = [str(engine), str(engine / "scripts")]
    from core.costs import LastMileCosts

    cases = [(size, f"{family}_{size // 100}_{replicate}") for size, family in product(SIZES, FAMILIES)]
    costs = LastMileCosts(F_standby=0)
    fields = (
        "case", "standbys", "load", "fee", "epoch", "routes", "multioption", "reach_change", "positive_new_edge",
        "active", "component", "product", "active_flexible", "competitive_flexible", "undominated",
        "changed_from_original", "changed_from_prior", "lower", "upper_proposal", "seconds",
        "shortage_days", "unserved_positive", "new_edge_days", "assignments", "displacement",
        "prior_shortage_days", "prior_displacement", "added_access_gain", "added_access_unloads_avoided",
        "prior_cost", "chosen_cost", "prior_gain", "prior_gain_se", "original_gain", "original_gain_se",
        "prior_unloads_avoided", "prior_late_avoided",
        "row_regret_bound", "box_regret_bound", "combined_regret_bound",
        "exact_in_sample_regret", "exact_certificate_gap", "exact_prior_gain",
        "exact_prior_gain_se", "exact_prior_unloads_avoided", "exact_prior_late_avoided",
    )
    with output.open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(fields)
        for size, name in cases:
            if case and name != case:
                continue
            raw = load(*(fetch(cache, remote) for remote in source_files(size, name)))
            design = geometry(raw, target)
            if design is None:
                print(name, "no reachable synchronized routes", flush=True)
                continue
            epoch, _, records = design
            print(name, epoch, len(records), sum(len(opts) > 1 for _, opts in records), flush=True)
            seed = 10019 + size * 7 + FAMILIES.index(name.split("_")[0]) + 199 * (replicate - 1)
            for standbys, load_factor, fee in product((2, 4), (1.15, 1.45), (0, 5)):
                model, heldout, physical = fit(raw, design, standbys, load_factor, fee, seed, samples, costs)
                start = perf_counter()
                result = proposal(model)
                elapsed = perf_counter() - start
                plan = result.choices
                prior = model.prior_plan()
                baseline, *_ = evaluate(model, heldout, physical, (0,) * len(plan))
                earlier, prior_shortage, _, _, _, prior_displacement = evaluate(model, heldout, physical, prior)
                chosen, *traffic = evaluate(model, heldout, physical, plan)
                restricted, *_ = evaluate(model, heldout, physical, plan, original_edges=True)
                gain = earlier - chosen
                original = baseline[0] - chosen[0]
                edge_gain = (restricted - chosen).mean(axis=1)
                changed, active_edges, graph = audit(model)
                old, box, combined = reference_certificates(model, prior)
                if graph[2] > 16384:
                    exact_fields = (None,) * 6
                else:
                    fitted = model.solve(quantile=True, scenario_limit=4096, time_limit=2)
                    regret = model.cost(prior) - fitted.cost
                    gap = fitted.cost - fitted.lower_bound
                    optimum, *_ = evaluate(model, heldout, physical, fitted.choices)
                    exact_gain = earlier - optimum
                    assert regret <= combined + 1e-6 <= box + 2e-6 <= old + 3e-6
                    exact_fields = (regret, gap, exact_gain[0].mean(), exact_gain[0].std(ddof=1)/np.sqrt(samples),
                                    exact_gain[1].mean(), exact_gain[2].mean())
                writer.writerow((name, standbys, load_factor, fee, epoch, len(plan), sum(len(a) > 1 for a in model.menus),
                                 changed, active_edges, *graph, sum(a > 0 for a in plan),
                                 sum(a != b for a, b in zip(plan, prior)), result.lower_bound, result.policy_cost,
                                 elapsed, *traffic, prior_shortage, prior_displacement, *edge_gain[:2],
                                 earlier[0].mean(), chosen[0].mean(), gain[0].mean(),
                                 gain[0].std(ddof=1)/np.sqrt(samples), original.mean(), original.std(ddof=1)/np.sqrt(samples),
                                 gain[1].mean(), gain[2].mean(), old, box, combined, *exact_fields))
                stream.flush()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--samples", type=int, default=2048)
    parser.add_argument("--case")
    parser.add_argument("--target", choices=("flexibility", "new-edge"), default="flexibility")
    parser.add_argument("--replicate", type=int, choices=(1, 2), default=1)
    args = parser.parse_args()
    if args.samples < 2:
        parser.error("At least two training and holdout draws are required")
    main(args.cache, args.output, args.samples, args.case, args.target, args.replicate)
