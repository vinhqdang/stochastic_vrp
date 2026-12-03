"""Global stochastic menu selection on a supplied nice union decomposition."""

from collections import defaultdict
from dataclasses import dataclass
from fractions import Fraction as F
from itertools import product
from math import ceil, isfinite


@dataclass(frozen=True)
class Bag:
    vertices: tuple
    children: tuple = ()
    edge: tuple | None = None


@dataclass(frozen=True)
class Selection:
    plan: tuple
    surrogate_profit: F
    peak_records: int
    rounding_error: F


def score_grid(model, step):
    """Round scalar scores down and standby adjustments up on a rational grid."""
    step = F(step)
    if step <= 0:
        raise ValueError("The reward grid must be positive")
    laws = []
    for menu, charges in zip(model.menus, model.charges):
        row = []
        for option, edges in zip(menu, charges):
            finite = [F(float(d)) for d in edges if isfinite(d)]
            if not finite:
                row.append(((tuple([0] * len(edges)), F(1)),))
                continue
            minimum = min(finite)
            fees = [ceil((F(float(d)) - minimum) / step) if isfinite(d) else None for d in edges]
            scores = defaultdict(F)
            for value, p in option.signal.outcomes:
                score = max(0, F(value) - minimum) // step
                scores[score] += F(p)
            total = sum(scores.values())
            row.append(tuple((tuple(step * max(0, score - fee) if fee is not None else F(0)
                                    for fee in fees), p / total) for score, p in sorted(scores.items())))
        laws.append(tuple(row))
    return tuple(laws)


def _quantize(masses, denominator):
    if denominator is None:
        return tuple(sorted(masses.items())), F(0)
    scaled = [(profile, mass * denominator) for profile, mass in masses.items()]
    counts = {profile: int(value) for profile, value in scaled}
    order = sorted(scaled, key=lambda pair: (-(pair[1] % 1), pair[0]))
    for profile, _ in order[:denominator - sum(counts.values())]:
        counts[profile] += 1
    rounded = {profile: F(count, denominator) for profile, count in counts.items()}
    radius = max(max(row) for profile in masses for row in profile)
    variation = sum(max(0, rounded[profile] - mass) for profile, mass in masses.items())
    return tuple(sorted((profile, mass) for profile, mass in rounded.items() if mass)), radius * variation


def _add_bit(mask, position):
    low = (1 << position) - 1
    return (mask & low) | ((mask & ~low) << 1)


def _join_profile(left, right):
    merged = []
    for mask in range(len(left)):
        value = left[mask]
        subset = mask
        while subset:
            value = max(value, left[mask ^ subset] + right[subset])
            subset = (subset - 1) & mask
        merged.append(value)
    return tuple(merged)


def select(costs, laws, bags, *, denominator=None):
    """Optimize the exact or rounded objective on a nice decomposition.

    A route's option law contains (standby reward vector, probability) pairs.
    Route vertices are 0 through n-1. Standby b has vertex n+b. Costs,
    scores and probabilities are rational. Bags are sorted, in postorder,
    with an empty root and empty leaves and one introduction per union edge.
    The returned rounding error bounds the difference between the surrogate
    and the unrounded objective uniformly over plans. Exact mode is intended
    for small verification cases.
    """
    if denominator is not None and denominator < 1:
        raise ValueError("The rounding denominator must be positive")
    n = len(laws)
    costs = tuple(tuple(map(F, menu)) for menu in costs)
    laws = tuple(tuple(tuple((tuple(map(F, weights)), F(q)) for weights, q in law)
                       for law in menu) for menu in laws)
    tables = {}
    peak = 0
    rounding_error = F(0)
    for t, node in enumerate(bags):
        vertices = node.vertices
        routes = tuple(v for v in vertices if v < n)
        table = {}
        local_error = F(0)
        if not node.children:
            table[(), ((((0,),), F(1)),)] = F(0), ()
        elif len(node.children) == 2:
            left, right = (tables.pop(c) for c in node.children)
            by_labels = defaultdict(list)
            for (labels, distribution), data in right.items():
                by_labels[labels].append((distribution, *data))
            for (labels, left_law), (left_value, left_plan) in left.items():
                for right_law, right_value, right_plan in by_labels[labels]:
                    masses = defaultdict(F)
                    for (h, p), (g, q) in product(left_law, right_law):
                        response = tuple(_join_profile(a, b) for a, b in zip(h, g))
                        masses[response] += p * q
                    distribution, error = _quantize(masses, denominator)
                    local_error = max(local_error, error)
                    key = labels, distribution
                    value = left_value + right_value
                    if key not in table or value > table[key][0]:
                        table[key] = value, left_plan + right_plan
        else:
            child, = node.children
            child_vertices = bags[child].vertices
            child_routes = tuple(v for v in child_vertices if v < n)
            old = tables.pop(child)
            if node.edge is not None:
                route, standby = node.edge
                bits = (1 << vertices.index(route)) | (1 << vertices.index(standby))
                r = routes.index(route)
                for (labels, distribution), (value, plan) in old.items():
                    state_ids = product(*(range(len(laws[i][a])) for i, a in zip(routes, labels)))
                    rewards = [laws[route][labels[r]][s[r]][0][standby - n] for s in state_ids]
                    masses = defaultdict(F)
                    for response, p in distribution:
                        profiles = tuple(tuple(max(entry, reward + h[s ^ bits]) if s & bits == bits else entry
                                               for s, entry in enumerate(h))
                                         for h, reward in zip(response, rewards))
                        masses[profiles] += p
                    rounded, error = _quantize(masses, denominator)
                    local_error = max(local_error, error)
                    key = labels, rounded
                    if key not in table or value > table[key][0]:
                        table[key] = value, plan
            elif len(vertices) > len(child_vertices):
                v, = set(vertices) - set(child_vertices)
                pos = vertices.index(v)
                low = (1 << pos) - 1
                old_mask = tuple((s & low) | ((s >> 1) & ~low) for s in range(1 << len(vertices)))
                for (labels, distribution), data in old.items():
                    if v >= n:
                        transformed = tuple(sorted((tuple(tuple(h[s] for s in old_mask) for h in response), p)
                                                   for response, p in distribution))
                        table[labels, transformed] = data
                        continue
                    r = routes.index(v)
                    old_states = product(*(range(len(laws[i][b])) for i, b in zip(child_routes, labels)))
                    ids = {state: j for j, state in enumerate(old_states)}
                    for a in range(len(laws[v])):
                        new_labels = labels[:r] + (a,) + labels[r:]
                        new_states = product(*(range(len(laws[i][b])) for i, b in zip(routes, new_labels)))
                        mapping = [ids[s[:r] + s[r+1:]] for s in new_states]
                        transformed = tuple(sorted((tuple(tuple(response[j][s] for s in old_mask) for j in mapping), p)
                                                   for response, p in distribution))
                        table[new_labels, transformed] = data
            else:
                v, = set(child_vertices) - set(vertices)
                pos = child_vertices.index(v)
                bit = 1 << pos
                old_mask = tuple(_add_bit(s, pos) | bit for s in range(1 << len(vertices)))
                r = child_routes.index(v) if v < n else None
                for (labels, distribution), (value, plan) in old.items():
                    next_labels = labels if r is None else labels[:r] + labels[r+1:]
                    ids = product(*(range(len(laws[i][a])) for i, a in zip(child_routes, labels)))
                    state_index = {state: j for j, state in enumerate(ids)}
                    states = tuple(product(*(range(len(laws[i][a])) for i, a in zip(routes, next_labels))))
                    if r is None:
                        selections = [(list(range(len(states))), F(1))]
                    else:
                        selections = [([state_index[s[:r] + (j,) + s[r:]] for s in states], q)
                                      for j, (_, q) in enumerate(laws[v][labels[r]]) if q]
                    masses = defaultdict(F)
                    baseline = F(0)
                    for response, p in distribution:
                        for indices, q in selections:
                            base = response[indices[0]][bit]
                            # Other boundary vertices are absent from this singleton table entry.
                            assert all(response[j][bit] == base for j in indices)
                            mass = p * q
                            baseline += mass * base
                            profiles = tuple(tuple(response[j][s] - base for s in old_mask) for j in indices)
                            masses[profiles] += mass
                    rounded, error = _quantize(masses, denominator)
                    local_error = max(local_error, error)
                    key = next_labels, rounded
                    value += baseline
                    if r is not None:
                        value -= costs[v][labels[r]]
                        plan += ((v, labels[r]),)
                    if key not in table or value > table[key][0]:
                        table[key] = value, plan
        peak = max(peak, len(table))
        rounding_error += local_error
        tables[t] = table
    value, plan = max(tables[len(bags) - 1].values())
    return Selection(tuple(a for _, a in sorted(plan)), value, peak, rounding_error)
