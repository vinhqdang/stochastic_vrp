"""Exact dispatch valuation for standby vehicles on a corridor."""

from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from itertools import product
from math import fsum, isfinite

from fleet_batches import Signal


def expected_corridor_savings(standbys, handoffs, laws, radius):
    """Value the best reachable assignment for normalized, independent score laws."""
    if not isfinite(radius) or radius < 0 or len(handoffs) != len(laws):
        raise ValueError("Require a nonnegative radius and one law per handoff")
    standbys = sorted(standbys)
    size = len(standbys)
    routes = []
    for x, law in sorted(zip(handoffs, laws), key=lambda row: row[0]):
        left = bisect_left(standbys, x - radius)
        right = bisect_right(standbys, x + radius)
        if left < right:
            routes.append((left, right, law))

    tails = [0.0] * len(routes)
    events = {}
    for i, (_, _, law) in enumerate(routes):
        for reward, probability in law:
            if reward > 0:
                tails[i] += probability
                events.setdefault(reward, []).append((i, probability))

    total = previous = 0.0
    for threshold in sorted(events):
        pointers = [1.0] + [0.0] * size
        rank = 0.0
        for (left, right, _), p in zip(routes, tails):
            if p <= 0:
                continue
            p = min(p, 1.0)
            updated = [0.0] * (size + 1)
            for pointer, mass in enumerate(pointers):
                if mass == 0:
                    continue
                eligible = max(left, pointer)
                if eligible < right:
                    assigned = p * mass
                    rank += assigned
                    updated[eligible + 1] += assigned
                    updated[eligible] += (1 - p) * mass
                else:
                    updated[eligible] += mass
            pointers = updated
        total += (threshold - previous) * rank
        for i, probability in events[threshold]:
            tails[i] -= probability
        previous = threshold
    return total


@dataclass(frozen=True)
class CorridorOption:
    position: float
    primary_cost: float
    signal: Signal

    def __post_init__(self):
        if not isfinite(self.position) or not isfinite(self.primary_cost):
            raise ValueError("Handoff position and primary cost must be finite")

    @property
    def cost(self):
        return self.primary_cost + self.signal.cost


def plan_cost(options, standbys, radius):
    options = tuple(options)
    savings = expected_corridor_savings(
        standbys, [option.position for option in options],
        [option.signal.outcomes for option in options], radius,
    )
    return fsum(option.cost for option in options) - savings


@dataclass(frozen=True)
class CorridorPlan:
    choices: tuple[int, ...]
    cost: float
    evaluations: int
    largest_component: int


def optimize_corridor_menus(menus, standbys, radius):
    """Enumerate route choices separately in each union-eligibility component."""
    menus = tuple(tuple(menu) for menu in menus)
    if not isfinite(radius) or radius < 0 or any(not menu for menu in menus):
        raise ValueError("Require a nonnegative radius and nonempty route menus")
    standbys = sorted(standbys)
    routes = len(menus)
    parent = list(range(routes + len(standbys)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, menu in enumerate(menus):
        for option in menu:
            left = bisect_left(standbys, option.position - radius)
            right = bisect_right(standbys, option.position + radius)
            for j in range(left, right):
                parent[root(routes + j)] = root(i)

    route_groups, standby_groups = {}, {}
    for i in range(routes):
        route_groups.setdefault(root(i), []).append(i)
    for j, position in enumerate(standbys):
        standby_groups.setdefault(root(routes + j), []).append(position)

    choices = [0] * routes
    costs = []
    evaluations = 0
    for group, indices in route_groups.items():
        available = standby_groups.get(group, [])
        best_cost = float("inf")
        for trial in product(*(range(len(menus[i])) for i in indices)):
            cost = plan_cost([menus[i][a] for i, a in zip(indices, trial)], available, radius)
            evaluations += 1
            if cost < best_cost:
                best_cost = cost
                for i, a in zip(indices, trial):
                    choices[i] = a
        costs.append(best_cost)
    largest_component = max(map(len, route_groups.values()), default=0)
    return CorridorPlan(tuple(choices), fsum(costs), evaluations, largest_component)
