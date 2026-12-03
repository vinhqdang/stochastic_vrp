"""Exact independent edge-activation valuation on a standby tree decomposition."""

from collections import defaultdict
from fractions import Fraction


def canonical(blocks):
    return tuple(sorted((tuple(sorted(vertices)), cyclic) for vertices, cyclic in blocks))


def singleton(bag):
    return tuple(((v,), False) for v in sorted(bag))


def accumulate(table, state, mass, moment):
    previous_mass, previous_moment = table.get(state, (0, 0))
    table[state] = previous_mass + mass, previous_moment + moment


def trim(table, bag):
    """Translate to a parent bag, counting trees whose last boundary vertex leaves."""
    result = {}
    for blocks, (mass, moment) in table.items():
        kept = []
        missing = set(bag)
        closed = 0
        for vertices, cyclic in blocks:
            remaining = bag.intersection(vertices)
            if remaining:
                kept.append((remaining, cyclic))
                missing.difference_update(remaining)
            elif not cyclic:
                closed += 1
        kept.extend(((v,), False) for v in missing)
        accumulate(result, canonical(kept), mass, moment + mass * closed)
    return result


def join_states(left, right):
    """Combine two connectivity partitions with edge-disjoint interiors."""
    blocks = left + right
    parent = list(range(len(blocks)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    first = {v: i for i, (vertices, _) in enumerate(left) for v in vertices}
    for j, (vertices, _) in enumerate(right, len(left)):
        for v in vertices:
            parent[root(j)] = root(first[v])
    merged = defaultdict(lambda: [set(), 0, False])
    for i, (vertices, cyclic) in enumerate(blocks):
        group = merged[root(i)]
        group[0].update(vertices)
        group[1] += 1
        group[2] |= cyclic
    # Every bag vertex contributes one edge to the incidence multigraph.
    return canonical((vertices, cyclic or len(vertices) >= parts)
                     for vertices, parts, cyclic in merged.values())


def join(left, right):
    result = {}
    for a, (ma, ta) in left.items():
        for b, (mb, tb) in right.items():
            accumulate(result, join_states(a, b), ma * mb, ta * mb + ma * tb)
    return result


def introduce_edge(table, u, v, probability):
    result = {}
    for state, (mass, moment) in table.items():
        if probability < 1:
            accumulate(result, state, mass * (1 - probability), moment * (1 - probability))
        if probability > 0:
            left = next(i for i, (vertices, _) in enumerate(state) if u in vertices)
            right = next(i for i, (vertices, _) in enumerate(state) if v in vertices)
            blocks = [block for i, block in enumerate(state) if i not in (left, right)]
            a, cyclic_a = state[left]
            b, cyclic_b = state[right]
            blocks.append((set(a) | set(b), left == right or cyclic_a or cyclic_b))
            accumulate(result, canonical(blocks), mass * probability, moment * probability)
    return result


def decompose(vertices, edges, bags, links):
    """Validate a bag tree and assign each edge to one containing bag."""
    vertices = set(vertices)
    bags = tuple(frozenset(bag) for bag in bags)
    if not bags or set().union(*bags) != vertices:
        raise ValueError("Bags must cover the standby vertices")
    adjacency = [[] for _ in bags]
    for a, b in links:
        if not 0 <= a < len(bags) or not 0 <= b < len(bags) or a == b:
            raise ValueError("Invalid bag link")
        adjacency[a].append(b)
        adjacency[b].append(a)
    parent = {0: None}
    order = [0]
    for a in order:
        for b in adjacency[a]:
            if b == parent[a]:
                continue
            if b in parent:
                raise ValueError("Bag links must form a tree")
            parent[b] = a
            order.append(b)
    if len(order) != len(bags):
        raise ValueError("Bag links must form a connected tree")

    containing = defaultdict(list)
    for a in order:
        for v in bags[a]:
            containing[v].append(a)
    for v, positions in containing.items():
        if sum(parent[a] is None or v not in bags[parent[a]] for a in positions) != 1:
            raise ValueError("Bags containing each standby must form a subtree")

    owned = [[] for _ in bags]
    for u, v, probability in edges:
        if not 0 <= probability <= 1:
            raise ValueError("Probabilities must belong to [0, 1]")
        owner = next((a for a in containing[u] if v in bags[a]), None)
        if owner is None:
            raise ValueError("Every edge needs a bag containing both endpoints")
        owned[owner].append((u, v, Fraction(probability)))
    return bags, order, parent, owned


def evaluate_decomposition(bags, order, parent, owned):
    subtrees = {}
    for a in reversed(order):
        table = subtrees.pop(a, None)
        if table is None:
            table = {singleton(bags[a]): (1, 0)}
        for u, v, probability in owned[a]:
            table = introduce_edge(table, u, v, probability)
        target = parent[a]
        if target is None:
            return table
        child = trim(table, bags[target])
        if target in subtrees:
            subtrees[target] = join(subtrees[target], child)
        else:
            subtrees[target] = child


def expected_rank(vertices, edges, bags, links):
    """Evaluate edge-to-endpoint matching exactly for rational edge probabilities."""
    vertices = set(vertices)
    table = evaluate_decomposition(*decompose(vertices, edges, bags, links))
    return len(vertices) - trim(table, frozenset())[()][1]


def all_cyclic(vertices, edges, bags, links, pins):
    """Probability that each pinned standby belongs to a cyclic component."""
    vertices, pins = set(vertices), set(pins)
    if not pins <= vertices:
        raise ValueError("A pinned standby must be in the graph")
    extended = [set(bag) | pins for bag in bags]
    table = evaluate_decomposition(*decompose(vertices, edges, extended, links))
    return sum((mass for state, (mass, _) in table.items()
                if all(cyclic or pins.isdisjoint(block) for block, cyclic in state)), Fraction())


def treewidth_cut(vertices, endpoints, laws, plan, bags, links):
    """Tight price cut for options with up to two equally rewarded edges.

    Each independent route law contains (option scalar rewards, probability)
    pairs. The supplied decomposition covers the selected plan's graph.
    """
    vertices = set(vertices)
    if len(endpoints) != len(laws) or len(laws) != len(plan):
        raise ValueError("Require one reward law and one selected option per route")
    if any(not 0 <= a < len(menu) for a, menu in zip(plan, endpoints)):
        raise ValueError("Selected options must exist")
    if any(len(option) > 2 or not set(option) <= vertices for menu in endpoints for option in menu):
        raise ValueError("Options may have up to two eligible standbys in the graph")
    selected = [menu[a] for menu, a in zip(endpoints, plan)]
    anchors = [(edge[0], edge[-1]) if edge else None for edge in selected]
    levels = sorted({Fraction(z) for law in laws for rewards, _ in law for z in rewards if z > 0})
    laws = [tuple((tuple(map(Fraction, rewards)), Fraction(mass))
                  for rewards, mass in law) for law in laws]
    if any(sum(p for _, p in law) != 1 or any(len(z) != len(menu) or p < 0 for z, p in law)
           for law, menu in zip(laws, endpoints)):
        raise ValueError("Require a probability law on each route's option rewards")
    coefficients = [[Fraction() for _ in menu] for menu in endpoints]
    previous = intercept = Fraction()

    for level in levels:
        width = level - previous
        previous = level
        edges = [(*edge, sum(mass for rewards, mass in law if rewards[a] >= level))
                 if edge else None for edge, law, a in zip(anchors, laws, plan)]
        active_edges = [edge for edge in edges if edge is not None]
        intercept += width * sum(all_cyclic(vertices, active_edges, bags, links, (b,)) for b in vertices)
        for i, (menu, law, a) in enumerate(zip(endpoints, laws, plan)):
            for c, pins in enumerate(menu):
                if not pins:
                    continue
                masses = [Fraction(), Fraction()]
                for rewards, mass in law:
                    if rewards[c] >= level:
                        masses[int(rewards[a] >= level)] += mass
                for present, mass in enumerate(masses):
                    if mass:
                        conditioned = active_edges
                        if edges[i] is not None:
                            u, v, _ = edges[i]
                            conditioned = [(*edge[:2], present) if j == i else edge
                                           for j, edge in enumerate(edges) if edge is not None]
                        probability = all_cyclic(vertices, conditioned, bags, links, pins)
                        coefficients[i][c] += width * mass * (1 - probability)
    value = intercept + sum(row[a] for row, a in zip(coefficients, plan))
    return intercept, tuple(x for row in coefficients for x in row), value
