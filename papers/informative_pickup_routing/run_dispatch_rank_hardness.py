"""Exact arithmetic checks for the sparse expected-rank reduction."""

from collections import Counter
from fractions import Fraction
from itertools import combinations, product
from math import ceil, comb, floor, prod


def union_data(vertices, edges):
    parent = list(range(vertices))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for u, v in edges:
        parent[root(u)] = root(v)
    sizes = Counter(root(i) for i in range(vertices))
    counts = Counter(root(u) for u, _ in edges)
    return (sizes[root(0)] - 1 == counts[root(0)],
            sum(min(size, counts[k]) for k, size in sizes.items()), sizes[root(0)])


def graph(n, conflicts):
    degrees = Counter(v for edge in conflicts for v in edge)
    degree = max(degrees.values(), default=0)
    edges = [(0, v, 0) for v in range(1, n + 1)]
    edges += [(u, v, 1) for u, v in conflicts]
    nodes = n + 1
    for v in range(1, n + 1):
        for _ in range(degree - degrees[v]):
            edges.append((v, nodes, 1))
            nodes += 1
    edges += [(v, v, 2) for v in range(1, nodes)]
    return nodes, edges, degree


def split_vertices(nodes, edges):
    half_edges = [[] for _ in range(nodes)]
    for i, (u, v, _) in enumerate(edges):
        half_edges[u].append((i, 0))
        half_edges[v].append((i, 1))
    ports, result = {}, []
    fresh = 1  # Node 0 is the free root endpoint.
    for u, uses in enumerate(half_edges):
        previous = 0 if u == 0 else None
        for end in uses:
            if previous is not None:
                result.append((previous, fresh, 3))
            ports[end] = fresh
            previous = fresh
            fresh += 1
    result[:0] = [(ports[i, 0], ports[i, 1], kind) for i, (_, _, kind) in enumerate(edges)]
    return fresh, result


def moments(nodes, typed, widths):
    """Compute exact gadget moments by enumerating small base states only."""
    lengths = [widths[category] for _, _, category in typed]
    opened = [2**length - 1 for length in lengths]
    m = sum(lengths)
    numerator, real = 0, 0
    for bits in product((False, True), repeat=len(typed)):
        numerator_mass = prod(1 if active else q for active, q in zip(bits, opened))
        outcome = [(u, v) for (u, v, _), active in zip(typed, bits) if active]
        tree, rank, _ = union_data(nodes, outcome)
        numerator += numerator_mass * tree
        real += numerator_mass * rank
    return (m, Fraction(numerator, 2**m),
            Fraction(m, 2) - sum(Fraction(1, 2**length) for length in lengths)
            + Fraction(real, 2**m))


def recover(real, m, ell):
    shifted = real - Fraction(ell, 2)
    baseline = Fraction(ceil(shifted * 2**m), 2**m)
    return 1 + 2**ell * (shifted - baseline)


def one_call_check(n, conflicts, *, split=True):
    nodes, base, degree = graph(n, conflicts)
    if split:
        nodes, typed = split_vertices(nodes, base)
        max_degree = Counter(v for u, v, _ in typed for v in (u, v))
        assert max(max_degree.values()) <= 3 and max_degree[0] <= 1
    else:
        typed = base
    caps = [sum(k == j for _, _, k in typed) for j in range(4)]
    shifts = [prod(size + 1 for size in caps[:j]) for j in range(4)]
    width = 2 * len(typed) + 4
    radix = 2**width
    m, original, mean = moments(nodes, typed, [width * s for s in shifts])
    ell = m + 3
    oracle = mean + Fraction(ell, 2) - Fraction(1, 2**ell) * (1 - original)
    value = recover(oracle, m, ell)
    terms = Counter()
    for powers in product(*(range(k + 1) for k in reversed(caps))):
        coefficient = floor(value + Fraction(1, 2))
        terms[powers[::-1]] = coefficient
        value = radix * (value - coefficient)
    assert value == 0

    # Expand z^a(1+z)^(n-a)(1-w)^b(1-t)^c and specialize u=1.
    counts = []
    for k in range(n + 1):
        target = degree * k
        total = sum(coef * comb(n-a, k-a) * comb(b, target) * comb(c, k)
                    for (a, b, c, _), coef in terms.items() if a <= k
                    and b >= target and c >= k)
        counts.append((-1)**(target+k)*total)
    conflict = set(conflicts)
    independent = [sum(not any(pair in conflict for pair in combinations(chosen, 2))
                       for chosen in combinations(range(1, n+1), k)) for k in range(n+1)]
    assert counts == independent


def verify_root_cycle():
    # Directly enumerate one expanded graph, including the root tag: a
    # triangle meeting a stochastic path. No gadget expectation is assumed.
    base = [(0, 1), (1, 2)]
    m, ell = len(base), len(base) + 3
    tag = [(a, b) for a, b in zip((0, 3, 4, 5, 6), (3, 4, 5, 6, 0))]
    true = Fraction(0)
    for state in product((False, True), repeat=m + ell):
        edges = [edge for edge, use in zip(base + tag, state) if use]
        true += Fraction(union_data(7, edges)[1], 2**(m+ell))
    assert recover(true, m, ell) == 1

    # A base triangle shares only its root with the tag. Both trees and
    # cyclic components occur at the root.
    base = [(0, 1), (1, 2), (2, 0)]
    m, ell = len(base), len(base) + 3
    walk = (0, 3, 4, 5, 6, 7, 0)
    tag = list(zip(walk, walk[1:]))
    true = Fraction(0)
    for state in product((False, True), repeat=m + ell):
        edges = [edge for edge, use in zip(base + tag, state) if use]
        true += Fraction(union_data(8, edges)[1], 2**(m+ell))
    assert recover(true, m, ell) == Fraction(7, 8)


if __name__ == "__main__":
    verify_root_cycle()
    for conflicts in ((), ((1, 2),)):
        one_call_check(2, conflicts)
    possible = tuple(combinations(range(1, 4), 2))
    for active in product((False, True), repeat=len(possible)):
        one_call_check(3, tuple(edge for edge, use in zip(possible, active) if use), split=False)
    print("Exact arithmetic verified root-tag decoding on two expanded graphs.")
    print("The radix reduction recovered all independent-set counts on ten graphs, including two with vertex splitting.")
