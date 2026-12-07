"""Plans, execution rule and local search for one trip (PROJECT.md section 10).

Universe: index 0 = station (depot proxy), 1..N-1 AOIs (the last one is the "other" bucket).
``D`` is the (N, N) km matrix (haversine x 1.3).

A plan is an integer sequence over nodes; 0 inside the sequence is a PLANNED station visit (the
vehicle drives there and unloads its pickups; travel cost only).

Execution rule (identical for every arm), for realised pickups ``p`` and deliveries ``deliv``:
 1. The vehicle leaves the station with all deliveries of the trip on board.  Effective capacity is
    ``Qe = max(Q, total_deliveries + 1)``: a vehicle must be able to carry its own manifest (the
    +1 guarantees every forced return makes progress).
 2. Plan nodes with neither deliveries nor realised pickups are skipped.
 3. Nodes with realised pickups (or deliveries) that are not in the plan are inserted, one at a
    time in order of decreasing pickups (ties: lower index), at the cheapest position of the current
    route (station visits included).
 4. The route is driven in order.  At a node the deliveries are unloaded, then the pickups are
    loaded; the part that does not fit under ``Qe`` is handled by forced station round trips from
    that node: each costs 2 d(node, station) + h, empties the pickups on board and loads the next
    chunk.  Planned station visits cost only the travel and empty the pickups on board.
 5. The vehicle returns to the station.
Cost = km driven + h per forced round trip (h in km-equivalents).
"""
from __future__ import annotations

import time

import numpy as np
from numba import njit


# ------------------------------------------------------------------ execution
@njit(cache=True)
def run_one(seq, deliv, p, D, Q, h):
    """Realised (cost, number of forced returns) of ``seq`` for one pickup vector ``p``."""
    N = D.shape[0]
    n = len(seq)
    inseq = np.zeros(N, np.bool_)
    route = np.empty(n + N + 1, np.int64)
    m = 0
    dtot = 0
    for i in range(N):
        dtot += deliv[i]
    for i in range(n):
        x = seq[i]
        if x == 0:
            route[m] = 0
            m += 1
        else:
            inseq[x] = True
            if deliv[x] > 0 or p[x] > 0:
                route[m] = x
                m += 1
    cnt = 0
    off = np.empty(N, np.int64)
    key = np.empty(N, np.int64)
    for x in range(1, N):
        if (p[x] > 0 or deliv[x] > 0) and not inseq[x]:
            off[cnt] = x
            key[cnt] = -p[x]
            cnt += 1
    if cnt > 0:
        order = np.argsort(key[:cnt], kind="mergesort")
        for oi in range(cnt):
            x = off[order[oi]]
            best = 1e18
            bpos = 0
            prev = 0
            for pos in range(m + 1):
                nxt = route[pos] if pos < m else 0
                c = D[prev, x] + D[x, nxt] - D[prev, nxt]
                if c < best - 1e-12:
                    best = c
                    bpos = pos
                prev = nxt
            for q in range(m, bpos, -1):
                route[q] = route[q - 1]
            route[bpos] = x
            m += 1
    Qe = Q if Q > dtot + 1 else dtot + 1
    loc = 0
    rem = dtot
    load = dtot
    cost = 0.0
    nret = 0
    for i in range(m):
        x = route[i]
        cost += D[loc, x]
        loc = x
        if x == 0:
            load = rem
            continue
        rem -= deliv[x]
        load -= deliv[x]
        left = p[x]
        take = Qe - load
        if take > left:
            take = left
        load += take
        left -= take
        while left > 0:
            cost += 2.0 * D[x, 0] + h
            nret += 1
            load = rem
            take = Qe - load
            if take > left:
                take = left
            load += take
            left -= take
    cost += D[loc, 0]
    return cost, nret


@njit(cache=True)
def eval_plan(seq, deliv, P, D, Q, h):
    """Mean realised cost over the rows of P and the mean number of forced returns."""
    S = P.shape[0]
    tot = 0.0
    nr = 0.0
    for s in range(S):
        c, r = run_one(seq, deliv, P[s], D, Q, h)
        tot += c
        nr += r
    return tot / S, nr / S


def cost_and_returns(seq, deliv, P, D, Q, h):
    """Per-scenario (cost, forced returns) arrays (for reporting and tests)."""
    P = np.atleast_2d(P)
    out = np.array([run_one(np.asarray(seq, np.int64), deliv, P[s], D, float(Q), float(h)) for s in range(len(P))])
    return out[:, 0], out[:, 1]


# ------------------------------------------------------------------ construction
def initial_tour(nodes, D) -> np.ndarray:
    """Nearest-neighbour tour from the station over ``nodes``, improved by distance-only 2-opt.

    Identical for every arm (the common starting plan)."""
    nodes = [int(x) for x in nodes]
    if len(nodes) <= 2:
        return np.array(nodes, np.int64)
    left = set(nodes)
    tour, cur = [], 0
    while left:
        nxt = min(sorted(left), key=lambda x: D[cur, x])
        tour.append(nxt)
        left.remove(nxt)
        cur = nxt
    return _two_opt_dist(np.array(tour, np.int64), D)


@njit(cache=True)
def _two_opt_dist(t, D):
    n = len(t)
    improved = True
    it = 0
    while improved and it < 50:
        improved = False
        it += 1
        for i in range(n - 1):
            for j in range(i + 1, n):
                a = 0 if i == 0 else t[i - 1]
                b = t[i]
                c = t[j]
                d = 0 if j == n - 1 else t[j + 1]
                if D[a, c] + D[b, d] < D[a, b] + D[c, d] - 1e-9:
                    lo, hi = i, j
                    while lo < hi:
                        tmp = t[lo]
                        t[lo] = t[hi]
                        t[hi] = tmp
                        lo += 1
                        hi -= 1
                    improved = True
    return t


# ------------------------------------------------------------------ local search
@njit(cache=True)
def _ls_chunk(seq, cost0, deliv, P, D, Q, h, n_iter, seed, max_station):
    """``n_iter`` random moves (relocate, 2-opt, insert/remove station visit), accept-if-better."""
    np.random.seed(seed)
    cur = seq.copy()
    cur_cost = cost0
    for _ in range(n_iter):
        n = len(cur)
        r = np.random.random()
        cand = cur
        if r < 0.40 and n >= 2:                       # relocate
            i = np.random.randint(0, n)
            j = np.random.randint(0, n)
            if i == j:
                continue
            cand = np.empty(n, np.int64)
            x = cur[i]
            k = 0
            for a in range(n):
                if a == i:
                    continue
                if k == j:
                    cand[k] = x
                    k += 1
                cand[k] = cur[a]
                k += 1
            if k == n - 1:
                cand[k] = x
        elif r < 0.70 and n >= 2:                     # 2-opt (segment reversal)
            i = np.random.randint(0, n - 1)
            j = np.random.randint(i + 1, n)
            cand = cur.copy()
            lo, hi = i, j
            while lo < hi:
                tmp = cand[lo]
                cand[lo] = cand[hi]
                cand[hi] = tmp
                lo += 1
                hi -= 1
        elif r < 0.88:                                # insert a planned station visit
            ns = 0
            for a in range(n):
                if cur[a] == 0:
                    ns += 1
            if ns >= max_station:
                continue
            j = np.random.randint(0, n + 1)
            cand = np.empty(n + 1, np.int64)
            for a in range(j):
                cand[a] = cur[a]
            cand[j] = 0
            for a in range(j, n):
                cand[a + 1] = cur[a]
        else:                                         # remove a planned station visit
            ns = 0
            for a in range(n):
                if cur[a] == 0:
                    ns += 1
            if ns == 0:
                continue
            kth = np.random.randint(0, ns)
            cand = np.empty(n - 1, np.int64)
            k = 0
            seen = 0
            for a in range(n):
                if cur[a] == 0:
                    if seen == kth:
                        seen += 1
                        continue
                    seen += 1
                cand[k] = cur[a]
                k += 1
        c, _r = eval_plan(cand, deliv, P, D, Q, h)
        if c < cur_cost - 1e-9:
            cur = cand
            cur_cost = c
    return cur, cur_cost


def local_search(seq0, deliv, P, D, Q, h, n_iter: int = 300, seed: int = 0, max_station: int = 3,
                 time_cap: float = 20.0, chunk: int = 100):
    """Improve ``seq0`` under its own objective (mean realised cost over the rows of P).

    Same fixed ``n_iter`` for every arm; ``time_cap`` seconds is only a failsafe (the number of
    capped plans is reported by the caller).  Never returns a plan worse than ``seq0``.
    Returns (seq, cost, capped)."""
    P = np.atleast_2d(np.ascontiguousarray(P, dtype=np.int64))
    deliv = np.ascontiguousarray(deliv, dtype=np.int64)
    cur = np.asarray(seq0, np.int64).copy()
    cost, _ = eval_plan(cur, deliv, P, D, float(Q), float(h))
    t0, done, capped = time.time(), 0, False
    while done < n_iter:
        step = min(chunk, n_iter - done)
        cur, cost = _ls_chunk(cur, cost, deliv, P, D, float(Q), float(h), step, seed + done, max_station)
        done += step
        if time.time() - t0 > time_cap and done < n_iter:
            capped = True
            break
    return cur, float(cost), capped
