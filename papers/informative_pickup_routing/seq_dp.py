"""Module 3 of the sequential extension (SEQ_MODEL.md section 6, gate G2): exact dynamic programme for small single-courier cells.

Instance: one courier of a cell with 3..7 pending tasks whose tasks span at most 3 distinct known areas (tasks with an
unknown area are deterministic with volume 1).  The start is the courier position at the snapshot minute; the depot is
the region centre.  The information state is the set S of training rows (bitmask over the 92 rows of the prior) that
are consistent with every revealed area value (exact equality).  Each row has equal weight 1/R.

Volumes: v_j = 1 + X_a / n_a for a task of area a (n_a: region pending count of a at the snapshot, from the cell).
Visiting a task of area a reveals X_a; the visit's immediate cost depends only on X_a, so the expectation after a visit
is a weighted sum over the groups of S that share the value of X_a.

Travel and time: minutes(a, b) of run_lade_appointment_audit (25 km/h); km = minutes * VEHICLE_SPEED / 60.
  * Arrival at task j at time T: service start = max(T, opened_j) (waiting allowed); late if start > due_j (1.5).
  * Service lasts SERVE (2) minutes.  The overflow detour is charged after the service start (see `visit`).
Overflow (load + v_j > Q): pick up Q - load, drive to depot, unload, drive back to j, pick up the remainder; repeat
while the remainder exceeds Q.  Each depot trip costs 2 * minutes(j, depot) of driving plus UNLOAD_TIME (= DWELL,
interpretation: the spec gives no unloading time; the audit's only dwell constant is DWELL); km 2 * km(j, depot).
Courier km cost 0.10 per km; the courier always ends by driving to the depot.
On-demand driver: fee 8 + 1.2 * 0.10 per km of its tour depot -> unvisited tasks in EDD order -> depot, starting at the
current time from the depot; its tasks can be late (1.5 each); its capacity is unlimited, so its cost does not depend on
volumes and handing off reveals nothing.

EDD order (used by the driver, V_EDD, V_FV): (due, distance from depot in minutes, index).  The spec's tie rule only
names "distance"; the depot distance is path-independent, which is why it is used.

Actions: at the start and after every completed visit: (a) visit an unvisited task, (b) preemptive return to the depot
(unload, load 0), not allowed when the courier is already at the depot after a return, (c) hand all unvisited tasks to
the driver.  Decision epochs also follow a return (only (b) is excluded there); see the report for why this choice
does not change V_DP (a return followed by a hand-off is never cheaper than a hand-off at once).

Quantities (all expectations over the R training rows, equal weights):
  V_DP   optimal fully adaptive policy (recursion over (visited, location, time, load, S), memoised);
  V_PI   mean over rows of the optimal cost when that row is known at the start (exhaustive over action sequences,
         memoised on the deterministic state);
  V_FIX  min over fixed visiting orders of the expected cost with adaptive returns and hand-offs;
  V_FV   the submitted model: first task fixed without information; after it one decision (hand all remaining tasks
         to the driver, or continue in EDD order with forced overflow only);
  V_EDD  EDD order, forced overflow only.
Ordering that must hold: V_PI <= V_DP <= V_FIX <= V_FV (V_FIX <= V_FV holds because V_FV's policies are a subset of
the adaptive fixed-order policies).  solve_instance reports violations instead of raising.
"""

from __future__ import annotations

import itertools
import math
import time as timer
from dataclasses import dataclass

import numpy as np

import run_lade_appointment_audit as A
from seq_cells import Cell, Task

COST_KM = 0.10
LATE_COST = 1.5
DRIVER_FEE = 8.0
DRIVER_KM_RATE = 1.2 * COST_KM
SERVE = A.SERVE
UNLOAD_TIME = A.DWELL          # minutes per depot trip for unloading (interpretation, see module docstring)
STATE_LIMIT = 2_000_000
EPS = 1e-12
TOL = 1e-9
MIN_TASKS, MAX_TASKS, MAX_AREAS = 3, 7, 3
INF = math.inf


class StateLimitExceeded(RuntimeError):
    """The exact DP memo exceeded STATE_LIMIT."""


class TimeBudgetExceeded(RuntimeError):
    """The wall-clock deadline passed during solving."""


@dataclass
class Instance:
    city: str
    region: str
    day_label: str
    hour: int
    courier_id: str
    planning: float          # absolute snapshot minute
    position: tuple          # courier (lng, lat) at the snapshot
    depot: tuple             # region centre (lng, lat)
    capacity: float          # Q (courier capacity, whole parcels)
    tasks: list              # list[Task]; Task.aoi None for unknown area
    areas: list              # sorted known areas of the instance (strings)
    n_area: list             # region pending count per instance area, same order as `areas`
    prior: np.ndarray        # shape (R, len(areas)): training-day counts, restricted to the instance areas
    weights: object = None   # optional row probabilities (S2 scenario tables); None = equal weights (G2 / S1)


def make_instances(cell: Cell, centres: dict, max_areas: int = MAX_AREAS):
    """Yield one Instance per eligible courier of a cell.

    Eligible: 3 <= number of pending tasks <= 7 and at most 3 distinct known areas.  `centres` maps region -> depot
    (the region centre, computed by run_seq_g2.region_centres; a Cell does not carry it).
    """
    for courier in cell.couriers:
        n = len(courier.tasks)
        if not (MIN_TASKS <= n <= MAX_TASKS):
            continue
        known = sorted({t.aoi for t in courier.tasks if t.aoi is not None})
        if len(known) > max_areas:
            continue
        col = np.asarray([cell.areas.index(a) for a in known], dtype=int)
        prior = np.ascontiguousarray(cell.prior[:, col]) if len(col) else np.zeros((cell.prior.shape[0], 0))
        yield Instance(city=cell.city, region=cell.region, day_label=cell.day_label, hour=cell.hour,
                       courier_id=courier.id, planning=float(cell.planning), position=tuple(courier.position),
                       depot=tuple(centres[cell.region]), capacity=float(courier.capacity), tasks=list(courier.tasks),
                       areas=known, n_area=[int(cell.n_area[a]) for a in known], prior=prior)


class _Solver:
    """All solution methods for one Instance.  Node ids: tasks 0..n-1, depot n, courier start n+1."""

    def __init__(self, inst: Instance, deadline=None, driver_fee=DRIVER_FEE, area_handoff=False, weights=None):
        self.inst = inst
        self.deadline = deadline
        self.driver_fee = float(driver_fee)
        self.area_handoff = bool(area_handoff)
        tasks = inst.tasks
        n = self.n = len(tasks)
        self.D = n
        self.START = n + 1
        coords = [tuple(t.stop) for t in tasks] + [tuple(inst.depot), tuple(inst.position)]
        m = n + 2
        self.M = [[0.0 if i == j else A.minutes(coords[i], coords[j]) for j in range(m)] for i in range(m)]
        speed = A.VEHICLE_SPEED
        self.K = [[self.M[i][j] * speed / 60.0 for j in range(m)] for i in range(m)]
        self.opened = [float(t.opened) for t in tasks]
        self.due = [float(t.due) for t in tasks]
        self.aoi = [inst.areas.index(t.aoi) if t.aoi is not None else -1 for t in tasks]
        self.nA = inst.n_area
        self.Q = float(inst.capacity)
        if self.Q <= 0:
            raise ValueError("capacity must be positive")
        self.t0 = float(inst.planning)
        prior = np.asarray(inst.prior, dtype=float)
        self.prior = prior
        self.R = prior.shape[0]
        self.full = (1 << self.R) - 1
        # Row weights.  None (default): equal weights, and every expectation uses the exact bit-count ratios of the
        # G2/S1 code.  Otherwise normalised probabilities; a zero-probability row is not allowed (drop it upstream).
        if weights is None:
            weights = inst.weights
        if weights is None:
            self.uniform = True
            self.w = None
        else:
            wv = [float(x) for x in np.asarray(weights, dtype=float).ravel()]
            if len(wv) != self.R or min(wv) <= 0.0:
                raise ValueError("weights must have one strictly positive entry per prior row")
            tot = sum(wv)
            self.uniform = False
            self.w = [x / tot for x in wv]
        self._wc = {}
        self.vals, self.masks = [], []
        for a in range(prior.shape[1]):
            col = prior[:, a]
            vals = sorted({float(x) for x in col})
            masks = {}
            for x in vals:
                mk = 0
                for r in np.flatnonzero(col == x):
                    mk |= 1 << int(r)
                masks[x] = mk
            self.vals.append(vals)
            self.masks.append(masks)
        self.drv_cache = {}

    # ----- primitives -------------------------------------------------------------------------------------------
    def _tick(self):
        if self.deadline is not None and timer.perf_counter() > self.deadline:
            raise TimeBudgetExceeded("instance exceeded its time budget")

    def volume(self, j, x):
        """Volume of task j given the value x of its area (ignored for unknown areas)."""
        a = self.aoi[j]
        if a < 0:
            return 1.0
        return 1.0 + float(x) / self.nA[a]

    def vol_row(self, j, r):
        a = self.aoi[j]
        if a < 0:
            return 1.0
        return 1.0 + float(self.prior[r, a]) / self.nA[a]

    def split(self, S, j):
        """Groups of S by the value of task j's area: list of (subset bitmask, value); [(S, None)] if unknown area."""
        a = self.aoi[j]
        if a < 0:
            return [(S, None)]
        out = []
        masks = self.masks[a]
        for x in self.vals[a]:
            g = S & masks[x]
            if g:
                out.append((g, x))
        return out

    def visit(self, loc, time, load, j, v):
        """Visit task j from node `loc` at `time` with `load`, volume v.  Returns (cost, completion time, load)."""
        M, K, D = self.M, self.K, self.D
        arrive = time + M[loc][j]
        start = arrive if arrive > self.opened[j] else self.opened[j]
        late = LATE_COST if start > self.due[j] else 0.0
        Q = self.Q
        if load + v > Q + EPS:
            rem = v - (Q - load)          # first pickup fills the vehicle
            trips = 1
            while rem > Q + EPS:          # each further depot trip picks up Q
                rem -= Q
                trips += 1
            new_load = max(rem, 0.0)
            km_detour = trips * 2.0 * K[j][D]
            t_detour = trips * (2.0 * M[j][D] + UNLOAD_TIME)
        else:
            new_load = load + v
            km_detour = 0.0
            t_detour = 0.0
        cost = COST_KM * (K[loc][j] + km_detour) + late
        return cost, start + SERVE + t_detour, new_load

    def driver_cost(self, nodes, T):
        """On-demand driver: depot at time T -> nodes in EDD order -> depot.  Fee + 1.2 * 0.10 per km + late costs."""
        key = (tuple(sorted(nodes)), T)
        hit = self.drv_cache.get(key)
        if hit is not None:
            return hit
        D = self.D
        order = sorted(nodes, key=lambda j: (self.due[j], self.M[j][D], j))
        t, loc, km, late = T, D, 0.0, 0
        for j in order:
            arrive = t + self.M[loc][j]
            km += self.K[loc][j]
            start = arrive if arrive > self.opened[j] else self.opened[j]
            if start > self.due[j]:
                late += 1
            t = start + SERVE
            loc = j
        km += self.K[loc][D]
        val = self.driver_fee + DRIVER_KM_RATE * km + LATE_COST * late
        self.drv_cache[key] = val
        return val

    def edd_order(self, nodes):
        D = self.D
        return tuple(sorted(nodes, key=lambda j: (self.due[j], self.M[j][D], j)))

    def forced_run(self, order, loc, time, load, r):
        """Cost of visiting `order` in sequence for row r with forced overflow only, then driving to the depot."""
        total = 0.0
        for j in order:
            c, time, load = self.visit(loc, time, load, j, self.vol_row(j, r))
            total += c
            loc = j
        total += COST_KM * self.K[loc][self.D]
        return total

    def rows_of(self, S):
        return [r for r in range(self.R) if (S >> r) & 1]

    def wsum(self, S):
        """Total row weight of the bitmask S (equal weights: the row count)."""
        if self.uniform:
            return S.bit_count()
        v = self._wc.get(S)
        if v is None:
            v = 0.0
            x = S
            while x:
                low = x & -x
                v += self.w[low.bit_length() - 1]
                x ^= low
            self._wc[S] = v
        return v

    def frac(self, Sg, S):
        """Conditional probability of the subset Sg given S (normalised row weights of the current set)."""
        if self.uniform:
            return Sg.bit_count() / S.bit_count()
        return self.wsum(Sg) / self.wsum(S)

    def mean_over(self, S, fn):
        """Average of fn(r) over the rows r of S with the row weights of S (equal weights: plain mean)."""
        rows = self.rows_of(S)
        if self.uniform:
            return sum(fn(r) for r in rows) / len(rows)
        return sum(self.w[r] * fn(r) for r in rows) / self.wsum(S)

    def handoff_groups(self, nodes):
        """Area hand-off options: (area index, tasks of that known area among nodes), in area order.  Unknown-area
        tasks are never handed off."""
        out = {}
        for j in nodes:
            a = self.aoi[j]
            if a >= 0:
                out.setdefault(a, []).append(j)
        return [(a, out[a]) for a in sorted(out)]

    # ----- V_DP -------------------------------------------------------------------------------------------------
    def dp(self):
        memo = {}
        D = self.D
        n = self.n

        def V(mask, loc, time, load, S):
            key = (mask, loc, round(time, 3), round(load, 6), S)
            hit = memo.get(key)
            if hit is not None:
                return hit
            U = [j for j in range(n) if not (mask >> j) & 1]
            back = COST_KM * self.K[loc][D]
            if not U:
                val = back
            else:
                best = back + self.driver_cost(U, time)
                if loc != D:
                    best = min(best, back + V(mask, D, time + self.M[loc][D], 0.0, S))
                if self.area_handoff:
                    for a, ts in self.handoff_groups(U):
                        bits = sum(1 << j for j in ts)
                        cand = self.driver_cost(ts, time) + V(mask | bits, loc, time, load, S)
                        if cand < best:
                            best = cand
                for j in U:
                    tot = 0.0
                    for Sg, x in self.split(S, j):
                        c, comp, ln = self.visit(loc, time, load, j, self.volume(j, x))
                        tot += self.frac(Sg, S) * (c + V(mask | (1 << j), j, comp, ln, Sg))
                    if tot < best:
                        best = tot
                val = best
            memo[key] = val
            if len(memo) > STATE_LIMIT:
                raise StateLimitExceeded(f"DP memo exceeded {STATE_LIMIT} states")
            if len(memo) % 2048 == 0:
                self._tick()
            return val

        val = V(0, self.START, self.t0, 0.0, self.full)
        return val, len(memo)

    # ----- V_PI -------------------------------------------------------------------------------------------------
    def perfect_information_row(self, r):
        """Optimal deterministic cost when row r's volumes are known at the start.  Exhaustive over the same action
        set (visit / return / hand-off), memoised on the deterministic state."""
        memo = {}
        D = self.D
        n = self.n

        def W(mask, loc, time, load):
            key = (mask, loc, round(time, 3), round(load, 6))
            hit = memo.get(key)
            if hit is not None:
                return hit
            U = [j for j in range(n) if not (mask >> j) & 1]
            back = COST_KM * self.K[loc][D]
            if not U:
                val = back
            else:
                best = back + self.driver_cost(U, time)
                if loc != D:
                    best = min(best, back + W(mask, D, time + self.M[loc][D], 0.0))
                if self.area_handoff:
                    for a, ts in self.handoff_groups(U):
                        bits = sum(1 << j for j in ts)
                        best = min(best, self.driver_cost(ts, time) + W(mask | bits, loc, time, load))
                for j in U:
                    c, comp, ln = self.visit(loc, time, load, j, self.vol_row(j, r))
                    best = min(best, c + W(mask | (1 << j), j, comp, ln))
                val = best
            memo[key] = val
            if len(memo) % 2048 == 0:
                self._tick()
            return val

        return W(0, self.START, self.t0, 0.0)

    # ----- V_FIX ------------------------------------------------------------------------------------------------
    def fixed_value(self, memo, rem, loc, time, load, S):
        """Optimal expected cost from a state when the visiting order is the tuple `rem` (returns and hand-offs
        adaptive).  Area hand-offs (if enabled) remove that area's tasks from `rem` and keep the order of the rest."""
        D = self.D
        if not rem:
            return COST_KM * self.K[loc][D]
        key = (rem, loc, round(time, 3), round(load, 6), S)
        hit = memo.get(key)
        if hit is not None:
            return hit
        back = COST_KM * self.K[loc][D]
        best = back + self.driver_cost(rem, time)
        if loc != D:
            best = min(best, back + self.fixed_value(memo, rem, D, time + self.M[loc][D], 0.0, S))
        if self.area_handoff:
            for a, ts in self.handoff_groups(rem):
                rem2 = tuple(j for j in rem if self.aoi[j] != a)
                cand = self.driver_cost(ts, time) + self.fixed_value(memo, rem2, loc, time, load, S)
                if cand < best:
                    best = cand
        j = rem[0]
        tot = 0.0
        for Sg, x in self.split(S, j):
            c, comp, ln = self.visit(loc, time, load, j, self.volume(j, x))
            tot += self.frac(Sg, S) * (c + self.fixed_value(memo, rem[1:], j, comp, ln, Sg))
        best = min(best, tot)
        memo[key] = best
        if len(memo) % 2048 == 0:
            self._tick()
        return best

    def fixed_order(self):
        """min over permutations of the expected cost with the order fixed and returns / hand-offs adaptive."""
        memo = {}
        best = INF
        for perm in itertools.permutations(range(self.n)):
            best = min(best, self.fixed_value(memo, perm, self.START, self.t0, 0.0, self.full))
        return best

    # ----- V_FV -------------------------------------------------------------------------------------------------
    def first_then_edd(self):
        """Submitted model: first task fixed without information; then one decision given what it revealed: hand all
        remaining tasks to the driver, or continue in EDD order with forced overflow only."""
        D = self.D
        n = self.n
        edd = self.edd_order(range(n))
        best = INF
        for a in range(n):
            rest = tuple(j for j in edd if j != a)
            tot = 0.0
            for Sg, x in self.split(self.full, a):
                c, comp, ln = self.visit(self.START, self.t0, 0.0, a, self.volume(a, x))
                hand = COST_KM * self.K[a][D] + self.driver_cost(rest, comp)
                cont = self.mean_over(Sg, lambda r: self.forced_run(rest, a, comp, ln, r))
                tot += self.frac(Sg, self.full) * (c + min(hand, cont))
            self._tick()
            if tot < best:
                best = tot
        return best


    # ----- first action of V_DP ----------------------------------------------------------------------------------
    def first_action_is_handoff(self, v_dp):
        """1 when handing all tasks to the driver at the start is an optimal action (value within TOL of V_DP; a tie
        with a visit or a return counts as 1), else 0.  Reads the DP's own hand-off value; V_DP is not changed."""
        D = self.D
        hand = COST_KM * self.K[self.START][D] + self.driver_cost(list(range(self.n)), self.t0)
        return int(hand <= v_dp + TOL)

    # ----- row-vectorised primitives for the open-loop plan (same arithmetic as visit / driver_cost) ------------
    def _vol_all(self, j):
        """Volume of task j for every training row (array of length R); equals volume(j, prior[r, a]) row by row."""
        a = self.aoi[j]
        if a < 0:
            return np.ones(self.R)
        return 1.0 + self.prior[:, a] / self.nA[a]

    def visit_rows(self, loc, time, load, j, v):
        """Vector form of `visit`: time, load and v are arrays over rows.  Returns (cost, completion, load) arrays."""
        M, K, D = self.M, self.K, self.D
        arrive = time + M[loc][j]
        opened = self.opened[j]
        start = np.where(arrive > opened, arrive, opened)
        late = np.where(start > self.due[j], LATE_COST, 0.0)
        Q = self.Q
        over = load + v > Q + EPS
        rem = v - (Q - load)
        trips = np.ones(self.R)
        while True:
            m = over & (rem > Q + EPS)
            if not m.any():
                break
            rem = np.where(m, rem - Q, rem)
            trips = trips + m
        new_load = np.where(over, np.maximum(rem, 0.0), load + v)
        km_detour = np.where(over, trips * 2.0 * K[j][D], 0.0)
        t_detour = np.where(over, trips * (2.0 * M[j][D] + UNLOAD_TIME), 0.0)
        cost = COST_KM * (K[loc][j] + km_detour) + late
        return cost, start + SERVE + t_detour, new_load

    def driver_rows(self, nodes, T):
        """Vector form of `driver_cost` for start times T (array over rows); nodes in EDD order as in driver_cost."""
        D = self.D
        order = sorted(nodes, key=lambda j: (self.due[j], self.M[j][D], j))
        R = self.R
        t = T
        loc = D
        km = np.zeros(R)
        late = np.zeros(R)
        for j in order:
            arrive = t + self.M[loc][j]
            km = km + self.K[loc][j]
            start = np.where(arrive > self.opened[j], arrive, self.opened[j])
            late = late + (start > self.due[j])
            t = start + SERVE
            loc = j
        km = km + self.K[loc][D]
        return self.driver_fee + DRIVER_KM_RATE * km + LATE_COST * late

    # ----- V_OL: best open-loop plan ---------------------------------------------------------------------------
    def open_loop(self):
        """No-learning control.  A plan is a permutation of the tasks, a set of return points (a return to the depot
        is made before visiting the task at that position, unless the courier is already at the depot) and a hand-off
        index k (the tasks at positions k, k+1, ... go to the on-demand driver, started from the depot at the time the
        courier reaches position k, after the courier's drive back to the depot; k = n means no hand-off).  A plan
        is fixed before any volume is seen; it is evaluated row by row with forced overflow and averaged with equal
        weights.  Enumerated as a recursion over prefixes, carrying per-row (time, load, cost) arrays.  Returns the
        minimum over plans.  The depot-return and hand-off options coincide with those of the DP, so V_DP <= V_OL."""
        D, n, M, K = self.D, self.n, self.M, self.K
        R = self.R
        zeros = np.zeros(R)
        vols = [self._vol_all(j) for j in range(n)]
        best = [INF]

        wvec = None if self.uniform else np.asarray(self.w, dtype=float)

        def total_of(total):
            return total.sum() / R if wvec is None else wvec @ total

        def consider(total):
            val = float(total.sum()) / R if wvec is None else float(wvec @ total)
            if val < best[0]:
                best[0] = val

        def rec(mask, loc, time, load, cost):
            self._tick()
            # Every cost term is non-negative, so the expected cost so far bounds every completion from below: a prefix
            # that already reaches the incumbent cannot yield a strictly better plan (exact pruning).
            partial = float(total_of(cost))
            if partial >= best[0]:
                return
            U = [j for j in range(n) if not (mask >> j) & 1]
            back = COST_KM * K[loc][D]
            if not U:
                consider(cost + back)
                return
            consider(cost + back + self.driver_rows(U, time))
            if self.area_handoff:
                for a, ts in self.handoff_groups(U):
                    bits = sum(1 << j for j in ts)
                    rec(mask | bits, loc, time, load, cost + self.driver_rows(ts, time))
            for j in U:
                c, comp, ln = self.visit_rows(loc, time, load, j, vols[j])
                rec(mask | (1 << j), j, comp, ln, cost + c)
                if loc != D:
                    t1 = time + M[loc][D]
                    c, comp, ln = self.visit_rows(D, t1, zeros, j, vols[j])
                    rec(mask | (1 << j), j, comp, ln, cost + back + c)

        rec(0, self.START, np.full(R, self.t0), zeros, zeros)
        return best[0]


def solve_instance(inst: Instance, deadline=None, driver_fee=DRIVER_FEE, open_loop=False, area_handoff=False,
                   weights=None) -> dict:
    """Solve the five quantities of SEQ_MODEL.md section 6 for one instance.

    Returns V_PI, V_DP, V_FIX, V_FV, V_EDD, the number of DP states, runtime (seconds), the first-action flag
    `first_handoff` (1 when a hand-off is an optimal action at the start), and violation flags (1 when an ordering that
    must hold fails by more than TOL).  Violations are reported, not raised.

    driver_fee: on-demand driver fee (default DRIVER_FEE = 8.0, the submitted value); open_loop: also compute V_OL
    (key "V_OL"; absent when False).  Defaults reproduce the earlier outputs exactly.
    """
    t_start = timer.perf_counter()
    s = _Solver(inst, deadline, driver_fee=driver_fee, area_handoff=area_handoff, weights=weights)
    edd = s.edd_order(range(s.n))
    v_edd = s.mean_over(s.full, lambda r: s.forced_run(edd, s.START, s.t0, 0.0, r))
    v_pi = s.mean_over(s.full, s.perfect_information_row)
    v_dp, states = s.dp()
    first_handoff = s.first_action_is_handoff(v_dp)
    v_fix = s.fixed_order()
    v_fv = s.first_then_edd()
    out = {
        "V_PI": v_pi, "V_DP": v_dp, "V_FIX": v_fix, "V_FV": v_fv, "V_EDD": v_edd,
        "first_handoff": first_handoff,
        "states": states,
        "viol_pi_dp": int(v_pi > v_dp + TOL),
        "viol_dp_fix": int(v_dp > v_fix + TOL),
        "viol_dp_fv": int(v_dp > v_fv + TOL),
        "viol_fix_fv": int(v_fix > v_fv + TOL),
    }
    if open_loop:
        v_ol = s.open_loop()
        out["V_OL"] = v_ol
        out["viol_dp_ol"] = int(v_dp > v_ol + TOL)
        out["viol_pi_ol"] = int(v_pi > v_ol + TOL)
        out["viol_fix_ol"] = int(v_fix > v_ol + TOL)
        out["viol_ol_edd"] = int(v_ol > v_edd + TOL)
    out["seconds"] = timer.perf_counter() - t_start
    return out
