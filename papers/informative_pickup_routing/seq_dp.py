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


def make_instances(cell: Cell, centres: dict):
    """Yield one Instance per eligible courier of a cell.

    Eligible: 3 <= number of pending tasks <= 7 and at most 3 distinct known areas.  `centres` maps region -> depot
    (the region centre, computed by run_seq_g2.region_centres; a Cell does not carry it).
    """
    for courier in cell.couriers:
        n = len(courier.tasks)
        if not (MIN_TASKS <= n <= MAX_TASKS):
            continue
        known = sorted({t.aoi for t in courier.tasks if t.aoi is not None})
        if len(known) > MAX_AREAS:
            continue
        col = np.asarray([cell.areas.index(a) for a in known], dtype=int)
        prior = np.ascontiguousarray(cell.prior[:, col]) if len(col) else np.zeros((cell.prior.shape[0], 0))
        yield Instance(city=cell.city, region=cell.region, day_label=cell.day_label, hour=cell.hour,
                       courier_id=courier.id, planning=float(cell.planning), position=tuple(courier.position),
                       depot=tuple(centres[cell.region]), capacity=float(courier.capacity), tasks=list(courier.tasks),
                       areas=known, n_area=[int(cell.n_area[a]) for a in known], prior=prior)


class _Solver:
    """All solution methods for one Instance.  Node ids: tasks 0..n-1, depot n, courier start n+1."""

    def __init__(self, inst: Instance, deadline=None):
        self.inst = inst
        self.deadline = deadline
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
        val = DRIVER_FEE + DRIVER_KM_RATE * km + LATE_COST * late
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
                nS = S.bit_count()
                for j in U:
                    tot = 0.0
                    for Sg, x in self.split(S, j):
                        c, comp, ln = self.visit(loc, time, load, j, self.volume(j, x))
                        tot += (Sg.bit_count() / nS) * (c + V(mask | (1 << j), j, comp, ln, Sg))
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
                for j in U:
                    c, comp, ln = self.visit(loc, time, load, j, self.vol_row(j, r))
                    best = min(best, c + W(mask | (1 << j), j, comp, ln))
                val = best
            memo[key] = val
            return val

        return W(0, self.START, self.t0, 0.0)

    # ----- V_FIX ------------------------------------------------------------------------------------------------
    def fixed_order(self):
        """min over permutations of the expected cost with the order fixed and returns / hand-offs adaptive."""
        memo = {}
        D = self.D

        def F(rem, loc, time, load, S):
            if not rem:
                return COST_KM * self.K[loc][D]
            key = (rem, loc, round(time, 3), round(load, 6), S)
            hit = memo.get(key)
            if hit is not None:
                return hit
            back = COST_KM * self.K[loc][D]
            best = back + self.driver_cost(rem, time)
            if loc != D:
                best = min(best, back + F(rem, D, time + self.M[loc][D], 0.0, S))
            j = rem[0]
            nS = S.bit_count()
            tot = 0.0
            for Sg, x in self.split(S, j):
                c, comp, ln = self.visit(loc, time, load, j, self.volume(j, x))
                tot += (Sg.bit_count() / nS) * (c + F(rem[1:], j, comp, ln, Sg))
            best = min(best, tot)
            memo[key] = best
            if len(memo) % 2048 == 0:
                self._tick()
            return best

        best = INF
        for perm in itertools.permutations(range(self.n)):
            best = min(best, F(perm, self.START, self.t0, 0.0, self.full))
        return best

    # ----- V_FV -------------------------------------------------------------------------------------------------
    def first_then_edd(self):
        """Submitted model: first task fixed without information; then one decision given what it revealed: hand all
        remaining tasks to the driver, or continue in EDD order with forced overflow only."""
        D = self.D
        n = self.n
        edd = self.edd_order(range(n))
        best = INF
        N = self.R
        for a in range(n):
            rest = tuple(j for j in edd if j != a)
            tot = 0.0
            for Sg, x in self.split(self.full, a):
                c, comp, ln = self.visit(self.START, self.t0, 0.0, a, self.volume(a, x))
                hand = COST_KM * self.K[a][D] + self.driver_cost(rest, comp)
                rows = self.rows_of(Sg)
                cont = sum(self.forced_run(rest, a, comp, ln, r) for r in rows) / len(rows)
                tot += (len(rows) / N) * (c + min(hand, cont))
            self._tick()
            if tot < best:
                best = tot
        return best


def solve_instance(inst: Instance, deadline=None) -> dict:
    """Solve the five quantities of SEQ_MODEL.md section 6 for one instance.

    Returns V_PI, V_DP, V_FIX, V_FV, V_EDD, the number of DP states, runtime (seconds) and violation flags (1 when an
    ordering that must hold fails by more than TOL).  Violations are reported, not raised.
    """
    t_start = timer.perf_counter()
    s = _Solver(inst, deadline)
    R = s.R
    edd = s.edd_order(range(s.n))
    v_edd = sum(s.forced_run(edd, s.START, s.t0, 0.0, r) for r in range(R)) / R
    v_pi = sum(s.perfect_information_row(r) for r in range(R)) / R
    v_dp, states = s.dp()
    v_fix = s.fixed_order()
    v_fv = s.first_then_edd()
    seconds = timer.perf_counter() - t_start
    return {
        "V_PI": v_pi, "V_DP": v_dp, "V_FIX": v_fix, "V_FV": v_fv, "V_EDD": v_edd,
        "states": states, "seconds": seconds,
        "viol_pi_dp": int(v_pi > v_dp + TOL),
        "viol_dp_fix": int(v_dp > v_fix + TOL),
        "viol_dp_fv": int(v_dp > v_fv + TOL),
        "viol_fix_fv": int(v_fix > v_fv + TOL),
    }
