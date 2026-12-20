"""Implementable policies P2-P5 of the semi-synthetic study S2 (SIM_SPEC section 5), valued exactly over the scenario table.

Every policy is a deterministic rule from the information state (unvisited set, location, time, load, posterior row set S)
to an action.  The action set is the one of the exact DP (seq_dp, area hand-off on): visit an unvisited task, return to
the depot (not when already there), hand all unvisited tasks to the on-demand driver, or hand all unvisited tasks of one
known area to the driver.  The policy value is the expected realised cost of its own choices, computed by recursion over
the states the policy reaches (not a minimum over actions, since the choice is fixed by the rule).

Rules (ties broken by a fixed order: visits by task index, then the return, then hand-offs: all remaining tasks, then one
known area at a time by area index; a candidate replaces the incumbent only when strictly smaller):

  Rollout policies (P2, P4, P5): one-step look-ahead.  For each candidate action a,
      Q(a) = immediate cost(a) + E[ base(successor) ],
  where the expectation over a visit's outcome uses the policy's posterior S (exact Bayes on the table), and base(.) is the
  base policy's value from the successor state.  The action with minimal Q is taken.

  P2  base = EDD order (remaining tasks) with optimal returns and hand-offs (fixed-order recourse, seq_dp.fixed_value),
      valued under the product of the prior marginals (areas independent, uniform over the 3^m level vectors), starting from
      the successor state with the full prior row set.  The base does not use the posterior S, so it does not value what
      a visit teaches about other areas (or about the same area; see the report).
  P5  base = the same EDD recourse valued under the current posterior S (updated as areas are revealed).
  P4  base = deterministic optimum of the remaining tasks at posterior-mean volumes (minimum over all orders, returns and
      hand-offs; the perfect-information recursion with mean volumes).

  P3  fixed-sequence recourse (BATON type): the only visit candidate is the head of the EDD order of the remaining tasks;
      returns and hand-offs are chosen with the posterior, valued by the EDD recourse of P5 (seq_dp.fixed_value).  Its value
      equals the optimal value of the EDD-restricted recourse problem, so P3 >= V_FIX.

  S2c variants (SIM_SPEC section 9; requested with `kinds`, not in POLICIES):
   P5o  base = min over all orders of the remaining tasks of the fixed-order recursion under the posterior S (P5 base
       with the best order instead of EDD).
   P4e  base = P4 base with visits restricted to the EDD head of the remaining tasks (returns and hand-offs free).

Ordering that must hold: every policy value >= V_DP (tolerance 1e-9), since every policy uses only DP actions and is
non-anticipative.  P3 >= V_FIX (EDD is one fixed order).  On a single-row table P4 = V_DP (its base is then the optimum);
P2, P3 and P5 are equal to V_DP only when the EDD-based recourse is optimal (not in general).
"""

from __future__ import annotations

import dataclasses
import itertools

import numpy as np

import seq_dp as D

POLICIES = ("P2", "P3", "P4", "P5")
# S2c variants (SIM_SPEC section 9); evaluated only when requested through the `kinds` argument.
EXTRA = ("P5o", "P4e")
ALL_KINDS = POLICIES + EXTRA
COST_KM = D.COST_KM


class PolicyEngine:
    """Exact values of P2-P5 for one instance.

    s:  _Solver on the instance (true table weights, area hand-off on).
    sp: _Solver on the same geometry with the product-of-marginals table (uniform weights, area hand-off on).
    """

    def __init__(self, s: D._Solver, sp: D._Solver):
        if not (s.area_handoff and sp.area_handoff):
            raise ValueError("policies are defined on the area hand-off action set")
        self.s = s
        self.sp = sp
        self.memo_fix = {}          # EDD recourse under the posterior (P5 base, P3 base and value)
        self.memo_prod = {}         # EDD recourse under the product law (P2 base)
        self._w4 = {}               # posterior row set -> (mean volumes, W memo) for the P4 base
        self._w4e = {}              # the same for the P4e base (EDD head only; its own memo)
        self._min_orders = {}       # (remaining tasks, loc, t, load, S) -> min over orders (P5o base)

    # ----- helpers --------------------------------------------------------------------------------------------
    def unvisited(self, mask):
        return [j for j in range(self.s.n) if not (mask >> j) & 1]

    def _mean_volumes(self, S):
        """Posterior-mean volume of every task (exact over the rows of S; equal to the revealed value for known areas)."""
        s = self.s
        vm = []
        for j in range(s.n):
            a = s.aoi[j]
            if a < 0:
                vm.append(1.0)
            else:
                mean_x = s.mean_over(S, lambda r, a=a: float(s.prior[r, a]))
                vm.append(1.0 + mean_x / s.nA[a])
        return vm

    def _w4_for(self, S, head_only=False):
        store = self._w4e if head_only else self._w4
        hit = store.get(S)
        if hit is None:
            hit = (self._mean_volumes(S), {})
            store[S] = hit
        return hit

    def mean_optimum(self, mask, loc, t, load, S, head_only=False):
        """P4 base: deterministic optimum of the remaining tasks at posterior-mean volumes (all orders; returns and
        hand-offs; the same action set as the perfect-information recursion).
        head_only=True (P4e base): visits are restricted to the EDD head of the remaining tasks; returns and hand-offs
        stay free.  Separate memo from the P4 base."""
        s = self.s
        vm, memo = self._w4_for(S, head_only)
        Dn = s.D

        def W(mk, lc, tt, ld):
            key = (mk, lc, round(tt, 3), round(ld, 6))
            hit = memo.get(key)
            if hit is not None:
                return hit
            U = self.unvisited(mk)
            back = COST_KM * s.K[lc][Dn]
            if not U:
                val = back
            else:
                best = back + s.driver_cost(U, tt)
                if lc != Dn:
                    best = min(best, back + W(mk, Dn, tt + s.M[lc][Dn], 0.0))
                for a, ts in s.handoff_groups(U):
                    bits = sum(1 << j for j in ts)
                    best = min(best, s.driver_cost(ts, tt) + W(mk | bits, lc, tt, ld))
                for j in (s.edd_order(U)[:1] if head_only else U):
                    c, comp, ln = s.visit(lc, tt, ld, j, vm[j])
                    best = min(best, c + W(mk | (1 << j), j, comp, ln))
                val = best
            memo[key] = val
            if len(memo) % 2048 == 0:
                s._tick()
            return val

        return W(mask, loc, t, load)

    def base(self, kind, mask, loc, t, load, S):
        """Value of the base policy of `kind` from a state (used for rollout successors)."""
        s = self.s
        U = self.unvisited(mask)
        if kind == "P2":
            return self.sp.fixed_value(self.memo_prod, self.sp.edd_order(U), loc, t, load, self.sp.full)
        if kind in ("P3", "P5"):
            return s.fixed_value(self.memo_fix, s.edd_order(U), loc, t, load, S)
        if kind == "P4":
            return self.mean_optimum(mask, loc, t, load, S)
        if kind == "P5o":
            return self.best_order_value(mask, loc, t, load, S)
        if kind == "P4e":
            return self.mean_optimum(mask, loc, t, load, S, head_only=True)
        raise ValueError(kind)

    def best_order_value(self, mask, loc, t, load, S):
        """P5o base: min over all orders of the remaining tasks of the fixed-order recursion under the current posterior S
        (returns and hand-offs adaptive).  The EDD order is one of the orders, so this is at most the P5 base."""
        key = (mask, loc, round(t, 3), round(load, 6), S)
        hit = self._min_orders.get(key)
        if hit is None:
            s = self.s
            U = tuple(self.unvisited(mask))
            hit = min(s.fixed_value(self.memo_fix, perm, loc, t, load, S) for perm in itertools.permutations(U))
            self._min_orders[key] = hit
        return hit

    # ----- policy value ---------------------------------------------------------------------------------------
    def choose(self, kind, mask, loc, t, load, S):
        """The policy's action at an information state: ("visit", j, None) | ("return", None, None) |
        ("driver", None, None) | ("area", a, (ts, bits)).  Candidates in the fixed tie order; strict improvement only."""
        s = self.s
        Dn = s.D
        U = self.unvisited(mask)
        back = COST_KM * s.K[loc][Dn]
        cands = []
        visit_tasks = [s.edd_order(U)[0]] if kind == "P3" else U
        for j in visit_tasks:
            q = 0.0
            for Sg, x in s.split(S, j):
                c, comp, ln = s.visit(loc, t, load, j, s.volume(j, x))
                q += s.frac(Sg, S) * (c + self.base(kind, mask | (1 << j), j, comp, ln, Sg))
            cands.append((q, "visit", j, None))
        if loc != Dn:
            q = back + self.base(kind, mask, Dn, t + s.M[loc][Dn], 0.0, S)
            cands.append((q, "return", None, None))
        cands.append((back + s.driver_cost(U, t), "driver", None, None))
        for a, ts in s.handoff_groups(U):
            bits = sum(1 << j for j in ts)
            q = s.driver_cost(ts, t) + self.base(kind, mask | bits, loc, t, load, S)
            cands.append((q, "area", a, (ts, bits)))
        best = cands[0]
        for cand in cands[1:]:
            if cand[0] < best[0]:
                best = cand
        return best[1], best[2], best[3]

    def value(self, kind):
        """Expected realised cost of policy `kind` from the start state (over the true table), by recursion over the
        states the policy reaches."""
        if kind not in ALL_KINDS:
            raise ValueError(kind)
        s = self.s
        Dn = s.D
        memo = {}

        def V(mask, loc, t, load, S):
            key = (mask, loc, round(t, 3), round(load, 6), S)
            hit = memo.get(key)
            if hit is not None:
                return hit
            U = self.unvisited(mask)
            back = COST_KM * s.K[loc][Dn]
            if not U:
                val = back
            else:
                what, a, payload = self.choose(kind, mask, loc, t, load, S)
                if what == "visit":
                    val = 0.0
                    for Sg, x in s.split(S, a):
                        c, comp, ln = s.visit(loc, t, load, a, s.volume(a, x))
                        val += s.frac(Sg, S) * (c + V(mask | (1 << a), a, comp, ln, Sg))
                elif what == "return":
                    val = back + V(mask, Dn, t + s.M[loc][Dn], 0.0, S)
                elif what == "driver":
                    val = back + s.driver_cost(U, t)
                else:
                    ts, bits = payload
                    val = s.driver_cost(ts, t) + V(mask | bits, loc, t, load, S)
            memo[key] = val
            if len(memo) % 2048 == 0:
                s._tick()
            return val

        return V(0, s.START, s.t0, 0.0, s.full)

    def simulate_row(self, kind, r):
        """Realised cost of policy `kind` when row r is the true day: the same rule, applied along the path that row r
        induces (revealed values filter the row set).  Independent of the expectation recursion in `value`."""
        s = self.s
        Dn = s.D
        mask, loc, t, load, S = 0, s.START, s.t0, 0.0, s.full
        cost = 0.0
        while True:
            U = self.unvisited(mask)
            back = COST_KM * s.K[loc][Dn]
            if not U:
                return cost + back
            what, a, payload = self.choose(kind, mask, loc, t, load, S)
            if what == "visit":
                j = a
                x = None if s.aoi[j] < 0 else float(s.prior[r, s.aoi[j]])
                c, comp, ln = s.visit(loc, t, load, j, s.volume(j, x))
                if s.aoi[j] >= 0:
                    S = S & s.masks[s.aoi[j]][x]
                cost += c
                mask, loc, t, load = mask | (1 << j), j, comp, ln
            elif what == "return":
                cost += back
                t, loc, load = t + s.M[loc][Dn], Dn, 0.0
            elif what == "driver":
                return cost + back + s.driver_cost(U, t)
            else:
                ts, bits = payload
                cost += s.driver_cost(ts, t)
                mask = mask | bits


def make_product_solver(inst: D.Instance, product_prior, driver_fee, deadline=None, product_weights=None) -> D._Solver:
    """Solver on the product-of-marginals table: the same geometry, capacity and fee; rows = all level vectors.
    product_weights None: uniform weights (S2: the three-level law is uniform at rho = 0); otherwise the row
    probabilities of the product law (S2b: the spike law at rho = 0 is not uniform)."""
    prod = dataclasses.replace(inst, prior=np.asarray(product_prior, dtype=float), weights=product_weights)
    return D._Solver(prod, deadline, driver_fee=driver_fee, area_handoff=True)


def policy_values(inst: D.Instance, product_prior, driver_fee=D.DRIVER_FEE, deadline=None,
                  product_weights=None, kinds=POLICIES) -> dict:
    """Values of the policies `kinds` (default P2-P5; S2c adds P5o, P4e) for one instance with its scenario table in
    `inst.prior` / `inst.weights`.

    product_prior: (3^m, m) matrix of all level vectors' area counts (sim_law.merged_table at rho = 0), or the
    (2^m, m) spike-law matrix (sim_law.spike_merged_table at rho = 0) with its probabilities as product_weights.
    """
    s = D._Solver(inst, deadline, driver_fee=driver_fee, area_handoff=True)
    sp = make_product_solver(inst, product_prior, driver_fee, deadline, product_weights=product_weights)
    eng = PolicyEngine(s, sp)
    return {k: eng.value(k) for k in kinds}
