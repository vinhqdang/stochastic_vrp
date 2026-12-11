"""Numerical checks for THEORY_V5.md (Q1-Q3).  Run:
    PYTHONPATH=. python -m transvrp.robust.experiments [section ...]
Sections: dp, rstar, clip, markov, q3.  Every number in THEORY_V5.md comes from here."""
from __future__ import annotations

import sys

import numpy as np

from .lp import solve_frontier, solve_rstar
from .model import build_tree, make_instance, with_advice
from .policies import (budget_dp, evaluate, greedy_survival_plan, markov_frontier,
                       per_stage_clip_plan, repaired_clip, rstar_formula)


# ------------------------------------------------------------------ instance families
def random_instance(rng, m_lo=2, m_hi=6, gmax=3, var_E=False, var_H=False):
    m = int(rng.integers(m_lo, m_hi + 1))
    G = [sorted(set(rng.integers(-2, 3, size=rng.integers(2, gmax + 1)).tolist()))
         for _ in range(m)]
    P = [list(rng.dirichlet(np.ones(len(g)))) for g in G]
    H = float(rng.uniform(1, 5))
    B = int(rng.integers(0, 4))
    if var_H:
        tabH = {(k, w): float(rng.uniform(1, 5)) for k in range(m + 1) for w in range(-15, 20)}
        Hc = (lambda k, w, t=tabH: t[(k, w)])
    else:
        Hc = H
    if var_E:
        tab = {(f, w): float(rng.uniform(0.2 * H, 4 * H)) for f in range(m + 1)
               for w in range(-15, 20)}
        Ec = (lambda f, w, t=tab: t[(f, w)])
    else:
        Ec = H + float(rng.uniform(0.5, 10))
    return make_instance(G, B, Hc, Ec, P=P)


def repeated_danger(n: int, H: float, E: float, p: float | list = 0.1):
    """D_n: m = n+1 stops, g_k in {0, 1}, B = 0.  Every decision state (k, 0), k=1..n,
    is a danger state with a safe completion (all zeros)."""
    m = n + 1
    ps = p if isinstance(p, list) else [p] * m
    return make_instance([[0, 1]] * m, 0, H, E, P=[[1 - q, q] for q in ps],
                         name=f"D_{n}")


def diamond(H: float, E: float, p: float):
    """Markov counterexample: g1 in {0}, g2, g3, g4 in {0, 1}, B = 1.  Danger states
    (2,1) and (3,1); (3,1) is reached from (2,1) [already cut] and from (2,0) [not]."""
    return make_instance([[0], [0, 1], [0, 1], [0, 1]], 1, H, E,
                         P=[[1.0], [1 - p, p], [1 - p, p], [1 - p, p]], name="diamond")


# ------------------------------------------------------------------ sections
def sec_dp(n_inst=300, seed=2):
    """Theorem 1/3: budget-level DP == sequence-form LP (constant H, arbitrary E)."""
    rng = np.random.default_rng(seed)
    mx, pts = 0.0, 0
    for _ in range(n_inst):
        inst = random_instance(rng, var_E=True)
        tree = build_tree(inst)
        rs, _ = solve_rstar(inst, tree)
        for r in [rs, rs + 0.1, rs + 0.5, rs + 2.0]:
            F, _ = solve_frontier(inst, r, tree)
            D, c = budget_dp(inst, r, tree)
            if np.isfinite(F):
                R, C = evaluate(inst, c, tree)
                assert R <= r + 1e-7
                mx = max(mx, abs(F - D))
                pts += 1
    print(f"[dp] {n_inst} random instances (m=2..6, |G|<=3, constant H, random E(f,W)),"
          f" {pts} frontier points: max |F_LP - F_DP| = {mx:.2e}")


def sec_rstar(n_inst=300, seed=3):
    rng = np.random.default_rng(seed)
    mxc = 0.0
    for _ in range(n_inst):
        inst = random_instance(rng, var_E=True)
        rs, _ = solve_rstar(inst)
        mxc = max(mxc, abs(rs - rstar_formula(inst)))
    print(f"[rstar] constant H, random E: {n_inst} instances, max |r*_LP - formula| = {mxc:.2e}")
    from .rstar_pairs import pair_lower_bound
    rng = np.random.default_rng(4)
    gaps = []
    for i in range(n_inst):
        inst = random_instance(rng, m_lo=3, var_E=True, var_H=True)
        rs, _ = solve_rstar(inst)
        gaps.append(rs - pair_lower_bound(inst))
    gaps = np.array(gaps)
    print(f"[rstar] variable H(k,W) and E(f,W): {n_inst} instances, pair bound valid "
          f"(min gap {gaps.min():.2e}); not tight on {int((gaps > 1e-7).sum())} "
          f"(max gap {gaps.max():.3f})")


def sec_clip():
    print("[clip] D_n (g in {0,1}, B=0), H=1, E=2, p=0.05 (Bayes continues):")
    print("  n   r*     R(per-stage clip at r*)  H(1-(H/E)^n)")
    for n in [1, 2, 3, 4, 5]:
        inst = repeated_danger(n, 1.0, 2.0, 0.05)
        tree = build_tree(inst)
        rs = rstar_formula(inst)
        R, _ = evaluate(inst, per_stage_clip_plan(inst, rs, tree), tree)
        print(f"  {n}  {rs:.3f}  {R:.4f}                   {1 - 0.5 ** n:.4f}")
    print("[clip] consistency at robustness r: F(r) vs repaired per-stage clip vs greedy"
          " survival clip (D_n, H=1, E=2)")
    for p in [0.05, 0.4]:
        for n in [2, 4]:
            inst = repeated_danger(n, 1.0, 2.0, p)
            tree = build_tree(inst)
            for r in [0.5, 0.6, 0.75, 0.9]:
                F, _ = budget_dp(inst, r, tree)
                Cc, rp = repaired_clip(inst, r, tree)
                Rg, Cg = evaluate(inst, greedy_survival_plan(inst, r, tree), tree)
                print(f"  p={p} n={n} r={r}: F={F:.4f}  clip={Cc:.4f} (r'={rp if rp is None else round(rp, 3)})"
                      f"  greedy={Cg:.4f} (R={Rg:.3f})")
    rng = np.random.default_rng(11)
    worst_c, worst_g, inf_c, n = 0.0, 0.0, 0, 0
    for _ in range(150):
        inst = random_instance(rng, m_lo=3)
        tree = build_tree(inst)
        rs = rstar_formula(inst)
        H, E = inst.const_costs
        for r in [rs + 0.05 * H, rs + 0.25 * H]:
            F, _ = budget_dp(inst, r, tree)
            Cc, _ = repaired_clip(inst, r, tree, iters=30)
            Rg, Cg = evaluate(inst, greedy_survival_plan(inst, r, tree), tree)
            assert Rg <= r + 1e-7
            n += 1
            if not np.isfinite(Cc):
                inf_c += 1
            else:
                worst_c = max(worst_c, (Cc - F) / H)
            worst_g = max(worst_g, (Cg - F) / H)
    print(f"[clip] random constant-cost instances ({n} points): repaired clip infeasible on"
          f" {inf_c}, max (C_clip - F)/H = {worst_c:.3f}; max (C_greedy - F)/H = {worst_g:.3f}")


def sec_markov():
    print("[markov] diamond instance, H=1, E=2 (a=r, b=1-r):")
    for p in [0.05, 0.2]:
        inst = diamond(1.0, 2.0, p)
        tree = build_tree(inst)
        for r in [0.5, 0.6, 0.7, 0.8]:
            F, _ = budget_dp(inst, r, tree)
            Mk, _ = markov_frontier(inst, r, tree, starts=40)
            print(f"  p={p} r={r}: F={F:.5f}  best Markov(k,W) found={Mk:.5f}  gap={Mk - F:.5f}")
        rm, _ = markov_frontier(inst, None, tree, starts=40)
        print(f"  p={p}: r*={rstar_formula(inst):.4f}, min robustness over Markov found={rm:.4f}")


def sec_q3():
    """sup over advice of F(r) vs the one-decision value Phi(r)."""
    H, E = 1.0, 3.0
    phi = lambda r: max((E - H) * (1 - r / H), H * (1 - r / (E - H)), 0.0)
    rng = np.random.default_rng(5)
    print(f"[q3] H={H}, E={E}, r*={H * (E - H) / E:.4f}; sup_P F(r) over random product advice")
    for r in [0.667, 0.75, 0.9, 1.2, 1.6]:
        best = 0.0
        for n in [1, 2, 3, 4]:
            for _ in range(300):
                ps = list(rng.beta(0.3, 0.3, size=n + 1))
                inst = repeated_danger(n, H, E, ps)
                F, _ = budget_dp(inst, r)
                best = max(best, F)
        for _ in range(300):
            inst = random_instance(rng, m_lo=2, m_hi=5)
            inst = make_instance(inst.G, inst.B, H, E, P=inst.P)
            F, _ = budget_dp(inst, r)
            if np.isfinite(F):
                best = max(best, F)
        print(f"  r={r}: max F found={best:.4f}   Phi_1(r)={phi(r):.4f}")


def sec_timing():
    import time
    from .fast import Grid
    from .policies import layered_frontier
    print("[timing] exact LP vs budget-level DP vs single-coin layered DP (constant H, E)")
    rng = np.random.default_rng(9)
    for m, ng in [(4, 5), (5, 5), (6, 4), (6, 5)]:
        G = [list(range(-(ng // 2), ng - ng // 2))] * m
        P = [list(rng.dirichlet(np.ones(ng))) for _ in range(m)]
        inst = make_instance(G, 2, 1.0, 3.0, P=P)
        r = rstar_formula(inst) + 0.2
        t0 = time.perf_counter(); tree = build_tree(inst); F, _ = solve_frontier(inst, r, tree)
        t1 = time.perf_counter(); D, _ = budget_dp(inst, r, None, return_value=True)
        t2 = time.perf_counter(); Lf, _ = layered_frontier(inst, r); t3 = time.perf_counter()
        print(f"  m={m} |G|={ng}: prefixes={len(tree.prefixes)} sequences={len(tree.terminals)}"
              f"  LP {t1 - t0:.2f}s  level-DP {t2 - t1:.4f}s  layered {t3 - t2:.4f}s"
              f"  |F_LP-F_DP|={abs(F - D):.1e} |F_LP-F_lay|={abs(F - Lf):.1e}")
    print("[timing] vectorised layered DP on realistic grids (g in -40..40 with drift +8, "
          "B=150, loads -300..B, H=1, r=0.8)")
    for m in [8, 15, 22]:
        for B, kind in [(150, "constant E"), (150, "E grows with overflow")]:
            gv = np.arange(-40, 41)
            P = [np.exp(-0.5 * ((gv - 8) / 15.0) ** 2) for _ in range(m)]
            P = [p / p.sum() for p in P]
            if kind == "constant E":
                Ef = lambda f, W: 3.0 + 0.0 * np.asarray(W)
            else:
                Ef = lambda f, W, B=B: 2.0 + 0.02 * (np.asarray(W) - B)
            gr = Grid(m, gv, P, B, 1.0, Ef, -300)
            t0 = time.perf_counter(); F, nl = gr.frontier(0.8); t1 = time.perf_counter()
            print(f"  m={m} grid={gr.nW} |G|={len(gv)} {kind}: layers={nl} F={F:.4f} time {t1 - t0:.2f}s")


SECTIONS = {"timing": sec_timing, "dp": sec_dp, "rstar": sec_rstar, "clip": sec_clip, "markov": sec_markov,
            "q3": sec_q3}

if __name__ == "__main__":
    for s in (sys.argv[1:] or list(SECTIONS)):
        SECTIONS[s]()
