"""D5: estimands, bootstrap, Holm, decision classes, rho summaries and gates for EXPERIMENT D
(EXPERIMENT_D.md sections 5 and 6).

Instance ratio (per source, per instance i, summed over its eligible routes, the 5 mappings
and the days of the split):
    delta_i(a vs b) = 100 * (sum C_b - sum C_a) / sum C_b     (positive: a is cheaper)
An instance is excluded from a contrast when sum C_b < 1e-3 * sum E0 over the same sum.
Delta-bar = mean over the included instances.

CI95: 10,000 bootstrap draws (seed 20261208). Each draw resamples the included instances with
replacement and resamples the days in moving blocks of 7 (block starts uniform in 0..n-7,
blocks concatenated and truncated to n; the same day draw serves every instance).
Two-sided sign p-value: p = min(1, 2 * min(share of draws <= 0, share of draws >= 0)).

Families: QD1 (boost_f3 vs baton, margin 0.25) and QD2 (baton vs thr, margin 0.7), each Holm
adjusted over the 4 sources. Class (checked in this order):
  equivalent   CI95 inside (-delta, +delta);
  gain / loss  Holm-adjusted p < 0.05 and point > 0 / point < 0;
  inconclusive otherwise.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from .run_d import ARMS, RESULTS_ROOT, SPLITS, verify_split_gate
from .sources import SOURCES

BOOT_DRAWS = 10_000
BOOT_SEED = 20261208
BLOCK_LEN = 7
ALPHA = 0.05
EXCL_FRAC = 1e-3
DELTA_QD1 = 0.25
DELTA_QD2 = 0.7
QD1 = ("boost_f3", "baton")       # (a, b): a vs b
QD2 = ("baton", "thr")
SECONDARY = (("boost_f0", "baton"), ("boost_f3", "thr"))
GAP_ARMS = ("baton", "thr", "boost_f0", "boost_f3")
RHO_GATE = 0.05                   # G2 tolerance
G1_TOL = 1e-9
G3_PAIR = ("baton", "none")
SUMMARY_COLS = ("source", "contrast", "a", "b", "margin", "n_inst", "n_excluded", "n_days",
                "point", "ci95_lo", "ci95_hi", "p_raw", "p_holm", "holm_k", "class")


# ======================================================================================
# Pure estimands
# ======================================================================================

def holm(pvals) -> np.ndarray:
    """Holm step-down adjusted p-values, returned in the input order:
    p_(j) adjusted = max over i <= j of min(1, (K - i + 1) * p_(i)) with i ascending."""
    p = np.asarray(pvals, dtype=float)
    K = p.size
    if K == 0:
        return p.copy()
    order = np.argsort(p, kind="stable")
    adj_sorted = np.empty(K)
    running = 0.0
    for pos, idx in enumerate(order):
        running = max(running, min(1.0, (K - pos) * p[idx]))
        adj_sorted[pos] = running
    out = np.empty(K)
    out[order] = adj_sorted
    return out


def moving_block_indices(n: int, rng: np.random.Generator, block: int = BLOCK_LEN) -> np.ndarray:
    """n day indices from moving blocks of ``block`` consecutive days, no circular wrap:
    starts uniform in 0..n-block, blocks concatenated and truncated to n."""
    if n < block:
        raise ValueError(f"need at least {block} days for moving blocks, got {n}")
    n_blocks = -(-n // block)
    starts = rng.integers(0, n - block + 1, size=n_blocks)
    idx = (starts[:, None] + np.arange(block)[None, :]).ravel()
    return idx[:n]


def instance_ratio(sa: np.ndarray, sb: np.ndarray, esum: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-instance delta (a vs b) and the mask of instances kept (not excluded).
    sa, sb: summed costs per instance; esum: summed E0 per instance over the same sum."""
    sa = np.asarray(sa, float)
    sb = np.asarray(sb, float)
    keep = sb >= EXCL_FRAC * np.asarray(esum, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        delta = np.where(keep, 100.0 * (sb - sa) / np.where(keep, sb, 1.0), np.nan)
    return delta, keep


def point_estimate(sa: np.ndarray, sb: np.ndarray, esum: np.ndarray) -> dict:
    delta, keep = instance_ratio(sa, sb, esum)
    return {"point": float(delta[keep].mean()) if keep.any() else float("nan"),
            "n_inst": int(keep.sum()), "n_excluded": int((~keep).sum()), "delta": delta,
            "keep": keep}


def bootstrap_draws(ca_day: np.ndarray, cb_day: np.ndarray, keep: np.ndarray,
                    n_draws: int = BOOT_DRAWS, seed: int = BOOT_SEED) -> np.ndarray:
    """Bootstrap draws of Delta-bar. ca_day, cb_day: (n_inst, n_days) per-day costs.
    Per draw: day indices from moving blocks, then instance indices with replacement
    among the kept instances. The day draw is taken first from the generator."""
    ca = np.asarray(ca_day, float)[keep]
    cb = np.asarray(cb_day, float)[keep]
    k, n = ca.shape
    if k == 0:
        return np.full(n_draws, np.nan)
    rng = np.random.default_rng(seed)
    draws = np.empty(n_draws)
    for d in range(n_draws):
        idx = moving_block_indices(n, rng)
        pick = rng.integers(0, k, size=k)
        sa = ca[:, idx].sum(axis=1)[pick]
        sb = cb[:, idx].sum(axis=1)[pick]
        draws[d] = float((100.0 * (sb - sa) / sb).mean())
    return draws


def sign_p(draws: np.ndarray) -> float:
    d = np.asarray(draws, float)
    p_le = float(np.mean(d <= 0.0))
    p_ge = float(np.mean(d >= 0.0))
    return min(1.0, 2.0 * min(p_le, p_ge))


def classify(point: float, ci_lo: float, ci_hi: float, p_holm: float, delta: float,
             alpha: float = ALPHA) -> str:
    """Section 5 classes, checked in order: equivalent, gain, loss, inconclusive."""
    if ci_lo > -delta and ci_hi < delta:
        return "equivalent"
    if p_holm < alpha and point > 0:
        return "gain"
    if p_holm < alpha and point < 0:
        return "loss"
    return "inconclusive"


# ======================================================================================
# Data loading
# ======================================================================================

def load_split(split: str, results_root: Path = RESULTS_ROOT) -> tuple[dict, dict]:
    """(rows by source, jobs by source) for the sources whose files exist."""
    base = Path(results_root) / split
    rows, jobs = {}, {}
    for s in SOURCES:
        rp, jp = base / f"rows_{s}.csv.gz", base / f"jobs_{s}.csv"
        if rp.exists() and jp.exists():
            rows[s] = pd.read_csv(rp)
            jobs[s] = pd.read_csv(jp)
    return rows, jobs


def day_arrays(rows: pd.DataFrame, jobs: pd.DataFrame) -> dict:
    """Per source: insts (sorted), costs[arm] (n_inst, n_days) summed over routes and
    mappings, esum (n_inst,) = sum over the instance's jobs of E0 * n_eval, n_days."""
    insts = sorted(jobs["inst"].unique())
    n_days = int(rows["day"].max()) + 1
    pos = {i: k for k, i in enumerate(insts)}
    costs = {}
    for arm in ARMS:
        sub = rows[rows["arm"] == arm]
        M = np.zeros((len(insts), n_days))
        np.add.at(M, (sub["inst"].map(pos).to_numpy(), sub["day"].to_numpy(int)),
                  sub["cost"].to_numpy(float))
        costs[arm] = M
    esum = np.zeros(len(insts))
    np.add.at(esum, jobs["inst"].map(pos).to_numpy(), jobs["E0"].to_numpy(float) * jobs["n_eval"].to_numpy(float))
    return {"insts": insts, "costs": costs, "esum": esum, "n_days": n_days}


def contrast_for_source(arrs: dict, a: str, b: str, margin: float, n_draws: int = BOOT_DRAWS,
                        seed: int = BOOT_SEED) -> dict:
    ca, cb = arrs["costs"][a], arrs["costs"][b]
    pe = point_estimate(ca.sum(axis=1), cb.sum(axis=1), arrs["esum"])
    draws = bootstrap_draws(ca, cb, pe["keep"], n_draws=n_draws, seed=seed)
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return {"a": a, "b": b, "margin": margin, "n_inst": pe["n_inst"],
            "n_excluded": pe["n_excluded"], "n_days": arrs["n_days"], "point": pe["point"],
            "ci95_lo": float(lo), "ci95_hi": float(hi), "p_raw": sign_p(draws)}


def family_table(arrays_by_source: dict, pair: tuple[str, str], margin: float, name: str,
                 n_draws: int = BOOT_DRAWS) -> pd.DataFrame:
    recs = []
    for s, arrs in arrays_by_source.items():
        r = contrast_for_source(arrs, pair[0], pair[1], margin, n_draws=n_draws)
        r["source"] = s
        recs.append(r)
    if not recs:
        return pd.DataFrame(columns=SUMMARY_COLS)
    p_adj = holm([r["p_raw"] for r in recs])
    K = len(recs)
    for r, pa in zip(recs, p_adj):
        r["p_holm"] = float(pa)
        r["holm_k"] = K
        r["class"] = classify(r["point"], r["ci95_lo"], r["ci95_hi"], pa, margin)
        r["contrast"] = name
    return pd.DataFrame(recs)[list(SUMMARY_COLS)]


def secondary_table(arrays_by_source: dict, n_draws: int = BOOT_DRAWS) -> pd.DataFrame:
    recs = []
    for s, arrs in arrays_by_source.items():
        for a, b in SECONDARY:
            r = contrast_for_source(arrs, a, b, float("nan"), n_draws=n_draws)
            recs.append({"kind": "contrast", "source": s, "name": f"{a} vs {b}",
                         "value": r["point"], "ci95_lo": r["ci95_lo"], "ci95_hi": r["ci95_hi"],
                         "p_raw": r["p_raw"], "n_inst": r["n_inst"],
                         "n_excluded": r["n_excluded"]})
        for arm in GAP_ARMS:
            C = {k: float(arrs["costs"][k].sum()) for k in ("none", "oracle", arm)}
            gap = C["none"] - C["oracle"]
            recs.append({"kind": "gap_closed", "source": s, "name": arm,
                         "value": (C["none"] - C[arm]) / gap if gap != 0 else float("nan"),
                         "ci95_lo": np.nan, "ci95_hi": np.nan, "p_raw": np.nan,
                         "n_inst": len(arrs["insts"]), "n_excluded": 0})
    return pd.DataFrame(recs)


def rho_table(jobs_by_source: dict) -> pd.DataFrame:
    recs = []
    for s, j in jobs_by_source.items():
        recs.append({"source": s, "n_jobs": int(len(j)),
                     "rho_d": float(j["rho_d"].mean()), "rho_p": float(j["rho_p"].mean()),
                     "rho_pd": float(j["rho_pd"].mean())})
    return pd.DataFrame(recs)


# ======================================================================================
# Gates (section 6)
# ======================================================================================

def gate_g1(rows_by_source: dict, jobs_by_source: dict) -> dict:
    n_nonfinite = 0
    n_missing = 0
    n_viol = 0
    worst = 0.0
    n_checked = 0
    for s, rows in rows_by_source.items():
        n_nonfinite += int((~np.isfinite(rows["cost"].to_numpy(float))).sum())
        jm = rows.groupby(["inst", "route_id", "q", "arm"])["cost"].agg(["mean", "size"]).reset_index()
        n_jobs = len(jobs_by_source[s])
        n_missing += int(n_jobs * len(ARMS) - len(jm))
        piv = jm.pivot_table(index=["inst", "route_id", "q"], columns="arm", values="mean")
        if "oracle" not in piv.columns:
            n_missing += len(piv)
            continue
        for arm in ARMS:
            if arm == "oracle" or arm not in piv.columns:
                continue
            diff = piv["oracle"].to_numpy(float) - piv[arm].to_numpy(float)
            n_checked += diff.size
            n_viol += int((diff > G1_TOL).sum())
            if diff.size:
                worst = max(worst, float(diff.max()))
    passed = n_nonfinite == 0 and n_missing == 0 and n_viol == 0
    return {"passed": passed, "nonfinite": n_nonfinite, "missing": n_missing,
            "checked": n_checked, "violations": n_viol, "worst_excess": worst}


def gate_g2(jobs_by_source: dict) -> pd.DataFrame:
    recs = []
    for s, j in jobs_by_source.items():
        gen = float(j["gen_W_mean"].mean())
        hist = float(j["hist_W_mean"].mean())
        rel = abs(gen - hist) / abs(hist) if hist != 0 else float("nan")
        recs.append({"source": s, "gen_W_mean": gen, "hist_W_mean": hist, "rel_diff": rel,
                     "passed": bool(rel <= RHO_GATE), "mean_rho_d": float(j["rho_d"].mean()),
                     "mean_rho_p": float(j["rho_p"].mean()),
                     "mean_rho_pd": float(j["rho_pd"].mean())})
    return pd.DataFrame(recs)


def gate_g3(rows_by_source: dict) -> pd.DataFrame:
    recs = []
    for s, rows in rows_by_source.items():
        tot = rows.groupby("arm")["cost"].sum()
        a, b = G3_PAIR
        recs.append({"source": s, "baton_total": float(tot.get(a, np.nan)),
                     "none_total": float(tot.get(b, np.nan)),
                     "passed": bool(tot.get(a, np.inf) <= tot.get(b, -np.inf))})
    return pd.DataFrame(recs)


def gates_markdown(g1: dict, g2: pd.DataFrame, g3: pd.DataFrame) -> str:
    g2_ok = bool(g2["passed"].all()) if len(g2) else False
    g3_ok = bool(g3["passed"].all()) if len(g3) else False
    lines = ["# EXPERIMENT D dev gates", "",
             "| gate | result |", "|---|---|",
             f"| G1 pipeline | {'PASS' if g1['passed'] else 'FAIL'} |",
             f"| G2 generator | {'PASS' if g2_ok else 'FAIL'} |",
             f"| G3 sanity | {'PASS' if g3_ok else 'FAIL'} |", "",
             "## G1 pipeline", "",
             f"- finite costs: {'yes' if g1['nonfinite'] == 0 else 'NO'} "
             f"(non-finite values: {g1['nonfinite']})",
             f"- missing (job, arm) combinations: {g1['missing']}",
             f"- oracle-vs-arm comparisons (job means): {g1['checked']}",
             f"- violations (oracle mean > arm mean + {G1_TOL:g}): {g1['violations']}",
             f"- worst excess of oracle over an arm: {g1['worst_excess']:.3e}", "",
             "## G2 generator (mean net load at the last stop, pooled over route-mappings)", "",
             "| source | gen W_m | hist W_m | rel. diff | pass (<= 5%) | mean rho_d | mean rho_p | mean rho_pd |",
             "|---|---|---|---|---|---|---|---|"]
    for r in g2.itertuples(index=False):
        lines.append(f"| {r.source} | {r.gen_W_mean:.1f} | {r.hist_W_mean:.1f} | "
                     f"{100 * r.rel_diff:.2f}% | {'PASS' if r.passed else 'FAIL'} | "
                     f"{r.mean_rho_d:.4f} | {r.mean_rho_p:.4f} | {r.mean_rho_pd:.4f} |")
    lines += ["", "## G3 sanity (pooled total cost, baton_eq vs none)", "",
              "| source | baton total | none total | pass |", "|---|---|---|---|"]
    for r in g3.itertuples(index=False):
        lines.append(f"| {r.source} | {r.baton_total:.4f} | {r.none_total:.4f} | "
                     f"{'PASS' if r.passed else 'FAIL'} |")
    return "\n".join(lines) + "\n"


# ======================================================================================
# Driver
# ======================================================================================

def _fmt(x, nd=3) -> str:
    return "nan" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{nd}f}"


def summary_markdown(split: str, qd1: pd.DataFrame, qd2: pd.DataFrame, sec: pd.DataFrame,
                     rho: pd.DataFrame, gates_md: str) -> str:
    out = [f"# EXPERIMENT D analysis, split `{split}`", "",
           "Positive point = first arm cheaper (% of summed cost). CI95 from 10,000 "
           "instance-and-7-day-block bootstrap draws (seed 20261208). p = two-sided sign p; "
           "Holm over the 4 sources within each family.", ""]
    for title, df, margin in (("QD1: Boost-F3 vs BATON (margin 0.25)", qd1, DELTA_QD1),
                              ("QD2: BATON vs THR (margin 0.7)", qd2, DELTA_QD2)):
        out += [f"## {title}", "",
                "| source | n inst (excl.) | point | CI95 | p raw | p Holm | class |",
                "|---|---|---|---|---|---|---|"]
        for r in df.to_dict("records"):
            out.append(f"| {r['source']} | {r['n_inst']} ({r['n_excluded']}) | {_fmt(r['point'])} | "
                       f"[{_fmt(r['ci95_lo'])}, {_fmt(r['ci95_hi'])}] | {_fmt(r['p_raw'], 4)} | "
                       f"{_fmt(r['p_holm'], 4)} | {r['class']} |")
        out.append("")
    out += ["## Secondary (no Holm)", "", "| kind | source | contrast / arm | value | CI95 | p raw |",
            "|---|---|---|---|---|---|"]
    for r in sec.itertuples(index=False):
        ci = "" if r.kind == "gap_closed" else f"[{_fmt(r.ci95_lo)}, {_fmt(r.ci95_hi)}]"
        out.append(f"| {r.kind} | {r.source} | {r.name} | {_fmt(r.value)} | {ci} | "
                   f"{'' if r.kind == 'gap_closed' else _fmt(r.p_raw, 4)} |")
    out += ["", "## QD3: fitted copula correlation (mean over route-mappings)", "",
            "| source | jobs | rho_d | rho_p | rho_pd |", "|---|---|---|---|---|"]
    for r in rho.itertuples(index=False):
        out.append(f"| {r.source} | {r.n_jobs} | {_fmt(r.rho_d, 4)} | {_fmt(r.rho_p, 4)} | "
                   f"{_fmt(r.rho_pd, 4)} |")
    out += ["", gates_md.replace("# EXPERIMENT D dev gates", "## Gates (section 6)", 1)]
    return "\n".join(out) + "\n"


def analyse(split: str, results_root: Path = RESULTS_ROOT, n_draws: int = BOOT_DRAWS,
            out_dir: Path | None = None) -> dict:
    verify_split_gate(split)
    rows, jobs = load_split(split, results_root)
    if not rows:
        raise FileNotFoundError(f"no merged rows for split {split} under {results_root}")
    arrays = {s: day_arrays(rows[s], jobs[s]) for s in rows}
    qd1 = family_table(arrays, QD1, DELTA_QD1, "QD1", n_draws)
    qd2 = family_table(arrays, QD2, DELTA_QD2, "QD2", n_draws)
    sec = secondary_table(arrays, n_draws)
    rho = rho_table(jobs)
    g1 = gate_g1(rows, jobs)
    g2 = gate_g2(jobs)
    g3 = gate_g3(rows)
    gates_md = gates_markdown(g1, g2, g3)
    out_dir = Path(out_dir) if out_dir else Path(results_root) / f"analysis_{split}"
    out_dir.mkdir(parents=True, exist_ok=True)
    qd1.to_csv(out_dir / "qd1.csv", index=False)
    qd2.to_csv(out_dir / "qd2.csv", index=False)
    sec.to_csv(out_dir / "secondary.csv", index=False)
    rho.to_csv(out_dir / "rho.csv", index=False)
    (out_dir / "gates.md").write_text(gates_md, encoding="utf-8")
    (out_dir / "summary.md").write_text(
        summary_markdown(split, qd1, qd2, sec, rho, gates_md), encoding="utf-8")
    return {"qd1": qd1, "qd2": qd2, "secondary": sec, "rho": rho,
            "g1": g1, "g2": g2, "g3": g3, "out_dir": str(out_dir)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="EXPERIMENT D analysis")
    ap.add_argument("--split", required=True, choices=SPLITS)
    args = ap.parse_args(argv)
    res = analyse(args.split)
    print((Path(res["out_dir"]) / "summary.md").read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
