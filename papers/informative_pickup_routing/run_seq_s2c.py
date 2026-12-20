"""Study S2c (SIM_SPEC section 9): base order x treatment of uncertainty in the one-step rollout.

Four rollout policies share one look-ahead (the full action set with area hand-off) and differ only in the base value of
the successor state:
    P5   base = EDD order, volumes under the posterior distribution (existing);
    P5o  base = best fixed order (min over all orders of the remaining tasks), posterior distribution (new);
    P4e  base = deterministic optimum at posterior-mean volumes, visits restricted to the EDD head (new);
    P4   base = deterministic optimum at posterior-mean volumes, all orders (existing).
Each solve also recomputes V_DP (optimal adaptive policy) and is checked against the S2b (or S2) checkpoint of the same
instance and setting: V_DP, P4 and P5 must agree within 1e-9.

Instances, sample and costs are as S2b (spike law, run_seq_s2b.scenario_spike) or S2 (three-level law, run_seq_s2._scenario_s2):
150 instances (4..7 tasks, 2..4 known areas, 30 per city, numpy default_rng(0)), G2 cells, region-centre depots, costs as
G2, driver fee F, capacity the q-quantile of the total route load.

Settings:
  default (--law s2b): CV in {4.82, 2.41} x rho in {0, 0.17, 0.5, 0.9} x F in {8, 1, 0.25}, q = 0.5 (24 settings);
                       the LaDe point (CV 4.82, rho 0.17, F 8) is marked.  Outputs s2c_instances.csv, s2c_skipped.csv,
                       s2c_summary.md; the reproduction reference is s2b_instances.csv.
  --law s2:            c in {0.25, 0.6, 0.9} x rho in {0, 0.5, 0.9} x F in {8, 1, 0.25}, q = 0.5 (27 settings).  Outputs
                       s2c_s2_instances.csv, s2c_s2_skipped.csv, s2c_s2_summary.md; reference s2_instances.csv.
  --pilot N:           timing pilot on the first N // 5 sampled instances of each city (default N = 20, so the first 4 per
                       city) at the LaDe point of S2b only.  Writes s2c_pilot_instances.csv, s2c_pilot_skipped.csv and
                       s2c_pilot_report.md (timings, skips, reproduction check, wall-time projections).  No summary.

Budget: 300 s wall-clock per solve; a solve over budget, over the DP state limit or with an error is skipped and recorded.
Checkpoints: present (setting, instance) rows are not recomputed (resumable).

Usage (from this directory): python run_seq_s2c.py [--workers 3] [--pilot 20] [--law s2b|s2] [--max-jobs N] [--summary-only]
"""

from __future__ import annotations

import argparse
import csv
import itertools
import math
import multiprocessing
import sys
import time as timer
from collections import defaultdict
from pathlib import Path

import numpy as np

import run_seq_s2 as S2
import run_seq_s2b as B
import seq_dp as D
import seq_policies as P
from run_seq_g1 import CITIES_ALL, DATA_DIR
from run_seq_s1 import bootstrap_shares, fmt, share_cell

HERE = Path(__file__).resolve().parent
DEFAULT_OUT = HERE / "manuscript_results" / "seq"
TIME_BUDGET = 300.0
PER_CITY = 30
WORKERS = 3
TOL = D.TOL
PILOT_N = 20
LADE_POINT = (4.82, 0.17, 8.0, 0.5)
KINDS = ("P4", "P5", "P5o", "P4e")
REPRO_KEYS = ("V_DP", "P4", "P5")
CHECKS = (("V_DP <= P4", "V_DP", "P4"), ("V_DP <= P5", "V_DP", "P5"),
          ("V_DP <= P5o", "V_DP", "P5o"), ("V_DP <= P4e", "V_DP", "P4e"))
SOLVED_FIELDS = ("c", "rho", "fee", "q", "city", "region", "day", "hour", "courier", "n_tasks", "n_areas", "R",
                 "capacity", "V_DP", "P4", "P5", "P5o", "P4e", "states", "seconds")
SKIP_FIELDS = ("c", "rho", "fee", "q", "city", "region", "day", "hour", "courier", "n_tasks", "n_areas", "reason",
               "seconds")
VALUE_KEYS = ("capacity", "V_DP", "P4", "P5", "P5o", "P4e", "seconds")

SPIKE_SETTINGS = tuple(itertools.product(B.CVS, B.RHOS, B.FEES, (0.5,)))
S2_SETTINGS = tuple(itertools.product(S2.SPREADS, S2.RHOS, S2.FEES, (0.5,)))
LAWS = {
    "s2b": {"prefix": "s2c", "settings": SPIKE_SETTINGS, "reference": "s2b_instances.csv", "name": "CV",
            "scenario": B.scenario_spike},
    "s2": {"prefix": "s2c_s2", "settings": S2_SETTINGS, "reference": "s2_instances.csv", "name": "c",
           "scenario": S2._scenario_s2},
}


def solve_job(job, scenario_fn):
    """Worker: V_DP, P4, P5, P5o, P4e for one (instance, setting) under the time budget."""
    inst, c, rho, fee, q = job
    started = timer.perf_counter()
    deadline = started + TIME_BUDGET
    try:
        s2, prod, Q, prod_w = scenario_fn(inst, c, rho, q)
        s = D._Solver(s2, deadline, driver_fee=fee, area_handoff=True)
        v_dp, states = s.dp()
        sp = P.make_product_solver(s2, prod, fee, deadline, product_weights=prod_w)
        eng = P.PolicyEngine(s, sp)
        out = {"V_DP": v_dp, "states": states}
        for k in KINDS:
            out[k] = eng.value(k)
    except D.TimeBudgetExceeded:
        return "time", job, timer.perf_counter() - started
    except D.StateLimitExceeded:
        return "states", job, timer.perf_counter() - started
    except Exception as exc:          # recorded as an error skip with its message; never silently dropped
        return "error", job, (timer.perf_counter() - started, f"{type(exc).__name__}: {exc}")
    out["capacity"] = Q
    out["R"] = int(s2.prior.shape[0])
    out["seconds"] = timer.perf_counter() - started
    return "ok", job, out


def _solve_spike(job):
    return solve_job(job, B.scenario_spike)


def _solve_s2(job):
    return solve_job(job, S2._scenario_s2)


SOLVERS = {"s2b": _solve_spike, "s2": _solve_s2}


def reproduction(rows, reference_rows):
    """Max absolute difference of V_DP, P4, P5 against the reference checkpoint of the same instance and setting."""
    ref = {S2._key(r["c"], r["rho"], r["fee"], r["q"], r["city"], r["region"], r["day"], r["hour"], r["courier"]): r
           for r in reference_rows}
    diffs = {k: [] for k in REPRO_KEYS}
    matched = 0
    missing = 0
    for r in rows:
        key = S2._key(r["c"], r["rho"], r["fee"], r["q"], r["city"], r["region"], r["day"], r["hour"], r["courier"])
        ref_row = ref.get(key)
        if ref_row is None:
            missing += 1
            continue
        matched += 1
        for k in REPRO_KEYS:
            diffs[k].append(abs(float(r[k]) - float(ref_row[k])))
    maxes = {k: (max(v) if v else float("nan")) for k, v in diffs.items()}
    return {"matched": matched, "missing": missing, "max_abs": maxes,
            "worst": max(maxes.values()) if matched else float("nan")}


def violations_of(rows):
    return {name: sum(r[lo] > r[hi] + TOL for r in rows) for name, lo, hi in CHECKS}


def load_rows(path):
    """S2.load_csv plus the two S2c value columns (P5o, P4e)."""
    rows = S2.load_csv(path)
    for r in rows:
        for k in ("P5o", "P4e"):
            if k in r and r[k] != "":
                r[k] = float(r[k])
    return rows


def setting_rows(rows, setting):
    c, rho, fee, q = setting
    return [r for r in rows if (r["c"], r["rho"], r["fee"], r["q"]) == (c, rho, fee, q)]


def setting_stats(rows):
    den = lambda r: r["V_DP"]
    return bootstrap_shares(rows, {
        "p5": (lambda r: r["P5"] - r["V_DP"], den),
        "p5o": (lambda r: r["P5o"] - r["V_DP"], den),
        "p4e": (lambda r: r["P4e"] - r["V_DP"], den),
        "p4": (lambda r: r["P4"] - r["V_DP"], den),
        "ord_dist": (lambda r: r["P5"] - r["P5o"], den),
        "ord_mean": (lambda r: r["P4e"] - r["P4"], den),
        "unc_edd": (lambda r: r["P4e"] - r["P5"], den),
        "unc_opt": (lambda r: r["P4"] - r["P5o"], den),
        "inter": (lambda r: (r["P5"] - r["P5o"]) - (r["P4e"] - r["P4"]), den),
    })


def write_summary(path, solved, skipped, settings, law, n_instances, repro, runtime, job_count):
    name = law["name"]
    lines = [
        f"# S2c semi-synthetic study: base order x treatment of uncertainty (SIM_SPEC section 9, law {law['tag']})", "",
        f"Instances: one courier, 4..7 pending tasks, 2..4 known areas (G2 cells); sample {n_instances} (30 per city, seed 0), "
        f"the same in all {len(settings)} settings; q = 0.5; costs as G2; 300 s budget per solve.", "",
        "Shares are of sum(V_DP) over the solved (instance, setting) rows of each setting. Brackets: day-cluster bootstrap "
        "95 % intervals (10,000 resamples of LaDe calendar dates, seed 0). Contrasts: order effect P5 - P5o (distribution "
        "base) and P4e - P4 (mean base); uncertainty effect P4e - P5 (EDD base) and P4 - P5o (optimised order), positive = "
        "the distribution-based base is better; interaction (P5 - P5o) - (P4e - P4).", "",
        f"## Table (all {len(settings)} settings)", "",
        f"| {name} | rho | F | q | solved | skipped | P5-V_DP | P5o-V_DP | P4e-V_DP | P4-V_DP | P5-P5o | P4e-P4 | "
        "P4e-P5 | P4-P5o | interaction |",
        "|---:|---:|---:|---:|---:|---:|---|---|---|---|---|---|---|---|---|",
    ]
    results = {}
    for setting in settings:
        c, rho, fee, q = setting
        rows = setting_rows(solved, setting)
        sk = [r for r in skipped if (r["c"], r["rho"], r["fee"], r["q"]) == (c, rho, fee, q)]
        st = setting_stats(rows)
        results[setting] = {"stats": st, "solved": len(rows), "skipped": len(sk)}
        lines.append(
            f"| {c:g}{law['marks'].get(setting, '')} | {rho:g} | {fee:g} | {q:g} | {len(rows)} | {len(sk)} | "
            f"{share_cell(st['p5'])} | {share_cell(st['p5o'])} | {share_cell(st['p4e'])} | {share_cell(st['p4'])} | "
            f"{share_cell(st['ord_dist'])} | {share_cell(st['ord_mean'])} | {share_cell(st['unc_edd'])} | "
            f"{share_cell(st['unc_opt'])} | {share_cell(st['inter'])} |")
    lines += ["", "## Ordering checks (solved rows violating each check; tolerance 1e-9)", "",
              f"| {name} | rho | F | q | " + " | ".join(n for n, _, _ in CHECKS) + " |",
              "|---:|---:|---:|---:|" + "---:|" * len(CHECKS)]
    for setting in settings:
        c, rho, fee, q = setting
        v = violations_of(setting_rows(solved, setting))
        lines.append(f"| {c:g} | {rho:g} | {fee:g} | {q:g} | " + " | ".join(str(v[n]) for n, _, _ in CHECKS) + " |")
    lines += ["", "## Skips per setting", "", f"| {name} | rho | F | q | skipped |", "|---:|---:|---:|---:|---:|"]
    for setting in settings:
        c, rho, fee, q = setting
        lines.append(f"| {c:g} | {rho:g} | {fee:g} | {q:g} | {results[setting]['skipped']} |")
    lines += ["", "## Reproduction check against the reference checkpoint", "",
              f"Reference: {law['reference']} (same instance keys, q = 0.5). Matched rows: {repro['matched']}; "
              f"rows without a reference: {repro['missing']}.",
              "", "| quantity | max absolute difference |", "|---|---:|"]
    for k in REPRO_KEYS:
        lines.append(f"| {k} | {fmt(repro['max_abs'][k], 12)} |")
    lines += ["", f"Worst of the three: {fmt(repro['worst'], 12)} (must be <= 1e-9).", "",
              "## Runs", "",
              f"Solved rows in total: {len(solved)}; skipped rows: {len(skipped)}; jobs run in this invocation: {job_count}.",
              f"Wall time of this invocation: {fmt(runtime, 0)} s.", ""]
    path.write_text("\n".join(lines), encoding="utf-8")
    return results


def write_pilot_report(path, solved, skipped, repro, runtime, workers, full_jobs):
    secs = np.asarray([float(r["seconds"]) for r in solved], dtype=float) if solved else np.array([])
    mean = float(secs.mean()) if secs.size else float("nan")
    mx = float(secs.max()) if secs.size else float("nan")
    per_job_wall = mean / workers if secs.size else float("nan")
    lines = [
        "# S2c pilot (20 fixed instances, LaDe point: CV 4.82, rho 0.17, F 8, q 0.5)", "",
        f"Jobs: {len(solved) + len(skipped)} (solved {len(solved)}, skipped {len(skipped)}); workers {workers}; "
        f"pilot wall time {fmt(runtime, 1)} s.", "",
        "| quantity | value |", "|---|---:|",
        f"| mean seconds per solved job (V_DP, P4, P5, P5o, P4e) | {fmt(mean, 2)} |",
        f"| max seconds per solved job | {fmt(mx, 2)} |",
        f"| skipped jobs | {len(skipped)} |",
        "", "Reproduction check against s2b_instances.csv (same instances, LaDe point): matched "
        f"{repro['matched']} rows, missing {repro['missing']}; max |diff| V_DP {fmt(repro['max_abs']['V_DP'], 12)}, "
        f"P4 {fmt(repro['max_abs']['P4'], 12)}, P5 {fmt(repro['max_abs']['P5'], 12)}.", "",
        "## Projection (mean seconds per job x jobs / workers; LaDe point timing applied to all settings)", "",
        "| run | jobs | projected wall time |", "|---|---:|---:|",
    ]
    for label, jobs in (("S2b full grid, 150 instances x 24 settings", 150 * 24),
                        ("S2b reduced, 15 per city (75 instances) x 24", 75 * 24),
                        ("S2 extension, 150 instances x 27 settings", 150 * 27)):
        hours = jobs * per_job_wall / 3600.0 if math.isfinite(per_job_wall) else float("nan")
        lines.append(f"| {label} | {jobs} | {fmt(hours, 2)} h |")
    lines += ["", "The projection uses the LaDe point only; other settings (F, rho, CV) change the DP size and may take longer."
              " Per-solve budget 300 s: the maximum observed is shown above."]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _settings_for(args):
    if args.pilot is not None:
        return (LADE_POINT,)
    return LAWS[args.law]["settings"]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cities", default=",".join(CITIES_ALL))
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--per-city", type=int, default=PER_CITY)
    parser.add_argument("--workers", type=int, default=WORKERS)
    parser.add_argument("--law", choices=sorted(LAWS), default="s2b", help="s2b (default, spike law) or s2 (S2 grid)")
    parser.add_argument("--pilot", type=int, nargs="?", const=PILOT_N, default=None,
                        help="timing pilot: first N // number-of-cities instances per city at the LaDe point (default 20)")
    parser.add_argument("--max-jobs", type=int, default=None, help="quick test: at most this many new jobs")
    parser.add_argument("--summary-only", action="store_true")
    args = parser.parse_args(argv)
    cities = [c.strip() for c in args.cities.split(",") if c.strip()]
    for c in cities:
        if c not in CITIES_ALL:
            parser.error(f"unknown city {c}")
    if args.pilot is not None and args.law != "s2b":
        parser.error("the pilot is defined at the S2b LaDe point only")
    law = LAWS[args.law]
    settings = _settings_for(args)
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    prefix = "s2c_pilot" if args.pilot is not None else law["prefix"]
    inst_path = out_dir / f"{prefix}_instances.csv"
    skip_path = out_dir / f"{prefix}_skipped.csv"
    t_run = timer.perf_counter()

    chosen, _ = S2.build_sample(args.data_dir, cities, args.per_city)
    if args.pilot is not None:
        per = max(1, args.pilot // len(cities))
        chosen = {c: chosen[c][:per] for c in cities}
        print(f"pilot: {per} instances per city, {sum(len(v) for v in chosen.values())} instances, "
              f"LaDe point {LADE_POINT}", flush=True)
    n_instances = sum(len(chosen[c]) for c in cities)
    job_count = 0
    if not args.summary_only:
        done = S2.read_keys(inst_path) | S2.read_keys(skip_path)
        todo = []
        for (c, rho, fee, q) in settings:
            for city in cities:
                for inst in chosen[city]:
                    if S2._skey(c, rho, fee, q, inst) not in done:
                        todo.append((inst, c, rho, fee, q))
        if args.max_jobs is not None:
            todo = todo[:args.max_jobs]
        job_count = len(todo)
        print(f"solving {len(todo)} (setting, instance) jobs with {args.workers} workers", flush=True)
        inst_stream, inst_writer = S2.open_writer(inst_path, SOLVED_FIELDS)
        skip_stream, skip_writer = S2.open_writer(skip_path, SKIP_FIELDS)
        counts = defaultdict(int)
        t_jobs = timer.perf_counter()
        solve = SOLVERS[args.law]
        try:
            ctx = multiprocessing.get_context("fork")
            with ctx.Pool(processes=max(1, args.workers)) as pool:
                for k, (status, job, payload) in enumerate(pool.imap_unordered(solve, todo, chunksize=1), 1):
                    inst, c, rho, fee, q = job
                    base = {"c": repr(float(c)), "rho": repr(float(rho)), "fee": repr(float(fee)),
                            "q": repr(float(q)), "city": inst.city, "region": inst.region, "day": inst.day_label,
                            "hour": inst.hour, "courier": inst.courier_id, "n_tasks": len(inst.tasks),
                            "n_areas": len(inst.areas)}
                    if status == "ok":
                        out = payload
                        inst_writer.writerow({**base, "R": out["R"], "capacity": repr(out["capacity"]),
                                              **{kk: repr(out[kk]) for kk in REPRO_KEYS + ("P5o", "P4e")},
                                              "states": out["states"], "seconds": f"{out['seconds']:.3f}"})
                        inst_stream.flush()
                    elif status == "error":
                        secs, msg = payload
                        print(f"ERROR job {S2._skey(c, rho, fee, q, inst)}: {msg}", flush=True)
                        skip_writer.writerow({**base, "reason": "error", "seconds": f"{secs:.3f}"})
                        skip_stream.flush()
                    else:
                        skip_writer.writerow({**base, "reason": status, "seconds": f"{payload:.3f}"})
                        skip_stream.flush()
                    counts[status] += 1
                    if k % 10 == 0 or k == len(todo):
                        el = timer.perf_counter() - t_jobs
                        rate = el / k
                        print(f"progress {k}/{len(todo)} ok={counts['ok']} time_skip={counts['time']} "
                              f"state_skip={counts['states']} err={counts['error']} elapsed={el:.0f}s "
                              f"mean_per_job={rate:.1f}s eta={rate * (len(todo) - k):.0f}s", flush=True)
        finally:
            inst_stream.close()
            skip_stream.close()

    sampled = {S2._skey(c, rho, fee, q, inst) for (c, rho, fee, q) in settings for city in cities
               for inst in chosen[city]}
    solved = [r for r in load_rows(inst_path) if S2._key(r["c"], r["rho"], r["fee"], r["q"], r["city"], r["region"],
                                                           r["day"], r["hour"], r["courier"]) in sampled]
    skipped = [r for r in S2.load_csv(skip_path) if S2._key(r["c"], r["rho"], r["fee"], r["q"], r["city"], r["region"],
                                                             r["day"], r["hour"], r["courier"]) in sampled]
    reference = S2.load_csv(out_dir / law["reference"])
    reference = [r for r in reference if r["q"] == 0.5]
    repro = reproduction(solved, reference)
    if args.pilot is None:
        summary_path = out_dir / f"{prefix}_summary.md"
        law_info = {"name": law["name"], "reference": law["reference"], "tag": args.law,
                    "marks": {LADE_POINT: " (LaDe)"} if args.law == "s2b" else {}}
        write_summary(summary_path, solved, skipped, settings, law_info, n_instances, repro,
                      timer.perf_counter() - t_run, job_count)
        print(f"wrote {summary_path}", flush=True)
    else:
        report_path = out_dir / "s2c_pilot_report.md"
        write_pilot_report(report_path, solved, skipped, repro, timer.perf_counter() - t_run, args.workers,
                           job_count)
        print(f"wrote {report_path}", flush=True)
    return 0


if __name__ == "__main__":
    # Re-import under the module name so the workers are pickled by their module path, not as __main__.
    import run_seq_s2c as module
    sys.exit(module.main())
