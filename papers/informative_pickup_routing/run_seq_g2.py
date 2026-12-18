"""Gate G2 (SEQ_MODEL.md section 6): do the sequence and the adaptive order matter in small single-courier cells.

For cities jl, yt, sh, hz, cq: build the snapshot cells (seq_cells.build_cells), take every eligible single-courier
instance (3..7 pending tasks, at most 3 known areas; seq_dp.make_instances).  If a city has more than 400 eligible
instances, a seeded sample of 400 (numpy default_rng(0), sorted) is solved and the sample size is recorded.
Each instance is solved by seq_dp.solve_instance with a 60 s wall-clock budget; instances over budget (or over the DP
state limit) are skipped and counted.

Outputs (manuscript_results/seq/):
  g2_instances.csv  one row per solved instance (checkpoint: rows already present are not recomputed on restart)
  g2_skipped.csv    instances skipped for time or state limit (also checkpointed)
  g2_summary.md     counts, pooled sums, g, the adaptive-order share, means, ordering violations, bootstrap interval, verdict
  g2_run.log        progress (written by the shell command that starts this script)

g = sum(V_FV - V_DP) / sum(V_FV - V_PI), pooled over solved instances.  The day-cluster bootstrap resamples the
evaluation calendar dates (MM-DD, pooled over the five cities) with replacement, 10,000 times, seed 0.
Verdict: g < 0.05 -> "STOP: decide with the author", otherwise "GO".
"""

from __future__ import annotations

import argparse
import csv
import math
import multiprocessing
import time as timer
from collections import defaultdict
from pathlib import Path

import numpy as np

import run_lade_appointment_audit as A
import seq_cells as S
import seq_dp as D
from run_phase2_audit import region_geometry
from run_seq_g1 import CITIES_ALL, DATA_DIR

HERE = Path(__file__).resolve().parent
DEFAULT_OUT = HERE / "manuscript_results" / "seq"
SAMPLE_CAP = 400
SAMPLE_SEED = 0
TIME_BUDGET = 60.0
BOOT_RESAMPLES = 10_000
BOOT_SEED = 0
THRESHOLD = 0.05
REGIONS_PER_CITY = 6
FIELDS = ("city", "region", "day", "hour", "courier", "n_tasks", "n_areas",
          "V_PI", "V_DP", "V_FIX", "V_FV", "V_EDD", "states", "seconds")
SKIP_FIELDS = ("city", "region", "day", "hour", "courier", "n_tasks", "n_areas", "reason", "seconds")


def region_centres(csv_path, city, limit_regions=REGIONS_PER_CITY):
    """Region depot = region centre, computed exactly as run_r2_snapshots does (run_phase2_audit.region_geometry:
    component-wise median of the unique training-day pickup stops).  seq_cells does not carry it, so it is recomputed
    here from the same pickup log."""
    jobs, _, train = A.read_logs(csv_path, city)
    regions = [r for r, _ in train.most_common(limit_regions)]
    start = int(A.timestamp("08-01 00:00:00") // A.MINUTES_PER_DAY)
    geo = region_geometry(jobs, set(regions), start)
    return {r: tuple(geo[r]["centre"]) for r in regions}


def sample(instances, cap=SAMPLE_CAP, seed=SAMPLE_SEED):
    if len(instances) <= cap:
        return list(instances)
    rng = np.random.default_rng(seed)
    idx = np.sort(rng.choice(len(instances), size=cap, replace=False))
    return [instances[i] for i in idx]


def key_of(inst):
    return (inst.city, inst.region, inst.day_label, str(inst.hour), inst.courier_id)


def read_keys(path):
    if not path.exists():
        return set()
    with path.open(newline="", encoding="utf-8") as stream:
        return {(r["city"], r["region"], r["day"], r["hour"], r["courier"]) for r in csv.DictReader(stream)}


def open_writer(path, fields):
    new = not path.exists() or path.stat().st_size == 0
    stream = path.open("a", newline="", encoding="utf-8")
    writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
    if new:
        writer.writeheader()
        stream.flush()
    return stream, writer


def load_rows(path):
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    for r in rows:
        for k in ("V_PI", "V_DP", "V_FIX", "V_FV", "V_EDD", "seconds"):
            r[k] = float(r[k])
        r["states"] = int(r["states"])
        r["n_tasks"] = int(r["n_tasks"])
        r["n_areas"] = int(r["n_areas"])
    return rows


def ratio(num, den):
    return num / den if den != 0 else float("nan")


def aggregate(rows):
    out = {"n": len(rows)}
    if not rows:
        return out
    tot = {k: sum(r[k] for r in rows) for k in ("V_PI", "V_DP", "V_FIX", "V_FV", "V_EDD")}
    out.update({f"sum_{k}": v for k, v in tot.items()})
    out["g"] = ratio(tot["V_FV"] - tot["V_DP"], tot["V_FV"] - tot["V_PI"])
    out["share_fix"] = ratio(tot["V_FIX"] - tot["V_DP"], tot["V_FV"] - tot["V_PI"])
    for k in ("V_PI", "V_DP", "V_FIX", "V_FV", "V_EDD"):
        out[f"mean_{k}"] = tot[k] / len(rows)
    out["viol_pi_dp"] = sum(r["V_PI"] > r["V_DP"] + D.TOL for r in rows)
    out["viol_dp_fix"] = sum(r["V_DP"] > r["V_FIX"] + D.TOL for r in rows)
    out["viol_dp_fv"] = sum(r["V_DP"] > r["V_FV"] + D.TOL for r in rows)
    out["viol_fix_fv"] = sum(r["V_FIX"] > r["V_FV"] + D.TOL for r in rows)
    out["mean_states"] = sum(r["states"] for r in rows) / len(rows)
    out["max_seconds"] = max(r["seconds"] for r in rows)
    out["sum_seconds"] = sum(r["seconds"] for r in rows)
    return out


def bootstrap_g(rows):
    """Day-cluster bootstrap of pooled g: resample calendar dates with replacement, recompute the ratio of sums."""
    days = sorted({r["day"] for r in rows})
    index = {d: i for i, d in enumerate(days)}
    num = np.zeros(len(days))
    den = np.zeros(len(days))
    for r in rows:
        i = index[r["day"]]
        num[i] += r["V_FV"] - r["V_DP"]
        den[i] += r["V_FV"] - r["V_PI"]
    rng = np.random.default_rng(BOOT_SEED)
    draws = rng.integers(0, len(days), size=(BOOT_RESAMPLES, len(days)))
    nsum = num[draws].sum(axis=1)
    dsum = den[draws].sum(axis=1)
    g_star = nsum / dsum
    g_star = g_star[np.isfinite(g_star)]
    return float(np.percentile(g_star, 2.5)), float(np.percentile(g_star, 97.5)), len(days)


def fmt(x, digits=4):
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return "n/a"
    return f"{x:.{digits}f}"


def write_summary(path, rows_by_city, skipped_by_city, eligible_by_city, timing, pooled, boot, cities):
    lo, hi, ndays = boot
    g = pooled.get("g", float("nan"))
    verdict = ("STOP: decide with the author" if g < THRESHOLD else "GO")
    lines = [
        "# G2 exact DP: does the sequence matter? (SEQ_MODEL.md section 6)", "",
        "Cells: one courier, 3..7 pending tasks, at most 3 known areas; exact DP over the 92 training rows (equal weights). "
        "Evaluation days 08-01..10-31, snapshots 08:00 and 10:00, six regions per city, H = 20 min, p50 capacity, "
        "volumes v = 1 + X_a / n_a, costs of the submitted paper (courier km 0.10, late 1.5, driver fee 8 + 1.2 x 0.10 per km).",
        "",
        "## Counts", "",
        "| City | Eligible | Sampled (cap 400, seed 0) | Solved | Skipped (time > 60 s) | Skipped (state limit) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for c in cities:
        skipped = skipped_by_city.get(c, {})
        lines.append(f"| {c} | {eligible_by_city.get(c, 0)} | {min(eligible_by_city.get(c, 0), SAMPLE_CAP)} | "
                     f"{len(rows_by_city.get(c, []))} | {skipped.get('time', 0)} | {skipped.get('states', 0)} |")
    lines += ["", "## Pooled values (sums over solved instances)", "",
              "| Quantity | Sum | Mean |", "|---|---:|---:|"]
    for k in ("V_PI", "V_DP", "V_FIX", "V_FV", "V_EDD"):
        lines.append(f"| {k} | {fmt(pooled.get('sum_' + k, float('nan')), 2)} | {fmt(pooled.get('mean_' + k, float('nan')), 3)} |")
    lines += ["", "## Gate statistics", "",
              "| Scope | Instances | g = sum(V_FV-V_DP)/sum(V_FV-V_PI) | Share sum(V_FIX-V_DP)/sum(V_FV-V_PI) |",
              "|---|---:|---:|---:|"]
    for c in cities:
        agg = aggregate(rows_by_city.get(c, []))
        if agg["n"]:
            lines.append(f"| {c} | {agg['n']} | {fmt(agg['g'])} | {fmt(agg['share_fix'])} |")
    lines.append(f"| **pooled** | {pooled.get('n', 0)} | **{fmt(g)}** | {fmt(pooled.get('share_fix', float('nan')))} |")
    lines += ["", f"Day-cluster bootstrap 95 % interval for pooled g: [{fmt(lo)}, {fmt(hi)}] "
              f"({BOOT_RESAMPLES} resamples of {ndays} evaluation dates pooled over the cities, seed {BOOT_SEED}).",
              "", "## Ordering checks (tolerance 1e-9; counts of violations)", "",
              "| Check | Violations |", "|---|---:|",
              f"| V_PI <= V_DP | {pooled.get('viol_pi_dp', 0)} |",
              f"| V_DP <= V_FIX | {pooled.get('viol_dp_fix', 0)} |",
              f"| V_DP <= V_FV | {pooled.get('viol_dp_fv', 0)} |",
              f"| V_FIX <= V_FV | {pooled.get('viol_fix_fv', 0)} |", "",
              "## Runtime", "",
              f"Mean DP states per instance: {fmt(pooled.get('mean_states', float('nan')), 1)}; "
              f"max seconds per instance: {fmt(pooled.get('max_seconds', float('nan')), 2)}; "
              f"total solver seconds: {fmt(pooled.get('sum_seconds', float('nan')), 1)}.",
              "Build and read time (seconds): " + "; ".join(f"{c} {t:.1f}" for c, t in timing.items()), "",
              f"**Verdict:** {verdict} (pooled g = {fmt(g)}, threshold {THRESHOLD}).", "",
              "Notes: V_FIX - V_DP is the part due to adapting the order itself; V_FV - V_DP the part due to the submitted "
              "model's first-visit-only decision. Intervals are descriptive for the pooled point estimate.", ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def _solve(inst):
    """Worker: solve one instance under the time budget.  Returns (status, inst, payload)."""
    started = timer.perf_counter()
    try:
        out = D.solve_instance(inst, deadline=started + TIME_BUDGET)
    except D.TimeBudgetExceeded:
        return "time", inst, timer.perf_counter() - started
    except D.StateLimitExceeded:
        return "states", inst, timer.perf_counter() - started
    return "ok", inst, out


def _base(inst):
    return {"city": inst.city, "region": inst.region, "day": inst.day_label, "hour": inst.hour,
            "courier": inst.courier_id, "n_tasks": len(inst.tasks), "n_areas": len(inst.areas)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cities", default=",".join(CITIES_ALL), help="comma list of: " + ", ".join(CITIES_ALL))
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--workers", type=int, default=3, help="parallel solver processes (default 3)")
    parser.add_argument("--max-instances", type=int, default=None,
                        help="quick test: solve at most this many new instances in total (default: all sampled)")
    args = parser.parse_args(argv)
    cities = [c.strip() for c in args.cities.split(",") if c.strip()]
    for c in cities:
        if c not in CITIES_ALL:
            parser.error(f"unknown city {c}")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    inst_path = args.out_dir / "g2_instances.csv"
    skip_path = args.out_dir / "g2_skipped.csv"
    done = read_keys(inst_path) | read_keys(skip_path)

    eligible_by_city, timing, todo = {}, {}, []
    for city in cities:
        t0 = timer.perf_counter()
        csv_path = args.data_dir / f"pickup_{city}.csv"
        cells = S.build_cells(city, csv_path, limit_regions=REGIONS_PER_CITY)
        centres = region_centres(csv_path, city)
        instances = [inst for cell in cells for inst in D.make_instances(cell, centres)]
        eligible_by_city[city] = len(instances)
        chosen = sample(instances)
        timing[city] = timer.perf_counter() - t0
        new = [inst for inst in chosen if key_of(inst) not in done]
        todo.extend(new)
        print(f"[{city}] cells={len(cells)} eligible={len(instances)} sampled={len(chosen)} "
              f"already_done={len(chosen) - len(new)} to_solve={len(new)} build={timing[city]:.1f}s", flush=True)
    if args.max_instances is not None:
        todo = todo[:args.max_instances]
    print(f"solving {len(todo)} instances with {args.workers} workers", flush=True)

    inst_stream, inst_writer = open_writer(inst_path, FIELDS)
    skip_stream, skip_writer = open_writer(skip_path, SKIP_FIELDS)
    t_run = timer.perf_counter()
    counts = defaultdict(int)
    try:
        ctx = multiprocessing.get_context("fork")
        with ctx.Pool(processes=max(1, args.workers)) as pool:
            for k, (status, inst, payload) in enumerate(pool.imap_unordered(_solve, todo, chunksize=1), 1):
                base = _base(inst)
                if status == "ok":
                    out = payload
                    inst_writer.writerow({**base, "V_PI": repr(out["V_PI"]), "V_DP": repr(out["V_DP"]),
                                          "V_FIX": repr(out["V_FIX"]), "V_FV": repr(out["V_FV"]),
                                          "V_EDD": repr(out["V_EDD"]), "states": out["states"],
                                          "seconds": f"{out['seconds']:.3f}"})
                    inst_stream.flush()
                else:
                    skip_writer.writerow({**base, "reason": status, "seconds": f"{payload:.3f}"})
                    skip_stream.flush()
                counts[status] += 1
                if k % 25 == 0 or k == len(todo):
                    print(f"progress {k}/{len(todo)} ok={counts['ok']} time_skip={counts['time']} "
                          f"state_skip={counts['states']} elapsed={timer.perf_counter() - t_run:.0f}s", flush=True)
    finally:
        inst_stream.close()
        skip_stream.close()

    all_rows = [r for r in load_rows(inst_path) if r["city"] in cities]
    pooled = aggregate(all_rows)
    rows_by_city = {c: [r for r in all_rows if r["city"] == c] for c in cities}
    boot = bootstrap_g(all_rows) if all_rows else (float("nan"), float("nan"), 0)
    skipped_by_city = defaultdict(lambda: defaultdict(int))
    if skip_path.exists():
        with skip_path.open(newline="", encoding="utf-8") as stream:
            for r in csv.DictReader(stream):
                if r["city"] in cities:
                    skipped_by_city[r["city"]][r["reason"]] += 1
    write_summary(args.out_dir / "g2_summary.md", rows_by_city, skipped_by_city, eligible_by_city, timing, pooled,
                  boot, cities)
    print(f"pooled g = {fmt(pooled.get('g', float('nan')))}; n = {pooled['n']}; "
          f"interval [{fmt(boot[0])}, {fmt(boot[1])}]", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
