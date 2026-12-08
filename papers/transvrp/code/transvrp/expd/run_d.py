"""D4: fit every arm per (source, route, mapping) on a training generator fitted from the
history days, and evaluate on the days of one split (EXPERIMENT_D.md sections 3, 4, 6, 9).

Per job (source, inst, route_id, q):
  mapping -> history paths -> FittedGenerator (history only) -> N = 10^5 training paths
  -> arms none / baton_eq / oracle (expa.baselines), thr (expb registry),
     boost_f0 / boost_f3 (expc.boost_sets, rep 0) fitted on the training paths
  -> evaluation on the days of the split: per-day recourse costs of every arm.

Only the ``dev`` split may be run freely. ``test`` is refused unless RESEARCH_LOG.md holds a
line ``FROZEN COMMIT D: <hash>`` equal to the current HEAD and the code tree is clean.

Outputs (code/results/expD/<split>/):
  partial/<source>/<inst>_r<route_id>_q<q>.npz   one file per job (resumable; a job is
                                                 skipped when its file exists)
  rows_<source>.csv.gz, jobs_<source>.csv        merged at the end of a run

CLI: python -m transvrp.expd.run_d --split dev [--sources hz,divvy] [--routes 3]
     [--q 0,1] [--workers 4]
"""
import os

# single-threaded numerics in every process, set before the heavy imports below
for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from dataclasses import dataclass  # noqa: E402
from functools import lru_cache  # noqa: E402
from multiprocessing import get_context  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from ..expa.baselines import classical_ladder, eval_classical  # noqa: E402
from ..expa.features import RouteCache, RouteStats  # noqa: E402
from ..expa.paths import current_commit, route_specs, tree_is_clean  # noqa: E402
from ..expa.simulate import simulate_policy  # noqa: E402
from ..expb.registry import fit_arm  # noqa: E402
from ..expc.boost_sets import fit_boost_set  # noqa: E402
from .copula import FittedGenerator  # noqa: E402
from .mapping import eligible_routes, mapping, route_paths, stable_hash  # noqa: E402,F401
from .sources import CODE_DIR, SOURCES, build_source  # noqa: E402

N_TRAIN = 100_000
FIT_WINDOW = 28                # section 4 (changelog 2026-12-08): fit on the 28 usable days before the split
TRAIN_SEED_OFFSET = 1          # training seed = mapping seed + 1 (section 4)
Q_VALUES = (0, 1, 2, 3, 4)
SPLITS = ("dev", "test")
ARMS = ("none", "baton", "oracle", "thr", "boost_f0", "boost_f3")
LADDER_LABEL = {"none": "none", "baton": "baton_eq", "oracle": "oracle"}
BOOST_SET = {"boost_f0": "F0", "boost_f3": "F3"}

RESEARCH_LOG = CODE_DIR.parent / "RESEARCH_LOG.md"
RESULTS_ROOT = CODE_DIR / "results" / "expD"
FROZEN_D_RE = re.compile(r"^FROZEN COMMIT D: ([0-9a-f]{40})\r?$", re.MULTILINE)


class SplitGateError(RuntimeError):
    """Raised when the test split is requested without a matching frozen commit."""


# ======================================================================================
# Gate
# ======================================================================================

def verify_split_gate(split: str) -> None:
    """Dev is always allowed. Test requires a ``FROZEN COMMIT D: <hash>`` line in
    RESEARCH_LOG.md with hash == current HEAD, and a clean code tree. Reads the module
    globals ``RESEARCH_LOG``, ``current_commit`` and ``tree_is_clean`` at call time."""
    if split == "dev":
        return
    if split != "test":
        raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
    log = Path(RESEARCH_LOG)
    recorded = set()
    if log.exists():
        recorded = {m.group(1) for m in FROZEN_D_RE.finditer(log.read_text(encoding="utf-8"))}
    head = current_commit()
    if head not in recorded:
        raise SplitGateError(
            "test split refused: RESEARCH_LOG.md has no line 'FROZEN COMMIT D: <hash>' "
            f"matching HEAD ({head})")
    if not tree_is_clean():
        raise SplitGateError("test split refused: uncommitted or untracked .py changes "
                             "under papers/transvrp/code")


# ======================================================================================
# Paths and jobs
# ======================================================================================

@dataclass(frozen=True)
class Job:
    source: str
    inst: str
    route_id: int
    q: int


def split_dir(split: str, results_root: Path = RESULTS_ROOT) -> Path:
    return Path(results_root) / split


def partial_path(split: str, job: Job, results_root: Path = RESULTS_ROOT) -> Path:
    return (split_dir(split, results_root) / "partial" / job.source
            / f"{job.inst}_r{job.route_id}_q{job.q}.npz")


def make_jobs(sources, routes_limit=None, qs=Q_VALUES) -> list:
    routes = eligible_routes()
    if routes_limit is not None:
        routes = routes[: int(routes_limit)]
    return [Job(s, inst, rid, int(q)) for s in sources for (inst, rid) in routes for q in qs]


@lru_cache(maxsize=None)
def _source(name: str):
    return build_source(name)


@lru_cache(maxsize=None)
def _spec(inst: str, route_id: int):
    for s in route_specs(inst):
        if s.route_id == route_id:
            return s
    raise ValueError(f"{inst} has no route {route_id}")


# ======================================================================================
# One job
# ======================================================================================

def _eval_simulated(spec, models, stats, ev) -> np.ndarray:
    cache = RouteCache(spec, ev, stats)
    costs, _ = simulate_policy(cache, spec.B, spec.H, spec.E, models, H_bill=spec.H)
    return np.asarray(costs, dtype=float)


def fit_window_source(source, split: str, window: int = FIT_WINDOW):
    """Copy of ``source`` whose 'history' is the ``window`` usable days immediately before
    the first day of ``split`` (weekday weights and generator both use these days).
    For dev these are the last history days; for test, the last dev and history days."""
    import dataclasses
    start = int(source.split[split][0])
    if start < window:
        raise ValueError(f"split {split!r} starts at day {start} < window {window}")
    hist = np.arange(start - window, start)
    return dataclasses.replace(source, split={**source.split, "history": hist})


def compute_job(source, spec, q: int, split: str, n_train: int = N_TRAIN) -> dict:
    """Fit all arms on the training paths of one (source, route, mapping) and evaluate them
    on the days of ``split``. Returns {"costs": {arm: (n_eval,)}, "record": dict}.
    Only the FIT_WINDOW days before ``split`` (generator fit) and the days of ``split`` are read."""
    t_job = time.perf_counter()
    source = fit_window_source(source, split)
    mp = mapping(source, spec, q)
    hist = route_paths(source, spec, mp, "history")
    gen = FittedGenerator.fit(hist)
    train = gen.sample(int(n_train), seed=mp.seed + TRAIN_SEED_OFFSET)
    ev = route_paths(source, spec, mp, split)

    costs: dict = {}
    fit_s: dict = {}
    stats_train = RouteStats.fit(train)
    for arm, label in LADDER_LABEL.items():
        t0 = time.perf_counter()
        models = classical_ladder(spec, train.g, (label,), stats=stats_train)
        fit_s[arm] = time.perf_counter() - t0
        costs[arm] = np.asarray(eval_classical(spec, models, ev.g)[label]["costs"], dtype=float)

    t0 = time.perf_counter()
    models, stats, _diag, _budget = fit_arm("thr", spec, train, int(n_train), 0)
    fit_s["thr"] = time.perf_counter() - t0
    costs["thr"] = _eval_simulated(spec, models, stats, ev)

    for arm, set_name in BOOST_SET.items():
        t0 = time.perf_counter()
        models, stats, _diag = fit_boost_set(spec, train, int(n_train), 0, set_name)
        fit_s[arm] = time.perf_counter() - t0
        costs[arm] = _eval_simulated(spec, models, stats, ev)

    record = {
        "source": source.name, "inst": spec.inst, "route_id": int(spec.route_id), "q": int(q),
        "m": int(spec.m), "B": float(spec.B), "E0": float(spec.E0),
        "n_hist": int(hist.p.shape[0]), "n_eval": int(ev.p.shape[0]), "n_train": int(n_train),
        "seed": int(mp.seed), "centre": int(mp.centre),
        "rho_d": float(gen.rho_d), "rho_p": float(gen.rho_p), "rho_pd": float(gen.rho_pd),
        "hist_W_mean": float(hist.g.sum(axis=1).mean()),
        "gen_W_mean": float(train.g.sum(axis=1).mean()),
        "job_seconds": time.perf_counter() - t_job,
    }
    for arm in ARMS:
        record[f"fit_seconds_{arm}"] = float(fit_s[arm])
    return {"costs": costs, "record": record}


def _save_job(path: Path, out: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name[: -len(".npz")] + ".tmp.npz")
    arrays = {f"cost__{arm}": out["costs"][arm] for arm in ARMS}
    arrays["record"] = np.array(json.dumps(out["record"]))
    np.savez(tmp, **arrays)
    os.replace(tmp, path)


def run_job(args) -> str:
    """Worker entry point: args = (split, Job, results_root). Returns 'skip' or 'done'."""
    split, job, results_root = args
    path = partial_path(split, job, results_root)
    if path.exists():
        return "skip"
    source = _source(job.source)
    spec = _spec(job.inst, job.route_id)
    out = compute_job(source, spec, job.q, split)
    _save_job(path, out)
    return "done"


def _init_worker() -> None:
    try:
        import torch
        torch.set_num_threads(1)
    except ImportError:            # torch is optional for the arms in this module
        pass


# ======================================================================================
# Merge
# ======================================================================================

def load_partial(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as z:
        record = json.loads(str(z["record"]))
        costs = {arm: np.asarray(z[f"cost__{arm}"], dtype=float) for arm in ARMS}
    return {"record": record, "costs": costs}


def merge_source(split: str, source_name: str, results_root: Path = RESULTS_ROOT) -> dict:
    """Writes rows_<source>.csv.gz and jobs_<source>.csv from all partial files of the source."""
    base = split_dir(split, results_root)
    files = sorted((base / "partial" / source_name).glob("*.npz")) \
        if (base / "partial" / source_name).exists() else []
    src = _source(source_name)
    day_idx = src.split[split]
    labels = [src.days[int(i)] for i in day_idx]
    row_parts, job_recs = [], []
    for f in files:
        p = load_partial(f)
        rec = p["record"]
        job_recs.append(rec)
        n_eval = len(next(iter(p["costs"].values())))
        base_cols = {"source": source_name, "inst": rec["inst"], "route_id": rec["route_id"],
                     "q": rec["q"]}
        for arm in ARMS:
            c = p["costs"][arm]
            row_parts.append(pd.DataFrame({
                **base_cols, "day": np.arange(n_eval), "day_label": labels[:n_eval],
                "arm": arm, "cost": c}))
    base.mkdir(parents=True, exist_ok=True)
    rows_path = base / f"rows_{source_name}.csv.gz"
    jobs_path = base / f"jobs_{source_name}.csv"
    rows = pd.concat(row_parts, ignore_index=True) if row_parts else pd.DataFrame(
        columns=["source", "inst", "route_id", "q", "day", "day_label", "arm", "cost"])
    rows.to_csv(rows_path, index=False, compression="gzip")
    pd.DataFrame(job_recs).to_csv(jobs_path, index=False)
    return {"source": source_name, "jobs": len(job_recs), "rows": int(len(rows)),
            "rows_path": str(rows_path), "jobs_path": str(jobs_path)}


# ======================================================================================
# Driver
# ======================================================================================

def run_split(split: str, sources, routes_limit=None, qs=Q_VALUES, workers: int = 4,
              results_root: Path = RESULTS_ROOT, log=print) -> dict:
    verify_split_gate(split)                      # refuses test before any data is read
    sources = list(sources)
    for s in sources:
        if s not in SOURCES:
            raise ValueError(f"unknown source {s!r}; expected one of {SOURCES}")
    jobs = make_jobs(sources, routes_limit, qs)
    todo = [j for j in jobs if not partial_path(split, j, results_root).exists()]
    log(f"split={split} jobs={len(jobs)} todo={len(todo)} workers={workers}")
    t0 = time.time()
    done = 0
    args = [(split, j, results_root) for j in todo]
    if workers <= 1 or len(args) <= 1:
        _init_worker()
        it = map(run_job, args)
        for j, status in zip(todo, it):
            done += 1
            log(f"[{done}/{len(todo)}] {j.source} {j.inst} r{j.route_id} q{j.q} {status} "
                f"elapsed={time.time() - t0:.0f}s")
    else:
        ctx = get_context("spawn")
        with ProcessPoolExecutor(max_workers=workers, mp_context=ctx,
                                 initializer=_init_worker) as ex:
            for j, status in zip(todo, ex.map(run_job, args, chunksize=1)):
                done += 1
                log(f"[{done}/{len(todo)}] {j.source} {j.inst} r{j.route_id} q{j.q} {status} "
                    f"elapsed={time.time() - t0:.0f}s")
    merged = [merge_source(split, s, results_root) for s in sources]
    for mrg in merged:
        log(f"merged {mrg['source']}: jobs={mrg['jobs']} rows={mrg['rows']}")
    log(f"DONE split={split} elapsed={time.time() - t0:.0f}s")
    return {"jobs": len(jobs), "computed": done, "merged": merged}


def _parse_list(text: str, cast=str):
    return [cast(x.strip()) for x in text.split(",") if x.strip()]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="EXPERIMENT D: fit arms and evaluate per day")
    ap.add_argument("--split", required=True, choices=SPLITS)
    ap.add_argument("--sources", default=",".join(SOURCES))
    ap.add_argument("--routes", type=int, default=None,
                    help="first N eligible routes (file order) per source; default all")
    ap.add_argument("--q", default=",".join(str(q) for q in Q_VALUES))
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args(argv)
    try:
        verify_split_gate(args.split)
    except SplitGateError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    run_split(args.split, _parse_list(args.sources), args.routes,
              tuple(_parse_list(args.q, int)), args.workers,
              log=lambda msg: print(msg, flush=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
