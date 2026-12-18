"""Module 1 of the sequential extension (SEQ_MODEL.md sections 1 and 2): snapshot cells and the per-area prior/posterior.

Cells mirror run_r2_snapshots._run (imported helpers, not copied):
  * regions: the top `limit_regions` by training orders (fixed 05-01..07-31 window, as in A.read_logs);
  * days: evaluation 08-01..10-31 (92 days); snapshots at 08:00 and 10:00;
  * pending task of a courier at snapshot t: accepted <= t < min(picked, due) (the _run definition; strict_open only
    changes the first-stop menu, never the pending set, so it does not enter a cell);
  * position: the latest pickup GPS fix seen within the preceding STALE_LIMIT (60) minutes (the _run rule);
  * n_area[a]: number of pending tasks of area a over ALL couriers of the region at the snapshot (the _run area_tasks
    count, which includes couriers later dropped for lacking a fix);
  * courier capacity: capacity_rule(sum of its pending tasks' training-day loads, 'p50') over the fixed 92 training
    days, where a task's training-day load is 1 + X_a,d / n_a (or 1 when its area is unknown);
  * prior: the 92 training-day counts X_a,d of new bookings in [t, t+20 min) per area, same clock window (horizon 20,
    via r2_lib.read_new_bookings); the realised row is the evaluation day's count in the same window.

Deliberate differences from _run: couriers with >= 1 pending task are kept (not >= 2).  Only training days 0..91 enter
the prior; an assertion guards that every training day precedes the snapshot day.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path

import numpy as np

import run_lade_appointment_audit as A
from r2_lib import FIXED_DAYS, HOURS, capacity_rule, day_labels, read_new_bookings, training_range
from run_lade_replay import CITIES

SEQ_HORIZON = 20          # minutes; X counts new bookings in [t, t + 20)
CAPACITY_MODE = "p50"
EVAL_START, EVAL_END = "08-01 00:00:00", "10-31 00:00:00"


@dataclass(frozen=True)
class Task:
    id: str
    aoi: str | None
    stop: tuple          # (lng, lat)
    opened: float        # absolute minutes (day index * 1440 + minute of day), as in run_lade_appointment_audit
    due: float
    accepted: float
    picked: float


@dataclass
class Courier:
    id: str
    position: tuple      # (lng, lat) of the latest pickup GPS fix within the preceding hour
    tasks: list          # list[Task], pending at the snapshot
    capacity: float      # p50 of training-day route loads (whole parcels)


@dataclass
class Cell:
    city: str
    region: str
    day_label: str       # "MM-DD" evaluation day
    hour: int            # snapshot hour (8 or 10)
    couriers: list       # list[Courier], each with >= 1 pending task and a position fix
    areas: list          # sorted area ids (aoi strings) appearing in the region's pending tasks
    n_area: dict         # aoi -> number of pending tasks of that aoi in the region at the snapshot
    prior: np.ndarray    # shape (FIXED_DAYS, len(areas)): training-day counts X_a,d in [t, t+20)
    realised: np.ndarray  # shape (len(areas),): evaluation-day counts in the same window
    planning: float = 0.0  # absolute snapshot minute (day index * 1440 + hour * 60)


def volume(task, x_by_area, cell):
    """Parcel volume of a task under observed/hypothesised area counts: v_j = 1 + X_a / n_a (1 if the area is unknown)."""
    if task.aoi is None:
        return 1.0
    return 1.0 + float(x_by_area[task.aoi]) / cell.n_area[task.aoi]


def posterior_weights(prior, observed):
    """Kernel posterior over training days (SEQ_MODEL.md section 2).

    observed: dict area_index -> observed count x_a.  Weight of day d is proportional to
    prod_a exp(-(x_a - X_a,d)^2 / (2 s_a^2)) with s_a = max(1, 0.5 * sd_a), sd_a the sample standard deviation of
    column a over the training rows (ddof = 1).  Nothing observed gives the uniform weights.
    """
    prior = np.asarray(prior, dtype=float)
    n = prior.shape[0]
    if not observed:
        return np.full(n, 1.0 / n)
    log_w = np.zeros(n)
    for a, x in observed.items():
        col = prior[:, a]
        s = max(1.0, 0.5 * float(col.std(ddof=1))) if n > 1 else 1.0
        log_w += -((float(x) - col) ** 2) / (2.0 * s * s)
    w = np.exp(log_w - log_w.max())
    return w / w.sum()


def exact_posterior(prior, observed):
    """Exact conditioning on equality: uniform over the training rows equal to the observations on every observed area.

    Returns None when no training row matches (the normalised weights do not exist).  With nothing observed every row
    matches, so the result is uniform.
    """
    prior = np.asarray(prior, dtype=float)
    match = np.ones(prior.shape[0], dtype=bool)
    for a, x in observed.items():
        match &= prior[:, a] == float(x)
    if not match.any():
        return None
    w = match.astype(float)
    return w / w.sum()


def expected_load(courier, cell, weights):
    """Expected parcel load of a courier's pending tasks under the weighted prior: sum_j E[v_j]."""
    w = np.asarray(weights, dtype=float)
    index = {a: i for i, a in enumerate(cell.areas)}
    total = 0.0
    for task in courier.tasks:
        if task.aoi is None:
            total += 1.0
        else:
            total += 1.0 + float(w @ cell.prior[:, index[task.aoi]]) / cell.n_area[task.aoi]
    return total


def build_cells(city, csv_path, limit_regions=6, limit_days=None):
    """All snapshot cells of one city (evaluation days 08-01..10-31, hours 8 and 10); the CSV is read once per call.

    limit_days keeps only the first N evaluation days (for quick tests).  Cells with no courier are not returned.
    """
    if city not in CITIES:
        raise ValueError(f"unknown city {city!r}")
    csv_path = Path(csv_path)
    jobs, positions, train = A.read_logs(csv_path, city)
    nb, area_of = read_new_bookings(csv_path, hours=HOURS, horizon=SEQ_HORIZON)
    regions = [r for r, _ in train.most_common(limit_regions)]
    labels = day_labels()
    index = {lab: i for i, lab in enumerate(labels)}
    start = int(A.timestamp(EVAL_START) // A.MINUTES_PER_DAY)
    end = int(A.timestamp(EVAL_END) // A.MINUTES_PER_DAY)
    assert end - start + 1 == 92, "evaluation window must be 92 days"
    eval_days = set(range(start, end + 1))
    if limit_days is not None:
        eval_days = set(sorted(eval_days)[:limit_days])

    data = defaultdict(list)
    for (day, region, courier), pending in jobs.items():
        if day in eval_days and region in regions:
            data[day, region].append((courier, pending, positions[day, region, courier]))

    series_cache = {}

    def series(hour, region, aoi):
        key = (hour, region, aoi)
        if key not in series_cache:
            series_cache[key] = nb.series(hour, region, aoi, labels)
        return series_cache[key]

    cells = []
    for (day, region), records in sorted(data.items()):
        label = (date(2000, 1, 1) + timedelta(days=day)).strftime("%m-%d")
        di = index[label]
        lo, hi = training_range("fixed", di)
        assert hi <= di and (lo, hi) == (0, FIXED_DAYS), "training days must precede the snapshot day"
        for hour in HOURS:
            planning = day * A.MINUTES_PER_DAY + hour * 60
            # Region-level pending counts per area, over all couriers (as run_r2_snapshots area_tasks).
            area_tasks = Counter()
            pending_by_courier = []
            for courier, options, fixes in records:
                pending = [job for job in options if job.accepted <= planning < min(job.picked, job.due)]
                if not pending:
                    continue
                for job in pending:
                    a = area_of.get((region, *job.stop))
                    if a is not None:
                        area_tasks[a] += 1
                pending_by_courier.append((courier, pending, fixes))
            # Couriers need a GPS fix in the preceding hour (the _run staleness rule).
            usable = []
            for courier, pending, fixes in pending_by_courier:
                recent = [(seen, point) for observed, seen, point in fixes
                          if planning - A.STALE_LIMIT <= seen <= observed <= planning]
                if recent:
                    usable.append((courier, pending, max(recent)[1]))
            if not usable:
                continue
            areas = sorted(area_tasks)
            n_area = {a: int(area_tasks[a]) for a in areas}
            if areas:
                prior = np.column_stack([series(hour, region, a)[lo:hi] for a in areas])
                realised = np.array([series(hour, region, a)[di] for a in areas], dtype=float)
            else:
                prior = np.zeros((hi - lo, 0))
                realised = np.zeros(0)
            col = {a: i for i, a in enumerate(areas)}
            couriers = []
            for courier, pending, position in usable:
                ordered = sorted(pending, key=lambda job: (job.due, job.accepted))
                tasks = [Task(id=f"{courier}-{k}", aoi=area_of.get((region, *job.stop)), stop=job.stop,
                              opened=job.opened, due=job.due, accepted=job.accepted, picked=job.picked)
                         for k, job in enumerate(ordered)]
                # Training-day route load: sum of per-task training loads (1 + X / n_a, or 1 for unknown areas).
                total = np.zeros(hi - lo)
                for task in tasks:
                    if task.aoi is None:
                        total += 1.0
                    else:
                        total += 1.0 + prior[:, col[task.aoi]] / n_area[task.aoi]
                couriers.append(Courier(id=courier, position=position, tasks=tasks,
                                        capacity=float(capacity_rule(total, CAPACITY_MODE))))
            cells.append(Cell(city=city, region=region, day_label=label, hour=hour, couriers=couriers,
                              areas=areas, n_area=n_area, prior=prior, realised=realised, planning=float(planning)))
    return cells
