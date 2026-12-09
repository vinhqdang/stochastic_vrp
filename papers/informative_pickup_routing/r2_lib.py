"""Shared helpers for the R2/R3 revision experiments (see R2_RESULTS.md).

R2-a construct:
  at a snapshot at clock time t (08:00 or 10:00) the pending tasks are known (one parcel each); the uncertain part of
  stop i's volume is the number of NEW pickup orders in i's area booked in [t, t+H) by accept_time.  R2 used H = 60 min
  (default here), but routes are dispatched at t + 20 min, so 40 minutes of that window lie after dispatch; R3 uses
  H = 20 (read_new_bookings(..., horizon=20)), which is observable at dispatch.
  The law of that count is the empirical distribution over earlier days of the count booked in the same clock window;
  the realised value on the snapshot day is the actual count in that window.  No order accepted at or after t+H, and no
  pickup/completion information, enters either quantity.
"""

import csv
from collections import Counter
from datetime import date, timedelta

import numpy as np

from run_lade_replay import YEAR

HORIZON = 60
HOURS = (8, 10)
NDAYS = 184  # labels 05-01 .. 10-31
FIXED_DAYS = 92  # training window 05-01 .. 07-31


class NewBookings:
    """Counts of orders booked in [h:00, h:00 + horizon) per (day label, region, aoi), for each planning hour h.

    Only orders whose accept_time falls inside such a window are ever counted (`add` drops everything else), and the
    extreme accept minutes counted are recorded so that `check` can assert the window was respected.
    """

    def __init__(self, hours=HOURS, horizon=HORIZON):
        self.hours, self.horizon = tuple(hours), horizon
        self.counts = {h: Counter() for h in self.hours}
        self.span = {h: [10 ** 9, -1] for h in self.hours}

    def add(self, label, region, aoi, minute_of_day):
        for h in self.hours:
            if h * 60 <= minute_of_day < h * 60 + self.horizon:
                self.counts[h][label, region, aoi] += 1
                s = self.span[h]
                s[0], s[1] = min(s[0], minute_of_day), max(s[1], minute_of_day)

    def check(self):
        for h in self.hours:
            lo, hi = self.span[h]
            assert lo >= h * 60 and hi < h * 60 + self.horizon, "a counted order lies outside the booking window"

    def series(self, h, region, aoi, labels):
        c = self.counts[h]
        return np.array([c.get((lab, region, aoi), 0) for lab in labels], dtype=float)


def read_new_bookings(path, hours=HOURS, horizon=HORIZON):
    """Return (NewBookings, area_of): area_of maps (region, lng, lat) -> aoi (static geography of an order)."""
    nb, area_of = NewBookings(hours, horizon), {}
    with path.open(newline="", encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            region, aoi, acc = row["region_id"], row["aoi_id"], row["accept_time"]
            if not (region and aoi.isdigit() and len(acc) >= 11):
                continue
            if row["lat"] and row["lng"]:
                try:
                    area_of.setdefault((region, float(row["lng"]), float(row["lat"])), aoi)
                except ValueError:
                    pass
            try:
                minute = int(acc[6:8]) * 60 + int(acc[9:11])
            except ValueError:
                continue
            nb.add(acc[:5], region, aoi, minute)
    nb.check()
    return nb, area_of


def day_labels():
    return [(date(YEAR, 5, 1) + timedelta(days=i)).strftime("%m-%d") for i in range(NDAYS)]


def training_range(window, di):
    """Half-open index range [lo, hi) of training days for snapshot day index di; always strictly before di."""
    if window == "fixed":
        lo, hi = 0, FIXED_DAYS
    elif window == "roll92":
        lo, hi = di - 92, di
    elif window == "win28":
        lo, hi = di - 28, di
    else:
        raise ValueError(window)
    assert 0 <= lo < hi <= di, "training days must precede the snapshot day"
    return lo, hi


def capacity_rule(total, mode):
    """Route capacity from the training route loads `total` (one per training day).  mode: 'p30','p40','p50','p75','p90','uncap'."""
    if mode == "uncap":
        return 10 ** 9
    q = {"p30": 0.3, "p40": 0.4, "p50": 0.5, "p75": 0.75, "p90": 0.9}[mode]
    return max(1, round(float(np.quantile(total, q))))


def recorded_choice(order, menu):
    """Option index (position in `menu`) of the courier's recorded first pickup, or None if it is not in the menu.

    order: pending jobs in EDF order; menu: tuples (edf_index, stop, slack).  The recorded first pickup is the pending
    task with the earliest pickup_time (stable on ties).
    """
    first = min(range(len(order)), key=lambda k: (order[k].picked, k))
    for p, (i, _, _) in enumerate(menu):
        if i == first:
            return p
    return None


def edd_choice(menu):
    """Menu position of the earliest-due first visit (the status-quo rule of visiting the earliest-due pending task).

    menu: tuples (edf_index, stop, slack) where edf_index is the stop's position in the earliest-due-first order of the
    pending jobs; the earliest-due menu entry is the one with the smallest edf_index (which need not be 0, because
    infeasible first visits are absent from the menu).
    """
    return min(range(len(menu)), key=lambda p: menu[p][0])
