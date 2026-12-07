"""M3: feature-cutoff guard (spec G4).

Convention: a record's absolute accept time is
``day_idx * 1440 + accept_time_off * 1440 + accept_time_min`` (minutes on the
city's relative day axis).  For a test day ``d`` and a planning cutoff (minutes
after midnight of day d) a record is admissible iff it lies strictly before
``d*1440 + cutoff`` -- equivalently days < d, plus day d with accept_time < cutoff.
Records of earlier days are admissible whole (the spec's "days < d" rule), even if
their accept time were to spill past midnight into day d; those spills are
treated by the strict absolute-time test below, which is the safer reading.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

MIN_PER_DAY = 1440


class LeakageError(AssertionError):
    """A feature uses information from after the planning cutoff."""


def abs_accept(df: pd.DataFrame, day_col: str = "day_idx") -> np.ndarray:
    off = df["accept_time_off"].to_numpy(dtype=float) if "accept_time_off" in df else 0.0
    return (df[day_col].to_numpy(dtype=float) * MIN_PER_DAY + off * MIN_PER_DAY
            + df["accept_time_min"].to_numpy(dtype=float))


def filter_records(df: pd.DataFrame, d: int, cutoff_min: float = 480.0,
                   day_col: str = "day_idx") -> pd.DataFrame:
    """Keep records with absolute accept time < d*1440 + cutoff_min.

    A record with a missing accept time cannot be shown to precede the cutoff and is
    dropped (NaN comparisons are False)."""
    return df[abs_accept(df, day_col) < d * MIN_PER_DAY + cutoff_min]


def assert_no_leakage(provenance, d: int, cutoff_min: float = 480.0,
                      day_col: str = "day_idx") -> None:
    """Raise LeakageError if any record behind a feature is at/after the cutoff.

    ``provenance`` is a DataFrame (or dict of name -> DataFrame) of the records that
    feed features, with ``day_idx`` and ``accept_time_min`` (and optionally
    ``accept_time_off``)."""
    items = provenance.items() if isinstance(provenance, dict) else [("features", provenance)]
    limit = d * MIN_PER_DAY + cutoff_min
    for name, df in items:
        if len(df) == 0:
            continue
        a = abs_accept(df, day_col)
        bad = ~(a < limit)
        if bad.any():
            raise LeakageError(
                f"{name}: {int(bad.sum())} record(s) at or after cutoff "
                f"(day {d}, {cutoff_min:g} min); latest abs-time {np.nanmax(a):g} >= {limit:g}")
