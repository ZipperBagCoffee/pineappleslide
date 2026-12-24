"""What a time column covers: its points, their step, and the periods that are absent.

The step is the most common gap between consecutive days (research doc 18,
section 5.1, row "시계열 구조": the mode of the gaps gives the frequency).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

_PERIOD_FREQ = {"day": "D", "week": "W", "month": "M", "quarter": "Q", "year": "Y"}


@dataclass(frozen=True)
class TimeAxis:
    n_points: int                       # distinct days
    start: str | None
    end: str | None
    grain: str | None = None            # None: fewer than two time points
    regular: bool | None = None
    n_expected: int | None = None       # periods between first and last at this grain
    missing: list[str] = field(default_factory=list)   # absent periods, in order


def describe_time(values: pd.Series) -> TimeAxis:
    present = values.dropna()
    if present.empty:
        return TimeAxis(0, None, None)
    days = pd.DatetimeIndex(present.dt.normalize().unique()).sort_values()
    whole_days = bool((present == present.dt.normalize()).all())
    start, end = (
        (present.min().strftime("%Y-%m-%d"), present.max().strftime("%Y-%m-%d")) if whole_days
        else (present.min().isoformat(sep=" "), present.max().isoformat(sep=" "))
    )
    if len(days) < 2:
        return TimeAxis(len(days), start, end)
    gaps = pd.Series(days[1:] - days[:-1]).dt.days
    grain = _grain_of(int(gaps.mode().min()))
    if grain == "irregular":
        return TimeAxis(len(days), start, end, "irregular", False)
    periods = days.to_period(_PERIOD_FREQ[grain]).unique()
    expected = pd.period_range(periods.min(), periods.max(), freq=_PERIOD_FREQ[grain])
    missing = [str(period) for period in expected.difference(periods)]
    regular = not missing and len(periods) == len(days)
    return TimeAxis(len(days), start, end, grain, regular, len(expected), missing)


def _grain_of(gap_days: int) -> str:
    """Calendar lengths, not tunable limits: a month is 28-31 days, a quarter 89-92, a year 365-366."""
    if gap_days == 1:
        return "day"
    if gap_days == 7:
        return "week"
    if 28 <= gap_days <= 31:
        return "month"
    if 89 <= gap_days <= 92:
        return "quarter"
    if 365 <= gap_days <= 366:
        return "year"
    return "irregular"
