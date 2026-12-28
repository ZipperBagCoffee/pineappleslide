"""Data profile: what the engine computes about the data before anything else."""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from .base import FieldType, Spec

CheckStatus = Literal["passed", "attention"]
TimeGrain = Literal["day", "week", "month", "quarter", "year", "irregular"]


class ColumnProfile(Spec):
    name: str
    type: FieldType
    is_identifier: bool = False
    semantic: str | None = None           # e.g. currency, percent, count, rate, date
    n_unique: int = Field(ge=0)
    unique_ratio: float = Field(ge=0, le=1)
    missing_count: int = Field(ge=0)
    missing_rate: float = Field(ge=0, le=1)
    max_label_len: int | None = None      # N/O: longest label, in characters
    top_values: list[tuple[str, int]] = Field(default_factory=list)
    # Q only
    min: float | None = None
    max: float | None = None
    mean: float | None = None
    has_negative: bool | None = None
    zero_rate: float | None = None        # share of the present values that are zero
    skew: float | None = None
    outlier_flag: bool | None = None
    sums_to_whole: bool | None = None     # None = cannot tell from data
    # T only
    n_time_points: int | None = None
    regular_interval: bool | None = None
    grain: TimeGrain | None = None
    time_start: str | None = None
    time_end: str | None = None


class QualityCheck(Spec):
    """One trust check shown on the 'Data and checks' slide."""

    id: str
    label: str
    status: CheckStatus
    detail: str


class DataProfile(Spec):
    source: str
    n_rows: int = Field(ge=0)               # rows of the table (exact duplicate rows already removed)
    n_rows_in_file: int | None = Field(default=None, ge=0)   # rows as read from the file
    # Set when the question leaves out a part of the table (analysis/engine.py): the rows analysed, their first and last date.
    n_rows_analysed: int | None = None
    dates_analysed: tuple[str, str] | None = None
    n_cols: int = Field(ge=0)
    columns: list[ColumnProfile]
    time_field: str | None = None
    quality_checks: list[QualityCheck] = Field(default_factory=list)

    def period(self) -> tuple[str, str] | None:
        """The first and the last date of the rows analysed, None when the table has no time axis."""
        time = self.column(self.time_field) if self.time_field else None
        if time is None or not (time.time_start and time.time_end):
            return None
        return self.dates_analysed or (time.time_start[:10], time.time_end[:10])

    def column(self, name: str) -> ColumnProfile:
        for col in self.columns:
            if col.name == name:
                return col
        known = ", ".join(c.name for c in self.columns)
        raise KeyError(f"no column {name!r} in the data (columns: {known})")

    def has_column(self, name: str) -> bool:
        return any(c.name == name for c in self.columns)
