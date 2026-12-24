"""What an analysis method receives and what it gives back.

A method function has the signature `fn(task: MethodTask) -> MethodOutput`. It computes;
it does not choose itself, name facts' ids or decide about causal wording. Those belong
to the engine (engine.py), so that every method reports in the same way.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import pandas as pd

from ..specs import QualityCheck
from .registry import MethodRef

if TYPE_CHECKING:
    from .context import DataContext, MeasureContext


class NotApplicable(Exception):
    """The method cannot run on this data (a role is missing, the series is too short, ...).
    The engine records the reason and goes on; any other error stops the run."""


@dataclass
class FactDraft:
    """One computed result, before the engine turns it into a ledger Fact."""

    key: str                                   # unique within the method run, e.g. "difference"
    type: str                                  # fact type F01..F18 (research doc 17, section 4.3)
    definition: str                            # what the number means, in words
    number: float
    unit: str = ""
    decimals: int = 1
    n: int | None = None
    ci: tuple[float, float] | None = None
    ci_level: float | None = None
    ci_kind: str | None = None                 # confidence | prediction | control_limit | ...
    direction: str | None = None
    aggregation: str | None = None
    breakdown: str | None = None
    subspace: list[tuple[str, str]] = field(default_factory=list)
    focus: list[tuple[str, str]] = field(default_factory=list)
    params: dict[str, Any] = field(default_factory=dict)
    checks: dict[str, Any] = field(default_factory=dict)
    compares_groups: bool = False              # a comparison between the levels of the group column
    headline: bool = False                     # the estimate a cross-check is compared with
    null_value: float | None = None            # the no-effect value of a headline (0 difference, ratio 1)
    scale: str | None = None                   # headlines on the same scale can be compared in size
    measure: str | None = None                 # the column the fact is about, when it is not the run's measure
    answers: list[str] = field(default_factory=list)   # sub-question ids, when the method knows them better than the run


@dataclass
class MethodOutput:
    facts: list[FactDraft] = field(default_factory=list)
    tables: dict[str, pd.DataFrame] = field(default_factory=dict)
    stats: dict[str, Any] = field(default_factory=dict)       # statistics the premise diagnostics test
    trust_checks: list[QualityCheck] = field(default_factory=list)
    limitations: list[str] = field(default_factory=list)
    assumptions: list[str] = field(default_factory=list)
    rejects_null: bool | None = None           # for a test with no estimate: does it reject 'no difference'
    verdict: tuple[str, str] | None = None     # a cross-check's own agreement rule: (agree | partly | disagree, why)

    def headline(self) -> FactDraft | None:
        return next((fact for fact in self.facts if fact.headline), None)


@dataclass
class MethodTask:
    data: "DataContext"
    measure: "MeasureContext"
    ref: MethodRef
    role: str                                  # main | check | cross_check
    main: MethodOutput | None = None           # for a cross-check: the output it checks

    exclusions: dict[str, int] = field(default_factory=dict)
    missing_by_group: dict[str, int] = field(default_factory=dict)   # rows of each compared group left out for a missing value
    rows_by_group: dict[str, int] = field(default_factory=dict)      # all its rows, those included

    def complete(self, *names: str | None) -> pd.DataFrame:
        """Track the union of missing required fields once per analysis population."""
        columns = sorted({c for c in names if c})
        frame = self.data.frame
        missing = frame[columns].isna().any(axis=1)
        # Only the columns with a gap: a complete one beside them is no reason for leaving a row out.
        lacking = [c for c in columns if frame[c].isna().any()]
        self.exclusions["missing " + ", ".join(lacking or columns)] = int(missing.sum())
        if missing.all():
            raise NotApplicable(f"No complete rows for {columns}")
        group = self.data.group
        if group is not None and set(columns) == {group.column, self.measure.field}:
            labels = frame[group.column].astype("string")
            self.rows_by_group = {level: int((labels == level).sum()) for level in group.levels}
            self.missing_by_group = {level: int(missing[labels == level].sum()) for level in group.levels}
        return frame.loc[~missing]

    def missing_periods(self) -> dict[str, list[str]]:
        """First and last date of the rows without an outcome, per compared group: an outcome not yet known at the end of
        the data reads otherwise than one lost anywhere. A group with an undated row among them has none."""
        frame, group, field = self.data.frame, self.data.group, self.measure.field
        dates = self.data.time.column if self.data.time else next(iter(frame.select_dtypes("datetime")), None)
        found = {}
        for level in [level for level, count in self.missing_by_group.items() if count and dates]:
            days = frame.loc[(frame[group.column].astype("string") == level).fillna(False) & frame[field].isna(), dates].dropna()
            if len(days) == self.missing_by_group[level]:
                found[level] = [f"{day:%Y-%m-%d}" for day in (days.min(), days.max())]
        return found

    def missing_note(self, place: dict[str, Any] | None = None) -> str | None:
        """Which compared groups lack outcomes, and the category that holds them (`place`, DataContext.missing_place).
        The counts and dates are parameters of the facts."""
        lacking = [level for level, count in self.missing_by_group.items() if count]
        if not lacking:
            return None
        others = [level for level in self.missing_by_group if level not in lacking]
        place = place or {}
        held = "All" if place.get("held") == place.get("missing") else "Most"
        return (f"Rows without a recorded {self.measure.field} are left out of the total of {', '.join(lacking)}."
                + (f" {', '.join(others)} lacks none." if len(others) == 1 else "")
                + (f" {held} of them have {place['column']} = {place['value']}." if "column" in place else "")
                + (f" They are exactly the rows with {place['reason_column']} = {place['reason_value']}." if "reason_column" in place else ""))

    def limit(self, path: str) -> Any:
        return self.data.limits.get(path)

    def main_table(self) -> pd.DataFrame:
        """The table of the main result a cross-check was told to work on (`uses` in the decision row)."""
        if self.main is None or self.ref.uses is None or self.ref.uses not in self.main.tables:
            raise NotApplicable(f"method {self.ref.key} needs table {self.ref.uses!r} of the result it cross-checks")
        return self.main.tables[self.ref.uses]


def passed(check_id: str, label: str, detail: str) -> QualityCheck:
    return QualityCheck(id=check_id, label=label, status="passed", detail=detail)


def attention(check_id: str, label: str, detail: str) -> QualityCheck:
    return QualityCheck(id=check_id, label=label, status="attention", detail=detail)


def level_text(value: Any) -> str:
    """A category value as text; a whole number stored as a float is written without the '.0'."""
    return str(int(value)) if isinstance(value, float) and value.is_integer() else str(value)


def sign_word(value: float, up: str = "increase", down: str = "decrease", flat: str = "no_change") -> str:
    return up if value > 0 else down if value < 0 else flat
