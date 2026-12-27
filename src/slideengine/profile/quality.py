"""Data quality checks shown on the 'Data and checks' slide (research doc 06, section 3.A).

The table checked here is the one the analysis uses. Exact copies are gone from it only where a column tells the rows apart.

Each check is `passed` or `attention` with a sentence that carries the numbers.
A check with nothing to look at (no identifier column, no time column, no column
with a known valid range) is left out rather than reported as passed.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import pandas as pd

from ..specs import ColumnProfile, QualityCheck
from .columns import label_text
from .timeaxis import describe_time


def run_quality_checks(
    table: pd.DataFrame,
    n_file_rows: int,
    columns: list[ColumnProfile],
    roles: dict[str, str],
    time_field: str | None,
    rules: dict[str, Any],
    *, keep_replicates: bool = False, counted_repeats: int = 0, guessed: Sequence[str] = (),
) -> list[QualityCheck]:
    limits, shown = rules["quality"]["checks"], rules["quality"]["examples_shown"]
    key_ratio = rules["types"]["identifier"]["key_min_unique_ratio"]
    key_time = next((c for c, role in roles.items() if role in ("visit", "time")), None) if keep_replicates else time_field
    retained = int(table.duplicated().sum()) if keep_replicates else 0
    found = [
        _check("how_it_was_read", limits["how_it_was_read"], True, " ".join(guessed)) if guessed else None,
        _missing(table, columns, limits["missing"]),
        _check("duplicate_rows", limits["duplicate_rows"], True,
               f"{retained} identical rows retained. Check that these are separate observations.")
        if retained else
        _check("duplicate_rows.counted", limits["duplicate_rows"], True,
               f"{counted_repeats} of {n_file_rows} rows are identical to an earlier one. All were counted, because no column "
               "tells the rows apart.")
        if counted_repeats else _duplicate_rows(n_file_rows, len(table), limits["duplicate_rows"]),
        _identifier_duplicates(table, columns, roles, key_time, key_ratio, limits["identifier_duplicates"], shown),
        _value_range(table, columns, roles, limits["value_range"], shown),
        _time_coverage(table, columns, time_field, limits["time_coverage"], shown),
        _sample_size(table, roles, limits["sample_size"]),
    ]
    return [check for check in found if check is not None]


def _check(check_id: str, limit: dict[str, Any], problem: bool, detail: str) -> QualityCheck:
    return QualityCheck(id=check_id, label=limit["label"], status="attention" if problem else "passed", detail=detail)


def _pct(rate: float) -> str:
    return f"{rate * 100:.1f} %"


def _missing(table: pd.DataFrame, columns: list[ColumnProfile], limit: dict[str, Any]) -> QualityCheck:
    gaps = sorted((c for c in columns if c.missing_count), key=lambda c: (-c.missing_rate, c.name))
    if not gaps:
        return _check("missing", limit, False,
                      f"No missing values in {len(table)} rows and {len(columns)} columns.")
    parts = ", ".join(f"{c.name} {c.missing_count} of {len(table)} ({_pct(c.missing_rate)})" for c in gaps)
    over = [c for c in gaps if c.missing_rate > limit["attention_rate"]]
    verdict = (
        f"{len(over)} above the {_pct(limit['attention_rate'])} limit" if over
        else f"all at or below the {_pct(limit['attention_rate'])} limit"
    )
    return _check("missing", limit, bool(over),
                  f"{len(gaps)} of {len(columns)} columns have missing values ({verdict}): {parts}.")


def _duplicate_rows(n_file_rows: int, n_kept: int, limit: dict[str, Any]) -> QualityCheck:
    """`table` is already without the exact copies; this check reports what was removed."""
    removed = n_file_rows - n_kept
    if not removed:
        return _check("duplicate_rows", limit, False, f"No two of the {n_file_rows} rows are identical.")
    return _check("duplicate_rows", limit, True,
                  f"{removed} exact duplicate row(s) removed before analysis "
                  f"({n_file_rows} rows in the file, {n_kept} kept).")


def _identifier_duplicates(
    table: pd.DataFrame, columns: list[ColumnProfile], roles: dict[str, str], time_field: str | None,
    key_ratio: float, limit: dict[str, Any], shown: int,
) -> QualityCheck | None:
    """Keys that should name one row each: the unit id the person gave, else every identifier
    column that is nearly unique. An identifier that repeats by design (a customer id on order
    rows) is not a row key and is not checked."""
    unit_columns = [name for name, role in roles.items() if role == "unit_id"]
    if unit_columns:
        # One row per unit, or per unit and time point when the data has a time axis.
        keys = [[name, time_field] if time_field and time_field != name else [name] for name in unit_columns]
    else:
        keys = [[c.name] for c in columns if c.is_identifier and c.unique_ratio > key_ratio]
    if not keys:
        return None
    parts, problem = [], False
    for key in keys:
        rows = table.dropna(subset=key)
        repeated = rows[rows.duplicated(subset=key, keep=False)]
        what = " + ".join(key)
        if repeated.empty:
            part = f"{what}: all {len(rows)} values are distinct"
            if len(key) > 1:        # a unit seen at several time points is repeated measurement, not a duplicate
                units = rows[key[0]]
                several = int(units[units.duplicated(keep=False)].nunique())
                part += f" ({several} {key[0]} values appear at more than one {key[1]})" if several else ""
            parts.append(part)
            continue
        problem = True
        groups = repeated.groupby(key, sort=True).size()
        examples = ", ".join(
            " / ".join(label_text(v) for v in (index if isinstance(index, tuple) else (index,)))
            for index in groups.index[:shown]
        )
        parts.append(f"{what}: {len(groups)} value(s) appear on more than one row "
                     f"({len(repeated)} rows in all; e.g. {examples})")
    return _check("identifier_duplicates", limit, problem, "; ".join(parts) + ".")


def _value_range(
    table: pd.DataFrame, columns: list[ColumnProfile], roles: dict[str, str], limit: dict[str, Any], shown: int,
) -> QualityCheck | None:
    checked, findings = [], []
    for column in columns:
        role = roles.get(column.name)
        values = table[column.name].dropna()
        if column.type == "Q" and (column.semantic in limit["non_negative_meanings"]
                                   or role in limit["non_negative_roles"]):
            checked.append(column.name)
            below = values[values < 0]
            if len(below):
                findings.append(f"{column.name} has {len(below)} negative value(s) (lowest {below.min():g})")
        if role == "event":
            checked.append(column.name)
            odd = values[~values.isin(limit["event_values"])]
            if len(odd):
                examples = ", ".join(label_text(v) for v in list(odd.unique())[:shown])
                findings.append(f"{column.name} has {len(odd)} value(s) other than 0 and 1 (e.g. {examples})")
    if not checked:
        return None
    if findings:
        return _check("value_range", limit, True, "; ".join(findings) + ".")
    return _check("value_range", limit, False,
                  f"No value outside its valid range in {len(checked)} checked column(s): {', '.join(checked)}.")


def _time_coverage(
    table: pd.DataFrame, columns: list[ColumnProfile], time_field: str | None, limit: dict[str, Any], shown: int,
) -> QualityCheck | None:
    names = [time_field] if time_field else [c.name for c in columns if c.type == "T"]
    if not names:
        return None
    parts, problem = [], False
    for name in names:
        axis = describe_time(table[name])
        if axis.n_points == 0:
            problem = True
            parts.append(f"{name}: no dates at all")
        elif axis.grain is None:
            parts.append(f"{name}: a single date, {axis.start}")
        elif axis.grain == "irregular":
            parts.append(f"{name}: {axis.start} to {axis.end}, {axis.n_points} dates at irregular steps "
                         "(no fixed step, so absent periods cannot be listed)")
        elif axis.missing:
            problem = True
            examples = ", ".join(axis.missing[:shown]) + (" ..." if len(axis.missing) > shown else "")
            parts.append(f"{name}: {axis.start} to {axis.end}, {axis.n_expected - len(axis.missing)} of "
                         f"{axis.n_expected} {axis.grain}s present; {len(axis.missing)} absent ({examples})")
        else:
            parts.append(f"{name}: {axis.start} to {axis.end}, {axis.n_points} {axis.grain}s, none absent")
    return _check("time_coverage", limit, problem, "; ".join(parts) + ".")


def _sample_size(table: pd.DataFrame, roles: dict[str, str], limit: dict[str, Any]) -> QualityCheck:
    n_rows = len(table)
    problem = n_rows < limit["min_rows"]
    parts = [f"{n_rows} rows" + (f" (fewer than {limit['min_rows']})" if problem else "")]
    for name in (name for name, role in roles.items() if role == "group"):
        sizes = table[name].dropna().map(label_text).value_counts()
        if sizes.empty:
            continue
        smallest = sizes[sizes == sizes.min()].sort_index()
        small = int(smallest.iloc[0]) < limit["min_group_rows"]
        problem = problem or small
        parts.append(f"smallest group in {name}: {smallest.index[0]} with {int(smallest.iloc[0])} rows"
                     + (f" (fewer than {limit['min_group_rows']})" if small else ""))
    return _check("sample_size", limit, problem, "; ".join(parts) + ".")
