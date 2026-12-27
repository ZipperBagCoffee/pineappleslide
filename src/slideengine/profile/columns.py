"""Turns raw cells into typed values and decides what each column is.

Rule layer only (research doc 16, section 3.3, layers 1 and 2; doc 18, section 5.1):
cell patterns, a column-name dictionary and counts. No language model. A column
role given by the person wins over every rule here. The thresholds and word
lists are data: registry/question/profile_rules.yaml.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date, datetime
from numbers import Real
from typing import Any

import numpy as np
import pandas as pd

from ..specs import SpecError

EXACT_DIGITS = 15               # whole numbers up to here are exact in a decimal number and in Excel; a longer one is a name
# A written number: no leading zeros (those are codes), optional thousands commas.
_NUMBER = re.compile(r"^(?:(?:0|[1-9]\d*|[1-9]\d{0,2}(?:,\d{3})+)(?:\.\d+)?|\.\d+)(?:[eE][+-]?\d+)?$")
_QUARTER = re.compile(r"^(?:(\d{4})[-\s]?Q([1-4])|Q([1-4])[-\s]?(\d{4}))$", re.IGNORECASE)


@dataclass(frozen=True)
class Cells:
    """One column after parsing. Missing cells are NaN / NaT / None."""

    values: pd.Series
    kind: str                 # "number" | "datetime" | "text"
    hint: str | None = None   # "currency" or "percent", when the cell text itself says so


@dataclass(frozen=True)
class Kind:
    """What a column is, with the values in their final form."""

    type: str                 # N | O | Q | T
    is_identifier: bool
    semantic: str | None
    values: pd.Series


# ---------------------------------------------------------------- cells -> values

def parse_cells(raw: pd.Series, name: str, reading: dict[str, Any]) -> Cells:
    missing_tokens = set(reading["missing_tokens"])
    cells = [None if _is_missing(v, missing_tokens) else v for v in raw]
    present = [v for v in cells if v is not None]
    if present and all(isinstance(v, Real) and not isinstance(v, (bool, np.bool_)) for v in present):
        return Cells(_tidy_numbers([np.nan if v is None else float(v) for v in cells]), "number")
    if present and all(isinstance(v, (datetime, date)) for v in present):
        # The clock time as it is written: Excel holds no time zones.
        return Cells(pd.Series(pd.to_datetime([pd.NaT if v is None else v.replace(tzinfo=None) if isinstance(v, datetime) else v for v in cells])), "datetime")

    texts = [None if v is None else _cell_text(v) for v in cells]
    soft = set(reading["soft_missing_tokens"])
    core = [t for t in texts if t is not None and t not in soft]
    if core:
        numbers = [_parse_number(t, reading["currency_symbols"]) for t in core]
        if all(n is not None for n in numbers):
            symbols = {n[1] for n in numbers if n[1]}
            percents = {n[2] for n in numbers}
            if len(symbols) <= 1 and len(percents) == 1:      # one unit in the whole column
                lookup = iter(n[0] for n in numbers)
                values = [np.nan if t is None or t in soft else next(lookup) for t in texts]
                hint = "currency" if symbols else ("percent" if percents == {True} else None)
                return Cells(_tidy_numbers(values), "number", hint)
        dates = _parse_dates(core, name, reading)
        if dates is not None:
            lookup = iter(dates)
            values = [pd.NaT if t is None or t in soft else next(lookup) for t in texts]
            return Cells(pd.Series(pd.to_datetime(values)), "datetime")
    return Cells(pd.Series(texts, dtype=object), "text")


def _is_missing(value: Any, missing_tokens: set[str]) -> bool:
    if isinstance(value, str):
        return value.strip() in missing_tokens
    return value is None or bool(pd.isna(value))


def _cell_text(value: Any) -> str:
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value).strip()


def _tidy_numbers(values: list[float]) -> pd.Series:
    series = pd.Series(values, dtype="float64")
    if len(series) and series.notna().all() and (series % 1 == 0).all():
        return series.astype("int64")
    return series


def _parse_number(text: str, currency_symbols: list[str]) -> tuple[float, str | None, bool] | None:
    """(value, currency symbol or None, written with %) or None when the text is not a number."""
    body, sign = text.strip(), ""
    if body[:1] in ("+", "-"):
        sign, body = body[0], body[1:].lstrip()
    symbol = None
    for candidate in currency_symbols:
        if body.startswith(candidate):
            symbol, body = candidate, body[len(candidate):].lstrip()
            break
        if body.endswith(candidate):
            symbol, body = candidate, body[: -len(candidate)].rstrip()
            break
    if not sign and body[:1] in ("+", "-"):
        sign, body = body[0], body[1:]
    percent = body.endswith("%")
    if percent:
        body = body[:-1].rstrip()
    if not _NUMBER.match(body):
        return None
    digits = body.replace(",", "")
    if digits.isdigit() and len(digits) > EXACT_DIGITS:     # as a decimal number two of them could become one
        return None
    return float(sign + digits), symbol, percent


def _parse_dates(texts: list[str], name: str, reading: dict[str, Any]) -> pd.Series | None:
    series = pd.Series(texts, dtype=object)

    def fit(fmt: str) -> pd.Series | None:
        parsed = pd.to_datetime(series, format=fmt, errors="coerce")
        return parsed if parsed.notna().all() else None

    for fmt in reading["date_formats"]:
        parsed = fit(fmt)
        if parsed is not None:
            return parsed
    fits = [(fmt, parsed) for fmt in reading["ambiguous_date_formats"] if (parsed := fit(fmt)) is not None]
    if len(fits) > 1:
        raise SpecError(
            f"column {name!r}: dates such as {texts[0]!r} can be read as month/day or day/month. "
            "Write them as YYYY-MM-DD and run again."
        )
    if fits:
        return fits[0][1]
    quarters = [_quarter_start(t) for t in texts]
    if all(q is not None for q in quarters):
        return pd.Series(quarters)
    return None


def _quarter_start(text: str) -> pd.Timestamp | None:
    match = _QUARTER.match(text.strip())
    if not match:
        return None
    year, quarter = (match.group(1), match.group(2)) if match.group(1) else (match.group(4), match.group(3))
    return pd.Timestamp(year=int(year), month=3 * int(quarter) - 2, day=1)


# ---------------------------------------------------------------- values -> what the column is

def classify(name: str, cells: Cells, role: str | None, n_rows: int, rules: dict[str, Any]) -> Kind:
    """Decide N / O / Q / T, identifier and meaning type. A given role wins over inference."""
    forced = rules["types"]["role_types"].get(role) if role else None
    if forced is not None:
        kind = _from_role(name, cells, role, forced, rules)
        if kind is not None:
            return kind
    if cells.kind == "datetime":
        return Kind("T", False, "date", cells.values)
    if cells.kind == "number":
        return _classify_numbers(name, cells, n_rows, rules)
    return _classify_text(name, cells, n_rows, rules)


def _from_role(name: str, cells: Cells, role: str, forced: dict[str, Any], rules: dict[str, Any]) -> Kind | None:
    present = cells.values.dropna()
    example = repr(present.iloc[0]) if len(present) else "no values"
    if forced["type"] == "T":
        if cells.kind == "datetime":
            return Kind("T", False, "date", cells.values)
        years = _as_years(cells, rules)
        if years is not None:
            return Kind("T", False, "date", years)
        raise SpecError(f"column {name!r} has the role {role!r} but its values are not dates (e.g. {example})")
    if forced["type"] == "Q":
        if cells.kind == "number":
            return Kind("Q", False, forced.get("semantic") or _numeric_meaning(name, cells, rules), cells.values)
        if forced.get("numeric_only"):
            return None                     # e.g. an outcome written as labels: infer as usual
        raise SpecError(f"column {name!r} has the role {role!r} but its values are not numbers (e.g. {example})")
    is_identifier = bool(forced.get("is_identifier"))
    semantic = "identifier" if is_identifier else forced.get("semantic") or _label_meaning(name, present, rules)
    return Kind(forced["type"], is_identifier, semantic, cells.values)


def _classify_numbers(name: str, cells: Cells, n_rows: int, rules: dict[str, Any]) -> Kind:
    values, names, types = cells.values, rules["names"], rules["types"]
    present = values.dropna()
    whole = bool(len(present)) and bool((present % 1 == 0).all())
    n_unique = int(present.nunique())
    if whole and name_matches(name, names["identifier"]):
        is_key = _is_key(n_unique, len(present), types["identifier"])
        return Kind("N", is_key, "identifier" if is_key else None, values)
    if name_matches(name, names["year"]):
        years = _as_years(cells, rules)
        if years is not None:
            return Kind("T", False, "date", years)
    meaning = _numeric_meaning(name, cells, rules)
    if meaning is not None:
        return Kind("Q", False, meaning, values)
    if whole and set(present.unique()) <= {0, 1}:
        return Kind("N", False, "flag", values)
    if whole and _repeats_like_a_category(n_unique, len(present), n_rows, types["low_cardinality"]):
        return Kind("N", False, None, values)
    return Kind("Q", False, None, values)


def _classify_text(name: str, cells: Cells, n_rows: int, rules: dict[str, Any]) -> Kind:
    values, names, types = cells.values, rules["names"], rules["types"]
    present = values.dropna()
    n_unique = int(present.nunique())
    is_key = _is_key(n_unique, len(present), types["identifier"])
    by_count = len(present) > 0 and n_rows > types["identifier"]["key_min_rows"] and (
        n_unique / len(present) > types["identifier"]["key_min_unique_ratio"])
    if (name_matches(name, names["identifier"]) and is_key) or by_count:
        return Kind("N", True, "identifier", values)
    if _has_natural_order(present, types):
        return Kind("O", False, None, values)
    return Kind("N", False, _label_meaning(name, present, rules), values)


def name_matches(name: str, entry: dict[str, list[str]]) -> bool:
    spaced = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", name)
    tokens = {token.lower() for token in re.split(r"[^A-Za-z0-9]+", spaced) if token}
    return any(t in tokens for t in entry.get("tokens", [])) or any(s in name for s in entry.get("substrings", []))


def _is_key(n_unique: int, n_present: int, limits: dict[str, Any]) -> bool:
    """Nearly one value per row, or more distinct values than a chart can show."""
    if n_present == 0:
        return False
    return n_unique / n_present > limits["key_min_unique_ratio"] or n_unique > limits["high_cardinality"]


def _repeats_like_a_category(n_unique: int, n_present: int, n_rows: int, limits: dict[str, Any]) -> bool:
    ratio = n_unique / n_present
    ratio_limit = limits["ratio_rows_le_split"] if n_rows <= limits["row_split"] else limits["ratio_rows_gt_split"]
    few_and_repeating = n_unique < limits["small_max_unique"] and ratio <= ratio_limit
    compass = n_unique < limits["compass_max_unique"] and ratio < limits["compass_max_ratio"]
    return few_and_repeating or compass


def _as_years(cells: Cells, rules: dict[str, Any]) -> pd.Series | None:
    """Whole numbers inside the plausible year range, as 1 January of each year."""
    present = cells.values.dropna()
    low, high = rules["reading"]["year_range"]
    if cells.kind != "number" or not len(present) or not (present % 1 == 0).all():
        return None
    if present.min() < low or present.max() > high:
        return None
    return pd.Series(pd.to_datetime(
        [pd.NaT if pd.isna(v) else pd.Timestamp(year=int(v), month=1, day=1) for v in cells.values]))


def _numeric_meaning(name: str, cells: Cells, rules: dict[str, Any]) -> str | None:
    if cells.hint:
        return cells.hint
    present = cells.values.dropna()
    for meaning in rules["numeric_meaning_order"]:
        if not name_matches(name, rules["names"][meaning]):
            continue
        if meaning == "rate_or_percent":
            within_unit = bool(len(present)) and present.min() >= 0 and present.max() <= 1
            return "percent" if within_unit else "rate"
        return meaning
    return None


def _label_meaning(name: str, present: pd.Series, rules: dict[str, Any]) -> str | None:
    labels = {label_text(v).lower() for v in present.unique()}
    if len(labels) == 2 and any(labels == set(pair) for pair in rules["types"]["flag_value_sets"]):
        return "flag"
    if name_matches(name, rules["names"]["geo"]):
        return "geo"
    return None


def _has_natural_order(present: pd.Series, types: dict[str, Any]) -> bool:
    labels = {str(v).strip().lower() for v in present.unique()}
    if len(labels) < 2:
        return False
    if any(labels <= {step.lower() for step in scale} for scale in types["ordered_scales"]):
        return True
    band = re.compile(types["ordered_band_pattern"])
    plain_codes = all(label.isdigit() for label in labels)         # "00123" is a code, not a band
    return not plain_codes and all(band.match(label) for label in labels)


def label_text(value: Any) -> str:
    """A category value as the label a chart would show."""
    if isinstance(value, (float, np.floating)) and float(value).is_integer():
        return str(int(value))
    if isinstance(value, (pd.Timestamp, datetime)):
        stamp = pd.Timestamp(value)
        return stamp.strftime("%Y-%m-%d") if stamp == stamp.normalize() else stamp.isoformat(sep=" ")
    return str(value)
