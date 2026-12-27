"""Stage 1: read the data once, describe every column, run the quality checks."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from ..config import read_registry_yaml
from ..specs import ColumnProfile, DataProfile, RunInputs, SpecError
from ..specs.inputs import STUDY_DESIGNS
from .columns import Kind, classify, label_text, parse_cells
from .quality import run_quality_checks
from .reader import read_table
from .timeaxis import describe_time


def profile_data(path: Path, inputs: RunInputs, *, encoding: str | None = None, sheet: str | int | None = None) -> tuple[pd.DataFrame, DataProfile]:
    """Return the data with typed columns and its profile. Stops with the reason on a file it cannot trust.

    An exact copy of a row is a mistake only where a column tells the rows apart: then the returned table and every number
    in the profile, `n_rows` included, are without the copies. Without such a column two equal rows are two cases that came
    out the same, and all of them count, as they do in domain designs, pairs and state transitions.
    The duplicate-rows check says how many were removed, or how many were counted all the same.
    """
    rules = read_registry_yaml("question", "profile_rules.yaml")
    in_file, source, guessed = read_table(path, encoding, sheet)
    roles = dict(inputs.column_roles)
    paired = [name for pair in inputs.pairs for name in (pair.before, pair.after)]
    for what, names in (("column role(s)", roles), ("lower_is_better", inputs.lower_is_better), ("pairs", paired)):
        unknown = sorted(set(names) - set(in_file.columns))
        if unknown:
            raise SpecError(
                f"{what} given for column(s) not in the data: {', '.join(unknown)} "
                f"(columns: {', '.join(in_file.columns)})"
            )

    # Identical measurements may be real replicates. Longitudinal methods check
    # subject/visit uniqueness themselves, including identical rows.
    raw = in_file if inputs.keep_replicates else in_file[~in_file.duplicated(keep="first")].reset_index(drop=True)
    kinds = _kinds(raw, inputs, roles, paired, rules)
    repeats = len(in_file) - len(raw)
    if repeats and not _tells_rows_apart(kinds, roles, repeats, in_file, rules["types"]["identifier"]):
        raw, kinds = in_file, _kinds(in_file, inputs, roles, paired, rules)
    table = pd.DataFrame({name: kind.values for name, kind in kinds.items()})
    columns = [_column_profile(name, kind, rules["stats"]) for name, kind in kinds.items()]

    time_field = _time_field(columns, roles) if not inputs.domain_design else None
    profile = DataProfile(
        source=source,
        n_rows=len(table),
        n_rows_in_file=len(in_file),
        n_cols=len(columns),
        columns=columns,
        time_field=time_field,
        quality_checks=run_quality_checks(table, len(in_file), columns, roles, time_field, rules,
                                          keep_replicates=inputs.keep_replicates,
                                          counted_repeats=repeats if len(raw) == len(in_file) else 0, guessed=guessed),
    )
    return table, profile


def _tells_rows_apart(
    kinds: dict[str, Kind], roles: dict[str, str], repeats: int, in_file: pd.DataFrame, limits: dict[str, Any],
) -> bool:
    """Is each row named, so that an exact copy is one case written twice? `kinds` holds the rows without the copies.

    The unit id the person gave names it, an identifier with nearly one value per row does, and in a table that is not small so
    does any column of dates, words or whole numbers in which no value comes back. Not where more rows would go than stay:
    a product code stands once in what is left of its equal sales, too. Unless the same rows follow in the same order again:
    that is a file put together from copies of itself.
    A ledger has one row per month, department and category. Its dates and words name the row together, and an amount that is
    like hardly another one does not come back by chance. Equal sales at a fixed price do, so the words alone are not enough."""
    if "unit_id" in roles.values():
        return True
    rows = len(next(iter(kinds.values())).values)
    if repeats > rows and not in_file.iloc[rows:].reset_index(drop=True).equals(in_file.iloc[:-rows].reset_index(drop=True)):
        return False
    for kind in kinds.values():
        present = kind.values.dropna()
        unique = int(present.nunique())
        if kind.is_identifier and unique > limits["key_min_unique_ratio"] * len(present):
            return True
        if rows > limits["key_min_rows"] and unique == rows and (kind.type != "Q" or (present % 1 == 0).all()):
            return True
    words = pd.DataFrame({name: kind.values for name, kind in kinds.items() if kind.type != "Q" and kind.semantic != "flag"})
    amounts = [kind.values.nunique() for kind in kinds.values() if kind.type == "Q"]
    return (rows > limits["key_min_rows"] and words.shape[1] > 1 and not words.duplicated().any()
            and max(amounts, default=0) > limits["key_min_unique_ratio"] * rows)


def _kinds(
    raw: pd.DataFrame, inputs: RunInputs, roles: dict[str, str], paired: list[str], rules: dict[str, Any],
) -> dict[str, Kind]:
    kinds: dict[str, Kind] = {}
    for name in raw.columns:
        cells = parse_cells(raw[name], name, rules["reading"])
        role = roles.get(name)
        # Keep baseline covariates numeric even if named like calendar years.
        if inputs.domain_design in STUDY_DESIGNS and role and role != "time":
            labels = STUDY_DESIGNS[inputs.domain_design][1]
            role = "group" if role in labels else "domain_numeric"
        if inputs.domain_design and role in ("time", "visit"):
            role = "time" if cells.kind == "datetime" else "visit"
        if inputs.domain_design and role in ("feature", "covariate"):
            role = "domain_numeric"
        if inputs.causal_design and role == "covariate":
            role = "causal_covariate"
        if name in paired:
            role = "pair"
        kinds[name] = classify(name, cells, role, len(raw), rules)
    return kinds


def _time_field(columns: list[ColumnProfile], roles: dict[str, str]) -> str | None:
    """The time axis: the column the person named, else the only time column. Several
    time columns and no role: the data cannot tell which one is the axis, so None."""
    given = [name for name, role in roles.items() if role == "time"]
    if given:
        return given[0]
    found = [c.name for c in columns if c.type == "T"]
    return found[0] if len(found) == 1 else None


def _column_profile(name: str, kind: Kind, stats: dict[str, Any]) -> ColumnProfile:
    values = kind.values
    present = values.dropna()
    n_unique = int(present.nunique())
    data: dict[str, Any] = {
        "name": name,
        "type": kind.type,
        "is_identifier": kind.is_identifier,
        "semantic": kind.semantic,
        "n_unique": n_unique,
        "unique_ratio": n_unique / len(present) if len(present) else 0.0,   # among the values present
        "missing_count": int(len(values) - len(present)),
        "missing_rate": (len(values) - len(present)) / len(values) if len(values) else 0.0,
    }
    if kind.type in ("N", "O"):
        data.update(_label_stats(present, stats))
    elif kind.type == "Q":
        data.update(_number_stats(present.astype("float64"), kind.semantic, stats))
    else:
        axis = describe_time(values)
        data.update(n_time_points=axis.n_points, regular_interval=axis.regular, grain=axis.grain,
                    time_start=axis.start, time_end=axis.end)
    return ColumnProfile(**data)


def _label_stats(present: pd.Series, stats: dict[str, Any]) -> dict[str, Any]:
    labels = present.map(label_text)
    counts = labels.value_counts()
    ranked = sorted(counts.items(), key=lambda item: (-item[1], item[0]))     # ties in label order
    return {
        "max_label_len": int(labels.str.len().max()) if len(labels) else None,
        "top_values": [(label, int(count)) for label, count in ranked[: stats["top_values"]]],
    }


def _number_stats(present: pd.Series, semantic: str | None, stats: dict[str, Any]) -> dict[str, Any]:
    if present.empty:
        return {}
    low, high = float(present.min()), float(present.max())
    skew = float(present.skew()) if len(present) >= stats["min_values_for_skew"] else float("nan")
    q1, q3 = float(present.quantile(0.25)), float(present.quantile(0.75))
    fence = stats["outlier_iqr_multiplier"] * (q3 - q1)
    return {
        "min": low,
        "max": high,
        "mean": float(present.mean()),
        "has_negative": low < 0,
        "zero_rate": float((present == 0).mean()),
        "skew": None if pd.isna(skew) else skew,
        "outlier_flag": bool(((present < q1 - fence) | (present > q3 + fence)).any()),
        "sums_to_whole": _sums_to_whole(present, semantic, stats["sums_to_whole_tolerance"]),
    }


def _sums_to_whole(present: pd.Series, semantic: str | None, tolerance: float) -> bool | None:
    """True / False only when the values themselves settle it; None = the data cannot tell."""
    if present.min() < 0:
        return False                      # a negative value cannot be a part of a whole
    if semantic == "percent":
        whole = 1.0 if present.max() <= 1 else 100.0
        if abs(float(present.sum()) - whole) <= tolerance * whole:
            return True
    return None
