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


def profile_data(path: Path, inputs: RunInputs) -> tuple[pd.DataFrame, DataProfile]:
    """Return the data with typed columns and its profile. Stops with the reason on a file it cannot trust.

    Domain designs, pairs and state transitions retain replicate observations. Otherwise (engine default, D001)
    the returned table and every number in the profile, `n_rows` included, are without them.
    The duplicate-rows check says how many were removed and how many rows the file had.
    """
    rules = read_registry_yaml("question", "profile_rules.yaml")
    in_file, source = read_table(Path(path), rules["reading"]["csv_encoding"])
    # Identical measurements may be real replicates. Longitudinal methods check
    # subject/visit uniqueness themselves, including identical rows.
    raw = in_file if inputs.keep_replicates else in_file[~in_file.duplicated(keep="first")].reset_index(drop=True)
    roles = dict(inputs.column_roles)
    paired = [name for pair in inputs.pairs for name in (pair.before, pair.after)]
    for what, names in (("column role(s)", roles), ("lower_is_better", inputs.lower_is_better), ("pairs", paired)):
        unknown = sorted(set(names) - set(raw.columns))
        if unknown:
            raise SpecError(
                f"{what} given for column(s) not in the data: {', '.join(unknown)} "
                f"(columns: {', '.join(raw.columns)})"
            )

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
                                          keep_replicates=inputs.keep_replicates),
    )
    return table, profile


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
