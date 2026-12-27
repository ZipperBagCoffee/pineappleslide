"""Data shape of the table a chart would show: the values the selection rules test.

The variables are those of `charts/registry.py` (SHAPE_VARS; research doc 08 section 2.1, doc 16
section 3), computed for the table as it will be drawn, plus the question-side variables that
`registry/charts/selection.yaml` names (`extra_variables`). A variable that cannot be computed
is left out, so a condition on it evaluates to "unknown" (None), not to false.

How the table is read:
  axis      the category or time column the marks are placed along
  series    a second category column that splits the marks into series or groups
  measures  the quantity columns that are drawn as values (not interval bounds, references or counts)
A table with more rows than axis x series combinations holds repeated observations ("raw"): then
`n_groups` counts the axis categories and `obs_per_group` the smallest group. Otherwise it is an
aggregated table: `obs_per_group` is 1 and `n_groups` counts the wholes compared (the axis categories
when there is a series column, else 1).
"""

from __future__ import annotations

import calendar
import re
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from ..analysis import load_method_registry
from ..profile.timeaxis import describe_time
from ..specs import DataProfile, Fact, QuestionSpec, RunInputs
from .registry import SHAPE_VARS
from .rules_extra import SelectionRules


@dataclass
class ChartTable:
    """A table a chart may show, with what is known about its columns."""

    frame: pd.DataFrame
    types: dict[str, str]                                   # column -> N, O, Q or T
    kinds: dict[str, str] = field(default_factory=dict)     # column -> axis | series | measure | lower | upper | reference | context
    roles: dict[str, str] | None = None                     # chart role -> column, when the analysis method names them
    metadata: dict[str, Any] = field(default_factory=dict)
    form: str = "raw"                                       # what the measure columns already are: raw, share, difference, ...
    shape: dict[str, Any] | None = None                     # a shape the caller states instead of having it computed


@dataclass
class ShapeContext:
    """What the shape needs besides the table: the question, the audience and the fact the title states."""

    spec: QuestionSpec
    profile: DataProfile
    inputs: RunInputs
    lead: Fact | None
    slot_width: int
    focus: list[str] = field(default_factory=list)          # labels to single out


def column_types(frame: pd.DataFrame, profile: DataProfile | None = None) -> dict[str, str]:
    """Field type per column: the profile's type for a data column, else from the values."""
    types = {}
    for name in frame.columns:
        values = frame[name]
        if isinstance(values.dtype, pd.CategoricalDtype) and values.dtype.ordered:
            types[name] = "O"
        elif profile is not None and profile.has_column(name):
            types[name] = profile.column(name).type
        elif pd.api.types.is_datetime64_any_dtype(values):
            types[name] = "T"
        elif pd.api.types.is_bool_dtype(values) or not pd.api.types.is_numeric_dtype(values):
            types[name] = "N"
        else:
            types[name] = "Q"
    return types


def read_columns(view: ChartTable, rules: SelectionRules) -> tuple[str | None, str | None, list[str]]:
    """(axis, series, measures) of a table, from the column kinds or the method's roles, else from the types."""
    names, types = list(view.frame.columns), view.types
    by_kind = {kind: [c for c in names if view.kinds.get(c) == kind] for kind in ("axis", "series", "measure")}
    if view.kinds:
        return (by_kind["axis"] or [None])[0], (by_kind["series"] or [None])[0], by_kind["measure"]
    if view.roles is not None:
        series_roles, skip = rules.series_roles, set(rules.interval_roles) | set(rules.target_roles) | set(rules.context_roles)
        series = next((c for r, c in view.roles.items() if r in series_roles and c in types), None)
        # Point flags annotate observations and cannot be the category axis of a numeric trace.
        axis = next((c for r, c in view.roles.items()
                     if r not in series_roles and r != "flag" and types.get(c) in ("N", "O", "T")), None)
        measures = [c for r, c in view.roles.items() if r not in skip and r not in series_roles and types.get(c) == "Q"]
        return axis, series, list(dict.fromkeys(measures))
    labels = [c for c in names if types[c] in ("N", "O", "T")]
    return (labels or [None])[0], (labels[1:] or [None])[0], [c for c in names if types[c] == "Q"]


def semantics(view: ChartTable) -> dict[str, str]:
    """Only declared roles and column kinds carry semantic meaning."""
    return {**{k: c for c, k in view.kinds.items() if c in view.frame},
            **{k: c for k, c in (view.roles or {}).items() if c in view.frame}}


def table_shape(view: ChartTable, context: ShapeContext, rules: SelectionRules) -> dict[str, Any]:
    frame, types = view.frame, view.types
    axis, series, measures = read_columns(view, rules)
    spec, inputs, lead = context.spec, context.inputs, context.lead
    shape: dict[str, Any] = {
        "n_rows": int(len(frame)), "n_measures": len(measures), "audience": inputs.audience,
        "read_mode": spec.read_mode, "purpose": inputs.purpose, "has_boundary": inputs.boundary_path is not None,
        "has_censoring": "event" in inputs.column_roles.values(),
        "has_treatment": bool({"group", "treatment"} & set(inputs.column_roles.values())) or spec.comparison.basis == "control",
    }
    semantic = semantics(view)
    units = frame.attrs.get("units", {})
    if measures and all(c in units for c in measures):
        shape["n_units"] = len({units[c] for c in measures})
    elif len(measures) == 1:
        shape["n_units"] = 1
    levels = [c for c in frame if view.kinds.get(c) == "level"]
    if levels:
        shape["n_levels"] = len(levels)
        shape["n_categories"] = int(frame[levels].drop_duplicates().shape[0])
    if {"parent", "child"} <= semantic.keys():
        pairs = frame[[semantic["parent"], semantic["child"]]].dropna()
        shape["n_nodes"] = len(set(pairs.to_numpy().ravel()))
        shape["n_levels"] = max(shape.get("n_levels", 0), 2)
    if "category" in semantic and view.metadata.get("declared"):
        labels = frame[semantic["category"]].astype(str).str.casefold()
        shape["calendar_cycle"] = labels.is_unique and any(
            set(labels) == {name.casefold() for name in names if name}
            for names in (calendar.day_abbr, calendar.day_name, calendar.month_abbr, calendar.month_name))
    if "set" in semantic:
        memberships = frame[semantic["set"]].dropna().unique()
        shape["n_sets"] = len({part.strip() for cell in memberships
                               for part in re.split(r"[&,]", str(cell)) if part.strip()})
    stage_columns = [col for role, col in semantic.items() if role.rstrip("0123456789") == "stage"]
    if stage_columns or len(measures) > 1:
        shape["n_axes"] = len(stage_columns) or len(measures)
    if "stage" in semantic and measures:
        stages, values = frame[semantic["stage"]], frame[measures[0]]
        shape["is_stage_ordered"] = bool(stages.notna().all() and stages.is_unique and values.notna().all()
                                         and values.ge(0).all() and values.is_monotonic_decreasing)
    for left, right in (("source", "target"), ("row", "column")):
        if left not in semantic or right not in semantic:
            continue
        a, b = semantic[left], semantic[right]
        if types[a] in ("N", "O") and types[b] in ("N", "O"):
            keys = frame[[a, b]].dropna().drop_duplicates()
            if left == "source":
                shape["is_edge_list"] = True
            shape["n_nodes"] = len(set(keys.to_numpy().ravel()))
            nodes = set(keys[a])
            shape["is_matrix"] = bool(nodes and nodes == set(keys[b]) and len(keys) == len(nodes) ** 2 == len(frame))
            if left == "source" and measures:
                shape["is_two_way"] = _is_two_way(frame[[a, b, measures[0]]].dropna())
                if shape["is_two_way"] and series is None:
                    series = b if axis == a else a      # a table of places by places: both of its sides are categories
    if {"kind", "start", "end"} <= set(frame) and set(frame["kind"]) == {"total", "change"}:
        shape["is_bridge"] = True
    if {"before", "after"} <= semantic.keys():
        shape["paired"] = bool(frame[[semantic["before"], semantic["after"]]].notna().all().all())
    if series and types[series] == "O":
        shape["is_likert"] = bool(frame.attrs.get("scale") == "likert")
    cells = 1
    if axis is not None:
        labels = frame[axis].dropna()
        shape["n_categories"] = int(labels.nunique())
        shape["category_type"] = types[axis]
        shape["max_label_len"] = int(labels.astype(str).str.len().max()) if len(labels) else 0
        shape["has_geo"] = bool(context.profile.has_column(axis) and context.profile.column(axis).semantic == "geo")
        cells *= max(shape["n_categories"], 1)
        if types[axis] == "T" and pd.api.types.is_datetime64_any_dtype(frame[axis]):
            shape.update(_time_shape(frame[axis], frame[measures[0]] if measures else None))
        if types[axis] in ("N", "O"):
            width = shape["n_categories"] * shape["max_label_len"] * rules.setting("label_char_px")
            shape["labels_fit"] = bool(width <= context.slot_width)
    if series is not None:
        shape["n_series"] = int(frame[series].nunique())
        if axis is None:
            shape["n_categories"] = shape["n_series"]
        cells *= max(shape["n_series"], 1)
    elif measures:
        shape["n_series"] = len(measures)
    if len(stage_columns) > 1:
        shape["n_categories"] = int(frame[stage_columns].nunique().max())
    if "time" in semantic and "category" in semantic:
        shape["n_categories"] = int(frame[semantic["category"]].nunique())
    if {"latitude", "longitude"} <= semantic.keys():
        shape.update(has_geo=True, geo_kind="point")
    elif {"origin", "destination"} <= semantic.keys():
        shape.update(has_geo=True, geo_kind="route")
    elif shape.get("has_geo") or "region" in semantic or "location" in semantic or {"grid_row", "grid_column"} <= semantic.keys():
        shape.update(has_geo=True, geo_kind="region")
    if "time" in semantic and "n_time_points" not in shape:
        shape["n_time_points"] = int(frame[semantic["time"]].nunique())
    raw = len(frame) > cells
    groups = [c for c in frame if view.kinds.get(c) == "group"]
    category = axis or semantic.get("category")                     # numbered observations: a category by its role alone
    keys = list(dict.fromkeys(c for c in (category, series, *levels, *groups) if c is not None))
    known = frame.dropna(subset=[*keys, *measures[:1]])
    if keys:
        shape["repeats_key"] = bool(known.duplicated(keys).any())
    elif set(types.values()) <= {"Q"}:                              # no names at all: the rows are one group
        shape["repeats_key"] = len(known) > 1
    keys = [c for c in (axis, series) if c is not None]
    if raw:
        counts = frame.groupby(keys, sort=True).size() if keys else pd.Series([len(frame)])
        shape["n_groups"] = int(frame[keys[0]].nunique()) if keys else 1
        shape["obs_per_group"] = int(counts.min())
    else:
        shape["n_groups"] = shape.get("n_categories", 1) if series is not None else 1
        shape["obs_per_group"] = 1
    lower = _columns(view, rules.interval_roles[:1], "lower")
    upper = _columns(view, rules.interval_roles[1:], "upper")
    shape["has_interval"] = bool(lower and upper and frame[lower + upper].notna().any().all())
    if {"start", "end"} <= semantic.keys():
        shape["has_interval"] = bool((frame[semantic["start"]] <= frame[semantic["end"]]).all())
    shape["has_target"] = bool(_columns(view, rules.target_roles, "reference")
                               or (lead is not None and any(t.measure == lead.measure for t in inputs.targets)))
    if measures:
        shape.update(_value_shape(frame, measures, series, raw or axis is None, rules))
    if lead is not None:
        # A mosaic stacks observed counts even when the headline is a residual.
        stacked_counts = (view.metadata.get("precomputed") == "crosstab_count"
                          and {"category", "series", "value"} <= semantic.keys())
        whole = stacked_counts or rules.sums_to_whole(lead)
        if whole is not None:
            shape["sums_to_whole"] = whole and not shape.get("has_negative", False)
        shape["is_rate"] = bool(lead.value.unit in rules.rate_units or lead.aggregation == "rate")
        shape["fact_type"] = lead.type
    if shape.get("sums_to_whole") and measures and not raw and shape["n_groups"] == 1:
        values = frame[measures[0]].dropna().astype(float)
        if len(values) and values.sum() > 0:
            shape["dominant_share"] = float(values.max() / values.sum())
            if len(values) >= 2:
                first, second = values.nlargest(2)
                # A sole positive slice dominates. Use the largest finite
                # float so records remain serializable when second is zero.
                shape["dominance"] = float(first / second) if second else float(np.finfo(float).max)
    shape["has_focus"] = bool(context.focus)
    shape["basis"] = spec.comparison.basis
    unknown = [name for name in shape if name not in SHAPE_VARS and name not in rules.extra_variables]
    if unknown:
        raise ValueError(f"table_shape made variable(s) that neither SHAPE_VARS nor selection.yaml names: {unknown}")
    return shape


def _is_two_way(edges: pd.DataFrame) -> bool:
    """Is there a record of both directions between two different places? A name that stands on both sides is not enough:
    in a chain A to B to C nothing comes back. One row per directed pair."""
    source, target, _amount = edges.columns
    if edges.duplicated([source, target]).any():
        return False
    lanes = set(edges.loc[edges[source] != edges[target], [source, target]].itertuples(index=False, name=None))
    return any((end, start) in lanes for start, end in lanes)


def _columns(view: ChartTable, roles: list[str], kind: str) -> list[str]:
    found = [c for c in view.frame.columns if view.kinds.get(c) == kind]
    if view.roles is not None:
        found += [c for role, c in view.roles.items() if role in roles and c in view.frame.columns and c not in found]
    return found


def _time_shape(times: pd.Series, values: pd.Series | None) -> dict[str, Any]:
    described = describe_time(times)
    out: dict[str, Any] = {"n_time_points": described.n_points,
                           "regular_interval": True if described.regular is None else bool(described.regular)}
    out["has_gaps"] = bool(described.missing) or bool(values is not None and values.isna().any())
    season = load_method_registry().limits.get("time_series.season_period").get(described.grain)
    if season:
        out["period_len"] = int(round(season))
        out["n_cycles"] = float(described.n_points / season)
    return out


def _value_shape(frame: pd.DataFrame, measures: list[str], series: str | None, observations: bool,
                 rules: SelectionRules) -> dict[str, Any]:
    values = frame[measures[0]].dropna().astype(float)
    if values.empty:
        return {}
    out: dict[str, Any] = {
        "has_negative": bool((values < 0).any()), "has_zero": bool((values == 0).any()),
        "is_integer": bool((values == values.round()).all()),
    }
    positive = values[values > 0]
    if len(positive) and not out["has_negative"]:
        out["range_ratio"] = float(positive.max() / positive.min())
    if observations and len(values) >= 8:
        limits = load_method_registry().limits
        q1, q3 = np.percentile(values, [25, 75])
        spread = rules.outlier_iqr_multiplier * (q3 - q1)
        out["has_outliers"] = bool(((values < q1 - spread) | (values > q3 + spread)).any())
        out["skewed"] = bool(abs(float(values.skew())) > limits.get("two_groups.skew_abs_min"))
    if series is not None:
        means = frame.groupby(series, sort=True)[measures[0]].mean().dropna()
        if len(means) >= 2 and (means > 0).all():
            out["series_scale_ratio"] = float(means.max() / means.min())
    return out
