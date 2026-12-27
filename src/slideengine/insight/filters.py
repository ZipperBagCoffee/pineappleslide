"""Gates on facts: correction for many tests and the reversal (Simpson) check.

Research doc 17 section 5.4. The rules and their ids are in `registry/insight/filters.yaml`.
Trivial facts and repeats of ledger facts are stopped where they would be made (detect.py);
same-picture merging happens after the charts are chosen (charts/plan.py).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from ..analysis.context import DataContext, MeasureContext, dated_levels
from ..analysis.methods.timeseries import rate_in_percent
from ..specs import Fact
from .rules import InsightRules

_UP, _DOWN = ("increase", "higher"), ("decrease", "lower")


def benjamini_hochberg(p_values: dict[str, float], tests_run: int, alpha: float) -> dict[str, dict[str, Any]]:
    """Adjusted p-value per fact. `tests_run` counts every test made, also those that gave no fact:
    their p-values were above the level, so they rank after all the ones given here."""
    ranked = sorted(p_values.items(), key=lambda item: (item[1], item[0]))
    m = max(tests_run, len(ranked))
    adjusted: dict[str, float] = {}
    running = 1.0
    for rank in range(len(ranked), 0, -1):
        fact_id, p = ranked[rank - 1]
        running = min(running, p * m / rank)
        adjusted[fact_id] = running
    return {fact_id: {"method": "Benjamini-Hochberg", "tests": m, "adjusted_p": adjusted[fact_id],
                      "passes": bool(adjusted[fact_id] < alpha)} for fact_id, _ in ranked}


def _sign(fact: Fact) -> int:
    return 1 if fact.direction in _UP else -1 if fact.direction in _DOWN else 0


def _correlate_with(fact: Fact, ctx: DataContext) -> str | None:
    names = [fact.params.get("other_measure"), fact.params.get("x"), fact.breakdown, *ctx.covariates]
    return next((c for c in names if isinstance(c, str) and c in ctx.frame and c != fact.measure
                 and pd.api.types.is_numeric_dtype(ctx.frame[c])), None)


def _change_axis(fact, ctx, frame):
    """Match analysis.change_points: subgroup order for process means, dates otherwise."""
    at = fact.params["at"]
    if ctx.subgroup and fact.origin != "stats_only":
        axis = frame[ctx.subgroup]
        split = axis[axis.astype(str) == at]
        return axis, split.iloc[0] if len(split) else None
    periods = pd.PeriodIndex(frame[ctx.time.column], freq=ctx.time.freq)
    return pd.Series(periods, index=frame.index), pd.Period(at, freq=ctx.time.freq)


def _paired_change(fact: Fact, frame: pd.DataFrame) -> pd.Series | None:
    """After minus before per row, for a fact about a declared pair of columns."""
    before, after = fact.params.get("before"), fact.params.get("after")
    if fact.type != "F02" or before not in frame or after not in frame:
        return None
    return (frame[after].astype(float) - frame[before].astype(float)).dropna()


def _per_group(grouped, measure: MeasureContext | None) -> pd.Series:
    """One value per group as the analysis states it, and the mean for a column that is no measure of the question."""
    return grouped.mean() if measure is None else measure.aggregate(grouped)


def _loss_of_each(values: pd.Series, groups: pd.Series, measure: MeasureContext | None) -> pd.Series:
    """How the value of its group (`_per_group`) moves when this one row is left out. NaN for the only row of a mean or an
    order statistic."""
    grouped = values.groupby(groups)
    size = grouped.transform("size")
    if measure is not None and measure.additive:
        return -values
    if measure is None or not measure.order_statistic:
        return (grouped.transform("mean") - values) / (size - 1)

    def others(rows: pd.Series) -> pd.Series:
        n = len(rows)
        if n < 2:
            return rows * np.nan
        ordered, place = np.sort(rows.to_numpy(float)), rows.rank(method="first").to_numpy().astype(int) - 1
        low, high = {"min": (0, 0), "max": (n - 2, n - 2)}.get(measure.measure.aggregation, ((n - 2) // 2, (n - 1) // 2))
        # Among the rows that are left, everything from the removed place on moves up by one.
        left = (ordered[low + (place <= low)] + ordered[high + (place <= high)]) / 2
        return pd.Series(left, index=rows.index)
    return grouped.transform(others) - grouped.transform(measure.measure.aggregation)


def _effect(fact: Fact, ctx: DataContext, frame: pd.DataFrame) -> float | None:
    """Repeat the directional comparison on one slice, including any reference subtraction."""
    if frame.empty:
        return None
    paired = _paired_change(fact, frame)
    if paired is not None:
        return paired.mean()
    values = frame[fact.measure].astype(float)
    measure = next((m for m in ctx.measures if m.field == fact.measure), None)
    if measure is not None and measure.declared:
        return None  # a summary over pairs has no direction to repeat
    if fact.type == "F15":
        other = _correlate_with(fact, ctx)
        if not other or values.nunique() < 2 or frame[other].nunique() < 2:
            return None
        return values.corr(frame[other])
    if ctx.reference and (fact.type in ("F03", "F17") or fact.params.get("series", fact.measure) != fact.measure):
        values = values - frame[ctx.reference].astype(float)
        if fact.type in ("F03", "F17"):
            return values.sum(min_count=1)
    if fact.type == "F02" and ctx.group and fact.breakdown == ctx.group.column and len(ctx.group.levels) == 2:
        means = values.groupby(frame[ctx.group.column].astype("string")).mean()
        return means.get(ctx.group.others[0], np.nan) - means.get(ctx.group.baseline, np.nan)
    if fact.type == "F09" and (ctx.time or ctx.subgroup):
        if not isinstance(fact.params.get("at"), str):
            return None
        axis, split = _change_axis(fact, ctx, frame)
        if split is None:
            return None
        grouped = values.groupby(axis)
        series = _per_group(grouped, None if ctx.subgroup and fact.origin != "stats_only" else measure).dropna()
        return series[series.index >= split].mean() - series[series.index < split].mean()
    if ctx.time and fact.type in ("F02", "F08", "F16"):
        periods = pd.PeriodIndex(frame[ctx.time.column], freq=ctx.time.freq)
        series = _per_group(values.groupby(periods), measure).dropna()
        if len(series) < 2:
            return None
        if fact.type == "F16":
            if not fact.focus or fact.focus[0].field not in frame:
                return None
            focus = fact.focus[0]
            part = values.where(frame[focus.field].astype(str) == focus.value, 0).groupby(periods).sum()
            half = len(ctx.time.periods) // 2
            def share(window):
                total = series.reindex(window).sum()
                return part.reindex(window).sum() / total if total else np.nan
            return share(ctx.time.periods[-half:]) - share(ctx.time.periods[:half])
        if fact.type == "F08":
            return series.cov(pd.Series(series.index.asi8, index=series.index))
        return series.iloc[-1] - series.iloc[0]
    return None


def _scope(fact: Fact, ctx: DataContext, *, include_focus: bool = True) -> pd.DataFrame:
    frame = ctx.frame
    for pair in fact.subspace:
        if pair.field in frame:
            frame = frame[frame[pair.field].astype(str) == pair.value]
    if ((fact.type in ("F08", "F09") or (include_focus and fact.type in ("F03", "F17")))
            and fact.focus and fact.focus[0].field in frame):
        frame = frame[frame[fact.focus[0].field].astype(str) == fact.focus[0].value]
    return frame


def _single_record(fact, ctx, frame, values):
    """Test every deletion for a lost direction, without refitting per input row."""
    before = _effect(fact, ctx, frame)
    if before is None or not np.isfinite(before) or not before:
        return False

    def changed(after):
        return bool((~np.isfinite(after) | (np.sign(after) != np.sign(before))).any())

    paired = _paired_change(fact, frame)
    if paired is not None:
        return len(paired) < 2 or changed((paired.sum() - paired) / (len(paired) - 1))
    values = values.dropna()
    frame = frame.loc[values.index]
    if fact.type == "F15":
        other = frame[_correlate_with(fact, ctx)].dropna()
        values = values.loc[other.index]
        if len(values) <= 2:
            return True
        products = (values - values.mean()) * (other - other.mean())
        return changed(products.sum() - products * len(values) / (len(values) - 1))
    if fact.type in ("F03", "F17"):
        return changed(before - values)
    if fact.type == "F02" and ctx.group and fact.breakdown == ctx.group.column and len(ctx.group.levels) == 2:
        groups = frame[ctx.group.column].astype("string")
        agg = values.groupby(groups)
        weight = np.where(groups == ctx.group.baseline, -1, 1)
        return changed(before + weight * (agg.transform("mean") - values) / (agg.transform("size") - 1))

    if fact.type == "F09":
        periods, split = _change_axis(fact, ctx, frame)
        if split is None:
            return True
    else:
        periods = pd.Series(pd.PeriodIndex(frame[ctx.time.column], freq=ctx.time.freq), index=values.index)
    if fact.type == "F16":
        focus = fact.focus[0]
        part = values.where(frame[focus.field].astype(str) == focus.value, 0)
        half = len(ctx.time.periods) // 2

        def without(window):
            take = periods.isin(window)
            numerator, denominator = part.where(take, 0), values.where(take, 0)
            return (numerator.sum() - numerator) / (denominator.sum() - denominator)
        return changed(without(ctx.time.periods[-half:]) - without(ctx.time.periods[:half]))

    grouped = values.groupby(periods)
    measure = next((m for m in ctx.measures if m.field == fact.measure), None)
    if fact.type == "F09" and ctx.subgroup and fact.origin != "stats_only":
        measure = None                          # the subgroup means of a process
    series, counts = _per_group(grouped, measure), grouped.transform("size")
    delta = _loss_of_each(values, periods, measure)
    if fact.type == "F08":
        # Covariance numerator, adjusting both means if a whole period disappears.
        times = pd.Series(series.index.asi8, index=series.index)
        dx = periods.map(times - times.mean())
        after = before * (len(series) - 1) + dx * delta
        absent = before * (len(series) - 1) - dx * (values - series.mean()) * len(series) / (len(series) - 1)
        return changed(after.where(counts > 1, absent))
    if fact.type == "F09":
        groups = series.index >= split
        side = series.groupby(groups)
        size = periods.map(side.transform("size"))
        sign = periods.map(pd.Series(np.where(groups, 1, -1), index=series.index))
        absent = (periods.map(side.transform("mean")) - values) / (size - 1)
        return changed(before + sign * (delta / size).where(counts > 1, absent))
    first, last = series.index[0], series.index[-1]
    after = before + delta.where(periods == last, 0) - delta.where(periods == first, 0)
    after[(counts == 1) & (periods == last)] = series.iloc[-2] - series.iloc[0]
    after[(counts == 1) & (periods == first)] = series.iloc[-1] - series.iloc[1]
    return changed(after)


def evidence_checks(fact: Fact, ctx: DataContext, rules: InsightRules) -> dict[str, Any]:
    if any(m.field == fact.measure and m.outcome_type == "count" for m in ctx.measures):
        return {}  # row values are identifiers or labels, not magnitudes
    if fact.measure not in ctx.frame or not pd.api.types.is_numeric_dtype(ctx.frame[fact.measure]):
        return {}
    gate = rules.filters.trivial["fragile"]
    if fact.type == "F17" and "first_period" in fact.params:
        # A part of the change between two periods (analysis/methods/decompose.py) is no rank and has no reference. A sum
        # counts the rows there are, however few, and the method itself asks for enough rows behind a mean.
        held = _scope(fact, ctx)[fact.measure]
        return {"small_n": False, "missing_rate": float(held.isna().mean()) if len(held) else 0.0,
                "single_record_driven": False, "baseline_explained": False}
    frame = _scope(fact, ctx, include_focus=False)
    values = frame[fact.measure].astype(float)
    if ctx.reference and (fact.type in ("F03", "F17") or fact.params.get("series", fact.measure) != fact.measure):
        values = values - frame[ctx.reference]
    scoped = _scope(fact, ctx) if fact.type in ("F03", "F17") else frame
    sample = values.loc[scoped.index]
    n = int(sample.count())
    checks = {"small_n": min(n, fact.value.n if fact.value.n is not None else n) < gate["min_n"],
              "missing_rate": 1 - n / len(scoped) if len(scoped) else 1.0,
              "single_record_driven": False, "baseline_explained": False}
    if not n:
        return checks
    if fact.type in ("F04", "F05", "F06", "F07", "F12", "F17") and fact.focus:
        pair = fact.focus[0]
        if pair.field in frame:
            labels = frame[pair.field].astype(str)
            totals = values.groupby(labels).sum(min_count=1).dropna()
            member = labels == pair.value
            if len(totals) > 1 and pair.value in totals:
                best = totals.drop(pair.value).max()
                loss = values[member].max()
                checks["single_record_driven"] = bool(totals[pair.value] > best >= totals[pair.value] - loss)
                if fact.type == "F12" and ("fence_low" in fact.params or "fence_high" in fact.params):
                    after = totals[pair.value] - values[member]
                    checks["single_record_driven"] |= bool(after.between(
                        fact.params.get("fence_low", -np.inf), fact.params.get("fence_high", np.inf)).any())
                checks["small_n"] |= int(values[member].count()) < gate["min_n"]
                baseline = None
                if ctx.reference:
                    baseline = frame[ctx.reference].astype(float)
                elif ctx.time:
                    periods = pd.PeriodIndex(frame[ctx.time.column], freq=ctx.time.freq)
                    baseline = values.where(periods == periods.min())
                # A stable *share* explains a share claim, not a question
                # about the actual level or rank of a category.
                if fact.type in ("F04", "F05") and baseline is not None and baseline.sum() and values.sum():
                    delta = values[member].sum() / values.sum() - baseline[member].sum() / baseline.sum()
                    checks["baseline_explained"] = bool(abs(delta) <= gate["baseline_share_delta"])
    if fact.type in ("F02", "F03", "F08", "F09", "F15", "F16", "F17"):
        checks["single_record_driven"] |= _single_record(fact, ctx, scoped, sample)
    # The analysis anomaly fact key carries its period, while the
    # exploratory detector supplies the same label as a parameter.
    period = fact.params.get("period") or fact.id.partition(".anomaly.")[2]
    if fact.type == "F11" and ctx.time and period and "expected" in fact.params:
        periods = pd.PeriodIndex(scoped[ctx.time.column], freq=ctx.time.freq)
        points = sample[periods == pd.Period(period, freq=ctx.time.freq)].dropna()
        if len(points):
            expected = fact.params["expected"]
            measure = next((m for m in ctx.measures if m.field == fact.measure), None)
            if measure is not None:
                points = points * rate_in_percent(measure, ctx.limits)[1]       # in the unit of the expected value
            one = pd.Series(0, index=points.index)
            before = _per_group(points.groupby(one), measure).iloc[0]
            after = before + _loss_of_each(points, one, measure)
            checks["single_record_driven"] = bool((np.sign(after - expected) != np.sign(before - expected)).any())
    return checks


def _over_time(fact: Fact, ctx: DataContext) -> bool:
    """Is the direction of the fact a change along the time axis, not a difference between groups?"""
    return ctx.time is not None and not (ctx.group and fact.breakdown == ctx.group.column and fact.type == "F02")


def reversal_check(fact: Fact, ctx: DataContext, rules: InsightRules) -> dict[str, Any] | None:
    rule = rules.filters.reversal
    overall = _sign(fact)
    if fact.type == "F15" and not overall:
        overall = int(np.sign(fact.value.number))
    if fact.type not in rule["fact_types"] or not overall or fact.measure not in ctx.frame:
        return None
    if any(m.field == fact.measure and m.outcome_type in ("time_to_event", "count") for m in ctx.measures):
        return None
    frame = _scope(fact, ctx)
    taken = {fact.measure, fact.breakdown, ctx.reference, ctx.group.column if ctx.group else None}
    for column in [c.name for c in ctx.profile.columns if c.type in ("N", "O") and not c.is_identifier and c.name not in taken]:
        if not rule["levels_min"] <= frame[column].nunique() <= rule["levels_max"]:
            continue
        if fact.type in ("F02", "F08", "F09") and _over_time(fact, ctx) and dated_levels(frame, column):
            continue        # its levels are stretches of the time axis itself, not cases mixed at every point in time
        signs, weights = [], []
        for _, group in frame.groupby(column, observed=True):
            value = _effect(fact, ctx, group)
            if value is not None and np.isfinite(value):
                signs.append(np.sign(value))
                weights.append(group[fact.measure].count())
        if len(signs) < rule["levels_min"] or not sum(weights):
            continue
        within = float(np.average(signs, weights=weights))
        if within and np.sign(within) != overall:
            return {"condition_field": column, "direction_over_all_rows": overall, "mean_direction_within_levels": within,
                    "levels": len(signs)}
    return None
