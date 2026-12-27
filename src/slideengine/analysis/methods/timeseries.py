"""Time-series methods: period comparison (MTH-058), trend test (MTH-053), regression
(MTH-029), STL (MTH-052), harmonic regression for decomposition and forecast (MTH-063),
anomalies (MTH-057), change points (MTH-056), trends before and after a named date (MTH-080),
baseline forecasts (MTH-059) and hold-out accuracy (MTH-066). Research doc 18, section 3.4; conventions from doc 05, section 4.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from itertools import product

from ..context import MeasureContext, regression_design

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from statsmodels.tsa.api import VAR
from statsmodels.tsa.seasonal import STL

from ...specs import SpecError
from ...units import difference_unit, uncertainty_decimals
from ..base import FactDraft, MethodOutput, MethodTask, NotApplicable, attention, passed, sign_word


@dataclass
class Series:
    periods: pd.PeriodIndex
    observed: np.ndarray            # NaN where a period has no value
    season: float | None            # periods per seasonal cycle

    @property
    def filled(self):
        return pd.Series(self.observed).interpolate(limit_direction="both").to_numpy()

    @property
    def imputed(self) -> np.ndarray:
        return np.isnan(self.observed)

    @property
    def dates(self) -> pd.DatetimeIndex:
        return self.periods.to_timestamp(how="start")

    @property
    def cycle(self) -> int | None:
        return int(round(self.season)) if self.season else None


def rate_in_percent(measure: MeasureContext, limits) -> tuple[MeasureContext, float]:
    """(the measure as a series states it, what its values per period are multiplied by).

    The mean of a 0/1 outcome over a period is a share of rows, stated in percent as the other methods state it."""
    if not measure.is_share:
        return measure, 1.0
    return replace(measure, unit="%", decimals=limits.get("display.decimals")["percent"]), 100.0


def _prepared(task: MethodTask) -> tuple[MethodTask, Series]:
    """The task and its series, both in the unit the facts and the tables state."""
    measure, factor = rate_in_percent(task.measure, task.data.limits)
    series = _series(task)
    return replace(task, measure=measure), replace(series, observed=series.observed * factor)


def _series(task: MethodTask) -> Series:
    frame = task.complete(task.data.time.column, None if task.measure.outcome_type == "count" else task.measure.field)
    raw = task.data.series(task.measure, frame)
    present = task.data.frame[task.data.time.column].dt.to_period(task.data.time.freq)
    gaps = len(raw.index.difference(present.dropna()))
    if gaps:
        task.exclusions["periods absent from the calendar data"] = gaps
    return Series(periods=raw.index, observed=raw.values.astype(float),
                  season=task.data.time.season_period)


def _label(period: pd.Period) -> str:
    return str(period.start_time.date())


def _value_decimals(task: MethodTask, extra: int = 0) -> int:
    """A mean of amounts gets `extra` digits beyond the data. A rate already has the digits of the display convention."""
    return task.measure.decimals + (0 if task.measure.is_share else extra)


def _slope_decimals(task: MethodTask, interval: tuple[float, float] | None = None) -> int:
    """A rate can move by far less than a point per period: one digit more, as far as the interval supports it."""
    if not task.measure.is_share:
        return _value_decimals(task, 1)
    decimals = task.measure.decimals + 1
    return uncertainty_decimals((interval[1] - interval[0]) / 2, decimals) if interval else decimals


def _points(task: MethodTask, change: float) -> dict:
    """The size of a change between two percentages, as the number, unit and decimals of a fact."""
    return {"number": float(change), "unit": difference_unit("%"), "decimals": task.limit("display.decimals")["points"]}


# ---------------------------------------------------------------- MTH-058

def period_comparison(task: MethodTask) -> MethodOutput:
    """First against last period, and the latest seasonal cycle against the one before it."""
    task, series = _prepared(task)
    measure = task.measure
    field, unit, additive, order = measure.told, measure.unit, measure.additive, measure.order_statistic
    dec, pct = _value_decimals(task), task.limit("display.decimals")["percent"]
    points = unit == "%"            # "up 6%" from 65% could mean 69% or 71%
    how, scale = ("in percentage points", "point_change") if points else ("in percent", "percent_change")

    def sized(before: float, after: float) -> dict:
        if points:
            return _points(task, after - before)
        return {"number": 100 * (after / before - 1) if before > 0 else np.nan, "unit": "%", "decimals": pct}

    seen = np.flatnonzero(~series.imputed)
    first, last = seen[0], seen[-1]
    v_first, v_last = series.observed[first], series.observed[last]
    change = v_last - v_first
    word = "total" if additive else "mean"
    period_label = f"{field} per period" + ("" if order else f" ({word})")
    if measure.outcome_type == "count":
        statistic = "distinct count" if measure.measure.aggregation == "count_distinct" else "count"
        field = f"{statistic} of {field}"
        period_label = field
    facts = [
        FactDraft(key="first_period", type="F01", definition=f"{period_label} in the first period, {_label(series.periods[first])}",
                  number=v_first, unit=unit, decimals=dec, aggregation=measure.measure.aggregation, params={"period": _label(series.periods[first])}),
        FactDraft(key="last_period", type="F01", definition=f"{period_label} in the last period, {_label(series.periods[last])}",
                  number=v_last, unit=unit, decimals=dec, aggregation=measure.measure.aggregation, params={"period": _label(series.periods[last])}),
        FactDraft(key="change_first_to_last", type="F02",
                  definition=f"Change in {field} from the first period ({_label(series.periods[first])}) to the last ({_label(series.periods[last])}), {how}",
                  **sized(v_first, v_last), direction=sign_word(change),
                  params={"absolute_change": float(change), "favorable": measure.favorable(change), "first_value": float(v_first),
                          "last_value": float(v_last), "level_unit": unit, "level_decimals": dec},
                  headline=True, null_value=0.0, scale=scale),
    ]
    cycle = series.cycle
    notes = [] if points or v_first > 0 else ["First-to-last percentage omitted because the first value is not positive."]
    rows = []
    if cycle and len(series.periods) >= 2 * cycle:
        n_cycles = len(series.periods) // cycle
        offset = len(series.periods) - n_cycles * cycle
        # The median of a year is that of its rows. The medians of its months do not give it.
        frame = task.complete(task.data.time.column, measure.field) if order else None
        dated = pd.PeriodIndex(frame[task.data.time.column], freq=task.data.time.freq) if order else None
        for i in range(n_cycles):
            block = slice(offset + i * cycle, offset + (i + 1) * cycle)
            values = series.observed[block]
            rows.append({"cycle": i + 1, "first_period": series.dates[block][0], "last_period": series.dates[block][-1],
                         "n_periods": int((~np.isnan(values)).sum()), "total": float(np.nansum(values)),
                         "mean": float(np.nanmean(values))})
            if order:
                inside = frame.loc[dated.isin(series.periods[block]), measure.field].astype("float64")
                rows[-1]["value"] = float(getattr(inside, measure.measure.aggregation)())
        if additive and any(row["n_periods"] < cycle for row in rows):
            notes.append("Incomplete cycle totals are estimates scaled from the mean of observed periods.")
            for row in rows:
                if row["n_periods"] < cycle:
                    row["total"] = row["mean"] * cycle
        for row in rows:
            row.setdefault("value", row["total" if additive else "mean"])
            facts.append(FactDraft(
                key=f"cycle_{row['cycle']}", type="F01",
                definition=((f"{field} over the rows of" if order else
                             f"{word.capitalize()} {field} per {'cycle' if additive else 'period'} in") + f" seasonal cycle {row['cycle']} "
                            f"({row['first_period'].date()} to {row['last_period'].date()})"),
                number=row["value"], unit=unit, decimals=dec if additive else _value_decimals(task, 2), n=row["n_periods"],
                params={"observed_periods": row["n_periods"], "scaled": additive and row["n_periods"] < cycle, "first_period": str(row["first_period"].date()), "last_period": str(row["last_period"].date())}))
        latest, previous = rows[-1]["value"], rows[-2]["value"]
        if previous <= 0 and not points:
            notes.append("Cycle percentage change omitted because the previous cycle is not positive.")
        facts[2].headline = False
        facts.append(FactDraft(
            key="change_latest_cycle", type="F02",
            definition=(f"Change in {field if order else f'{word} {field}'} between the latest {cycle} periods and the {cycle} periods before them, {how}"),
            **sized(previous, latest), direction=sign_word(latest - previous),
            params={"latest": latest, "previous": previous, "periods_per_cycle": cycle,
                    "favorable": measure.favorable(latest - previous)},
            headline=True, null_value=0.0, scale=scale))
    window = cycle if cycle and cycle <= len(series.periods) else None
    moving = pd.Series(series.observed).rolling(window, min_periods=int(window * task.limit("time_series.moving_min_fraction"))).mean().values if window else np.full(len(series.periods), np.nan)
    table = pd.DataFrame({"period": series.dates, "value": series.observed, "moving_average": moving})
    cycles = pd.DataFrame(rows, columns=["cycle", "first_period", "last_period", "n_periods", "total", "mean", "value"])
    return MethodOutput(facts=facts, limitations=notes, tables={"time_series": table, "cycles": cycles})


# ---------------------------------------------------------------- MTH-053

def mann_kendall(task: MethodTask) -> MethodOutput:
    """Mann-Kendall trend test with Sen's slope."""
    task, series = _prepared(task)
    level = task.limit("confidence_level")
    keep = ~series.imputed
    adjusted, notes = _adjusted(task, series)
    t, y = np.arange(len(series.periods))[keep].astype(float), adjusted[keep]
    n = len(y)
    s = float(sum(np.sign(y[j] - y[i]) for i in range(n - 1) for j in range(i + 1, n)))
    _, counts = np.unique(y, return_counts=True)
    variance = (n * (n - 1) * (2 * n + 5) - (counts * (counts - 1) * (2 * counts + 5)).sum()) / 18
    z = (s - np.sign(s)) / np.sqrt(variance) if variance > 0 else 0.0
    p_value = float(2 * stats.norm.sf(abs(z)))
    tau = float(stats.kendalltau(t, y).statistic)
    slope, intercept, low, high = stats.theilslopes(y, t, alpha=level)
    line = intercept + slope * np.arange(len(series.periods))
    residual = y - (intercept + slope * t)
    lag1 = None
    if n > 2 and np.ptp(residual[:-1]) and np.ptp(residual[1:]):
        lag1 = float(np.corrcoef(residual[:-1], residual[1:])[0, 1])
    unit, field = task.measure.unit, task.measure.told
    grain = task.data.time.grain
    start = line[0]
    # A slope the test cannot tell from zero has a size, but no direction to claim.
    direction = sign_word(slope) if p_value < task.limit("significance_level") else None
    if unit == "%":
        how, over_range = "in percentage points", _points(task, line[-1] - start)
    else:
        how, over_range = "in percent of the starting level", {
            "number": float(100 * (line[-1] - start) / start) if start else np.nan, "unit": "%",
            "decimals": task.limit("display.decimals")["percent"]}
    facts = [
        FactDraft(key="slope", type="F08",
                  definition=f"Typical change in {field} per {grain} over the whole range (Sen's slope: the median of all pairwise slopes)",
                  number=float(slope), unit=difference_unit(unit), decimals=_slope_decimals(task, (low, high)), n=n,
                  ci=(float(low), float(high)), ci_level=level, ci_kind="confidence", direction=direction,
                  params={"p_value": p_value, "kendall_tau": tau, "test": "Mann-Kendall", "per": grain,
                          "favorable": task.measure.favorable(slope)},
                  checks={"interval_excludes_zero": bool(low > 0 or high < 0)},
                  headline=True, null_value=0.0, scale="per_period_change"),
        FactDraft(key="change_over_range", type="F08",
                  definition=(f"Change in {field} along the trend line from {_label(series.periods[0])} to "
                              f"{_label(series.periods[-1])}, {how}"),
                  **over_range, n=n, direction=direction,
                  params={"p_value": p_value, "test": "Mann-Kendall", "trend_start": float(start), "trend_end": float(line[-1])}),
    ]
    table = pd.DataFrame({"period": series.dates, "value": series.observed, "trend_line": line})
    return MethodOutput(facts=facts, tables={"trend": table}, assumptions=notes,
                        stats={"lag1_autocorrelation": lag1, "abs_lag1_autocorrelation": abs(lag1) if lag1 is not None else None,
                               "acf_bound": float(task.limit("time_series.acf_z") / np.sqrt(n))},
                        rejects_null=bool(p_value < task.limit("significance_level")))


# ---------------------------------------------------------------- MTH-029

def _coefficient_output(task: MethodTask, result, names: list[str], fact_type: str, covariance: str,
                        headline: str | None, over_time: bool = False) -> MethodOutput:
    unit = difference_unit(task.measure.unit) if over_time else task.measure.unit
    level = task.limit("confidence_level")
    interval = result.conf_int(alpha=1 - level)
    rows, facts = [], []
    for i, name in enumerate(names):
        low, high = float(interval[i][0]), float(interval[i][1])
        rows.append({"term": name, "estimate": float(result.params[i]), "std_error": float(result.bse[i]),
                     "ci_low": low, "ci_high": high, "p_value": float(result.pvalues[i])})
        if name == "(intercept)":
            continue
        is_headline = name == headline
        facts.append(FactDraft(
            key=f"coefficient.{name}", type=fact_type,
            definition=(f"Average difference in {task.measure.field} per unit of {name}, other terms held fixed "
                        f"(linear regression, {covariance} standard errors)"),
            number=float(result.params[i]), unit=unit,
            decimals=_slope_decimals(task, (low, high)) if over_time else _value_decimals(task, 1),
            n=int(result.nobs), ci=(low, high), ci_level=level, ci_kind="confidence",
            direction=sign_word(result.params[i]),
            params={"p_value": float(result.pvalues[i]), "r_squared": float(result.rsquared), "standard_errors": covariance},
            headline=is_headline, null_value=0.0 if is_headline else None,
            scale="per_period_change" if is_headline else None))
    return MethodOutput(facts=facts, tables={"coefficients": pd.DataFrame(rows)},
                        stats={"durbin_watson": _dw_value(result)})


def linear_regression(task: MethodTask) -> MethodOutput:
    """Ordinary least squares of the measure on the covariate columns (and the group), HC3 standard errors."""
    data = task.data
    columns = list(data.covariates) + ([data.group.column] if data.group else [])
    if not columns:
        raise NotApplicable("linear regression needs at least one column with the role `covariate`")
    frame = task.complete(task.measure.field, *columns)
    design = regression_design(frame, data.group, data.covariates)
    exog = sm.add_constant(design.values.astype(float), has_constant="add")
    result = sm.OLS(frame[task.measure.field].astype(float).values, exog).fit(cov_type="HC3")
    output = _coefficient_output(task, result, ["(intercept)"] + list(design.columns), "F15", "HC3", None)
    if result.df_resid > 1 and result.mse_resid > 0 and result.model.rank == exog.shape[1]:
        output.tables.update(_regression_views(result, design.columns[0], task.limit("confidence_level")))
    return output


def _regression_views(result, term, level):
    """Observation diagnostics and partial effects for the first reported coefficient."""
    x = result.model.exog
    n, p = x.shape
    influence = result.get_influence()
    leverage = influence.hat_matrix_diag
    if np.any(leverage >= 1):
        return {}
    residual = result.resid
    standardized = influence.resid_studentized_internal
    cooks = influence.cooks_distance[0]
    # Belsley, Kuh & Welsch leverage screen (twice mean leverage), Cook's 4/n
    # rule of thumb and the two-sided deleted-residual t reference.
    critical = stats.t.ppf((1 + level) / 2, result.df_resid - 1)
    # Deleted residual t via the full-fit identity, avoiding n OLS refits.
    denom = result.df_resid - standardized**2
    student = standardized * np.sqrt((result.df_resid - 1) / np.where(denom > 0, denom, np.nan))
    observations = pd.DataFrame(dict(
        observation=np.arange(1, n + 1), fitted=result.fittedvalues, residual=residual,
        spread=np.sqrt(np.abs(standardized)), leverage=leverage, studentized=student, cooks_d=cooks,
        limit_low=-critical, limit_high=critical, leverage_limit=2*p/n, threshold=4/n))
    others = np.delete(x, 1, axis=1)
    both = np.column_stack((x[:, 1], result.model.endog))
    partial = both - others @ np.linalg.lstsq(others, both, rcond=None)[0]
    components = pd.DataFrame(dict(term=term, predictor=x[:, 1], residual_x=partial[:, 0],
                                   residual_y=partial[:, 1], partial_residual=residual + result.params[1]*x[:, 1]))
    components["partial_fit"] = result.params[1]*partial[:, 0]
    components["component_fit"] = result.params[1]*x[:, 1]
    components["smooth"] = sm.nonparametric.lowess(components.partial_residual, x[:, 1], return_sorted=False)
    values = np.unique(x[:, 1])
    grid = np.tile(x.mean(axis=0), (len(values), 1))
    grid[:, 1] = values
    prediction = result.get_prediction(grid)
    low, high = prediction.conf_int(alpha=1-level).T
    effect = pd.DataFrame(dict(term=term, predictor=values, adjusted_mean=prediction.predicted_mean,
                               lower=low, upper=high, other_terms="held at sample means"))
    return {"observations": observations, "partial": components, "adjusted": effect}


def time_trend_regression(task: MethodTask) -> MethodOutput:
    """Slope of the measure over time by least squares, with autocorrelation-robust (HAC) standard errors."""
    task, series = _prepared(task)
    keep = ~series.imputed
    t = np.arange(len(series.periods))[keep].astype(float)
    lags = _hac_lags(task, keep.sum())
    adjusted, notes = _adjusted(task, series)
    result = sm.OLS(adjusted[keep], sm.add_constant(t)).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    name = f"one {task.data.time.grain}"
    output = _coefficient_output(task, result, ["(intercept)", name], "F08", f"HAC, {lags} lags", name, over_time=True)
    output.assumptions += notes
    if not keep.all():
        output.assumptions.append(_GAP_NOTE)
    output.facts[0].definition = (f"Average change in {task.measure.told} per {task.data.time.grain} "
                                  f"(least-squares line over time, HAC standard errors with {lags} lags)")
    return output


# ---------------------------------------------------------------- MTH-080

@dataclass
class _Line:
    """A straight line through one stretch of the time axis."""

    first: int                      # position of the stretch on the axis
    last: int
    slope: float
    start: float                    # height of the line at `first`
    cov: np.ndarray                 # of (height at `first`, slope)
    critical: float
    n: int                          # rows, or periods when only the periods are known
    p_value: float

    def at(self, t: np.ndarray) -> np.ndarray:
        return self.start + self.slope * (np.asarray(t, dtype=float) - self.first)

    def half(self, t: np.ndarray) -> np.ndarray:
        """Half-width of the interval of the line's height."""
        design = np.column_stack([np.ones(np.size(t)), np.atleast_1d(np.asarray(t, dtype=float)) - self.first])
        return self.critical * np.sqrt(np.einsum("ij,jk,ik->i", design, self.cov, design))

    @property
    def slope_interval(self) -> tuple[float, float]:
        half = float(self.critical * np.sqrt(self.cov[1, 1]))
        return self.slope - half, self.slope + half


def _line(t: np.ndarray, y: np.ndarray, first: int, last: int, level: float, *, rows: bool,
          weights: np.ndarray | None = None) -> _Line:
    """Rows get standard errors that allow unequal variance (HC1). A handful of periods gets the classical ones."""
    design = sm.add_constant(t.astype(float) - first, has_constant="add")
    model = sm.OLS(y, design) if weights is None else sm.WLS(y, design, weights=weights)
    fit = model.fit(cov_type="HC1", use_t=True) if rows else model.fit()
    return _Line(first, last, float(fit.params[1]), float(fit.params[0]), np.asarray(fit.cov_params()),
                 float(stats.t.ppf((1 + level) / 2, fit.df_resid)), len(y), float(fit.pvalues[1]))


def _span_label(periods: pd.PeriodIndex) -> str:
    return f"{periods[0]} – {periods[-1]}"


def trends_by_stretch(task: MethodTask) -> MethodOutput:
    """One line before the date the question names and one from it on (segmented regression).

    A mean or a share is fitted on its rows, so that a month with many rows counts for more and the interval rests on
    all of them. The same line fitted on the period values gives a second interval: it is the wider one when whole
    periods move more than their rows explain, and it is stated when it leads to another reading.
    """
    switch, time = task.data.switch, task.data.time
    if switch is None:
        raise NotApplicable("the question names no date that divides the time axis")
    task, series = _prepared(task)
    measure, level, grain = task.measure, task.limit("confidence_level"), time.grain
    field, unit = measure.field, measure.unit
    side = np.array(switch.side(series.periods), dtype=object)
    frame = task.complete(time.column, None if measure.outcome_type == "count" else field)
    position = pd.PeriodIndex(frame[time.column], freq=time.freq).asi8 - series.periods[0].ordinal
    counts = np.bincount(position, minlength=len(series.periods))
    by_rows = (measure.outcome_type in ("binary", "continuous") and measure.measure.aggregation in ("mean", "rate")
               and not task.data.dependence)
    values = frame[field].to_numpy(float) * rate_in_percent(measure, task.data.limits)[1] if by_rows else None
    axis = np.arange(len(series.periods))
    if switch.mixed is not None:
        task.exclusions[f"rows in the {grain} that holds the date the question names"] = int(counts[side == None].sum())  # noqa: E711

    table = pd.DataFrame({"period": series.dates, "value": series.observed, "n": counts, "stretch": None,
                          "trend_line": np.nan, "lower": np.nan, "upper": np.nan})
    facts, notes, lines, period_lines = [], [], {}, {}
    for name in ("before", "after"):
        inside = side == name
        seen = inside & ~series.imputed
        first, last = int(axis[inside][0]), int(axis[inside][-1])
        weights = counts[seen].astype(float) if by_rows else None
        by_period = _line(axis[seen], series.observed[seen], first, last, level, rows=False, weights=weights)
        chosen = inside[position] if by_rows else None
        line = _line(position[chosen], values[chosen], first, last, level, rows=True) if by_rows else by_period
        lines[name], period_lines[name] = line, by_period
        low, high = line.slope_interval
        clear = low > 0 or high < 0
        other_low, other_high = by_period.slope_interval
        label = _span_label(series.periods[inside])
        table.loc[inside, "stretch"] = label
        fitted, half = line.at(axis[inside]), line.half(axis[inside])
        table.loc[inside, ["trend_line", "lower", "upper"]] = np.column_stack([fitted, fitted - half, fitted + half])
        first_seen, last_seen = axis[seen][0], axis[seen][-1]
        facts.append(FactDraft(
            key=f"slope.{name}", type="F08",
            definition=(f"Average change in {measure.told} per {grain} from {series.periods[first]} to {series.periods[last]} "
                        f"(straight line through the {'rows' if by_rows else 'period values'} of this stretch only)"),
            number=line.slope, unit=difference_unit(unit), decimals=_slope_decimals(task, (low, high)), n=line.n,
            ci=(low, high), ci_level=level, ci_kind="confidence", direction=sign_word(line.slope) if clear else None,
            params={"p_value": line.p_value, "per": grain, "stretch": name, "stretch_label": label,
                    "first_period": str(series.periods[first]), "last_period": str(series.periods[last]),
                    "asked_stretch": switch.asked in (None, name), "switch": str(switch.first_after),
                    "n_periods": int(seen.sum()), "n_rows": int(counts[inside].sum()),
                    "first_value": float(series.observed[first_seen]), "last_value": float(series.observed[last_seen]),
                    "line_start": float(line.at(first)), "line_end": float(line.at(last)),
                    "standard_errors": "HC1 on rows" if by_rows else "least squares on period values",
                    "period_fit_low": other_low, "period_fit_high": other_high, "rejects_null": bool(clear),
                    "favorable": measure.favorable(line.slope) if clear else None},
            checks={"interval_excludes_zero": bool(clear)}, headline=True, null_value=0.0, scale="per_period_change"))
        if by_rows and clear and other_low <= 0 <= other_high:
            notes.append(f"The trend {'before' if name == 'before' else 'from'} the date is clear only when every row counts as a "
                         f"separate case. With each {grain} as one case its interval includes no change.")
    before, after = lines["before"], lines["after"]
    at = after.first

    def step(sides: dict[str, _Line]) -> tuple[float, float]:
        """(the distance between the two lines at the date, half the width of its interval)."""
        return (float(sides["after"].start - sides["before"].at(at)),
                float(np.hypot(sides["after"].half(at)[0], sides["before"].half(at)[0])))

    (jump, half), (period_jump, period_half) = step(lines), step(period_lines)
    clear = abs(jump) > half
    facts.append(FactDraft(
        key="level_change", type="F09",
        definition=(f"Difference in {measure.told} at {series.periods[at]} between the line from that {grain} on and the earlier line "
                    "carried forward to it"),
        number=jump, unit=difference_unit(unit), decimals=_value_decimals(task, 1), n=before.n + after.n,
        ci=(jump - half, jump + half), ci_level=level, ci_kind="confidence", direction=sign_word(jump) if clear else None,
        params={"at": _label(series.periods[at]), "asked_stretch": switch.asked is None, "level_before": float(before.at(at)), "level_after": after.start,
                "per": grain, "period_fit_low": period_jump - period_half, "period_fit_high": period_jump + period_half,
                "rejects_null": bool(clear), "favorable": measure.favorable(jump) if clear else None},
        checks={"interval_excludes_zero": bool(clear)}, null_value=0.0))
    notes.append(f"The {grain}s before and after the date are compared without a group that kept the earlier state: "
                 "something else that changed at the same time would look the same.")
    if series.cycle and len(series.periods) < task.limit("time_series.min_cycles") * series.cycle:
        notes.append(f"The {grain}s observed are too few to tell a seasonal pattern from a trend.")
    basis = ("Every row counts as an independent case; the standard errors allow unequal variance." if by_rows else
             "The period values are read as independent, with the same scatter around each line.")
    return MethodOutput(facts=facts, tables={"stretch_trends": table}, limitations=notes,
                        assumptions=[f"The trends before and after the date are two separate straight lines. {basis}"])


# ---------------------------------------------------------------- MTH-052

def _strength(component: np.ndarray, remainder: np.ndarray) -> float:
    total = np.var(component + remainder)
    return float(max(0.0, 1 - np.var(remainder) / total)) if total > 0 else 0.0


def stl_decomposition(task: MethodTask) -> MethodOutput:
    task, series = _prepared(task)
    if not series.cycle or len(series.periods) < task.limit("time_series.min_cycles") * series.cycle:
        raise NotApplicable("STL needs at least two seasonal cycles")
    fit = STL(pd.Series(series.filled), period=series.cycle, robust=True).fit()
    trend, seasonal, remainder = fit.trend.values, fit.seasonal.values, fit.resid.values
    slope = float(np.polyfit(np.arange(len(trend)), trend, 1)[0])
    field, grain = task.measure.told, task.data.time.grain
    facts = [
        FactDraft(key="trend_slope", type="F08",
                  definition=f"Average change of the trend component of {field} per {grain} (STL, season removed)",
                  number=slope, unit=difference_unit(task.measure.unit), decimals=_slope_decimals(task), n=len(trend),
                  direction=sign_word(slope), params={"trend_strength": _strength(trend, remainder), "robust": True,
                                                      "period": series.cycle},
                  headline=True, null_value=0.0, scale="per_period_change"),
        FactDraft(key="seasonal_strength", type="F10",
                  definition=f"Seasonal strength of {field} (0 = none, 1 = the season explains all short-term movement; STL)",
                  number=_strength(seasonal, remainder), decimals=2, n=len(trend),
                  params={"period": series.cycle, "threshold": task.limit("time_series.seasonal_strength_min")}),
    ]
    table = pd.DataFrame({"period": series.dates, "observed": series.observed, "trend": trend, "seasonal": seasonal,
                          "remainder": remainder, "imputed": series.imputed})
    positions = np.arange(len(table)) % series.cycle + 1
    cycles = table[["period", "seasonal"]].assign(position=positions.astype(str))
    return MethodOutput(facts=facts, tables={"decomposition": table, "seasonal_cycles": cycles})


# ---------------------------------------------------------------- MTH-063: harmonic regression

@dataclass
class HarmonicFit:
    result: object                  # statsmodels OLS result on the cleaned series
    terms: int                      # Fourier pairs chosen by AICc
    season: float | None
    replaced: np.ndarray            # spikes excluded at refit
    n: int                          # time span, including gaps
    annual_terms: int = 0
    annual: float | None = None

    def design(self, t: np.ndarray) -> np.ndarray:
        columns = [np.ones(len(t)), t.astype(float)]
        for season, terms in ((self.season, self.terms), (self.annual, self.annual_terms)):
            for k in range(1, terms+1):
                angle = 2*np.pi*k*t/season
                if 2*k != season:
                    columns.append(np.sin(angle))
                columns.append(np.cos(angle))
        return np.column_stack(columns)

    def trend(self, t: np.ndarray) -> np.ndarray:
        return self.result.params[0] + self.result.params[1] * t

    def seasonal(self, t: np.ndarray) -> np.ndarray:
        return self.design(t)[:, 2:] @ self.result.params[2:]

    def fitted(self, t: np.ndarray) -> np.ndarray:
        return self.design(t) @ self.result.params


def _fences(residual: np.ndarray, multiplier: float) -> tuple[float, float]:
    q1, q3 = np.percentile(residual, [25, 75])
    return q1 - multiplier * (q3 - q1), q3 + multiplier * (q3 - q1)


def harmonic_fit(values: np.ndarray, season: float | None, task: MethodTask) -> HarmonicFit:
    """AICc on observed times. Refit on ordinary periods, keeping the original calendar."""
    n = len(values)
    t = np.arange(n)
    annual = task.limit("time_series.daily_year") if task.data.time.grain == "day" else None
    observed = np.isfinite(values)
    def orders(period):
        enough = period and n >= period * task.limit("time_series.min_cycles")
        maximum = min(task.limit("time_series.fourier_terms_max"), int(period//2)) if enough else 0
        return range(maximum+1)

    def best(excluded):
        keep = observed & ~excluded
        best_score, winner = np.inf, None
        for terms, yearly in product(orders(season), orders(annual)):
            fit = HarmonicFit(None, terms, season, excluded, n, yearly, annual)
            design = fit.design(t[keep])
            k = design.shape[1]+1  # include residual variance
            if keep.sum() <= k+1 or np.linalg.matrix_rank(design) < k-1:
                continue
            fit.result = sm.OLS(values[keep], design).fit()
            score = fit.result.aic + 2*k*(k+1)/(keep.sum()-k-1)
            if score < best_score:
                best_score, winner = score, fit
        if winner is None:
            raise NotApplicable("insufficient observed periods for full-rank harmonic regression")
        return winner

    first = best(np.zeros(n, bool))
    residual = values - first.fitted(t)
    # Do not classify floating-point roundoff as extraordinary demand.
    if np.max(np.abs(residual[observed])) <= np.sqrt(np.finfo(float).eps)*np.max(np.abs(values[observed])):
        return first
    low, high = _fences(residual[observed], task.limit("time_series.anomaly_iqr_multiplier"))
    outside = (residual < low) | (residual > high)
    task.exclusions["spikes in harmonic fit (periods)"] = int(outside.sum())
    return best(outside) if outside.any() else first


_GAP_NOTE = ("HAC and Durbin-Watson lags count consecutive retained observations. "
             "Missing or excluded periods compress calendar gaps.")


def _dw_value(result):
    if not np.any(result.resid):
        return None
    value = float(sm.stats.durbin_watson(result.resid))
    if not np.isfinite(value):
        return None
    # A perfect fit can leave only floating-point roundoff in the residuals.
    if np.linalg.norm(result.resid) <= np.finfo(float).eps * result.nobs * np.linalg.norm(result.model.endog):
        return None
    return value


def _dw(task, fit):
    value = _dw_value(fit.result)
    if value is None:
        return None
    lower, upper = task.limit("time_series.durbin_watson_range")
    return {"durbin_watson": value, "durbin_watson_outside": float(not lower <= value <= upper)}


def _hac_lags(task, n):
    rule = task.limit("time_series.hac_maxlags")
    return int(np.floor(rule["factor"] * (n / rule["base"]) ** rule["exponent"]))


def _adjusted(task, series):
    # Spikes omitted while estimating seasonality remain in the adjusted series.
    fit = harmonic_fit(series.observed, series.season, replace(task, exclusions=task.exclusions.copy()))
    season = fit.seasonal(np.arange(fit.n))
    keep = ~series.imputed & ~fit.replaced
    strength = _strength(season[keep], fit.result.resid)
    if strength >= task.limit("time_series.seasonal_strength_min"):
        return series.observed - season, ["Trend tests use observations minus the fitted seasonal component."]
    return series.observed, []


def harmonic_decomposition(task: MethodTask) -> MethodOutput:
    task, series = _prepared(task)
    level = task.limit("confidence_level")
    fit = harmonic_fit(series.observed, series.season, task)
    t = np.arange(fit.n)
    trend, seasonal = fit.trend(t), fit.seasonal(t)
    remainder = series.observed - trend - seasonal
    slope = float(fit.result.params[1])
    robust = fit.result.get_robustcov_results(cov_type="HAC", maxlags=_hac_lags(task, fit.result.nobs),
                                              use_correction=True, use_t=True)
    low, high = robust.conf_int(alpha=1-level)[1]
    field, unit, grain = task.measure.told, task.measure.unit, task.data.time.grain
    strength = _strength(seasonal[~series.imputed & ~fit.replaced], fit.result.resid)
    facts = [FactDraft(
        key="trend_slope", type="F08",
        definition=f"Average change in {field} per {grain} once the seasonal pattern is removed (linear trend of a harmonic regression)",
        number=slope, unit=difference_unit(unit), decimals=_slope_decimals(task, (low, high)), n=int(fit.result.nobs),
        ci=(low, high), ci_level=level, ci_kind="confidence", direction=sign_word(slope),
        params={"per_cycle": slope * series.season if series.season else None, "fourier_terms": fit.terms,
                "annual_terms": fit.annual_terms, "df_resid": fit.result.df_resid, "standard_errors": "HAC", "excluded_spikes": int(fit.replaced.sum()), "favorable": task.measure.favorable(slope)},
        checks={"interval_excludes_zero": bool(low > 0 or high < 0)},
        headline=True, null_value=0.0, scale="per_period_change")]
    facts.append(FactDraft(
        key="seasonal_strength", type="F10",
        definition=f"Seasonal strength of {field} (0 = none, 1 = the season explains all short-term movement)",
        number=strength, decimals=2, n=int(fit.result.nobs),
        params={"fourier_terms": fit.terms, "seasonal_pattern_found": fit.terms + fit.annual_terms > 0,
                "threshold": task.limit("time_series.seasonal_strength_min")}))
    profile = pd.DataFrame(columns=["period", "position", "seasonal"])
    if fit.terms or fit.annual_terms:
        cycle = round(fit.annual) if fit.annual_terms else series.cycle
        last = t[-cycle:]
        shape = fit.seasonal(last)
        peak, trough = int(shape.argmax()), int(shape.argmin())
        facts.append(FactDraft(
            key="seasonal_amplitude", type="F10",
            definition=f"Size of the seasonal swing of {field}: half the gap between the seasonal high and low",
            number=float((shape.max() - shape.min()) / 2), unit=difference_unit(unit), decimals=_value_decimals(task), n=int(fit.result.nobs),
            params={"peak_period": _label(series.periods[last[peak]]), "trough_period": _label(series.periods[last[trough]]),
                    "periods_per_cycle": fit.annual if fit.annual_terms else series.season}))
        profile = pd.DataFrame({"period": series.dates[last], "position": np.arange(cycle), "seasonal": shape})
    table = pd.DataFrame({"period": series.dates, "observed": series.observed, "trend": trend, "seasonal": seasonal,
                          "remainder": remainder, "imputed": series.imputed, "replaced": fit.replaced})
    notes = _replaced_note(fit, series)
    diagnostics = _dw(task, fit) or {"durbin_watson": None, "durbin_watson_outside": None}
    facts[0].params.update(diagnostics, spike_dates=[_label(p) for p in series.periods[fit.replaced]])
    return MethodOutput(facts=facts, tables={"decomposition": table, "seasonal_profile": profile},
                        stats=diagnostics, assumptions=notes)


def _replaced_note(fit: HarmonicFit, series: Series) -> list[str]:
    notes = ["Harmonic regression assumes a linear trend and fixed seasonality. Prediction intervals assume "
             "independent errors and no future spikes. Trend confidence intervals use HAC errors."]
    if fit.replaced.any():
        notes.append("Flagged spikes were excluded from trend and season estimates.")
    if fit.replaced.any() or series.imputed.any():
        notes.append(_GAP_NOTE)
    return notes


def _forecast_frame(fit: HarmonicFit, steps: int, levels: list[float]) -> pd.DataFrame:
    future = np.arange(fit.n, fit.n + steps)
    prediction = fit.result.get_prediction(fit.design(future))
    frame = pd.DataFrame({"forecast": prediction.predicted_mean})
    for level in levels:
        bounds = prediction.conf_int(obs=True, alpha=1 - level)
        frame[f"lower_{round(100 * level)}"], frame[f"upper_{round(100 * level)}"] = bounds[:, 0], bounds[:, 1]
    return frame


def _horizon(task: MethodTask) -> int:
    time = task.data.time
    return time.horizon or task.limit("time_series.default_horizon")[time.grain]


def harmonic_forecast(task: MethodTask) -> MethodOutput:
    task, series = _prepared(task)
    measure = task.measure
    levels = task.limit("time_series.prediction_levels")
    wide = max(levels)
    steps = _horizon(task)
    fit = harmonic_fit(series.observed, series.season, task)
    frame = _forecast_frame(fit, steps, levels)
    future = task.data.time.future(steps)
    field, unit, dec, grain = measure.told, measure.unit, _value_decimals(task), task.data.time.grain
    lo, hi = f"lower_{round(100 * wide)}", f"upper_{round(100 * wide)}"
    facts = []
    for i, period in enumerate(future):
        row = frame.iloc[i]
        facts.append(FactDraft(
            key=f"forecast.{_label(period)}", type="F01", definition=f"Forecast of {field} for the {grain} starting {_label(period)}",
            number=float(row["forecast"]), unit=unit, decimals=dec, n=int(fit.result.nobs), ci=(float(row[lo]), float(row[hi])),
            ci_level=wide, ci_kind="prediction",
            params={"step": i + 1, **{name: float(row[name]) for name in frame.columns if name not in ("forecast", lo, hi)}}))
    # Interval of the total: parameter uncertainty of the summed mean plus independent period noise.
    design = fit.design(np.arange(fit.n, fit.n + steps))
    total = float(frame["forecast"].sum())
    ones = design.sum(axis=0)
    spread = np.sqrt(ones @ fit.result.cov_params() @ ones + steps * fit.result.scale)
    half = stats.t.ppf(0.5 + wide / 2, fit.result.df_resid) * spread
    peak = int(frame["forecast"].values.argmax())
    span = f"{_label(future[0])} to {_label(future[-1])}"
    facts += [
        FactDraft(key="total", type="F01", definition=f"Forecast total of {field} over the {steps} {grain}s from {span}",
                  number=total, unit=unit, decimals=dec, n=int(fit.result.nobs), ci=(total - half, total + half), ci_level=wide,
                  ci_kind="prediction", aggregation="sum", params={"periods": steps, "grain": grain}),
        FactDraft(key="mean", type="F01", definition=f"Forecast of {field} per {grain}, averaged over the {steps} {grain}s from {span}",
                  number=total / steps, unit=unit, decimals=dec, n=int(fit.result.nobs),
                  ci=((total - half) / steps, (total + half) / steps), ci_level=wide, ci_kind="prediction",
                  aggregation="mean", params={"periods": steps, "grain": grain}),
        FactDraft(key="peak", type="F06", definition=f"Highest forecast of {field} in a single {grain} between {span}",
                  number=float(frame["forecast"].iloc[peak]), unit=unit, decimals=dec, n=int(fit.result.nobs),
                  params={"period": _label(future[peak])}),
    ]
    if not measure.additive:
        facts = [fact for fact in facts if fact.key != "total"]        # shares, means and medians of periods do not add up
    history = pd.DataFrame({"period": series.dates, "kind": "history", "actual": series.observed})
    ahead = frame.assign(period=future.to_timestamp(how="start"), kind="forecast", actual=np.nan)
    table = pd.concat([history, ahead], ignore_index=True)[
        ["period", "kind", "actual", "forecast"] + [c for c in frame.columns if c != "forecast"]]
    cycles, min_cycles = task.data.time.season_cycles, task.limit("time_series.min_cycles")
    label = "History long enough for the seasonal pattern"
    detail = f"{fit.n} {grain}s of history = {cycles:.1f} seasonal cycles (at least {min_cycles} are needed)."
    check = passed("history_length", label, detail) if cycles >= min_cycles else attention("history_length", label, detail)
    notes = _replaced_note(fit, series)
    diagnostics = _dw(task, fit) or {"durbin_watson": None, "durbin_watson_outside": None}
    for fact in facts:
        if fact.key == ("total" if measure.additive else "mean"):
            fact.params.update(diagnostics, spike_dates=[_label(p) for p in series.periods[fit.replaced]])
        fact.params.update(df_resid=fit.result.df_resid, fourier_terms=fit.terms, annual_terms=fit.annual_terms)
    return MethodOutput(facts=facts, tables={"forecast": table},
                        stats=diagnostics,
                        trust_checks=[check], assumptions=notes)


# ---------------------------------------------------------------- MTH-057

def _expected(series: Series, task: MethodTask) -> tuple[np.ndarray, str]:
    """Trend plus season per period, from the harmonic regression.

    Doc 18 MTH-057 names the STL remainder. Measured with the engine on 200 simulated monthly series
    (6 cycles, one planted spike, fences at 3 x IQR): the remainder of statsmodels' robust STL gave 6.4
    false alarms per series (1.7 without `robust`), the harmonic remainder 0.005, because STL fits part
    of the noise and so narrows the fences. Both found the spike every time."""
    fit = harmonic_fit(series.observed, series.season, task)
    return fit.fitted(np.arange(fit.n)), "harmonic regression"


def anomalies(task: MethodTask) -> MethodOutput:
    """Periods whose value lies outside the fences of the remainder after trend and season are removed."""
    task, series = _prepared(task)
    expected, how = _expected(series, task)
    multiplier = task.limit("time_series.anomaly_iqr_multiplier")
    remainder = series.filled - expected
    low, high = _fences(remainder[~series.imputed], multiplier)
    flagged = ((remainder < low) | (remainder > high)) & ~series.imputed
    field, unit, dec = task.measure.told, task.measure.unit, _value_decimals(task)
    labels = [_label(p) for p in series.periods[flagged]]
    facts = [FactDraft(
        key="count", type="F11",
        definition=(f"Number of periods in which {field} lies outside its expected range "
                    f"(trend and season removed by {how}; fences at {multiplier:g} x the interquartile range)"),
        number=float(flagged.sum()), decimals=0, n=int((~series.imputed).sum()), params={"periods": labels})]
    for i in np.flatnonzero(flagged):
        label = _label(series.periods[i])
        facts.append(FactDraft(
            key=f"anomaly.{label}", type="F11", definition=f"{field} in the period starting {label}, outside its expected range",
            number=float(series.observed[i]), unit=unit, decimals=dec,
            direction="higher" if remainder[i] > 0 else "lower",
            params={"expected": float(expected[i]), "expected_low": float(expected[i] + low),
                    "expected_high": float(expected[i] + high), "ratio_to_expected": float(series.observed[i] / expected[i])}))
    table = pd.DataFrame({"period": series.dates, "value": series.observed, "expected": expected,
                          "lower": expected + low, "upper": expected + high, "is_anomaly": flagged})
    scores = pd.DataFrame({"residual": remainder[~series.imputed], "lower_fence": low, "upper_fence": high})
    return MethodOutput(facts=facts, tables={"anomaly_band": table, "anomaly_scores": scores})


# ---------------------------------------------------------------- MTH-056

def mean_shifts(values: np.ndarray, task: MethodTask) -> list[int]:
    """Positions where the mean level changes (index of the first point of each new segment), by binary
    segmentation: a split is kept when it lowers the squared error by more than the penalty."""
    rules = task.data.limits.group("time_series.change_point")
    min_segment, n = rules["min_segment"], len(values)
    noise = 1.4826 * np.median(np.abs(np.diff(values) - np.median(np.diff(values)))) / np.sqrt(2)
    if n < 2 * min_segment:
        return []
    penalty = rules["penalty_factor"] * noise**2 * np.log(n)

    def best_split(start: int, end: int) -> tuple[float, int] | None:
        part = values[start:end]
        if len(part) < 2 * min_segment:
            return None
        # Between-segment sum of squares from centered prefix sums.
        k = np.arange(min_segment, len(part)-min_segment+1)
        left = (part-part.mean()).cumsum()[k-1]
        gains = left**2 * len(part) / (k*(len(part)-k))
        best = int(gains.argmax())
        return float(gains[best]), start+int(k[best])

    breaks: list[int] = []
    segments = [(0, n)]
    while len(breaks) < rules["max_changes"]:
        candidates = [(split, seg) for seg in segments if (split := best_split(*seg)) is not None]
        if not candidates:
            break
        (gain, position), segment = max(candidates, key=lambda c: c[0][0])
        if gain <= penalty:
            break
        breaks.append(position)
        segments.remove(segment)
        segments += [(segment[0], position), (position, segment[1])]
    return sorted(breaks)


def _change_output(task: MethodTask, labels: list[str], values: np.ndarray, level_of: np.ndarray, what: str,
                   unit_word: str, breaks: list[int] | None = None) -> MethodOutput:
    """`values` is searched for shifts; `level_of` (the same series before any detrending) gives the levels reported."""
    if breaks is None:
        breaks = mean_shifts(values, task)
    bounds = [0] + breaks + [len(values)]
    unit, dec = difference_unit(task.measure.unit), _value_decimals(task, 1)
    rows, segment_mean = [], np.empty(len(values))
    for i, (start, end) in enumerate(zip(bounds[:-1], bounds[1:])):
        segment_mean[start:end] = values[start:end].mean()
        rows.append({"segment": i + 1, "first": labels[start], "last": labels[end - 1], "n": end - start,
                     "mean": float(level_of[start:end].mean())})
    facts = [FactDraft(
        key="count", type="F09", definition=f"Number of points where the level of {what} changes",
        number=float(len(breaks)), decimals=0, n=len(values), params={"at": [labels[b] for b in breaks]})]
    for i, position in enumerate(breaks):
        shift = float(values[position:bounds[i + 2]].mean() - values[bounds[i]:position].mean())
        facts.append(FactDraft(
            key=f"shift.{labels[position]}", type="F09",
            definition=f"Change in the level of {what} from {unit_word} {labels[position]} on, against the stretch before it",
            number=shift, unit=unit, decimals=dec, n=len(values), direction=sign_word(shift),
            params={"at": labels[position], "level_before": rows[i]["mean"], "level_after": rows[i + 1]["mean"],
                    "favorable": task.measure.favorable(shift)}))
    series_table = pd.DataFrame({"position": np.arange(len(values)), "label": labels, "value": values,
                                 "segment_mean": segment_mean})
    tables = {"segments": pd.DataFrame(rows), "series": series_table}
    # Brown-Durbin-Evans recursive-residual CUSUM for a constant mean.
    # statsmodels supplies the significance boundaries for the configured level.
    if len(values) > 2 and np.ptp(values):
        from statsmodels.stats.diagnostic import recursive_olsresiduals
        fit = sm.OLS(values, np.ones(len(values))).fit()
        *_, cusum, bounds = recursive_olsresiduals(fit, alpha=task.limit("confidence_level"))
        if np.isfinite(cusum).all():
            tables["cusum"] = pd.DataFrame({"position": series_table.position.iloc[1:].values,
                                             "cusum": cusum[1:], "lower": bounds[0], "upper": bounds[1]})
    return MethodOutput(facts=facts, tables=tables)


def change_points(task: MethodTask) -> MethodOutput:
    """Level shifts in the subgroup means of a process (in subgroup order), or in the raw series over time."""
    data, field = task.data, task.measure.field
    if data.subgroup is not None:
        # Keep floating-point summation order stable before accumulating recursive residuals.
        rows = task.complete(data.subgroup, field).sort_values([data.subgroup, field])
        measure, factor = rate_in_percent(task.measure, data.limits)
        task = replace(task, measure=measure)
        means = rows.groupby(data.subgroup, sort=True)[field].mean() * factor
        return _change_output(task, [str(label) for label in means.index], means.values.astype(float),
                              means.values.astype(float), f"the subgroup means of {field}", "subgroup")
    task, series = _prepared(task)
    return _change_output(task, [_label(p) for p in series.periods], series.filled, series.filled, task.measure.told, "the period starting")


def trend_and_step(values, task):
    """Compare a line with a common slope plus a level jump at each admissible break.

    Project both the outcome and the candidate step off the same linear trend.
    Cumulative sums give all partial sums of squares in one pass.
    """
    rules = task.data.limits.group("time_series.change_point")
    n, minimum = len(values), rules["min_segment"]
    t = np.arange(n, dtype=float)
    t -= t.mean()
    slope = (values @ t) / (t @ t)
    residual = values - values.mean() - slope*t
    k = np.arange(minimum, n-minimum+1)
    if len(k):
        weights = k*(n-k)
        norm = weights/n - (weights/2)**2/(t@t)
        gains = residual.cumsum()[k-1]**2/norm
        best = int(np.argmax(gains))
        # n log(RSS_line / RSS_split) > factor log(n), rearranged to avoid
        # division by zero for a perfect split. The split fits its own variance.
        penalty = -(residual @ residual) * np.expm1(-rules["penalty_factor"] * np.log(n) / n)
        if gains[best] > max(penalty, np.finfo(float).eps*(values@values)):
            pos = int(k[best])
            design = np.column_stack((np.ones(n), t, np.arange(n)>=pos))
            slope = np.linalg.lstsq(design, values, rcond=None)[0][1]
            return slope, [pos], values-slope*t
    return slope, [], values-slope*t


def change_points_detrended(task: MethodTask) -> MethodOutput:
    task, series = _prepared(task)
    adjusted, notes = _adjusted(task, series)
    values = pd.Series(adjusted).interpolate(limit_direction="both").to_numpy()
    slope, breaks, levels = trend_and_step(values, task)
    output = _change_output(task, [_label(p) for p in series.periods], levels, levels,
                            f"{task.measure.told} around its trend", "the period starting", breaks)
    output.facts[0].params.update(detrended_by="joint linear trend and step", slope=slope)
    output.assumptions += notes + ["The change model estimates a common trend and the strongest level break."]
    return output


# ---------------------------------------------------------------- MTH-059, MTH-066

def _baselines(values: np.ndarray, steps: int, cycle: int | None) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Baseline point forecasts and the standard deviation of each step's error (doc 05 section 4.2)."""
    h = np.arange(1, steps + 1)
    out = {"naive": (np.full(steps, values[-1]), np.std(np.diff(values), ddof=1) * np.sqrt(h))}
    if cycle and len(values) > cycle:
        seasonal = np.array([values[len(values) - cycle + (i % cycle)] for i in range(steps)])
        sigma = np.std(values[cycle:] - values[:-cycle], ddof=1) if len(values) > cycle+1 else np.nan
        out["seasonal_naive"] = (seasonal, sigma * np.sqrt((h - 1) // cycle + 1))
    return out


def baseline_forecast(task: MethodTask) -> MethodOutput:
    task, series = _prepared(task)
    steps = _horizon(task)
    levels = task.limit("time_series.prediction_levels")
    future = task.data.time.future(steps).to_timestamp(how="start")
    field, unit, grain = task.measure.told, task.measure.unit, task.data.time.grain
    total = "total" if task.measure.additive else "mean"    # shares, means and medians of periods do not add up
    rows, facts = [], []
    for name, (point, sigma) in _baselines(series.filled, steps, series.cycle).items():
        frame = pd.DataFrame({"period": future, "method": name, "forecast": point})
        for level in levels:
            z = stats.norm.ppf(0.5 + level / 2)
            frame[f"lower_{round(100 * level)}"], frame[f"upper_{round(100 * level)}"] = point - z * sigma, point + z * sigma
        rows.append(frame)
        words = {"naive": "every period repeats the last observed value",
                 "seasonal_naive": "every period repeats the value one seasonal cycle earlier"}[name]
        facts.append(FactDraft(
            key=f"{total}.{name}", type="F01",
            definition=f"Baseline forecast {total} of {field} over the next {steps} {grain}s ({words})",
            number=float(point.sum() if task.measure.additive else point.mean()), unit=unit, decimals=_value_decimals(task),
            n=len(series.periods), aggregation="sum" if task.measure.additive else "mean", params={"baseline": name, "periods": steps, "grain": grain}))
    return MethodOutput(facts=facts, tables={"baseline_forecast": pd.concat(rows, ignore_index=True)})


def _rolling_origin(task: MethodTask, series: Series, steps: int, holdout: pd.DataFrame,
                    output: MethodOutput) -> None:
    """Refit on expanding prefixes. Dates in the window table are half-open."""
    # Five recent disjoint test windows as in draw/_samples_items.py CH-1070.
    # Retain the holdout policy (more training history than test periods).
    n = len(series.periods)
    windows, scores = [], []
    for origin in reversed(range(n - steps, steps, -steps)[:5]):
        test = series.observed[origin:origin + steps]
        if not np.isfinite(test).any():
            continue
        if origin == n - steps:
            point = holdout["forecast"].to_numpy()
        else:
            try:
                fit = harmonic_fit(series.observed[:origin], series.season, replace(task, exclusions={}))
            except NotApplicable:
                continue
            point = fit.fitted(np.arange(origin, origin + steps))
        fold = len(scores) + 1
        start = series.periods[origin].start_time
        end = (series.periods[origin] + steps).start_time
        windows.extend([(fold, series.periods[0].start_time, start, "Train"), (fold, start, end, "Test")])
        scores.append(pd.DataFrame({"fold": fold, "horizon": np.arange(1, steps+1),
                                    "actual": test, "forecast": point, "absolute_error": np.abs(test-point)}))
    if len(scores) < 2:
        return
    splits = pd.DataFrame(windows, columns=["fold", "start", "end", "window"])
    splits["fold"] = pd.Categorical(splits["fold"], ordered=True)
    errors = pd.concat(scores, ignore_index=True)
    output.tables.update(cv_windows=splits, cv_predictions=errors)
    by_fold = errors.groupby("fold").absolute_error.agg(["mean", "count"])
    by_horizon = errors.groupby("horizon").absolute_error.agg(["mean", "count"])
    output.facts.append(FactDraft(
        key="cv_mae", type="F01", number=errors.absolute_error.mean(), n=errors.absolute_error.count(),
        unit=difference_unit(task.measure.unit), decimals=_value_decimals(task, 2),
        definition=f"Mean absolute error of the forecast for {task.measure.told} across {len(scores)} expanding windows",
        params={"folds": len(scores), "horizon": steps, "step": steps,
                "fold_mae": by_fold["mean"].to_dict(), "fold_n": by_fold["count"].to_dict(),
                "horizon_mae": by_horizon["mean"].to_dict(), "horizon_n": by_horizon["count"].to_dict()}))


def forecast_accuracy(task: MethodTask) -> MethodOutput:
    """Hold out the last periods, forecast them from the rest, and compare the error with the baselines'."""
    task, series = _prepared(task)
    steps = _horizon(task)
    wide = max(task.limit("time_series.prediction_levels"))
    if len(series.periods) <= task.limit("time_series.holdout_span_factor") * steps:
        raise NotApplicable(f"too short to hold out {steps} periods: {len(series.periods)} periods of history")
    train, actual = series.observed[:-steps], series.observed[-steps:]
    task.exclusions["unobserved hold-out periods"] = int(np.isnan(actual).sum())
    if not np.isfinite(actual).any():
        raise NotApplicable("no observed hold-out values")
    fit = harmonic_fit(train, series.season, task)
    frame = _forecast_frame(fit, steps, [wide])
    lo, hi = f"lower_{round(100 * wide)}", f"upper_{round(100 * wide)}"
    train = pd.Series(train).interpolate(limit_direction="both").to_numpy()
    forecasts = {"model": frame["forecast"].values, **{name: point for name, (point, _) in _baselines(train, steps, series.cycle).items()}}
    seen = ~np.isnan(actual)
    cycle = series.cycle
    scale = np.mean(np.abs(train[cycle:] - train[:-cycle])) if cycle and len(train) > cycle else np.mean(np.abs(np.diff(train)))
    rows = []
    for name, point in forecasts.items():
        error = actual[seen] - point[seen]
        rows.append({"method": name, "mae": float(np.abs(error).mean()), "mase": float(np.abs(error).mean() / scale) if scale else np.nan,
                     "wape_pct": float(100 * np.abs(error).sum() / np.abs(actual[seen]).sum()) if actual[seen].any() else np.nan, "bias": float(error.mean())})
    accuracy = pd.DataFrame(rows)
    mae = accuracy.set_index("method")["mae"]
    baseline_name = mae.drop("model").idxmin()
    improvement = 100 * (1 - mae["model"] / mae[baseline_name]) if mae[baseline_name] else np.nan
    inside = (actual[seen] >= frame[lo].values[seen]) & (actual[seen] <= frame[hi].values[seen])
    coverage = 100 * float(inside.mean())
    field, unit, grain = task.measure.told, task.measure.unit, task.data.time.grain
    span = f"the last {steps} {grain}s, {_label(series.periods[-steps])} to {_label(series.periods[-1])}"
    names = {"model": "the forecast model", "naive": "the naive baseline (repeat the last value)",
             "seasonal_naive": "the seasonal naive baseline (repeat the value one cycle earlier)"}
    facts = [FactDraft(
        key=f"mae.{row['method']}", type="F01",
        definition=f"Mean absolute error of {names[row['method']]} for {field} on held-out periods ({span})",
        number=row["mae"], unit=difference_unit(unit), decimals=_value_decimals(task, 2), n=int(seen.sum()),
        params={"model": row["method"], "mase": row["mase"], "wape_pct": row["wape_pct"], "bias": row["bias"], "evaluation_set": "hold-out", "mase_baseline": "seasonal_naive" if "seasonal_naive" in forecasts else "naive"})
        for row in rows]
    pct = task.limit("display.decimals")["percent"]
    facts += [
        FactDraft(key="improvement", type="F03",
                  definition=f"How much smaller the model's mean absolute error is than the best baseline's ({baseline_name.replace('_', ' ')}) on {span}",
                  number=float(improvement), unit="%", decimals=pct, n=int(seen.sum()),
                  direction="lower" if improvement > 0 else "higher", params={"best_baseline": baseline_name}),
        FactDraft(key="coverage", type="F04",
                  definition=f"Share of the held-out periods ({span}) whose actual value fell inside the {round(100 * wide)} % prediction interval",
                  number=coverage, unit="%", decimals=pct, n=int(seen.sum()), params={"nominal_pct": 100 * wide}),
    ]
    holdout = pd.DataFrame({"period": series.dates[-steps:], "actual": actual, "forecast": frame["forecast"].values,
                            "lower": frame[lo].values, "upper": frame[hi].values,
                            **{name: point for name, point in forecasts.items() if name != "model"},
                            "error": actual - frame["forecast"].values})
    if "seasonal_naive" not in holdout:
        holdout.insert(6, "seasonal_naive", np.nan)
    beats = bool((mae["model"] < mae.drop("model")).all())
    label = "Forecast beats the naive baselines on held-out periods"
    detail = "; ".join(f"{row['method'].replace('_', ' ')} {row['mae']:.1f}" for row in rows)
    detail = f"Mean absolute error on {span}: {detail}. {coverage:.0f} % of actual values fell inside the {round(100 * wide)} % interval."
    detail += f" Best baseline is {names[baseline_name]}."
    notes = ["Baselines and MASE interpolate training gaps only. The model omits gaps and flagged spikes."]
    horizons = pd.concat([pd.DataFrame({"horizon": np.arange(1, steps+1)[seen], "method": name,
                                        "absolute_error": np.abs(actual[seen] - point[seen])})
                          for name, point in forecasts.items()], ignore_index=True)
    output = MethodOutput(facts=facts, tables={"holdout": holdout, "accuracy": accuracy,
                                              "horizon_errors": horizons}, assumptions=notes,
                          trust_checks=[passed("forecast_accuracy", label, detail) if beats else attention("forecast_accuracy", label, detail)])
    _rolling_origin(task, series, steps, holdout, output)
    output.verdict = ("agree" if beats else "disagree",
                      "the model's hold-out error is below every baseline's" if beats else "a baseline forecasts the held-out periods at least as well")
    return output


# ---------------------------------------------------------------- MTH-212

def _expanding_slope(time, x, y, initial, level):
    """OLS with intercept and pointwise t intervals. Update centered sums once per observation."""
    if np.ptp(x[:initial]) == 0:
        raise SpecError("The initial window needs variation in the predictor")
    mean_x = mean_y = xx = xy = yy = 0.
    moments = []
    for n, (a, b) in enumerate(zip(x, y), 1):
        dx, dy = a - mean_x, b - mean_y
        mean_x += dx / n
        mean_y += dy / n
        xx += dx * (a - mean_x)
        xy += dx * (b - mean_y)
        yy += dy * (b - mean_y)
        if n >= initial:
            moments.append((xx, xy, yy))
    sxx, sxy, syy = np.array(moments).T
    slope = sxy / sxx
    df = np.arange(initial, len(x) + 1) - 2
    se = np.sqrt(np.maximum(syy - slope * sxy, 0) / df / sxx)
    half = stats.t.ppf((1 + level) / 2, df) * se
    return pd.DataFrame(dict(time=time[initial - 1:], slope=slope, lower=slope - half, upper=slope + half))


def _impulse_response(x, y, lags, horizon, level, predictor):
    """Cholesky order is predictor first, outcome second, with one innovation SD as the shock."""
    # Each equation fits a constant and two coefficients per lag. Two independent
    # residuals are necessary for a full-rank bivariate innovation covariance.
    if len(y) - lags - (1 + 2 * lags) < 2:
        raise SpecError("Too few observations for the declared VAR lag order")
    try:
        fit = VAR(np.column_stack([x, y])).fit(lags)
        if (np.linalg.matrix_rank(fit.endog_lagged) < fit.endog_lagged.shape[1]
                or np.linalg.matrix_rank(fit.sigma_u) < 2):
            raise SpecError("The VAR needs independent regressors and nonsingular innovations")
        if not fit.is_stable():
            raise SpecError("Impulse responses require a stable VAR")
        irf = fit.irf(horizon)
        response = irf.orth_irfs[:, 1, 0]
        half = stats.norm.ppf((1 + level) / 2) * irf.stderr(orth=True)[:, 1, 0]
    except SpecError:
        raise
    except (np.linalg.LinAlgError, ValueError) as exc:
        raise SpecError("The VAR could not identify independent shocks") from exc
    if not np.isfinite(half).all():
        raise SpecError("The VAR could not estimate finite impulse intervals")
    return pd.DataFrame(dict(horizon=np.arange(horizon + 1), response=response, lower=response - half,
                             upper=response + half, series=f"{predictor} shock"))


def structural(task: MethodTask) -> MethodOutput:
    """Lag dependence, expanding association and structural responses on one regular time axis."""
    params = task.data.inputs.domain_params
    initial, lags, horizon = params["initial"], params["lags"], params["horizon"]
    level = task.limit("confidence_level")
    fields = {role: names[0] for role, names in task.data.domain_columns.items()}
    data = task.data.frame.sort_values(fields["time"])
    n = len(data)
    if initial >= n:
        raise SpecError("The initial window must leave another period for expansion")
    time = data[fields["time"]].to_numpy()
    if pd.api.types.is_datetime64_any_dtype(time):
        regular = pd.infer_freq(time) is not None
    else:
        steps = np.diff(time.astype(float))
        regular = (steps > 0).all() and np.allclose(steps, steps[0], atol=0)
    if not regular:
        raise SpecError("Structural analysis requires one observation per regular period")
    event = data[fields["event"]].to_numpy()
    if set(event) != {0, 1}:
        raise SpecError("Event flags must include both zero and one")
    x, y = (data[fields[role]].to_numpy(float) for role in ("predictor", "outcome"))
    if np.ptp(y[:-1]) == 0 or np.ptp(y[1:]) == 0:
        raise SpecError("Lag correlation needs variation in both outcome windows")
    lag = pd.DataFrame(dict(previous=y[:-1], current=y[1:]))
    slope = _expanding_slope(time, x, y, initial, level)
    impulse = _impulse_response(x, y, lags, horizon, level, fields["predictor"])
    history = pd.DataFrame(dict(time=time, outcome=y, series=fields["outcome"], flag=event.astype(bool)))
    facts = [
        FactDraft("lag_pairs", "F01", "Correlation with the previous observation",
                  np.corrcoef(y[:-1], y[1:])[0, 1], decimals=3, n=n - 1),
        FactDraft("expanding_slope", "F01", "Final expanding window slope", slope.slope.iat[-1],
                  decimals=3, n=n, ci=(slope.lower.iat[-1], slope.upper.iat[-1]), ci_level=level,
                  ci_kind="confidence", params={"initial": initial, "predictor": fields["predictor"]}),
        FactDraft("impulse_response", "F01", "Immediate response to a predictor shock", impulse.response.iat[0],
                  decimals=3, n=n - lags, ci=(impulse.lower.iat[0], impulse.upper.iat[0]), ci_level=level,
                  ci_kind="confidence", params={"lags": lags, "horizon": horizon, "predictor": fields["predictor"],
                                                 "shock": "Cholesky, predictor first, one innovation SD"}),
        FactDraft("event_history", "F01", "Number of flagged periods", history.flag.sum(),
                  decimals=0, n=n, params={"event": fields["event"]}),
    ]
    return MethodOutput(facts, dict(lag_pairs=lag, expanding_slope=slope, impulse_response=impulse,
                                    event_history=history), stats={"stable_var": True})
