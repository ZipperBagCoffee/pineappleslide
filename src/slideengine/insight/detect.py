"""Stats-only fact detectors: what stands out in the data although the question did not ask for it.

Research doc 17 section 4 (fact types and their detection formulas) and section 5.3 (trivial facts).
Every limit comes from `registry/insight/detectors.yaml` or, where the analysis stage owns it,
from `registry/methods/limits.yaml`. A detector makes ledger facts (origin `stats_only`) and the
table a chart of them would show; it never repeats a fact the analysis already gave.

The data is put into one fixed row order first, so the result does not depend on the order of the rows.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from .. import config
from ..analysis.context import DataContext, MeasureContext, _is_binary
from ..analysis.methods.timeseries import rate_in_percent
from ..specs import Fact, FactValue, SpecError
from ..specs.question import FieldValue
from ..units import column_unit, difference_unit, uncertainty_decimals
from .model import Source, plain
from .rules import InsightRules

CODE = "slideengine.insight.detect"


@dataclass
class Detection:
    facts: list[Fact] = field(default_factory=list)
    sources: list[Source] = field(default_factory=list)
    p_values: dict[str, float] = field(default_factory=dict)      # fact id -> raw p-value of its test
    tests_run: int = 0                                            # every test, whether or not it gave a fact
    skipped: list[str] = field(default_factory=list)


# ---------------------------------------------------------------- small statistics

def mann_kendall_p(values: np.ndarray) -> float:
    """Two-sided p-value of the Mann-Kendall trend test (normal approximation with tie correction)."""
    n = len(values)
    s = float(sum(np.sign(values[j] - values[i]) for i in range(n - 1) for j in range(i + 1, n)))
    _, counts = np.unique(values, return_counts=True)
    variance = (n * (n - 1) * (2 * n + 5) - (counts * (counts - 1) * (2 * counts + 5)).sum()) / 18
    if variance <= 0:
        return 1.0
    return float(2 * stats.norm.sf(abs((s - np.sign(s)) / math.sqrt(variance))))


def best_step(values: np.ndarray, min_segment: int) -> tuple[float, int, int] | None:
    """(squared error, position, number of positions tried) of the best single level shift."""
    n = len(values)
    tried = [(float(((values[:k] - values[:k].mean()) ** 2).sum() + ((values[k:] - values[k:].mean()) ** 2).sum()), k)
             for k in range(min_segment, n - min_segment + 1)]
    if not tried:
        return None
    error, position = min(tried)
    return error, position, len(tried)


def line_or_step(values: np.ndarray, min_segment: int) -> tuple[str, int, int]:
    """Which simple shape describes the series better, a straight line or one level shift (lower BIC wins).
    Returns (shape, position of the shift, number of positions tried)."""
    n, t = len(values), np.arange(len(values), dtype=float)
    slope, intercept = np.polyfit(t, values, 1)
    floor = 1e-12 * max(float((values ** 2).sum()), 1e-300)
    line_error = max(float(((values - (intercept + slope * t)) ** 2).sum()), floor)
    step = best_step(values, min_segment)
    if step is None:
        return "line", 0, 0
    step_error, position, tried = max(step[0], floor), step[1], step[2]
    bic_line = n * math.log(line_error / n) + 2 * math.log(n)
    bic_step = n * math.log(step_error / n) + 3 * math.log(n)
    return ("step" if bic_step < bic_line else "line"), position, tried


def js_divergence(p: np.ndarray, q: np.ndarray) -> float:
    """Jensen-Shannon divergence (base 2) of two share distributions; 0 = the same, 1 = disjoint."""
    p, q = p / p.sum(), q / q.sum()
    m = (p + q) / 2

    def kl(a: np.ndarray, b: np.ndarray) -> float:
        keep = a > 0
        return float((a[keep] * np.log2(a[keep] / b[keep])).sum())

    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


def _label(period: pd.Period) -> str:
    return str(period.start_time.date())


# ---------------------------------------------------------------- the run

class _Run:
    def __init__(self, ctx: DataContext, rules: InsightRules, known: list[Fact]):
        self.ctx, self.values, self.known = ctx, rules.detectors, known
        self.filters = rules.filters
        self.out = Detection()
        self.alpha = self.values.get("significance_level")
        self.level = self.values.get("confidence_level")
        self.dims = self._dimensions()

    # -- shared pieces

    def _dimensions(self) -> list[str]:
        """Category columns a fact may be broken down by: labels with a usable number of levels that no role,
        measure or other column already stands for. A 0/1 column the question did not name is an outcome of the row,
        not a category of rows."""
        ctx = self.ctx
        taken = set(ctx.inputs.column_roles) | {m.field for m in ctx.measures}
        taken.update(ctx.inputs.table_roles.values())
        taken |= {ctx.group.column} if ctx.group else set()
        low, high = self.values.get("dimensions.levels_min"), self.values.get("dimensions.levels_max")
        asked = [b.field for b in ctx.spec.breakdowns]
        names = asked + [c.name for c in ctx.profile.columns
                         if c.type in ("N", "O") and not c.is_identifier and c.name not in taken and c.name not in asked
                         and not _is_binary(ctx.frame[c.name])]
        kept: list[str] = []
        for name in names:
            levels = ctx.frame[name].nunique()
            if not low <= levels <= high:
                if levels < low:
                    self.out.skipped.append(f"{self.filters.rule_id('trivial', 'single_member_group')}: {name} has {levels} level(s)")
                continue
            twin = next((k for k in kept if self._one_to_one(k, name)), None)
            if twin is not None:
                self.out.skipped.append(f"{self.filters.rule_id('trivial', 'dependent_dimension')}: {name} repeats {twin}")
                continue
            kept.append(name)
        return kept

    def _one_to_one(self, a: str, b: str) -> bool:
        frame = self.ctx.frame[[a, b]].dropna()
        pairs = len(frame.drop_duplicates())
        return pairs == frame[a].nunique() == frame[b].nunique()

    def _covered(self, types: tuple[str, ...], measure: str, breakdown: str | None, subspace: list[tuple[str, str]]) -> bool:
        """Did the analysis already give a fact of one of these types for the same measure, breakdown and scope?"""
        scope = sorted(subspace)
        for fact in self.known:
            if fact.type in types and fact.measure == measure and fact.breakdown == breakdown \
                    and sorted((s.field, s.value) for s in fact.subspace) == scope:
                return True
        return False

    def _answers(self, fact_type: str, measure: str, breakdown: str) -> list[str]:
        """The sub-questions a composition fact answers although no method was planned for them: the question names the
        measure and the breakdown, and the sub-question asks for this type of fact."""
        spec = self.ctx.spec
        if breakdown not in {b.field for b in spec.breakdowns} or measure not in {m.field for m in spec.measures}:
            return []
        return [sq.id for sq in spec.sub_questions
                if fact_type in sq.allowed_fact_types and (not sq.measures or measure in sq.measures)]

    def _fact(self, key: str, fact_type: str, definition: str, measure: MeasureContext | str, number: float, *,
              unit: str, decimals: int, n: int | None = None, ci: tuple[float, float] | None = None,
              direction: str | None = None, breakdown: str | None = None,
              subspace: list[tuple[str, str]] | None = None, focus: list[tuple[str, str]] | None = None,
              params: dict[str, Any] | None = None, checks: dict[str, Any] | None = None, detector: str,
              strength: float, impact: float, p_value: float | None = None, aggregation: str | None = None,
              answers: list[str] | None = None) -> Fact:
        field_name = measure if isinstance(measure, str) else measure.field
        stated = {} if isinstance(measure, str) else measure.stated_in(definition)
        interval = ci if ci and all(math.isfinite(v) for v in ci) else None
        value = FactValue(number=float(number), unit=unit, display_decimals=max(0, min(6, int(decimals))), n=n,
                          ci_low=interval[0] if interval else None, ci_high=interval[1] if interval else None,
                          ci_level=self.level if interval else None, ci_kind="confidence" if interval else None)
        fact = Fact(
            id=f"STAT.{key}", type=fact_type, definition=definition, measure=field_name, aggregation=aggregation,
            breakdown=breakdown, subspace=[FieldValue(field=f, value=v) for f, v in subspace or []],
            focus=[FieldValue(field=f, value=v) for f, v in focus or []], value=value, direction=direction,
            params=plain({**stated, **(params or {}), **({"p_value": p_value} if p_value is not None else {}), "detector": detector}),
            method_id=None, code_ref=f"{CODE}:{detector}", answers=answers or [], origin="stats_only",
            scores={"strength": float(min(1.0, max(0.0, strength))), "impact": float(min(1.0, max(0.0, impact)))},
            checks=plain(checks or {}), causal_language_allowed=False,
            limitations=["Found by scanning the data" + ("" if answers else ", not asked by the question")
                         + ": read it as a pointer, not a tested result."])
        self.out.facts.append(fact)
        if p_value is None:
            # Fence and concentration screens have no calibrated null model. They
            # stay descriptive and never enter the p-value family.
            fact.checks["descriptive_only"] = True
            fact.scores["strength"] = 0.0
        else:
            self.out.p_values[fact.id] = float(p_value)
        return fact

    def _source(self, key: str, table: pd.DataFrame, kinds: dict[str, str], facts: list[Fact], form: str = "raw") -> None:
        if facts:
            self.out.sources.append(Source(id=f"STAT.{key}", method_id=None, role="stats_only", tables={"data": table},
                                           links=[], fact_ids=[f.id for f in facts],
                                           answers=sorted({a for f in facts for a in f.answers}), kinds={"data": kinds},
                                           forms={"data": form}))

    @staticmethod
    def _scale_by_effect(facts: list[Fact], effects: dict[str, float], largest: float | None = None) -> None:
        """Facts of one detector about the levels of one column: strength = (1 - p) x effect / largest effect,
        so that the level that moved most leads (engine proposal; doc 17 section 4.2 gives no size term for these types).
        `largest` may come from a level without a fact of its own."""
        if largest is None:
            largest = max(effects.values(), default=0.0) if len(facts) > 1 else 0.0
        if largest <= 0:
            return
        for fact in facts:
            fact.scores = {**fact.scores, "strength": fact.scores["strength"] * effects[fact.id] / largest}

    def _period_series(self, frame: pd.DataFrame, measure: MeasureContext) -> pd.Series:
        """The measure per period (its gap to the reference column when there is one) on the full time axis, a rate in percent."""
        ctx, factor = self.ctx, rate_in_percent(measure, self.ctx.limits)[1]
        if not ctx.reference or measure.outcome_type == "count":
            return ctx.series(measure, frame) * factor
        values = frame[measure.field].astype("float64")
        if ctx.reference:
            reference = frame[ctx.reference].astype("float64")
            values = (values - reference).where(values.notna() & reference.notna())
        grouped = pd.Series(values.values, index=pd.PeriodIndex(frame[ctx.time.column], freq=ctx.time.freq)).groupby(level=0)
        return measure.aggregate(grouped).reindex(ctx.time.periods) * factor

    def _what(self, measure: MeasureContext) -> str:
        """The name of the series, which the checks compare with the column. A definition says the statistic too (`_told`)."""
        return f"{measure.field} minus {self.ctx.reference}" if self.ctx.reference else measure.field

    def _told(self, measure: MeasureContext) -> str:
        return " ".join(filter(None, (measure.order_statistic, self._what(measure))))

    def _scopes(self) -> list[tuple[str | None, str | None, pd.DataFrame]]:
        """(dimension, level, rows): the whole data first, then every level of every dimension."""
        frame = self.ctx.frame
        scopes: list[tuple[str | None, str | None, pd.DataFrame]] = [(None, None, frame)]
        for dim in self.dims:
            labels = frame[dim].astype("string")
            for level in sorted(labels.dropna().unique()):
                scopes.append((dim, str(level), frame[(labels == level).fillna(False).values]))
        return scopes

    # -- F08 trend, F09 change point

    @staticmethod
    def _level_change(series: pd.Series, split: int, additive: bool) -> float | None:
        """How far one level's mean per period moved across the split that all levels share. The changes of the levels of an
        additive measure add up to the change of the whole, so a level with a mean near zero cannot look larger than it is."""
        values = series.fillna(0.0) if additive else series
        before, after = values.iloc[:split].mean(), values.iloc[split:].mean()
        return float(after - before) if math.isfinite(before) and math.isfinite(after) else None

    def _change_shares(self, facts: list[Fact], own: dict[str, float], changes: list[float],
                       whole: pd.Series, split: int) -> None:
        """`change_share`: the level's part of the change of the whole series, positive when the level moved the way the
        whole did and negative when it offset it. Changes that offset each other can leave the whole almost still. Then
        the parts are read against the sum of the absolute changes. `change_share_of` says which of the two it is.
        `missing_share`: the part of the change in rows without a level, which no series of the breakdown shows."""
        net = self._level_change(whole, split, True) or 0.0
        sizes = [abs(change) for change in changes]
        explains = abs(net) >= max(sizes, default=0.0)
        total = abs(net) if explains else sum(sizes)
        if total > 0:
            for fact in facts:
                fact.params["change_share"] = own[fact.id] * (-1 if net < 0 else 1) / total
                fact.params["change_share_of"] = "net_change" if explains else "all_changes"
                fact.params["missing_share"] = abs(net - sum(changes)) / total

    def series_shape(self, measure: MeasureContext) -> None:
        ctx, values = self.ctx, self.values
        if not values.get("series_shape.enabled") or ctx.time is None or measure.outcome_type == "time_to_event":
            return
        min_periods = values.get("series_shape.min_periods")
        min_segment = ctx.limits.get("time_series.change_point.min_segment")
        what, told, unit, grain = self._what(measure), self._told(measure), difference_unit(measure.unit), ctx.time.grain
        rate = measure.is_share
        by_dim: dict[str | None, list[Fact]] = {}
        level_of: dict[str, str | None] = {}   # fact id -> the level its series belongs to
        own_change: dict[str, float] = {}      # fact id -> the change its own shape describes
        split = len(ctx.time.periods) // 2     # where the whole series changed level, or its middle
        series_of: dict[tuple[str | None, str | None], pd.Series] = {}
        for dim, level, rows in self._scopes():
            subspace = [(dim, level)] if dim else []
            if self._covered(("F08", "F09"), measure.field, None, subspace):
                self.out.skipped.append(f"{self.filters.rule_id('duplicates', 'already_in_ledger')}: trend or change point of "
                                        f"{measure.field}{f' where {dim} = {level}' if dim else ''}")
                continue
            series = self._period_series(rows, measure)
            series_of[(dim, level)] = series
            present = series.dropna()
            if len(present) < min_periods or present.nunique() < 2:
                continue
            y, periods = present.values.astype(float), present.index
            shape, position, tried = line_or_step(y, min_segment)
            where = f" where {dim} = {level}" if dim else ""
            key = f"{measure.field}" + (f".{dim}.{level}" if dim else "")
            impact = len(rows) / len(ctx.frame)
            if shape == "step":
                before, after = y[:position], y[position:]
                p_raw = float(stats.ttest_ind(after, before, equal_var=False).pvalue)
                if not math.isfinite(p_raw):
                    continue
                self.out.tests_run += 1
                p_value = min(1.0, p_raw * tried)
                if p_value >= self.alpha:
                    continue
                shift = float(after.mean() - before.mean())
                fact = self._fact(
                    f"shift.{key}", "F09",
                    f"Change in the level of {told} per {grain}{where} from the period starting {_label(periods[position])} on, "
                    "against the periods before it",
                    measure, shift, unit=unit, decimals=measure.decimals + (0 if rate else 1), n=len(y),
                    direction="increase" if shift > 0 else "decrease", subspace=subspace,
                    params={"at": _label(periods[position]), "grain": grain, "level_before": float(before.mean()),
                            "level_after": float(after.mean()), "positions_tried": tried,
                            "test": "Welch t-test at the best split, p multiplied by the number of splits tried",
                            "favorable": measure.favorable(shift), "series": what},
                    detector="series_shape", strength=1 - p_value, impact=impact, p_value=p_value)
                own_change[fact.id] = abs(shift)
                if dim is None:
                    split = int(series.index.get_loc(periods[position]))
            else:
                self.out.tests_run += 1
                p_value = mann_kendall_p(y)
                if p_value >= self.alpha:
                    continue
                t = np.flatnonzero(series.notna().values).astype(float)
                slope, intercept, low, high = stats.theilslopes(y, t, alpha=self.level)
                fact = self._fact(
                    f"trend.{key}", "F08",
                    f"Typical change in {told} per {grain}{where} from {_label(periods[0])} to {_label(periods[-1])} "
                    "(Sen's slope: the median of all pairwise slopes)",
                    measure, float(slope), unit=unit, n=len(y), ci=(float(low), float(high)),
                    decimals=uncertainty_decimals((high - low) / 2, measure.decimals + 1) if rate else measure.decimals + 1,
                    direction="increase" if slope > 0 else "decrease" if slope < 0 else "no_change", subspace=subspace,
                    params={"per": grain, "first_period": _label(periods[0]), "last_period": _label(periods[-1]),
                            "trend_start": float(intercept + slope * t[0]), "trend_end": float(intercept + slope * t[-1]),
                            "test": "Mann-Kendall", "favorable": measure.favorable(float(slope)), "series": what},
                    checks={"interval_excludes_zero": bool(low > 0 or high < 0)},
                    detector="series_shape", strength=1 - p_value, impact=impact, p_value=p_value)
                own_change[fact.id] = abs(float(slope * (t[-1] - t[0])))
            level_of[fact.id] = level
            by_dim.setdefault(dim, []).append(fact)
        for dim in sorted(by_dim, key=lambda d: (d is not None, d or "")):
            facts = by_dim[dim]
            if dim is not None:
                moved = {level: self._level_change(s, split, measure.additive) for (d, level), s in series_of.items() if d == dim}
                signed = {f.id: moved[level_of[f.id]] for f in facts}
                effects = {f.id: own_change[f.id] if signed[f.id] is None else abs(signed[f.id]) for f in facts}
                changes = [change for change in moved.values() if change is not None]
                self._scale_by_effect(facts, effects, max([*map(abs, changes), *effects.values()]))
                if measure.additive:
                    # The whole series counts even when the analysis already described it: rows without a level are only in it.
                    whole = series_of.get((None, None))
                    self._change_shares(facts, signed, changes,
                                        self._period_series(ctx.frame, measure) if whole is None else whole, split)
            if dim is None:
                series = series_of[(None, None)]
                table = pd.DataFrame({"period": series.index.to_timestamp(how="start"), "value": series.values})
                self._source(f"series.{measure.field}", table, {"period": "axis", "value": "measure"}, facts)
            else:
                parts = [pd.DataFrame({"period": s.index.to_timestamp(how="start"), dim: level, "value": s.values})
                         for (d, level), s in series_of.items() if d == dim]
                table = pd.concat(parts, ignore_index=True)
                self._source(f"series.{measure.field}.{dim}", table, {"period": "axis", dim: "series", "value": "measure"}, facts)

    # -- F11 periods outside the fences around a straight trend

    def period_outliers(self, measure: MeasureContext) -> None:
        ctx, values = self.ctx, self.values
        if not values.get("period_outliers.enabled") or ctx.time is None or measure.outcome_type == "time_to_event":
            return
        if ctx.time.season_cycles >= values.get("period_outliers.max_season_cycles"):
            return
        if self._covered(("F11",), measure.field, None, []):
            self.out.skipped.append(f"{self.filters.rule_id('duplicates', 'already_in_ledger')}: unexpected periods of {measure.field}")
            return
        series = self._period_series(ctx.frame, measure)
        present = series.dropna()
        if len(present) < values.get("series_shape.min_periods"):
            return
        t = np.flatnonzero(series.notna().values).astype(float)
        y = present.values.astype(float)
        slope, intercept, _, _ = stats.theilslopes(y, t)
        expected = intercept + slope * t
        remainder = y - expected
        multiplier = ctx.limits.get("time_series.anomaly_iqr_multiplier")
        q1, q3 = np.percentile(remainder, [25, 75])
        low, high = q1 - multiplier * (q3 - q1), q3 + multiplier * (q3 - q1)
        flagged = (remainder < low) | (remainder > high)
        what, facts = self._what(measure), []
        for i in np.flatnonzero(flagged):
            label = _label(present.index[i])
            facts.append(self._fact(
                f"unexpected.{measure.field}.{label}", "F11",
                f"{self._told(measure)} in the period starting {label}, outside its expected range (straight trend, fences at "
                f"{multiplier:g} x the interquartile range of the remainder)",
                measure, float(y[i]), unit=measure.unit, decimals=measure.decimals, n=len(y),
                direction="higher" if remainder[i] > 0 else "lower",
                params={"period": label, "expected": float(expected[i]), "expected_low": float(expected[i] + low),
                        "expected_high": float(expected[i] + high), "series": what},
                detector="period_outliers", strength=1.0, impact=1.0))
        table = pd.DataFrame({"period": present.index.to_timestamp(how="start"), "value": y, "lower": expected + low,
                              "upper": expected + high})
        self._source(f"unexpected.{measure.field}", table,
                     {"period": "axis", "value": "measure", "lower": "lower", "upper": "upper"}, facts)

    # -- F06 order, F07 outstanding first, F04 largest share, F05 concentration, F12 category outlier

    def category_extremes(self, measure: MeasureContext) -> None:
        ctx, values = self.ctx, self.values
        if not values.get("category_extremes.enabled") or not measure.additive or measure.outcome_type != "continuous":
            return
        field_name, pct = measure.field, ctx.limits.get("display.decimals")["percent"]
        for dim in self.dims:
            if self._covered(("F04", "F06"), field_name, dim, []):
                self.out.skipped.append(f"{self.filters.rule_id('duplicates', 'already_in_ledger')}: order and shares of "
                                        f"{field_name} by {dim}")
                continue
            frame = ctx.frame.dropna(subset=[field_name, dim])
            totals = frame.groupby(frame[dim].astype(str), sort=True)[field_name].sum().astype(float)
            if len(totals) < 2 or (totals < 0).any() or totals.sum() <= 0:
                continue
            order = sorted(totals.index, key=lambda name: (-totals[name], name))
            totals = totals[order]
            total, top, k = float(totals.sum()), order[0], len(order)
            shares = 100 * totals / total
            shared = {"breakdown": dim, "focus": [(dim, top)], "aggregation": "sum", "detector": "category_extremes"}
            top_impact = float(totals.iloc[0] / total)
            facts = [
                self._fact(f"rank.{field_name}.{dim}", "F06",
                           f"Order of the values of {dim} by total {field_name}: {top} is first of {k}",
                           measure, float(totals.iloc[0]), unit=measure.unit, decimals=measure.decimals, n=len(frame),
                           params={"rank": 1, "of": k, "order": order, "values": {name: float(totals[name]) for name in order}},
                           strength=0.0, impact=1.0, answers=self._answers("F06", field_name, dim), **shared),
                self._fact(f"share.{field_name}.{dim}", "F04",
                           f"Share of total {field_name} that comes from {dim} = {top}, the largest of {k}",
                           measure, float(shares.iloc[0]), unit="%", decimals=pct, n=len(frame),
                           params={"rank": 1, "of": k, "whole": total, "shares_pct": {name: float(shares[name]) for name in order}},
                           strength=top_impact, impact=1.0, answers=self._answers("F04", field_name, dim), **shared),
            ]
            ratio = float(totals.iloc[0] / totals.iloc[1]) if totals.iloc[1] > 0 else math.inf
            if math.isfinite(ratio) and ratio >= values.get("category_extremes.outstanding_ratio"):
                facts.append(self._fact(
                    f"outstanding.{field_name}.{dim}", "F07",
                    f"Total {field_name} of {dim} = {top}, the first, as a multiple of the second ({order[1]})",
                    measure, ratio, unit="", decimals=ctx.limits.get("display.decimals")["ratio"], n=len(frame),
                    params={"first": top, "second": order[1]}, strength=1 - 1 / ratio, impact=1.0, **shared))
            if top_impact >= values.get("category_extremes.concentration_share"):
                facts.append(self._fact(
                    f"concentration.{field_name}.{dim}", "F05",
                    f"Share of total {field_name} held by the largest of {k} values of {dim} ({top})",
                    measure, float(shares.iloc[0]), unit="%", decimals=pct, n=len(frame),
                    params={"categories": [top], "k": 1, "of": k}, strength=top_impact, impact=1.0,
                    answers=self._answers("F05", field_name, dim), **shared))
            facts += self._category_outliers(measure, dim, totals)
            table = pd.DataFrame({dim: order, "value": totals.values, "share_pct": shares.values})
            self._source(f"categories.{field_name}.{dim}", table, {dim: "axis", "value": "measure", "share_pct": "context"}, facts)

    def _category_outliers(self, measure: MeasureContext, dim: str, totals: pd.Series) -> list[Fact]:
        values = self.values
        if not values.get("category_outliers.enabled") or len(totals) < values.get("category_outliers.levels_min"):
            return []
        multiplier = values.get("category_outliers.iqr_multiplier")
        q1, q3 = np.percentile(totals.values, [25, 75])
        low, high = q1 - multiplier * (q3 - q1), q3 + multiplier * (q3 - q1)
        facts = []
        for name in totals.index:
            if low <= totals[name] <= high:
                continue
            facts.append(self._fact(
                f"outlier.{measure.field}.{dim}.{name}", "F12",
                f"Total {measure.field} where {dim} = {name}, outside the range of the other values of {dim} "
                f"(box-plot fences at {multiplier:g} x the interquartile range)",
                measure, float(totals[name]), unit=measure.unit, decimals=measure.decimals,
                direction="higher" if totals[name] > high else "lower", breakdown=dim, focus=[(dim, str(name))],
                params={"fence_low": float(low), "fence_high": float(high)}, aggregation="sum",
                detector="category_outliers", strength=1.0, impact=1.0))
        return facts

    # -- F16 a category's share rises or falls over time

    def mix_shift(self, measure: MeasureContext) -> None:
        ctx, values = self.ctx, self.values
        if not values.get("mix_shift.enabled") or ctx.time is None or not measure.additive \
                or measure.outcome_type != "continuous":
            return
        field_name, pct = measure.field, ctx.limits.get("display.decimals")["percent"]
        periods_all = ctx.time.periods
        if len(periods_all) < values.get("series_shape.min_periods"):
            return
        half = len(periods_all) // 2
        windows = [(periods_all[0], periods_all[half - 1]), (periods_all[-half], periods_all[-1])]
        # Keep the fact definitions stable across languages. Only the chart labels are localized.
        names = [f"{a}\nto {b}" for a, b in windows]
        labels = [config.phrase(ctx.inputs.language, "deck", "period", start=str(a), end=str(b)).replace(" ", "\n", 1)
                  for a, b in windows]
        for dim in self.dims:
            frame = ctx.frame.dropna(subset=[field_name, dim])
            periods = pd.PeriodIndex(frame[ctx.time.column], freq=ctx.time.freq)
            wide = (pd.DataFrame({"period": periods, "level": frame[dim].astype(str).values,
                                  "value": frame[field_name].astype("float64").values})
                    .groupby(["period", "level"], sort=True)["value"].sum().unstack("level").reindex(periods_all))
            if wide.shape[1] < 2 or (wide.fillna(0) < 0).any().any():
                continue
            complete = wide.dropna(how="any")
            if len(complete) < values.get("series_shape.min_periods"):
                continue
            share_series = complete.div(complete.sum(axis=1), axis=0) * 100
            first = wide.iloc[:half].sum()
            last = wide.iloc[-half:].sum()
            share_first, share_last = 100 * first / first.sum(), 100 * last / last.sum()
            divergence = js_divergence(first.values.astype(float), last.values.astype(float))
            facts = []
            for level in sorted(wide.columns):
                self.out.tests_run += 1
                p_value = mann_kendall_p(share_series[level].values.astype(float))
                if p_value >= self.alpha:
                    continue
                change = float(share_last[level] - share_first[level])
                facts.append(self._fact(
                    f"mix.{field_name}.{dim}.{level}", "F16",
                    f"Change in the share of total {field_name} that comes from {dim} = {level}, between the first "
                    f"{half} periods ({names[0]}) and the last {half} ({names[1]}), in percentage points",
                    measure, change, unit="pp", decimals=pct, n=len(complete),
                    direction="increase" if change > 0 else "decrease" if change < 0 else "no_change",
                    breakdown=dim, focus=[(dim, str(level))], aggregation="sum",
                    params={"share_first_pct": float(share_first[level]), "share_last_pct": float(share_last[level]),
                            "first_window": names[0], "last_window": names[1], "test": "Mann-Kendall on the share per period",
                            "js_divergence": divergence, "js_threshold": values.get("mix_shift.js_divergence")},
                    detector="mix_shift", strength=1 - p_value, impact=1.0,
                    p_value=p_value, answers=self._answers("F16", field_name, dim)))
            self._scale_by_effect(facts, {f.id: abs(f.value.number) for f in facts})
            levels = sorted(wide.columns, key=lambda name: (-float(first[name] + last[name]), name))
            table = pd.DataFrame({
                "window": [labels[0]] * len(levels) + [labels[1]] * len(levels), dim: levels * 2,
                "share_pct": [float(share_first[name]) for name in levels] + [float(share_last[name]) for name in levels]})
            self._source(f"mix.{field_name}.{dim}", table, {"window": "axis", dim: "series", "share_pct": "measure"}, facts,
                         form="share")

    # -- F02 difference between the two compared groups in numeric columns the question did not name

    def group_difference(self) -> None:
        ctx, values = self.ctx, self.values
        if not values.get("group_difference.enabled") or ctx.group is None or len(ctx.group.levels) != 2:
            return
        if ctx.dependence:
            self.out.skipped.append(f"differences between the values of {ctx.group.column}: {ctx.dependence}")
            return                      # the test below needs independent rows, as the methods of the analysis do
        taken = set(ctx.inputs.column_roles) | {m.field for m in ctx.measures}
        base_name, other_name = ctx.group.baseline, ctx.group.others[0]
        groups = ctx.frame[ctx.group.column].astype("string")
        for column in [c.name for c in ctx.profile.columns if c.type == "Q" and c.name not in taken]:
            if self._covered(("F02",), column, ctx.group.column, []):
                continue
            numbers = ctx.frame[column].astype("float64")
            base = numbers[(groups == base_name).fillna(False).values].dropna()
            other = numbers[(groups == other_name).fillna(False).values].dropna()
            if min(len(base), len(other)) < values.get("group_difference.min_group_n"):
                continue
            result = stats.ttest_ind(other, base, equal_var=False)
            interval = result.confidence_interval(self.level)
            diff, p_value = float(other.mean() - base.mean()), float(result.pvalue)
            if not math.isfinite(p_value):
                continue
            self.out.tests_run += 1
            excludes = bool(interval.low > 0 or interval.high < 0)
            decimals = next((d for d in range(7) if ((numbers.dropna().head(200) * 10**d).round()
                                                     - numbers.dropna().head(200) * 10**d).abs().max() < 1e-6), 6)
            unit = column_unit(column, ctx.inputs.labels.get(column, ""))
            fact = self._fact(
                f"difference.{column}.{ctx.group.column}", "F02",
                f"Difference in mean {column} over all rows that have a value (a value of 0 counts as a value), "
                f"{other_name} vs {base_name}",
                column, diff, unit=unit, decimals=decimals + 1, n=len(base) + len(other),
                ci=(float(interval.low), float(interval.high)),
                direction=("increase" if diff > 0 else "decrease") if excludes else "no_change",
                breakdown=ctx.group.column, focus=[(ctx.group.column, other_name)], aggregation="mean",
                params={"baseline": base_name, "mean_baseline": float(base.mean()), "mean_other": float(other.mean()),
                        "n_baseline": len(base), "n_other": len(other), "test": "Welch t-test",
                        "zero_share": float((pd.concat([base, other]) == 0).mean()),
                        "relative_change_pct": float(100 * diff / base.mean()) if base.mean() else None},
                checks={"interval_excludes_zero": excludes},
                detector="group_difference", strength=(1 - p_value) if excludes else 0.0,
                impact=(len(base) + len(other)) / len(ctx.frame), p_value=p_value)
            bounds = [stats.t.interval(self.level, len(g) - 1, g.mean(), stats.sem(g)) for g in (base, other)]
            table = pd.DataFrame({
                ctx.group.column: [base_name, other_name], "mean": [float(base.mean()), float(other.mean())],
                "lower": [float(b[0]) for b in bounds], "upper": [float(b[1]) for b in bounds],
                "n": [len(base), len(other)]})
            self._source(f"difference.{column}.{ctx.group.column}", table,
                         {ctx.group.column: "axis", "mean": "measure", "lower": "lower", "upper": "upper", "n": "context"}, [fact])


def observation_table(ctx: DataContext) -> tuple[pd.DataFrame, dict[str, str]]:
    """Keep the filtered observations behind a summary, with their declared structure."""
    roles = ctx.inputs.table_roles
    missing = set(roles.values()) - set(ctx.frame)
    if missing:
        raise SpecError(f"table_roles names missing columns: {sorted(missing)}")
    if not any(m.field in roles.values() for m in ctx.measures):
        raise SpecError("table_roles must include a measure from the question")
    table = ctx.frame[list(roles.values())].copy()
    kinds = {}
    for role, column in roles.items():
        if role in ("lower", "upper", "reference"):
            kind = role
        elif role in ("level", "level2", "level3"):
            kind = "level"
        elif role in ("tile_x", "tile_y", "grid_row", "grid_column", "stage_order"):
            kind = "context"
        elif role in ("series", "panel", "column") or (role == "y" and "size" in roles):
            kind = "series"
        elif role == "category" and "time" in roles:
            kind = "series"  # Each category is ranked within a time point.
        elif role.rstrip("0123456789") == "value" or role in (
                "size", "estimate", "status", "latitude", "longitude", "y", "width", "count", "weight", "color_value") or (
                role == "x" and pd.api.types.is_numeric_dtype(table[column]) and "size" not in roles):
            kind = "measure"
        else:
            kind = "axis"
        kinds[column] = kind
        if kind in ("measure", "context", "lower", "upper", "reference"):
            if not pd.api.types.is_numeric_dtype(table[column]) or not np.isfinite(table[column]).all():
                raise SpecError(f"table role {role} requires finite numbers in {column}")
    if "stage_order" in roles:
        stage, order = roles["stage"], roles["stage_order"]
        pairs = table[[stage, order]].drop_duplicates()
        if pairs[stage].hasnans or not pairs[stage].is_unique or not pairs[order].is_unique:
            raise SpecError("stage_order must give each stage a distinct position")
        value = roles.get("value")
        measure = next((m for m in ctx.measures if m.field == value), None)
        if measure and measure.measure.aggregation == "count_distinct":
            groups = table.sort_values(order).groupby([order, stage], sort=False, observed=True)[value]
            previous = None
            for _, members in groups:
                current = set(members)
                if previous is not None and not current <= previous:
                    raise SpecError("each stage must be a subset of the preceding stage")
                previous = current
            table = groups.nunique().reset_index()
            table.attrs["stage_counts"] = f"count_distinct({value}) by {stage} in {order} order"
        elif len(table) != len(pairs):
            raise SpecError("repeated stages require a distinct count of members")
    if "lower" in roles and (table[roles["lower"]] > table[roles["upper"]]).any():
        raise SpecError("a lower bound exceeds its upper bound")
    order = [roles[k] for k in ("stage_order", "time", "level", "level2", "level3") if k in roles]
    if order:
        table = table.sort_values(order, kind="stable")
    return table.reset_index(drop=True), kinds


def detect_stats_only(ctx: DataContext, rules: InsightRules, known: list[Fact]) -> Detection:
    """Run every enabled detector on the analysed data. `known` = the facts the analysis already gave."""
    ordered = ctx.frame.sort_values(list(ctx.frame.columns), kind="mergesort", na_position="last").reset_index(drop=True)
    ctx.frame = ordered
    run = _Run(ctx, rules, known)
    for measure in ctx.measures:
        if measure.declared:
            continue        # a pair or a move has its own analysis; its columns are not a series to explore
        per_period, _ = rate_in_percent(measure, ctx.limits)
        run.series_shape(per_period)
        run.period_outliers(per_period)
        run.category_extremes(measure)
        run.mix_shift(measure)
    run.group_difference()
    return run.out
