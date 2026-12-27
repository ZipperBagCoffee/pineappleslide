"""What the data, the question and the person's inputs say, read once at the stage's edge.

The analysis stage gets a typed table, its profile, the question spec and the run
inputs. This module checks that they fit together and turns them into one context:
which column plays which part, what the time axis is, and the variables the method
decision table tests. Anything that does not fit stops here with the reason.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
from scipy.stats import hypergeom

from ..config import read_registry_yaml
from ..specs import DataProfile, Measure, PairedSpec, QuestionSpec, RunInputs, SpecError, SubQuestion
from ..specs.inputs import STUDY_DESIGNS
from ..units import column_unit
from .registry import Limits
from .switch import PeriodSwitch, find_switch

if TYPE_CHECKING:
    from .methods.modeling import _TreeFit

_PERIOD_FREQ = {"day": "D", "week": "W", "month": "M", "quarter": "Q", "year": "Y"}
_COUNTS = ("count", "count_distinct")
# The one value of a period or group that is neither a total nor a mean, as a definition calls it.
_ORDER_STATISTICS = {"median": "median", "min": "lowest", "max": "highest"}
FAMILY_KEY = "pairs"


@dataclass
class GroupInfo:
    column: str
    baseline: str
    levels: list[str]                    # baseline first

    @property
    def others(self) -> list[str]:
        return self.levels[1:]


@dataclass
class TimeInfo:
    column: str
    grain: str
    freq: str                            # pandas period frequency
    periods: pd.PeriodIndex              # every period from the first to the last in the data
    season_period: float | None          # periods per seasonal cycle
    horizon: int                         # periods asked for beyond the data; 0 = none

    @property
    def n_periods(self) -> int:
        return len(self.periods)

    @property
    def season_cycles(self) -> float:
        return self.n_periods / self.season_period if self.season_period else 0.0

    def future(self, horizon: int) -> pd.PeriodIndex:
        return pd.period_range(self.periods[-1] + 1, periods=horizon, freq=self.freq)


@dataclass(frozen=True)
class RowUnit:
    """What one row is, in the words of `row_meaning`: "one repair job on a ticket machine" counts repair jobs. A machine
    can stand in several rows, so no number of rows is a number of machines."""

    one: str
    many: str
    id_column: str | None = None         # the column that tells the rows apart
    other: str | None = None             # the thing the row happens to, when a row does not stand for exactly one of them
    others: str | None = None
    other_column: str | None = None      # the column that tells those things apart; None: the table cannot count them


@dataclass(frozen=True)
class RepeatedUnits:
    """The rows of a table in which one unit stands in several rows: 80 rows can hold 40 different sites."""

    one: str
    many: str
    rows: int
    distinct: int | None                 # how many different units they are; None: the table does not show it


@dataclass
class MeasureContext:
    measure: Measure
    outcome_type: str                    # binary | continuous | count | time_to_event
    unit: str
    decimals: int                        # decimals the data itself carries
    lower_is_better: bool
    targets: dict[str, float]            # target kind -> value
    pair: PairedSpec | None = None       # this measure is the change (or agreement) between two columns
    family: tuple[PairedSpec, ...] = ()  # every change pair, for the comparison corrected across them
    transition: bool = False             # this measure is the move between two states

    @property
    def field(self) -> str:
        return self.measure.field

    @property
    def key(self) -> str:
        """Names the measure in run ids. Two pairs may share a column, so a pair goes by its own id."""
        if self.pair is not None:
            return self.pair.id
        return FAMILY_KEY if self.family else self.field

    @property
    def declared(self) -> bool:
        """The person named the analysis of this measure; only decision rows for that analysis apply."""
        return self.pair is not None or bool(self.family) or self.transition

    def answers_for(self, names: list[str]) -> bool:
        """May this measure answer a sub-question limited to these columns or pair ids? No names = no limit.
        The comparison across pairs answers when at least two of its pairs are asked about."""
        wanted = set(names)
        if not wanted or self.key in wanted:
            return True
        if self.family:
            return sum(bool(wanted & {p.id, p.before, p.after}) for p in self.family) > 1
        return self.field in wanted or (self.pair is not None and self.pair.before in wanted)

    @property
    def additive(self) -> bool:
        return self.measure.aggregation in ("sum", "count")

    def aggregate(self, grouped) -> pd.Series:
        """Count original values before any numeric conversion or reindexing."""
        if self.measure.aggregation == "count_distinct":
            return grouped.nunique()
        if self.measure.aggregation == "count":
            return grouped.count()
        if self.order_statistic:
            return getattr(grouped, self.measure.aggregation)()
        return grouped.sum(min_count=1) if self.additive else grouped.mean()

    @property
    def order_statistic(self) -> str | None:
        """"median", "lowest" or "highest" where the question asks for that value, else None."""
        return _ORDER_STATISTICS.get(self.measure.aggregation)

    @property
    def told(self) -> str:
        """The measure as a definition names what `aggregate` gives. A bare name reads as a total or a mean."""
        return f"{self.order_statistic} {self.field}" if self.order_statistic else self.field

    def stated_in(self, definition: str) -> dict[str, str]:
        """The parameter that tells the wording which statistic a definition is about, where it is about `told`."""
        return {"statistic": self.measure.aggregation} if self.order_statistic and self.told in definition else {}

    @property
    def is_share(self) -> bool:
        """Is one value per period or group the share of rows with a 1? The mean of a 0/1 outcome is."""
        return self.outcome_type == "binary" and not self.additive and not self.order_statistic

    @property
    def has_spec(self) -> bool:
        return "lower_spec" in self.targets or "upper_spec" in self.targets

    def favorable(self, change: float) -> bool | None:
        """Is a change in this direction good? None when the change is zero."""
        if change == 0:
            return None
        return (change < 0) == self.lower_is_better


@dataclass
class DataContext:
    frame: pd.DataFrame
    profile: DataProfile
    spec: QuestionSpec
    inputs: RunInputs
    limits: Limits
    group: GroupInfo | None
    time: TimeInfo | None
    duration: str | None
    event: str | None
    subgroup: str | None
    reference: str | None
    covariates: list[str]
    segment_dims: list[str]
    category_dims: list[str]
    measures: list[MeasureContext]
    domain_columns: dict[str, list[str]] = field(default_factory=dict)
    features: list[str] = field(default_factory=list)
    predictors: list[str] = field(default_factory=list)
    model_columns: dict[str, str] = field(default_factory=dict)
    tree_fit: _TreeFit | None = None
    model_tasks: dict[str, list[str]] = field(default_factory=dict)
    treatment: str | None = None
    period: str | None = None
    cohort_time: str | None = None
    running_var: str | None = None
    paired_measurement: str | None = None
    interim_look: str | None = None
    system_id: str | None = None
    event_time: str | None = None
    end_of_observation: str | None = None
    dependence: str | None = None
    goal: float | None = None            # the goal in percent the question states for its one rate
    goal_side: str | None = None         # "at_least" or "at_most", None when neither the question nor the inputs say
    unpaired_repeat: str | None = None   # set (as is `dependence`) when every group holds the same units and no column links them
    switch: PeriodSwitch | None = None   # the date the question divides the time axis at
    row_unit: RowUnit | None = None      # what one row is, when the person said so
    repeated_units: RepeatedUnits | None = None      # set when that unit stands in several rows, so rows are not units
    assumptions: list[str] = field(default_factory=list)

    def category_note(self) -> list[str]:
        """The assumption a method logs when it splits by categories the question did not name."""
        if self.spec.breakdowns or not self.category_dims:
            return []
        return [f"The question names no breakdown; categories were taken from the data: {', '.join(self.category_dims)}."]

    @property
    def censored(self) -> bool:
        return self.duration is not None and self.event is not None

    def missing_place(self, measure: MeasureContext) -> dict[str, Any] | None:
        """Where the rows without a value of this measure lie, or None when no column tells.

        `column`/`value`: the category that holds most of them, and more than its share of all rows explains.
        `reason_column`/`reason_value`: the category that holds exactly these rows, so it says why the value is missing
        (status = "Still waiting"). The compared group is not among them: it has counts of its own (missing_by_group).
        `also_column`/`also_missing`: another column that is empty in some of these rows and in no other row, so that part
        lacks more than this value (a job without an end has no result after its end either).
        """
        empty = self.frame[measure.field].isna()
        total, rows = int(empty.sum()), len(self.frame)
        if not 0 < total < rows:
            return None
        most = self.limits.get("structure.category_levels_max")
        names = [c.name for c in self.profile.columns if c.type in ("N", "O") and not c.is_identifier
                 and c.name != measure.field and 2 <= self.frame[c.name].nunique() <= most]
        found: dict[str, Any] = {"missing": total, "rows": rows}
        crowded, tests = [], 0
        for name in names:
            labels = self.frame[name].astype("string")
            sizes = labels.value_counts()
            held = labels[empty].value_counts()
            tests += len(sizes)
            for value, count in held.items():
                size = int(sizes[value])
                if count == total == size:
                    found.setdefault("reason_column", name)
                    found.setdefault("reason_value", str(value))
                elif 2 * count > total and (self.group is None or name != self.group.column):
                    # The chance of so many of the empty rows in this category if they were spread over all rows.
                    crowded.append((float(hypergeom.sf(count - 1, rows, size, total)), -int(count), name, str(value), size))
        crowded = [c for c in crowded if c[0] * tests < self.limits.get("significance_level")]      # Bonferroni
        if crowded:
            _, count, name, value, size = min(crowded)
            found.update(column=name, value=value, held=-count, held_rows=size)
        others = {name: self.frame[name].isna() for name in self.frame.columns if name != measure.field}
        lacking = {name: int(gaps.sum()) for name, gaps in others.items() if gaps.any()}
        nested = [(count, name) for name, count in lacking.items() if count < total and not (others[name] & ~empty).any()
                  and float(hypergeom.sf(count - 1, rows, total, count)) * len(lacking) < self.limits.get("significance_level")]
        if nested:
            count, name = max(nested)
            found.update(also_column=name, also_label=self.inputs.labels.get(name, name), also_missing=count)
        return found if len(found) > 2 else None

    def series(self, measure: MeasureContext, frame: pd.DataFrame | None = None) -> pd.Series:
        """The measure per period on the full regular time axis; a period with no value is NaN."""
        if self.time is None:
            raise SpecError("a time series was asked for but the data has no time axis")
        frame = self.frame if frame is None else frame
        periods = pd.PeriodIndex(frame[self.time.column], freq=self.time.freq)
        series = measure.aggregate(frame[measure.field].groupby(periods)).astype("float64")
        return series.reindex(self.time.periods).rename(measure.field)

    def requested_series(self, measure: MeasureContext) -> bool:
        """Direct summaries for counts and group means without a declared study design."""
        if measure.outcome_type == "count":
            return True
        return (measure.measure.aggregation == "mean" and self.group is not None
                and self.group.column not in self.inputs.column_roles and len(self.group.levels) > 2)

    def row_values(self, measure: MeasureContext) -> bool:
        """Is the measure read as the value of a typical row (its mean or median), with nothing to compare or follow it by?
        Then its spread over the rows is part of the answer."""
        return (measure.outcome_type == "continuous" and measure.measure.aggregation in ("mean", "median", "none")
                and not measure.declared and self.group is None and self.time is None and self.reference is None
                and not self.spec.breakdowns and not self.inputs.table_roles and not self.inputs.domain_design
                and not self.inputs.model_design and not self.inputs.causal_design
                and not self.model_tasks.get(measure.field) and not measure.targets and self.subgroup is None
                and self.inputs.column_roles.get(measure.field) in (None, "outcome") and self.paired_measurement is None)

    def variables(self, sub_question: SubQuestion, measure: MeasureContext) -> dict[str, Any]:
        """The decision-table variables for one sub-question and measure (decision_table.yaml `variables`)."""
        time = self.time
        role = self.inputs.column_roles.get(measure.field)
        return {
            "domain_design": self.inputs.domain_design,
            "causal_design": self.inputs.causal_design if role == "outcome" else None,
            "model_tasks": self.model_tasks.get(measure.field, []),
            "normality_check": role == "normality",
            "paired_readings": self.paired_measurement is not None and role in ("outcome", "normality"),
            "paired_change": measure.pair is not None and measure.pair.purpose == "change",
            "paired_agreement": measure.pair is not None and measure.pair.purpose == "agreement",
            "multi_pair": bool(measure.family),
            "transition": measure.transition,
            "equivalence_margin": "equivalence_margin" in measure.targets,
            "power_plan": "planned_effect" in measure.targets,
            "independent": not self.dependence,
            "unpaired_repeat": self.unpaired_repeat is not None,
            "row_values": self.row_values(measure),
            "intent": self.spec.intent,
            "question_type": sub_question.question_type,
            "fact_types": list(sub_question.allowed_fact_types),
            "basis": sub_question.comparison.basis,
            "outcome_type": measure.outcome_type,
            "additive": measure.additive,
            "requested_series": self.requested_series(measure),
            "order_statistic_by": measure.order_statistic is not None and any(
                b.match_type != "default" and b.field != measure.field for b in self.spec.breakdowns),
            "randomized": self.inputs.randomized is True,
            "planned_monitoring": self.interim_look is not None,
            "recurrent_events": self.event_time == measure.field,
            "n_groups": len(self.group.levels) if self.group else 0,
            "censored": self.censored,
            "subgrouped": self.subgroup is not None,
            "has_reference": self.reference is not None,
            "has_spec": measure.has_spec,
            "has_time": time is not None,
            "time_grain": time.grain if time else "none",
            "n_periods": time.n_periods if time else 0,
            "period_switch": self.switch is not None,
            "season_cycles": time.season_cycles if time else 0.0,
            "forecast_horizon": time.horizon if time else 0,
            "n_category_dims": len(self.category_dims),
            "n_segment_dims": len(self.segment_dims),
            "n_covariates": len(self.covariates),
            "n_predictors": list(self.inputs.column_roles.values()).count("predictor") if role in (None, "outcome") else 0,
            "n_rows": len(self.frame),
            "min_expected_count": self._min_expected_count(measure),
        }

    def _min_expected_count(self, measure: MeasureContext) -> float:
        if self.group is None or measure.outcome_type != "binary":
            return math.inf
        table = pd.crosstab(self.frame[self.group.column], self.frame[measure.field])
        if table.shape != (len(self.group.levels), 2):
            return 0.0
        expected = table.sum(axis=1).values[:, None] * table.sum(axis=0).values[None, :] / table.values.sum()
        return float(expected.min())


# ---------------------------------------------------------------- building the context

def build_context(
    frame: pd.DataFrame, profile: DataProfile, spec: QuestionSpec, inputs: RunInputs, limits: Limits,
) -> DataContext:
    assumptions: list[str] = []
    _check_columns(frame, profile, spec, inputs)
    roles = _roles(inputs)
    frame = _apply_filters(frame, spec)

    if inputs.domain_design:
        return _domain_context(frame, profile, spec, inputs, limits, roles)

    frame = _flags_as_numbers(frame, profile, spec, roles, assumptions)
    duration, event = _one(roles, "duration"), _one(roles, "event")
    if (duration is None) != (event is None):
        raise SpecError("time-to-event analysis needs both column roles, `duration` and `event`; only one was given")
    if event is not None:
        _require_binary(frame, event, "event")
        _require_numeric(frame, duration, "duration")

    time = _time_info(frame, profile, spec, roles, limits, assumptions)
    if time is not None and spec.time is not None:
        frame = _apply_time_range(frame, spec, time, assumptions)
        time = _time_info(frame, profile, spec, roles, limits, [])
    switch = None if time is None else find_switch(
        spec.raw, [f.value for f in spec.focus if f.field == time.column], frame, time.column, time.periods,
        limits.get("time_series.change_point.min_segment"))
    if switch is not None:
        # The date itself is in the parameters of the facts: a sentence of the ledger prints no number without a fact.
        assumptions.append("The question divides the time axis at one date: the periods before it and those from it on are read "
                           "separately." + (f" The {time.grain} that holds the date belongs to neither side." if switch.mixed is not None else ""))

    declared = _declared_measures(frame, profile, inputs, limits)
    owned = {name for pair in inputs.pairs for name in (pair.before, pair.after)}
    if inputs.has_transition:
        owned |= {name for role in ("state_from", "state_to", "count", "weight") for name in roles.get(role, [])}
    # A column that belongs to a declared pair or move is analysed as that pair or move only.
    measures = [_measure_context(frame, profile, m, inputs, duration, event, limits)
                for m in spec.measures if m.field not in owned]
    # A budget, plan or last-year column is what the outcome is compared with (data.reference), not an outcome itself.
    outcomes = [m for m in measures if inputs.column_roles.get(m.field) != "reference"]
    if outcomes or declared:
        measures = outcomes
    keys = [m.key for m in declared]
    if clash := sorted({key for key in keys if keys.count(key) > 1} | (set(keys) & {m.field for m in measures})):
        raise SpecError(f"the pair id(s) {', '.join(clash)} already name another measure; give those pairs another id")
    measures = declared + measures
    group = _group_info(frame, spec, roles, limits, assumptions)
    paired = _one(roles, "paired_measurement")
    if paired:
        _require_numeric(frame, paired, "paired_measurement")
        if _is_binary(frame[paired]):
            raise SpecError("paired_measurement requires continuous readings")
    for measure in measures:
        role = inputs.column_roles.get(measure.field)
        if "equivalence_margin" in measure.targets and (not group or len(group.levels) != 2):
            raise SpecError("equivalence_margin requires exactly two independent groups")
        if "target_power" in measure.targets and measure.targets["target_power"] <= limits.get("significance_level"):
            raise SpecError("target_power must exceed the significance level")
        paired_outcome = (paired and role in ("outcome", "normality")
                          or any(p.purpose == "agreement" and p.after == measure.field for p in inputs.pairs))
        if "agreement_limit" in measure.targets and not paired_outcome:
            raise SpecError("agreement_limit must be set on the paired outcome")
        if paired_outcome or role == "normality" or {"planned_effect", "equivalence_margin"} & measure.targets.keys():
            if measure.outcome_type != "continuous":
                raise SpecError(f"{measure.field} requires a continuous outcome for the declared analysis")
    look = _one(roles, "interim_look")
    if look:
        _require_numeric(frame, look, "interim_look")
        if group is None or len(group.levels) != 2 or frame[group.column].isna().any():
            raise SpecError("planned monitoring needs two fully specified arms")
        counts = frame[look].value_counts().sort_index()
        plan = inputs.planned_looks
        if (frame[look].isna().any() or counts.index.tolist() != list(range(1, len(counts)+1))
                or counts.cumsum().tolist() != plan[:len(counts)]):
            raise SpecError("interim_look must start at 1 and match the planned cumulative sample sizes")
    system, age, end = (_one(roles, r) for r in ("system_id", "event_time", "end_of_observation"))
    if system:
        _check_repairs(frame, system, age, end)
    taken = {c for columns in roles.values() for c in columns} | {m.field for m in spec.measures}
    taken |= {group.column} if group else set()
    labels = [c for c in profile.columns if c.type in ("N", "O") and not c.is_identifier and c.name not in taken]
    asked = {b.field for b in spec.breakdowns}
    seg_max = limits.get("structure.segment_levels_max")
    seg_min_n = limits.get("structure.segment_level_n_min")
    segment_dims = [
        c.name for c in labels
        if 2 <= frame[c.name].nunique() <= seg_max and frame[c.name].value_counts().min() >= seg_min_n
    ]
    # The breakdown the question names is the one that answers it. Without one, the scan takes the attributes of a row;
    # a 0/1 flag may be another result of the same row, and splitting by a result says nothing about who was compared.
    flags = [name for name in segment_dims if _is_binary(frame[name]) and name not in asked]
    segment_dims = [name for name in segment_dims if name in asked] or [name for name in segment_dims if name not in flags]
    if group and flags and not asked & set(segment_dims):
        assumptions.append(f"The groups were not compared inside the levels of {', '.join(flags)}: a 0/1 column can be a "
                           "result rather than an attribute. Name it as a breakdown in the question to split by it.")
    category_dims = [b.field for b in spec.breakdowns] or [
        c.name for c in labels if 2 <= frame[c.name].nunique() <= limits.get("structure.category_levels_max")
    ]
    unit, subgroup = _one(roles, "unit_id"), _one(roles, "subgroup")
    dependence = None
    if system:
        dependence = "Repairs on a system share a history. The independent units are systems."
    elif unit and (frame[unit].duplicated().any() or frame[unit].isna().any()):
        repeated, unnamed = int(frame[unit].dropna().duplicated().sum()), int(frame[unit].isna().sum())
        name = inputs.labels.get(unit, unit).replace("_", " ")
        dependence = (f"The rows are not all separate cases (rows that repeat an earlier {name}: {repeated}, "
                      f"rows without one: {unnamed}). "
                      "Comparing groups needs one value per case or an analysis that pairs the repeats.")
    elif subgroup and (group or roles.get("covariate")) and frame[subgroup].duplicated().any():
        dependence = f"Rows share {subgroup}. Independent comparisons require separate sampling units."
    unpaired_repeat = None if dependence else _unpaired_repeat(inputs, group)
    dependence = dependence or unpaired_repeat
    if dependence:
        assumptions.append(dependence)
    goal = _stated_goal(spec, measures, limits)
    counted = row_unit(inputs, frame)
    context = DataContext(dependence=dependence, unpaired_repeat=unpaired_repeat,
        frame=frame, profile=profile, spec=spec, inputs=inputs, limits=limits, group=group, time=time,
        duration=duration, event=event, subgroup=_one(roles, "subgroup"), reference=_one(roles, "reference"),
        covariates=roles.get("covariate", []), segment_dims=segment_dims, category_dims=category_dims,
        measures=measures, assumptions=assumptions, paired_measurement=paired, goal=goal,
        goal_side=None if goal is None else _goal_side(spec.raw, goal, measures[0].lower_is_better, limits),
        switch=switch, row_unit=counted,
        repeated_units=repeated_units(counted, inputs, frame, group if unpaired_repeat else None), interim_look=look, system_id=system, event_time=age, end_of_observation=end,
    )
    if inputs.causal_design:
        _causal_design(context, roles)
    _model_design(context, roles)
    return context


# "one repair job on a station ticket machine": a name of at most four words, up to the word that starts what follows it.
_ENDS = (r"(?=\s+(?:of|on|for|from|to|by|with|without|in|at|per|as|and|or|that|which|who|whose|when|where|between|under|before|after|"
         r"during|\w+ed\s+(?:by|in|at|on|for|under|once|as|with))\b|\s*[,;:.()]|\s*$)")
_ONE_ROW = re.compile(r"^(?:one|an?|each|every|a single)\s+(?P<one>\w[\w'-]*(?:\s+\w[\w'-]*){0,3}?)" + _ENDS
                      + r"(?:\s+(?:of|on|for|from|to|by)\s+(?:one|an?|the)\s+(?P<other>\w[\w'-]*(?:\s+\w[\w'-]*){0,3}?)" + _ENDS + ")?", re.I)
_ONE_ROW_KO = re.compile(r"^(?:(?P<other>[^,.()]+?)의\s+)?(?P<one>[^,.()]+?)\s*(?:한|1)\s*(?:건|대|개|명|권|회|번|곳|쌍|장|편|통)$")
_ID_ENDINGS = {"id", "ids", "no", "number", "code", "key", "serial"}


def row_unit(inputs: RunInputs, frame: pd.DataFrame) -> RowUnit | None:
    """What the person's sentence about a row says it counts, or None when the sentence names no such thing."""
    text = " ".join((inputs.row_meaning or "").split()).rstrip(".")
    korean = _ONE_ROW_KO.match(text)
    found = korean or _ONE_ROW.match(text)
    if found is None:
        return None
    many = (lambda name: name) if korean else _plural
    one, other = found["one"], found["other"]
    id_column = next((name for name, role in inputs.column_roles.items() if role == "unit_id"), None)
    if other is None or other.split()[-1].casefold() == one.split()[-1].casefold():
        return RowUnit(one, many(one), id_column)
    column = _names_thing(other, inputs, frame)
    if column is not None and frame[column].notna().all() and frame[column].is_unique:
        return RowUnit(one, many(one), id_column)       # one row for each of them: counting rows counts them too
    return RowUnit(one, many(one), id_column, other, many(other), column)


def repeated_units(unit: RowUnit | None, inputs: RunInputs, frame: pd.DataFrame, group: GroupInfo | None) -> RepeatedUnits | None:
    """Whether one of the units a row stands for is in several rows, and how many different ones there are.

    `group`: every value of this column holds the same units, once each, and no column links them. Their number is then
    the size of each group, when the groups are equally large. Otherwise only the identifier of the unit can show it: one
    that names something else ("one visit" with a patient number) repeats without a visit being counted twice.
    """
    if unit is None:
        return None
    if group is not None:
        sizes = frame[group.column].astype("string").value_counts()
        same = sizes.nunique() == 1 and int(sizes.sum()) == len(frame)
        return RepeatedUnits(unit.one, unit.many, len(frame), int(sizes.iloc[0]) if same else None)
    if unit.id_column is None or not frame[unit.id_column].dropna().duplicated().any():
        return None
    if _names_thing(unit.one, inputs, frame) != unit.id_column:
        return None
    known = frame[unit.id_column].notna().all()
    return RepeatedUnits(unit.one, unit.many, len(frame), int(frame[unit.id_column].nunique()) if known else None)


def _names_thing(name: str, inputs: RunInputs, frame: pd.DataFrame) -> str | None:
    """The column that holds which one of these things a row is about: "machine" or "machine_id" for a ticket machine. A
    column about a trait of it ("item_type", "Type of item") does not."""
    noun = name.split()[-1].casefold()
    for column in frame.columns:
        for text in (str(column), inputs.labels.get(column, "")):
            words = re.findall(r"[^\W_]+", text.casefold())
            while len(words) > 1 and words[-1] in _ID_ENDINGS:
                words.pop()
            if words and words[-1] == noun and not {"of", "per"} & set(words):
                return str(column)
    return None


def _plural(name: str) -> str:
    head, _, noun = name.rpartition(" ")
    low = noun.casefold()
    if low == "person":
        noun = noun[:-6] + "people"
    elif re.search(r"[^aeiou]y$", low):
        noun = noun[:-1] + "ies"
    elif not low.endswith("series"):
        noun += "es" if re.search(r"(?:s|x|z|ch|sh)$", low) else "s"
    return f"{head} {noun}".strip()


def _unpaired_repeat(inputs: RunInputs, group: GroupInfo | None) -> str | None:
    """Why the groups are not independent samples although no identifier repeats, or None.

    The table cannot show this: its rows look like different units. Only the person can say it, either as
    `units_repeat_across_groups` or in the sentence that says what one row is.
    """
    if group is None or inputs.units_repeat_across_groups is False:
        return None
    names = {group.column, inputs.labels.get(group.column, group.column)}
    if not inputs.units_repeat_across_groups and not _once_per_group(inputs.row_meaning or "", names):
        return None
    name = inputs.labels.get(group.column, group.column).replace("_", " ")
    return (f"The same cases appear under each {name}, but the data does not show which results belong to the same case. "
            "The difference is therefore given without a margin of error or a significance test.")


def _once_per_group(row_meaning: str, names: set[str]) -> bool:
    """Does the sentence state that one unit appears once under every value of the group column ("one visitor, counted
    once under each plan")? The column itself must be named: "one patient" says nothing about the groups."""
    text = re.sub(r"[_\s]+", " ", row_meaning.casefold())
    for name in names:
        word = re.escape(re.sub(r"[_\s]+", " ", name.casefold()).strip())
        if (re.search(rf"\bonce\b[^.;]*\b(?:each|every|both)\s+{word}s?\b", text)
                or re.search(rf"\b(?:each|every|both)\s+{word}s?\b[^.;]*\bonce\b", text)
                or re.search(rf"(?:{word}\s*(?:마다|별로)|각\s*{word}|{word}\s*각각)[^.;]*한\s*번", text)):
            return True
    return False


def _causal_design(context: DataContext, roles: dict[str, list[str]]) -> None:
    """Bind independent observations to explicit roles, allowing missing values for exclusion counts."""
    frame = context.frame
    design = context.inputs.causal_design
    if not set(roles["outcome"]).intersection(m.field for m in context.measures):
        raise SpecError("causal_design requires a question measure with the outcome role")
    context.treatment = _one(roles, "treatment")
    context.period = _one(roles, "period")
    context.cohort_time = _one(roles, "cohort_time")
    context.running_var = _one(roles, "running_var")
    if context.treatment is not None:
        _require_binary(frame, context.treatment, "treatment")
    for role in ("outcome", "period", "cohort_time", "running_var", "covariate"):
        for column in roles.get(role, []):
            _require_numeric(frame, column, role)
            values = frame[column].dropna()
            if not np.isfinite(values.to_numpy(float)).all():
                raise SpecError(f"{role} requires finite values")
            if role in ("period", "cohort_time") and (values % 1 != 0).any():
                raise SpecError(f"{role} requires integer periods")
            if role == "outcome" and design == "bayesian_ab" and not values.isin([0, 1]).all():
                raise SpecError("bayesian_ab requires a 0/1 outcome")


def _domain_context(frame, profile, spec, inputs, limits, roles) -> DataContext:
    """An explicit study has one outcome or one feature matrix. Visits are not forecast periods."""
    design = inputs.domain_design
    if design in STUDY_DESIGNS:
        required, labels, _ = STUDY_DESIGNS[design]
        numeric = required - labels - {"time"}
        # Preserve the original feature mask for the missingness map.
        complete = [c for role, names in roles.items() for c in names
                    if not (design == "profiles" and role == "feature")]
        if frame[complete].isna().any().any():
            raise SpecError(f"{design} needs complete observations")
        if "time" in roles:
            axis = frame[roles["time"][0]]
            if not pd.api.types.is_datetime64_any_dtype(axis):
                if design in ("portfolio", "markets"):
                    raise SpecError(f"{design} requires calendar dates")
                numeric.add("time")
    else:
        if "time" in roles:
            roles["visit"] = roles.pop("time")
        numeric = ("outcome", "feature", "factor", "covariate", "reference", "visit")
    for role in numeric:
        for column in roles.get(role, []):
            if role == "visit" and pd.api.types.is_datetime64_any_dtype(frame[column]):
                continue
            _require_numeric(frame, column, role)
            if not np.isfinite(frame[column].dropna().to_numpy(float)).all():
                raise SpecError(f"{role} requires finite values")
    eligible = roles.get("outcome", roles.get("feature"))
    anchor = next((m for m in spec.measures if m.field in eligible), None)
    if anchor is None or any(m.field not in eligible for m in spec.measures):
        raise SpecError("domain_design requires the declared outcome or features as question measures")
    measure = _measure_context(frame, profile, anchor, inputs, None, None, limits)
    if design not in STUDY_DESIGNS and "outcome" in roles and measure.outcome_type != "continuous":
        raise SpecError(f"{inputs.domain_design} requires a continuous outcome")
    return DataContext(
        frame=frame, profile=profile, spec=spec, inputs=inputs, limits=limits,
        group=None, time=None, duration=None, event=None, subgroup=None, reference=_one(roles, "reference"),
        covariates=roles.get("covariate", []), segment_dims=[], category_dims=[], measures=[measure],
        features=roles.get("feature", []), domain_columns=roles,
    )


def _model_design(context: DataContext, roles: dict[str, list[str]]) -> None:
    """Bind model inputs once. A matrix or a pair of scores is analysed only once."""
    frame, inputs = context.frame, context.inputs
    context.features = roles.get("feature", [])
    context.predictors = roles.get("predictor", context.covariates)
    singular = ("predicted_value", "exposure", "predicted_score", "true_label", "monitor_period", "train_size", "train_score", "validation_score")
    columns = context.model_columns = {r: _one(roles, r) for r in singular if r in roles}
    for role in (*singular, "feature", "predictor", "monitor_value"):
        if role == "monitor_period":
            continue
        for name in roles.get(role, []):
            _require_numeric(frame, name, role)
            if not np.isfinite(frame[name].dropna().to_numpy(float)).all():
                raise SpecError(f"{role} requires finite values")
    if "true_label" in columns:
        _require_binary(frame, columns["true_label"], "true_label")
        if not any(t.kind == "threshold" for t in inputs.targets):
            if not frame[columns["predicted_score"]].dropna().between(0, 1).all():
                raise SpecError("a cost-derived threshold needs calibrated probabilities in [0, 1]")
    if "train_size" in columns:
        sizes = frame[columns["train_size"]].dropna()
        if not ((sizes > 0) & (sizes % 1 == 0)).all():
            raise SpecError("train_size must be a positive integer")

    if inputs.model_design:
        _prediction_tasks(context, _one(roles, "outcome"))

    def bind_first(task, eligible):
        for m in context.measures:
            if m.field in eligible:
                context.model_tasks.setdefault(m.field, []).append(task)
                break

    bind_first("pca", context.features)
    if "true_label" in columns:
        bind_first("scored", [columns["true_label"], columns["predicted_score"]])
    if "train_size" in columns:
        bind_first("history", [columns["train_score"], columns["validation_score"]])
    for m in context.measures:
        role = inputs.column_roles.get(m.field)
        if "monitor_period" in columns and role in ("monitor_value", "predicted_score"):
            context.model_tasks.setdefault(m.field, []).append("drift")
        if inputs.model_design:
            continue  # the explicit design owns predictor columns, including for other measures
        if role == "outcome" and inputs.causal_design:
            continue  # covariate adjustment for an effect is not a prediction request
        if role not in (None, "outcome") or not context.predictors or m.outcome_type != "continuous":
            continue
        if inputs.regularization or "predictor" in roles:
            for name in context.predictors:
                _require_numeric(frame, name, "predictor")
            if not inputs.regularization and len(context.predictors) == 1:
                continue  # one predictor leaves nothing to choose between: the question is how the two are related (B01)
        elif not any("F15" in sq.allowed_fact_types for sq in context.spec.sub_questions) or not _collinear(
                frame, m.field, context.predictors):
            continue
        context.model_tasks.setdefault(m.field, []).append("penalized")


def _prediction_tasks(context: DataContext, outcome: str) -> None:
    design, frame = context.inputs.model_design, context.frame
    if not any(m.field == outcome for m in context.measures):
        raise SpecError("model_design requires the outcome as a question measure")
    _require_numeric(frame, outcome, "outcome")
    y = frame[outcome].dropna().to_numpy(float)
    if not np.isfinite(y).all():
        raise SpecError("model outcome requires finite values")
    tasks = context.model_tasks[outcome] = ["prediction"]
    if design == "regression_evaluation":
        tasks.append("regression_metrics")
    elif design in ("poisson", "negative_binomial"):
        if (y < 0).any() or (y % 1 != 0).any():
            raise SpecError("count GLMs require nonnegative integer outcomes")
        exposure = context.model_columns.get("exposure")
        if exposure and (frame[exposure].dropna() <= 0).any():
            raise SpecError("exposure must be positive")
        tasks.append("count_exposure" if exposure else "count_glm")
    elif design == "gamma":
        if (y <= 0).any():
            raise SpecError("Gamma requires positive outcomes")
        tasks.append("gamma")
    else:
        if design.endswith("_classification"):
            _require_binary(frame, outcome, "classification outcome")
        else:
            tasks.append("regression_metrics")
        tasks.append("tree")
        if context.inputs.detailed_explanations:
            tasks.append("explain")


def _collinear(frame: pd.DataFrame, outcome: str, predictors: list[str]) -> bool:
    """Decision row B09. Diagonal of the inverse correlation matrix gives each VIF."""
    if len(predictors) < 2 or not all(pd.api.types.is_numeric_dtype(frame[c]) for c in predictors):
        return False
    x = frame.dropna(subset=[outcome, *predictors])[predictors]
    if len(x) <= len(predictors):
        return True
    corr = x.corr().to_numpy()
    return (not np.isfinite(corr).all() or np.linalg.matrix_rank(corr) < len(predictors)
            or bool((np.diag(np.linalg.inv(corr)) > 5).any()))


def _check_repairs(frame: pd.DataFrame, system: str, age: str, end: str) -> None:
    _require_numeric(frame, age, "event_time")
    _require_numeric(frame, end, "end_of_observation")
    valid_end = frame[end].between(0, math.inf, inclusive="neither")
    if frame[system].isna().any() or frame[end].isna().any() or not valid_end.all():
        raise SpecError("each system_id needs a finite positive end_of_observation")
    if frame.groupby(system)[end].nunique().gt(1).any():
        raise SpecError("end_of_observation must be constant per system")
    if (frame[age].isna() & frame[system].duplicated(keep=False)).any():
        raise SpecError("a blank event_time represents a single row for a system with no repairs")
    if ((frame[age] <= 0) | (frame[age] > frame[end])).any():
        raise SpecError("event_time must be positive and no later than end_of_observation")


def _check_columns(frame: pd.DataFrame, profile: DataProfile, spec: QuestionSpec, inputs: RunInputs) -> None:
    columns = ", ".join(map(str, frame.columns))
    problems = [f"question spec names column {name!r}" for name in spec.referenced_fields() if name not in frame.columns]
    problems += [f"column role {role!r} is given for column {name!r}"
                 for name, role in inputs.column_roles.items() if name not in frame.columns]
    problems += [f"a target is given for measure {t.measure!r}" for t in inputs.targets if t.measure not in frame.columns]
    problems += [f"the data profile describes column {c.name!r}" for c in profile.columns if c.name not in frame.columns]
    if problems:
        raise SpecError("analysis inputs do not fit the data (columns: " + columns + "):\n"
                        + "\n".join(f"  - {p}, which is not in the data" for p in problems))
    if frame.empty:
        raise SpecError("analysis got a table with no rows")


def _roles(inputs: RunInputs) -> dict[str, list[str]]:
    roles: dict[str, list[str]] = {}
    for column, role in inputs.column_roles.items():
        roles.setdefault(role, []).append(column)
    return roles


def _one(roles: dict[str, list[str]], role: str) -> str | None:
    columns = roles.get(role, [])
    if len(columns) > 1:
        raise SpecError(f"column role {role!r} is given to several columns ({', '.join(columns)}); one is expected")
    return columns[0] if columns else None


def _require_numeric(frame: pd.DataFrame, column: str, what: str) -> None:
    if not pd.api.types.is_numeric_dtype(frame[column]):
        raise SpecError(f"the {what} column {column!r} must hold numbers, got {frame[column].dtype}")


def _is_binary(values: pd.Series) -> bool:
    present = values.dropna()
    return pd.api.types.is_numeric_dtype(present) and set(present.unique()) <= {0, 1} and present.nunique() == 2


def _require_binary(frame: pd.DataFrame, column: str, what: str) -> None:
    if not _is_binary(frame[column]):
        raise SpecError(f"the {what} column {column!r} must hold 0 and 1 only")


_FILTER_OPS = {
    "eq": lambda s, v: s == v[0], "ne": lambda s, v: s != v[0], "in": lambda s, v: s.isin(v),
    "gt": lambda s, v: s > v[0], "ge": lambda s, v: s >= v[0], "lt": lambda s, v: s < v[0],
    "le": lambda s, v: s <= v[0], "between": lambda s, v: (s >= v[0]) & (s <= v[1]),
}


def _apply_filters(frame: pd.DataFrame, spec: QuestionSpec) -> pd.DataFrame:
    for flt in spec.filters:
        column = frame[flt.field]
        if pd.api.types.is_numeric_dtype(column):
            values: list[Any] = [float(v) for v in flt.values]
        elif pd.api.types.is_datetime64_any_dtype(column):
            values = [pd.Timestamp(v) for v in flt.values]
        else:
            column, values = column.astype("string"), list(flt.values)
        frame = frame[_FILTER_OPS[flt.op](column, values).fillna(False)]
    if frame.empty:
        raise SpecError("the question's filters leave no rows to analyse")
    return frame.reset_index(drop=True)


def _flags_as_numbers(
    frame: pd.DataFrame, profile: DataProfile, spec: QuestionSpec, roles: dict[str, list[str]], assumptions: list[str],
) -> pd.DataFrame:
    """The frame with every yes/no column that is measured as 1 and 0. The methods, the scan of all data, its checks and the
    pictures read this one frame, so the words stand for the same numbers in all of them. A column that splits the rows
    keeps its words, and a missing value stays missing."""
    pairs = read_registry_yaml("question", "profile_rules.yaml")["types"]["flag_value_sets"]
    split = {b.field for b in spec.breakdowns} | {name for role in ("group", "subgroup") for name in roles.get(role, [])}
    for name in dict.fromkeys(m.field for m in spec.measures if m.aggregation not in _COUNTS):
        if name in split or profile.column(name).semantic != "flag" or pd.api.types.is_numeric_dtype(frame[name]):
            continue
        written = {label.lower(): label for label, _ in reversed(profile.column(name).top_values)}
        pair = next((pair for pair in pairs if written.keys() == set(pair)), None)
        if pair is None:
            continue
        words = frame[name].dropna().map(str).str.lower()
        frame = frame.assign(**{name: (words == pair[0]).astype("float64").reindex(frame.index)})
        assumptions.append(f"{name}: {written[pair[0]]!r} counts as 1 and {written[pair[1]]!r} as 0.")
    return frame


def _time_info(
    frame: pd.DataFrame, profile: DataProfile, spec: QuestionSpec, roles: dict[str, list[str]],
    limits: Limits, assumptions: list[str],
) -> TimeInfo | None:
    column = _one(roles, "time") or (spec.time.field if spec.time else None) or profile.time_field
    if column is None:
        return None
    if not pd.api.types.is_datetime64_any_dtype(frame[column]):
        raise SpecError(f"the time column {column!r} must hold dates, got {frame[column].dtype}")
    grain = (spec.time.grain if spec.time and spec.time.grain else None) or profile.column(column).grain
    if grain not in _PERIOD_FREQ:
        return None                                   # irregular or unknown spacing: no time-series method applies
    freq = _PERIOD_FREQ[grain]
    present = pd.PeriodIndex(frame[column].dropna(), freq=freq)
    periods = pd.period_range(present.min(), present.max(), freq=freq)
    horizon = 0
    if spec.time is not None and spec.time.end:
        horizon = max(0, (pd.Period(spec.time.end, freq=freq) - periods[-1]).n)
    season = limits.get("time_series.season_period").get(grain)
    return TimeInfo(column=column, grain=grain, freq=freq, periods=periods, season_period=season, horizon=horizon)


def _apply_time_range(frame: pd.DataFrame, spec: QuestionSpec, time: TimeInfo, assumptions: list[str]) -> pd.DataFrame:
    """Keep the question's time range. A start after the data is a forecast window, not a filter."""
    periods = pd.PeriodIndex(frame[time.column], freq=time.freq)
    keep = pd.Series(True, index=frame.index)
    if spec.time.start:
        start = pd.Period(spec.time.start, freq=time.freq)
        if start > time.periods[-1]:
            assumptions.append(f"The question's time range starts after the data ends ({time.periods[-1]}); "
                               "it was read as the period to forecast and all history was used.")
        else:
            keep &= periods >= start
    if spec.time.end:
        keep &= periods <= pd.Period(spec.time.end, freq=time.freq)
    if not keep.any():
        raise SpecError(f"the question's time range ({spec.time.start} to {spec.time.end}) holds no rows of the data")
    return frame[keep.values].reset_index(drop=True)


def _measure_context(
    frame: pd.DataFrame, profile: DataProfile, measure: Measure, inputs: RunInputs,
    duration: str | None, event: str | None, limits: Limits,
) -> MeasureContext:
    values = frame[measure.field]
    if measure.field in (duration, event):
        outcome_type = "time_to_event"
    elif measure.aggregation in _COUNTS and inputs.column_roles.get(measure.field) != "event_time":
        outcome_type = "count"
    elif _is_binary(values):
        outcome_type = "binary"
    elif pd.api.types.is_numeric_dtype(values):
        outcome_type = "continuous"
    else:
        raise SpecError(f"measure {measure.field!r} holds neither numbers nor 0/1 values ({values.dtype}); "
                        "the analysis stage cannot aggregate it")
    unit_field = duration if outcome_type == "time_to_event" else measure.field
    if inputs.domain_design in STUDY_DESIGNS:
        unit = inputs.domain_params.get("unit", "")
    else:
        unit = column_unit(unit_field, inputs.labels.get(unit_field, ""))
    targets = {t.kind: t.value for t in inputs.targets if t.measure == measure.field}
    if "lower_spec" in targets and "upper_spec" in targets and targets["lower_spec"] >= targets["upper_spec"]:
        raise SpecError(f"targets for {measure.field!r}: lower_spec must be below upper_spec")
    return MeasureContext(
        measure=measure, outcome_type=outcome_type, unit="" if outcome_type == "count" else unit,
        decimals=0 if outcome_type == "count" else _data_decimals(frame[unit_field]),
        lower_is_better=measure.field in inputs.lower_is_better, targets=targets,
    )


def _declared_measures(
    frame: pd.DataFrame, profile: DataProfile, inputs: RunInputs, limits: Limits,
) -> list[MeasureContext]:
    """One measure per declared pair, one for the change pairs together, and one for a move between states."""
    def measure_of(name: str, aggregation: str) -> MeasureContext:
        return _measure_context(frame, profile, Measure(field=name, aggregation=aggregation), inputs, None, None, limits)

    single = []
    for pair in inputs.pairs:
        for column in (pair.before, pair.after):
            _require_numeric(frame, column, f"pair {pair.id}")
        before, after = measure_of(pair.before, "mean"), measure_of(pair.after, "mean")
        if "binary" in (before.outcome_type, after.outcome_type):
            raise SpecError(f"pair {pair.id} holds 0/1 values; a paired comparison requires continuous readings")
        if before.unit and after.unit and before.unit != after.unit:
            raise SpecError(f"pair {pair.id} compares {pair.before} ({before.unit}) with {pair.after} ({after.unit}); "
                            "both columns must have the same unit")
        single.append(replace(after, pair=pair, unit=after.unit or before.unit,
                              decimals=max(after.decimals, before.decimals)))
    declared = list(single)
    changes = [m for m in single if m.pair.purpose == "change"]
    if len(changes) > 1:
        declared.insert(0, replace(changes[0], pair=None, family=tuple(m.pair for m in changes)))
    if inputs.has_transition:
        roles = _roles(inputs)
        for role in ("count", "weight"):
            for column in roles.get(role, []):
                _require_numeric(frame, column, role)
                values = frame[column].dropna()
                if (values < 0).any() or not np.isfinite(values.to_numpy(float)).all():
                    raise SpecError(f"the {role} column {column!r} must hold finite values of zero or more")
                if role == "count" and (values % 1 != 0).any():
                    raise SpecError(f"the count column {column!r} must hold whole numbers")
        declared.append(replace(measure_of(roles["state_to"][0], "count"), transition=True))
    return declared


def _data_decimals(values: pd.Series) -> int:
    """Decimals the data itself carries (at most 6), from a sample of its values."""
    present = values.dropna().astype("float64").head(200)
    for decimals in range(7):
        if ((present * 10**decimals).round() - present * 10**decimals).abs().max() < 1e-6:
            return decimals
    return 6


def dated_levels(frame: pd.DataFrame, column: str) -> list[str] | None:
    """The values of `column` from the earliest to the latest, when each value holds dates of its own and no two of these
    stretches overlap in some date column. None when no date column separates them, or two of them disagree."""
    labels, orders = frame[column].astype("string"), []
    for name in frame.columns:
        if name == column or not pd.api.types.is_datetime64_any_dtype(frame[name]):
            continue
        spans = frame[name].groupby(labels).agg(["min", "max"]).sort_values("min")
        if len(spans) > 1 and spans.notna().all(axis=None) and (spans["min"].shift(-1) > spans["max"]).iloc[:-1].all():
            orders.append([str(level) for level in spans.index])
    return orders[0] if orders and all(order == orders[0] for order in orders) else None


def goals_in(text: str, limits: Limits) -> set[float]:
    """The numbers in percent that a text calls a goal, a target or a limit."""
    return {number for number, _ in _goal_phrases(text, limits)}


def _goal_phrases(text: str, limits: Limits) -> list[tuple[float, str]]:
    return [(float(m.group(1)), m.group()) for pattern in limits.get("structure.goal_patterns")
            for m in re.finditer(pattern, text, re.IGNORECASE)]


def _goal_side(text: str, goal: float, lower_is_better: bool, limits: Limits) -> str | None:
    """Must the rate stay at or under the goal, or reach it from below? The words beside the number decide, then the
    measures the person listed as better when lower. Otherwise the direction is not known, and nothing is assumed."""
    words = " ".join(phrase for number, phrase in _goal_phrases(text, limits) if number == goal)
    named = [side for side, pattern in limits.get("structure.goal_sides").items() if re.search(pattern, words, re.IGNORECASE)]
    return named[0] if len(named) == 1 else "at_most" if not named and lower_is_better else None


def _stated_goal(spec: QuestionSpec, measures: list[MeasureContext], limits: Limits) -> float | None:
    """The goal in percent written in the question, when it names exactly one and asks about exactly one rate."""
    found = goals_in(spec.raw, limits)
    if len(found) != 1 or len(measures) != 1 or measures[0].outcome_type != "binary":
        return None
    goal = found.pop()
    return goal if 0 <= goal <= 100 else None


def _group_info(
    frame: pd.DataFrame, spec: QuestionSpec, roles: dict[str, list[str]], limits: Limits, assumptions: list[str],
) -> GroupInfo | None:
    column = _one(roles, "group")
    candidates = [b.field for b in spec.breakdowns if not spec.time or b.field != spec.time.field]
    if column is None and candidates and spec.comparison.basis in ("control", "peer", "rest"):
        column = candidates[0]
        assumptions.append(f"No column was given the role `group`; the groups compared are the values of {column}.")
    if column is None:
        return None
    levels = sorted(str(v) for v in frame[column].dropna().unique())
    if len(levels) < 2:
        raise SpecError(f"the group column {column!r} has fewer than two values ({', '.join(levels) or 'none'})")
    names = limits.get("structure.baseline_labels")
    focus = [f.value for f in spec.focus if f.field == column]
    known = [level for level in levels if level.casefold() in names]
    if known:
        baseline = known[0]
    elif len(focus) == 1 and len(levels) == 2:
        baseline = next(level for level in levels if level != focus[0])
    elif dated := dated_levels(frame, column):
        levels, baseline = dated, dated[0]
        assumptions.append(f"The values of {column} follow each other in time; the earliest, {baseline!r}, is the baseline.")
    else:
        baseline = levels[0]
        assumptions.append(f"No value of {column} is marked as the baseline; {baseline!r} (first in order) is used.")
    return GroupInfo(column=column, baseline=baseline, levels=[baseline] + [lv for lv in levels if lv != baseline])

def regression_design(frame: pd.DataFrame, group: GroupInfo | None, columns: list[str]) -> pd.DataFrame:
    """Use the comparison baseline even when it is numeric or sorts last."""
    parts = []
    if group:
        labels = frame[group.column].astype(str)
        parts.append(pd.DataFrame({f"{group.column}_{level}": (labels == level).astype(float)
                                   for level in group.others}, index=frame.index))
    if columns:
        parts.append(pd.get_dummies(frame[columns], drop_first=True, dtype=float))
    return pd.concat(parts, axis=1).astype(float)
