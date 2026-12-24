"""Rule data of the intent path: decision table, hard rules, chart-kind priority.

The intent path (D001 plan) collects candidates from the decision table, removes
those a hard rule forbids, then picks one by intent grade and the priority list.
This module only defines the formats, reads the three data files in
`registry/charts/` and evaluates one condition; the selection itself lives elsewhere.

Every chart is named by its registry id (CH-####). Reading a file fails when it
names a chart or a drawing archetype the registry does not have.
"""

from __future__ import annotations

from numbers import Real
from typing import Any, Literal, Mapping

from pydantic import Field, model_validator

from ..config import read_registry_yaml
from ..specs import INTENTS, Intent, Spec, SpecError, load_spec
from .registry import ChartRegistry, Condition, load_chart_registry

CHART_ID = r"^CH-\d{4}$"


# ---------------------------------------------------------------- condition evaluation

def evaluate(condition: Condition, shape: Mapping[str, Any]) -> bool | None:
    """Test one condition against a data shape (variable name -> value).

    Returns None when the shape does not carry the variable: unknown, not false.
    """
    actual = shape.get(condition.var)
    if actual is None:
        return None
    op, expected = condition.op, condition.value
    if op == "==":
        return actual == expected
    if op == "!=":
        return actual != expected
    if op == "in":
        return actual in expected
    if op == "not_in":
        return actual not in expected
    if op == "between":
        low, high = expected
        _need_numbers(condition, actual, low, high)
        return low <= actual <= high
    _need_numbers(condition, actual, expected)
    if op == "<=":
        return actual <= expected
    if op == ">=":
        return actual >= expected
    if op == "<":
        return actual < expected
    return actual > expected          # op == ">", the last member of Op


def _need_numbers(condition: Condition, *values: Any) -> None:
    for value in values:
        if isinstance(value, bool) or not isinstance(value, Real):
            raise SpecError(
                f"condition {condition.var} {condition.op} {condition.value!r}: "
                f"an ordering test needs numbers, got {value!r}"
            )


# ---------------------------------------------------------------- decision table

class ChartRef(Spec):
    """One recommended or alternative chart of a decision row."""

    chart: str = Field(pattern=CHART_ID)
    panel: str | None = Field(default=None, pattern=CHART_ID)   # for a composite form: the chart in its panels
    options: dict[str, Any] = Field(default_factory=dict)        # draw options the row asks for
    when: list[Condition] = Field(default_factory=list)          # extra conditions for this entry only
    note: str | None = None


class Forbidden(Spec):
    """What a decision row forbids: a chart, a way of drawing, or both."""

    chart: str | None = Field(default=None, pattern=CHART_ID)
    options: dict[str, Any] = Field(default_factory=dict)
    practice: str | None = None

    @model_validator(mode="after")
    def _says_something(self) -> "Forbidden":
        if self.chart is None and not self.practice:
            raise ValueError("a forbidden entry names a chart, a practice, or both")
        return self


class DecisionRow(Spec):
    """One row of research doc 08, section 2.2: intent x data condition -> candidates."""

    id: str = Field(pattern=r"^[A-KX]\d{1,2}$")                   # the row id of doc 08
    intent: Intent
    when_text: str                                               # the source condition, in words
    when: list[Condition] = Field(default_factory=list)          # all must hold
    when_any: list[Condition] = Field(default_factory=list)      # at least one must hold (an "or" in the source)
    when_unexpressed: list[str] = Field(default_factory=list)    # parts no data-shape variable can test yet
    when_any_unexpressed: list[str] = Field(default_factory=list)   # untestable members of the "or"
    recommend: list[ChartRef] = Field(min_length=1)
    alternative: list[ChartRef] = Field(default_factory=list)
    forbid: list[Forbidden] = Field(default_factory=list)
    unmapped: list[str] = Field(default_factory=list)            # charts of the source row with no registry item
    source: list[str] = Field(min_length=1)
    notes: str | None = None

    def chart_ids(self) -> list[str]:
        ids: list[str] = []
        for ref in [*self.recommend, *self.alternative]:
            ids.append(ref.chart)
            if ref.panel:
                ids.append(ref.panel)
        ids.extend(entry.chart for entry in self.forbid if entry.chart)
        return ids


class DecisionTable(Spec):
    source: str
    hit_policy: Literal["collect"]          # every matching row adds its candidates (doc 16, section 7.2)
    rows: list[DecisionRow] = Field(min_length=1)

    @model_validator(mode="after")
    def _unique_rows(self) -> "DecisionTable":
        seen: set[str] = set()
        for row in self.rows:
            if row.id in seen:
                raise ValueError(f"decision row {row.id} appears more than once")
            seen.add(row.id)
        return self

    def rows_for(self, intent: str) -> list[DecisionRow]:
        return [row for row in self.rows if row.intent == intent]


# ---------------------------------------------------------------- hard rules

class RuleTarget(Spec):
    """Which candidates a rule concerns. Empty lists mean "any"."""

    archetypes: list[str] = Field(default_factory=list)          # draw_function names
    families: list[str] = Field(default_factory=list)
    charts: list[str] = Field(default_factory=list)              # registry ids
    options: dict[str, Any] = Field(default_factory=dict)        # only candidates drawn with these options


class HardRule(Spec):
    """A rule that removes a candidate outright (doc 16, section 9.2 item 4)."""

    id: str = Field(pattern=r"^HR-\d{2}$")
    name: str = Field(pattern=r"^[a-z][a-z0-9_]*$")
    description: str
    reject_unknown: bool = False
    stage: Literal["candidate", "spec"]     # candidate: tested on the data shape; spec: on the chart's options
    applies_to: RuleTarget
    when: list[Condition] = Field(default_factory=list)          # all must hold; empty = whenever the target matches
    when_unexpressed: list[str] = Field(default_factory=list)    # parts no data-shape variable can test yet
    params: dict[str, Any] = Field(default_factory=dict)         # thresholds of a spec-stage check
    effect: Literal["remove"]
    exempt: RuleTarget | None = None                             # candidates the rule lets through
    exempt_requires: str | None = None                           # the exemption counts only when this setting is on
    proposed: bool = False
    source: list[str] = Field(min_length=1)
    notes: str | None = None

    @model_validator(mode="after")
    def _exemption_is_complete(self) -> "HardRule":
        if self.exempt_requires and self.exempt is None:
            raise ValueError("exempt_requires needs an exempt target")
        return self


class HardRules(Spec):
    source: str
    rules: list[HardRule] = Field(min_length=1)

    @model_validator(mode="after")
    def _unique_rules(self) -> "HardRules":
        ids = [rule.id for rule in self.rules]
        names = [rule.name for rule in self.rules]
        for kind, values in (("id", ids), ("name", names)):
            repeated = sorted({value for value in values if values.count(value) > 1})
            if repeated:
                raise ValueError(f"hard rule {kind} appears more than once: {', '.join(repeated)}")
        return self


# ---------------------------------------------------------------- chart-kind priority

class TypePriority(Spec):
    """Per intent, the order in which chart kinds win a tie. No weights (doc 16, section 9.2 item 5)."""

    proposed: bool
    basis: str
    source: list[str] = Field(min_length=1)
    order: dict[Intent, list[str]]

    @model_validator(mode="after")
    def _complete_and_unique(self) -> "TypePriority":
        missing = [intent for intent in INTENTS if intent not in self.order]
        if missing:
            raise ValueError(f"no priority list for intent(s): {', '.join(missing)}")
        for intent, charts in self.order.items():
            repeated = sorted({chart for chart in charts if charts.count(chart) > 1})
            if repeated:
                raise ValueError(f"{intent}: chart listed more than once: {', '.join(repeated)}")
        return self

    def rank(self, intent: str, chart: str) -> int | None:
        """Position of a chart in the intent's list (0 = first); None when it is not listed."""
        charts = self.order[intent]
        return charts.index(chart) if chart in charts else None


# ---------------------------------------------------------------- reading

def load_decision_table(registry: ChartRegistry | None = None) -> DecisionTable:
    registry = registry or load_chart_registry()
    table = load_spec(DecisionTable, read_registry_yaml("charts", "decision_table.yaml"), "chart decision table")
    problems = [
        f"row {row.id}: chart {chart} is not in the registry"
        for row in table.rows for chart in row.chart_ids() if not _is_registry_id(registry, chart)
    ]
    _fail_if(problems, "chart decision table")
    return table


def load_hard_rules(registry: ChartRegistry | None = None) -> HardRules:
    registry = registry or load_chart_registry()
    rules = load_spec(HardRules, read_registry_yaml("charts", "hard_rules.yaml"), "chart hard rules")
    archetypes = {item.draw_function for item in registry.items if item.draw_function}
    from .archetypes import load_archetypes
    contract = load_archetypes().by_name
    capabilities = read_registry_yaml("charts", "capabilities.yaml")["capabilities"]
    for rule in rules.rules:
        if "capability" not in rule.params:
            continue
        cap = capabilities[rule.params["capability"]]
        unknown = set(cap.get("tags", [])) - contract.keys()
        if unknown:
            raise SpecError(f"unknown archetype tags {unknown}")
        rule.applies_to.archetypes = sorted(name for name in archetypes if
            name not in cap.get("exclude", []) and (name in cap.get("tags", []) or any(f.name in cap.get("fields", []) for f in contract[name].fields)
            or any(key in contract[name].options for key in cap.get("options", []))
            or any(name.endswith(suffix) for suffix in cap.get("suffixes", []))))
    families = {item.family for item in registry.items}
    problems: list[str] = []
    for rule in rules.rules:
        for target in (rule.applies_to, rule.exempt):
            if target is None:
                continue
            problems += [f"{rule.id}: no chart is drawn by archetype {name!r}"
                         for name in target.archetypes if name not in archetypes]
            problems += [f"{rule.id}: no chart belongs to family {name!r}"
                         for name in target.families if name not in families]
            problems += [f"{rule.id}: chart {chart} is not in the registry"
                         for chart in target.charts if not _is_registry_id(registry, chart)]
    _fail_if(problems, "chart hard rules")
    return rules


def load_type_priority(registry: ChartRegistry | None = None) -> TypePriority:
    registry = registry or load_chart_registry()
    priority = load_spec(TypePriority, read_registry_yaml("charts", "type_priority.yaml"), "chart type priority")
    problems = [
        f"{intent}: chart {chart} is not in the registry"
        for intent, charts in priority.order.items() for chart in charts if not _is_registry_id(registry, chart)
    ]
    _fail_if(problems, "chart type priority")
    return priority


def _is_registry_id(registry: ChartRegistry, chart: str) -> bool:
    """True only for a registry id; a source id (alias) does not count."""
    return registry.has(chart) and registry.get(chart).id == chart


def _fail_if(problems: list[str], what: str) -> None:
    if problems:
        raise SpecError("\n".join([f"{what}: {len(problems)} broken reference(s)", *(f"  - {p}" for p in problems)]))
