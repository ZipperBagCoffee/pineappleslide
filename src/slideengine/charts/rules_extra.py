"""Everything chart selection evaluates, read once: the registry, the decision table with its
added conditions, the hard rules, the priority list, and the rule files of ticket D001_T010
(`selection.yaml`, `decision_table_extra.yaml`, `complexity.yaml`, `deck_rules.yaml`).

`rules.py` (ticket D001_T004) owns the formats of the first three; this module gives the new
files a checked form and puts all of it behind one object, so that selection code has no numbers
and no names of its own.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Mapping

from pydantic import Field, model_validator

from ..config import read_registry_yaml
from ..specs import INTENTS, Fact, Spec, SpecError, load_spec
from .archetypes import Archetypes, load_archetypes
from .registry import SHAPE_VARS, ChartRegistry, Op, load_chart_registry
from .rules import (
    DecisionRow,
    DecisionTable,
    HardRules,
    RuleTarget,
    TypePriority,
    evaluate,
    load_decision_table,
    load_hard_rules,
    load_type_priority,
)

_EXTRA: set[str] = set()        # extra variable names of selection.yaml, set before any condition is read


class ExtraCondition(Spec):
    """A condition on a data-shape variable or on an extra selection variable (selection.yaml)."""

    var: str
    op: Op
    value: Any
    proposed: bool = True
    note: str | None = None
    unknown_passes: bool = False    # when the variable is not known the condition counts as met (for "unless" conditions)

    @model_validator(mode="after")
    def _known(self) -> "ExtraCondition":
        if self.var not in SHAPE_VARS and self.var not in _EXTRA:
            raise ValueError(f"unknown variable {self.var!r}: neither a data-shape variable nor an extra variable of selection.yaml")
        if self.op == "between" and not (isinstance(self.value, list) and len(self.value) == 2):
            raise ValueError("op 'between' needs value [low, high]")
        if self.op in ("in", "not_in") and not isinstance(self.value, list):
            raise ValueError(f"op {self.op!r} needs a list value")
        return self


def holds(conditions: list[Any], shape: Mapping[str, Any]) -> bool | None:
    """True when every condition holds, False when one fails, None when none fails but one is unknown."""
    results = [evaluate(condition, shape) for condition in conditions]
    results = [True if result is None and getattr(condition, "unknown_passes", False) else result
               for condition, result in zip(conditions, results)]
    if any(result is False for result in results):
        return False
    return None if any(result is None for result in results) else True


class RowExtra(Spec):
    when: list[ExtraCondition] = Field(default_factory=list)
    when_any: list[ExtraCondition] = Field(default_factory=list)


class TransformRule(Spec):
    id: str
    fact_types: list[str]
    when: list[ExtraCondition] = Field(default_factory=list)
    transform: str
    reason: str


class CandidateRule(Spec):
    id: str
    description: str
    when: list[ExtraCondition] = Field(default_factory=list)
    intents: list[str] = Field(default_factory=list)
    applies_to: RuleTarget
    effect: str = Field(pattern=r"^(remove|set_options)$")
    options: dict[str, Any] = Field(default_factory=dict)


class ArrangementRule(Spec):
    id: str
    description: str
    when: list[ExtraCondition]
    options: dict[str, Any]
    applies_to: RuleTarget | None = None


class DomainSignal(Spec):
    domain: str
    when: list[ExtraCondition]


class AudienceRule(Spec):
    read: str = Field(pattern=r"^familiarity(_expert)?$")
    fallback: str | None = Field(default=None, pattern=r"^familiarity(_expert)?$")
    substitute: list[str] = Field(default_factory=list)
    explain: list[str] = Field(default_factory=list)


class DeckRule(Spec):
    id: str = Field(pattern=r"^DK-\d$")
    name: str
    description: str
    proposed: bool
    source: str
    signature: list[str] = Field(default_factory=list)
    inherit_options: list[str] = Field(default_factory=list)
    size_classes: dict[str, Any] | None = None
    counted: list[str] = Field(default_factory=list)
    max_changes: dict[str, Any] | None = None


def _sourced(node: Any, where: str) -> Any:
    if not isinstance(node, dict) or "value" not in node or not node.get("source"):
        raise SpecError(f"{where}: expected an entry with `value` and `source`")
    return node["value"]


@dataclass(frozen=True)
class SelectionRules:
    registry: ChartRegistry
    handover: dict[str, Any]
    extensions: dict[str, list[str]]
    base_guards: dict[str, set[str]]  # exact declared bindings, including optional roles
    archetypes: Archetypes
    table: DecisionTable
    row_extra: dict[str, RowExtra]
    hard: HardRules
    priority: TypePriority
    settings: dict[str, Any]
    extra_variables: dict[str, str]
    kind_roles: dict[str, list[str]]
    interval_roles: list[str]
    target_roles: list[str]
    series_roles: list[str]
    context_roles: list[str]
    fact_intents: dict[str, list[str]]
    domain_signals: list[DomainSignal]
    transforms: list[TransformRule]
    candidate_rules: list[CandidateRule]
    arrangement: list[ArrangementRule]
    emphasis_max: int
    emphasis_means: dict[str, str]
    whole: dict[str, list[str]]
    rate_units: list[str]
    outlier_iqr_multiplier: float
    needs: dict[str, list[ExtraCondition]]
    item_transforms: dict[str, str]
    engine_rules: dict[str, str]
    audiences: dict[str, AudienceRule]
    annotation_max: dict[str, int]
    how_to_read: dict[str, str]
    how_to_read_fallback: str
    deck: dict[str, DeckRule]

    def setting(self, name: str) -> Any:
        if name not in self.settings:
            raise SpecError(f"registry/charts/selection.yaml has no setting {name!r}")
        return self.settings[name]

    def sums_to_whole(self, fact: Fact) -> bool | None:
        """Is the sum of the values a chart of this fact shows a meaningful whole? None = cannot tell."""
        whole = self.whole
        if fact.type in whole["share_fact_types"] or fact.aggregation in whole["additive_aggregations"]:
            return True
        if fact.type in whole["other_fact_types"] or fact.aggregation in whole["other_aggregations"]:
            return False
        return None

    def row_conditions(self, row: DecisionRow) -> tuple[list[Any], list[Any]]:
        """(all-of, any-of) conditions of a decision row: its own plus the added ones."""
        extra = self.row_extra.get(row.id, RowExtra())
        return [*row.when, *extra.when], [*row.when_any, *extra.when_any]

    def rule_text(self, rule_id: str) -> str:
        """The sentence a readable record prints for a rule id."""
        head = rule_id.split(":")[0]
        if head in self.engine_rules:
            return self.engine_rules[head]
        for rule in self.hard.rules:
            if rule.id == rule_id:
                return rule.description
        for row in self.table.rows:
            if row.id == rule_id:
                return f"decision row {row.id} ({row.intent}): {row.when_text}"
        for group in (self.transforms, self.candidate_rules, self.arrangement):
            for rule in group:
                if rule.id == rule_id:
                    return getattr(rule, "description", None) or rule.reason
        if rule_id in self.deck:
            return self.deck[rule_id].description
        return rule_id


@lru_cache(maxsize=None)
def load_selection_rules() -> SelectionRules:
    registry, archetypes = load_chart_registry(), load_archetypes()
    raw = read_registry_yaml("charts", "selection.yaml")
    _EXTRA.clear()
    _EXTRA.update(raw["extra_variables"])
    where = "registry/charts/selection.yaml"

    table = load_decision_table(registry)
    additions = read_registry_yaml("charts", "decision_table_extra.yaml")
    extra_raw = additions["rows"]
    extensions = {}
    base_guards = {}
    for row in additions["extensions"]:
        if not row["proposed"] or not (row["roles"] or row["when"]):
            raise SpecError(f"missing conditions or provenance: {row}")
        item = registry.get(row["chart"])
        extensions[row["id"]] = row["roles"]
        if row.get("guard_base"):
            base_guards[row["id"]] = set(row["roles"]) | set(row.get("optional_roles", []))
        table.rows.append(DecisionRow(id=row["id"], intent=row["intent"], when=row["when"],
                                      when_text=f"roles {row['roles']}, conditions {row['when']}",
                                      recommend=[{"chart": item.id}], source=["doc 14, proposed refinement"]))
    known_rows = {row.id for row in table.rows}
    unknown = sorted(set(extra_raw) - known_rows)
    if unknown:
        raise SpecError(f"registry/charts/decision_table_extra.yaml names row(s) the decision table does not have: {', '.join(unknown)}")
    row_extra = {row_id: load_spec(RowExtra, data, f"decision_table_extra.yaml row {row_id}") for row_id, data in extra_raw.items()}

    roles = raw["table_roles"]
    fact_intents = _sourced(raw["fact_intents"], f"{where} fact_intents")
    bad = sorted({i for intents in fact_intents.values() for i in intents} - set(INTENTS))
    if bad:
        raise SpecError(f"{where} fact_intents: unknown intent(s) {', '.join(bad)}")
    emphasis = raw["emphasis"]
    candidate_rules = [load_spec(CandidateRule, r, f"{where} candidate rule {r.get('id')}") for r in raw["candidate_rules"]["rules"]]
    names = {a for a in archetypes.by_name}
    for rule in candidate_rules:
        missing = [a for a in rule.applies_to.archetypes if a not in names]
        if missing:
            raise SpecError(f"{where} candidate rule {rule.id}: unknown archetype(s) {', '.join(missing)}")

    complexity = read_registry_yaml("charts", "complexity.yaml")
    audiences = {name: load_spec(AudienceRule, data, f"complexity.yaml audience {name}")
                 for name, data in complexity["familiarity"]["audiences"].items()}
    how = complexity["how_to_read"]
    missing = [a for a in how["by_archetype"] if a not in names]
    if missing:
        raise SpecError(f"registry/charts/complexity.yaml how_to_read: unknown archetype(s) {', '.join(missing)}")

    deck_raw = read_registry_yaml("charts", "deck_rules.yaml")["rules"]
    deck = {r["id"]: load_spec(DeckRule, r, f"deck_rules.yaml {r.get('id')}") for r in deck_raw}

    return SelectionRules(
        handover=raw["handover"], extensions=extensions, base_guards=base_guards,
        registry=registry, archetypes=archetypes, table=table, row_extra=row_extra, hard=load_hard_rules(registry),
        priority=load_type_priority(registry),
        settings={name: _sourced(entry, f"{where} settings.{name}") for name, entry in raw["settings"].items()},
        extra_variables=dict(raw["extra_variables"]),
        kind_roles=_sourced(roles["kind_roles"], f"{where} table_roles.kind_roles"),
        interval_roles=_sourced(roles["interval_roles"], f"{where} table_roles.interval_roles"),
        target_roles=_sourced(roles["target_roles"], f"{where} table_roles.target_roles"),
        series_roles=_sourced(roles["series_roles"], f"{where} table_roles.series_roles"),
        context_roles=_sourced(roles["context_roles"], f"{where} table_roles.context_roles"),
        fact_intents=fact_intents,
        domain_signals=[load_spec(DomainSignal, r, f"{where} domain signal") for r in raw["domain_signals"]["rules"]],
        transforms=[load_spec(TransformRule, r, f"{where} transform rule {r.get('id')}") for r in raw["transforms"]["rules"]],
        candidate_rules=candidate_rules,
        arrangement=[load_spec(ArrangementRule, r, f"{where} arrangement rule {r.get('id')}") for r in raw["arrangement"]["rules"]],
        emphasis_max=int(_sourced(emphasis["max_targets"], f"{where} emphasis.max_targets")),
        emphasis_means=_sourced(emphasis["means"], f"{where} emphasis.means"),
        whole={key: list(raw["whole"][key]) for key in ("additive_aggregations", "share_fact_types", "other_aggregations", "other_fact_types")},
        rate_units=_sourced(raw["rate_units"], f"{where} rate_units"),
        outlier_iqr_multiplier=float(_sourced(raw["outlier_iqr_multiplier"], f"{where} outlier_iqr_multiplier")),
        needs={need: [load_spec(ExtraCondition, c, f"{where} needs.{need}") for c in conditions]
               for need, conditions in raw["needs"]["checks"].items()},
        item_transforms=_sourced(raw["item_transforms"], f"{where} item_transforms"),
        engine_rules=dict(raw["engine_rules"]),
        audiences=audiences,
        annotation_max=_sourced(complexity["annotation_max"], "registry/charts/complexity.yaml annotation_max"),
        how_to_read={**how["by_archetype"], **how["by_transform"]}, how_to_read_fallback=how["fallback"], deck=deck,
    )
