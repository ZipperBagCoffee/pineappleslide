"""Stage 5: the chart for one exhibit, with the record of why.

    decide(request, context) -> ChartDecision | Rejection

Three paths (D001 plan, research doc 16 section 9.2 and doc 17 section 6.3):
  requested  a chart the person asked for by name; the only way a discouraged chart is drawn
  method     the analysis method has standard output charts: one of them
  intent     decision table rows whose intent and conditions match give the candidates; hard rules and
             the items' own conditions and roles remove; intent grade, then the chart-kind priority
             list, then the registry id pick one. No weights.
A chart that is not drawable is removed when `require_drawable` is on; a method path with nothing left
falls to the intent path. After the choice, a chart the audience does not know is replaced by a familiar
alternative or gets a how-to-read note, and the five decision points (transform, chart, arrangement,
emphasis, title and annotations) are settled, each with its reason and rule ids.

Every rule is data (`registry/charts/`); this module evaluates it and has no branch on a chart, method,
field or domain name. Same inputs give the same decision: every choice among equals ends on the registry id.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from functools import cached_property, lru_cache
from typing import Any

import numpy as np
import pandas as pd

from ..analysis import load_method_registry
from ..config import read_registry_yaml
from ..specs import ChartSpec, DataProfile, Emphasis, Fact, FactLedger, QuestionSpec, RunInputs, Size
from ..units import column_unit
from ..specs.record import Candidate, ChartDecisionRecord, ComplexityAdjustment, DecisionPoint
from .handover import drawing_inputs, emphasised_groups, load_boundary, register_values
from .registry import ChartItem
from .rules import DecisionRow, HardRule, RuleTarget, evaluate
from .rules_extra import DeckRule, SelectionRules, holds
from .shape import ChartTable, ShapeContext, column_types, read_columns, semantics, table_shape

_RATE_WORDS = {"pct", "percent", "percentage", "share", "rate"}     # in a column name: the column is a rate
_UNRANKED = 10_000         # position of a chart the priority list of the intent does not name: after all named ones


# ---------------------------------------------------------------- what goes in and out

@dataclass
class ChartRequest:
    chart_id: str
    slide_id: str
    facts: list[Fact]                                  # the title fact first
    intent: str
    size: Size
    view: ChartTable | None = None                     # the table for the intent path (None: use the first linked table)
    linked: list[tuple[str, ChartTable]] = field(default_factory=list)   # method path: (chart id, table with the method's roles)
    method_id: str | None = None
    sub_question_id: str | None = None
    question_span: str | None = None
    requested: list[str] = field(default_factory=list)                   # chart ids asked for by name
    other_intents: list[str] = field(default_factory=list)               # intents to try when the first gives no chart
    annotation_fact_ids: list[str] = field(default_factory=list)
    placement: str = "body"


@dataclass
class Anchor:
    """The first chart of a comparison signature; later charts of the signature take its form (deck rule DK-1)."""

    chart_id: str
    registry_id: str
    options: dict[str, Any]


@dataclass
class SelectionContext:
    spec: QuestionSpec
    profile: DataProfile
    inputs: RunInputs
    rules: SelectionRules
    require_drawable: bool = True
    anchors: dict[tuple, Anchor] = field(default_factory=dict)
    ledger: FactLedger = field(default_factory=FactLedger)

    @cached_property
    def boundary(self):
        path = self.inputs.boundary_path
        return load_boundary(path) if path else None


@dataclass
class ChartDecision:
    spec: ChartSpec
    table: pd.DataFrame                                # the final table: every value the picture shows is in it
    record: ChartDecisionRecord
    title_fact_id: str
    annotation_fact_ids: list[str]
    shape: dict[str, Any]
    signature: tuple
    survivors: list[str]                               # registry ids that passed every rule, in rank order
    value_column: str | None                           # the column drawn on the value axis
    original: ChartSpec | None = None                  # the chart the audience rule replaced: an appendix candidate
    flags: list[str] = field(default_factory=list)     # deck-level notes for the story stage


@dataclass
class Rejection:
    chart_id: str
    reason: str
    candidates: list[Candidate]


@dataclass
class _Entry:
    item: ChartItem
    grade: int                                         # 0 recommended, 1 alternative, 2 not named by a matched row
    rows: list[str]
    options: dict[str, Any]
    view: ChartTable
    fields: dict[str, str] | None                      # None: the table cannot fill the chart
    problem: str = ""
    panel: str | None = None
    order: int = 0
    domain_match: bool = False
    required: bool = False
    prepared: Any = None
    transform: str = "raw"
    candidate: Candidate | None = None


# ---------------------------------------------------------------- tables and roles

def with_kinds(view: ChartTable, rules: SelectionRules) -> ChartTable:
    """A table whose columns the method names by chart role, with the kinds those roles imply."""
    if view.kinds or view.roles is None:
        return view
    axis, series, measures = read_columns(view, rules)
    kinds: dict[str, str] = {}
    for role, column in view.roles.items():
        kind = next((k for k, names in rules.kind_roles.items() if role in names), None)
        if kind is None and role in rules.context_roles:
            kind = "context"
        if kind:
            kinds.setdefault(column, kind)
    if axis:
        kinds.setdefault(axis, "axis")
    if series:
        kinds[series] = "series"
    for column in measures:
        kinds.setdefault(column, "measure")
    return ChartTable(frame=view.frame, types=view.types, kinds=kinds, roles=view.roles, form=view.form, metadata=view.metadata)


def fill_roles(item: ChartItem, view: ChartTable, rules: SelectionRules) -> tuple[dict[str, str] | None, str]:
    """Chart role -> column for a table the method did not map: declared role bindings first, then a
    column whose kind belongs to the role, then columns by type in table order. A column kept for another kind
    of role (interval bound, reference, context) is not taken by type; the series column is, but only by a
    required label field that nothing else fills (a chart may call its series `category` or `column`).
    Returns (fields, problem)."""
    columns, types, kinds = list(view.frame.columns), view.types, view.kinds
    reserved = {kind for kind in rules.kind_roles}
    fields: dict[str, str] = {}
    if not item.roles:
        return None, "no field contract for this item"
    semantic = semantics(view)
    if {"source", "target"} <= semantic.keys():         # a grid of flows reads from the row to the column
        semantic = {"row": semantic["source"], "column": semantic["target"], **semantic}
    if "part" in semantic and not any(r.name == "part" for r in item.roles):
        return None, "separate table parts require a layout"
    for role in item.roles:
        # An optional group must not consume a declared label, for example.
        reserved_columns = {semantic[r.name] for r in item.roles if r.name in semantic and r.name != role.name}
        free = [c for c in columns if c not in fields.values() and types[c] in role.types
                and (c not in reserved_columns or c == semantic.get(role.name))]
        by_name = [c for c in free if c == semantic.get(role.name)]
        by_kind = [c for c in free if role.name in rules.kind_roles.get(kinds.get(c, ""), [])]
        by_type = [c for c in free if kinds.get(c) not in reserved]
        if types and all(t == "Q" for t in role.types):
            by_type = [c for c in by_type if kinds.get(c, "measure") == "measure"]
        elif not role.required:
            by_type = [c for c in by_type if kinds.get(c) == "axis"]
        else:
            by_type = by_type or [c for c in free if kinds.get(c) == "series"]
        choice = (by_name or by_kind or by_type or [None])[0]
        if choice is not None:
            fields[role.name] = choice
        elif role.required:
            return None, f"no column for the field {role.name} ({'/'.join(role.types)})"
    # Bind every column of a repeatable role only after all mandatory roles
    # have their first column. Drawing functions accept value, value2, ...
    for role in item.roles:
        if role.name not in fields or role.max_count <= 1:
            continue
        first = fields[role.name]
        numbered = [semantic[f"{role.name}{n}"] for n in range(2, role.max_count + 1)
                    if f"{role.name}{n}" in semantic]
        if numbered and view.metadata.get("declared"):
            if any(types[c] not in role.types for c in numbered):
                return None, f"invalid column type for repeated field {role.name}"
            more = numbered
        else:
            more = [c for c in columns if c not in fields.values() and types[c] in role.types
                    and kinds.get(c) == kinds.get(first) and types[c] == types[first]]
        for n, column in enumerate(more[:role.max_count - 1], 2):
            fields[f"{role.name}{n}"] = column
    unused = [c for c in columns if kinds.get(c) in ("axis", "series") and c not in fields.values()
              and (view.shape is not None or view.frame[c].nunique() > 1)]
    if unused and item.roles:
        return None, f"the chart has no field for the column {unused[0]}"
    return fields, ""


def _target_matches(target: RuleTarget, item: ChartItem, options: dict[str, Any]) -> bool:
    return ((not target.archetypes or item.draw_function in target.archetypes)
            and (not target.families or item.family in target.families)
            and (not target.charts or item.id in target.charts)
            and all(options.get(key) == value for key, value in target.options.items()))


@lru_cache(maxsize=1)
def _capabilities():
    return read_registry_yaml("charts", "capabilities.yaml")["capabilities"]


def _hard_rule_fires(rule: HardRule, entry: _Entry, shape: dict[str, Any], rules: SelectionRules,
                     *, method: bool = False) -> bool:
    narrowed = bool(rule.applies_to.archetypes or rule.applies_to.families or rule.applies_to.charts or rule.applies_to.options)
    if not narrowed or not _target_matches(rule.applies_to, entry.item, entry.options):
        return False
    capability = rule.params.get("capability")
    if method:
        exempt = rule.params.get("method_exempt", {}).get(entry.item.draw_function)
        if exempt is not None and all(entry.options.get(k) == v for k, v in exempt.items()):
            return False
    required = _capabilities().get(capability, {}).get("requires_field", {}).get(entry.item.draw_function)
    if required and required not in (entry.fields or {}):
        return False
    if capability == "colour":
        # These layouts distinguish series by path or panel. They use one
        # context colour and an accent, regardless of the number of series.
        if entry.item.draw_function == "horizon":
            return False  # Series occupy separate rows. Colour encodes sign and magnitude.
        if entry.item.draw_function == "line" and entry.options.get("style") == "spaghetti":
            return False
        if entry.item.draw_function == "radar" and entry.options.get("small_multiples"):
            return False
    if capability == "area" and entry.options.get("allow_negative"):
        width = (entry.fields or {}).get("width")
        if width and not (entry.view.frame[width] < 0).any():
            return False
    if rule.exempt is not None and _target_matches(rule.exempt, entry.item, entry.options) \
            and (rule.exempt_requires is None or rules.setting(rule.exempt_requires)):
        return False
    if rule.when:
        result = holds(rule.when, shape)
        return result is True or (result is None and rule.reject_unknown)
    return not rule.when_unexpressed        # a rule on options alone fires on the match; an untestable one cannot


# ---------------------------------------------------------------- the decision

def comparison_signature(intent: str, shape: dict[str, Any], transform: str, rule: DeckRule) -> tuple:
    """DK-1 groups comparable charts identically during selection and final deck checks."""
    n = shape.get("n_categories")
    size = None if n is None else sum(n > bound for bound in rule.size_classes["value"])
    return (intent, shape.get("category_type"), (shape.get("n_series") or 1) > 1, transform, size,
            tuple(shape.get("declared_schema", ())))


class _Decision:
    def __init__(self, request: ChartRequest, context: SelectionContext):
        self.request, self.context, self.rules = replace(request), context, context.rules
        self.read_intent = request.intent
        self.lead = request.facts[0]
        focus = [f.value for f in context.spec.focus] + [f.value for f in [*self.lead.focus, *self.lead.subspace]]
        self.focus = list(dict.fromkeys(focus))
        self.shape_context = ShapeContext(spec=context.spec, profile=context.profile, inputs=context.inputs, lead=self.lead,
                                          slot_width=request.size.width, focus=self.focus)
        self.base_view = request.view or (with_kinds(request.linked[0][1], context.rules) if request.linked else None)
        self._shapes: dict[int, dict[str, Any]] = {}
        self.candidates: list[Candidate] = []
        self.variants: list[dict] = []
        self.adjustments: list[ComplexityAdjustment] = []

    # -- shape and rule tests

    def shape(self, view: ChartTable) -> dict[str, Any]:
        if id(view) in self._shapes:
            return self._shapes[id(view)]
        if view.shape is not None:
            inputs, spec = self.context.inputs, self.context.spec
            shape = {
                "audience": inputs.audience, "read_mode": spec.read_mode, "purpose": inputs.purpose, "has_boundary": False,
                "has_spec": False, "fact_type": self.lead.type, "has_focus": bool(self.focus), "basis": spec.comparison.basis,
                **view.shape}
        else:
            shape = table_shape(view, self.shape_context, self.rules)
            shape["has_spec"] = any(t.kind in ("lower_spec", "upper_spec") and t.measure == self.lead.measure
                                    for t in self.context.inputs.targets)
        # A declared observation structure differs from the same measure's aggregate comparison.
        if view.metadata.get("declared"):
            shape["declared_schema"] = sorted(view.roles)
        self._shapes[id(view)] = shape
        return shape

    def matched_rows(self, shape: dict[str, Any], view: ChartTable) -> list[DecisionRow]:
        rows = []
        for row in self.rules.table.rows_for(self.request.intent):
            if row.id in self.rules.base_guards:
                if not view.metadata.get("declared") or not self.context.inputs.table_roles.keys() <= self.rules.base_guards[row.id]:
                    continue
            if not set(self.rules.extensions.get(row.id, [])) <= semantics(view).keys():
                continue
            all_of, any_of = self.rules.row_conditions(row)
            if all_of and holds(all_of, shape) is not True:
                continue
            if any_of and not any(evaluate(c, shape) is True for c in any_of):
                continue
            rows.append(row)
        return rows

    def removal(self, entry: _Entry, *, asked: bool = False, method: bool = False) -> str | None:
        """The id of the first rule that removes the candidate, or None."""
        item, shape, rules = entry.item, self.shape(entry.view), self.rules
        if item.tier == "discouraged" and not asked:
            return "TIER"
        for need in item.needs:
            if need in rules.needs and holds(rules.needs[need], shape) is not True:
                return f"NEEDS:{need}"
        if not entry.fields or not set(entry.fields.values()) <= set(entry.view.frame):
            return "ROLES"
        for rule in rules.hard.rules:
            if rule.stage == "candidate" and _hard_rule_fires(rule, entry, shape, rules):
                return rule.id
        for rule in rules.candidate_rules:
            if rule.effect == "remove" and _target_matches(rule.applies_to, item, entry.options) \
                    and (not rule.intents or self.request.intent in rule.intents) \
                    and (not rule.when or holds(rule.when, shape) is True):
                return rule.id
        # Method links bind a computed output table. Raw observation
        # conditions belong to the input of the method, not this result.
        if not asked and not method:
            guarded = any(row in rules.base_guards for row in entry.rows)
            for condition in item.conditions:
                if (entry.panel and item.draw_function == "small_multiples" and "y2" in entry.fields
                        and condition.var == "n_series" and condition.op == ">="):
                    continue  # the lower limit on groups is for long tables
                result = evaluate(condition, shape)
                if result is False or (guarded and result is None):
                    return f"COND:{condition.var}"
        if self.context.require_drawable and item.status != "drawable":
            return "NOT-DRAWABLE"
        entry.prepared = self.prepare(entry, asked)
        options = entry.prepared[0]
        for rule in rules.hard.rules:
            if rule.stage == "spec" and _hard_rule_fires(rule, replace(entry, options=options), shape, rules,
                                                         method=method):
                return rule.id
        if entry.problem:
            return "DRAW-CONTRACT"
        return self.forbidden(replace(entry, options=options), self.matched_rows(shape, entry.view), asked)

    def note(self, entry: _Entry, removed_by: str | None) -> None:
        entry.candidate = Candidate(registry_id=entry.item.id, passed_hard_rules=removed_by is None, removed_by=removed_by)
        self.candidates.append(entry.candidate)
        self.variants.append({"rows": entry.rows, "panel": entry.panel, "options": entry.options,
                              "intent": self.request.intent, "problem": entry.problem})

    # -- candidates of each path

    def grade(self, item_id: str, rows: list[DecisionRow], shape: dict) -> tuple[int, list[str]]:
        named = [(grade, row.id) for row in rows
                 for grade, refs in enumerate((row.recommend, row.alternative))
                 if any(ref.chart == item_id and holds(ref.when, shape) is True for ref in refs)]
        return (min(g for g, _ in named), [row_id for _, row_id in named]) if named else (2, [])

    def method_entries(self) -> list[_Entry]:
        entries = []
        for order, (chart_key, view) in enumerate(self.request.linked):
            item = self.rules.registry.get(chart_key)
            # A direct ChartRequest may carry a method and role bindings without
            # the planner's table metadata. Only a unique registered link can
            # establish that contract. Never infer it from physical column names.
            if self.request.method_id and not view.metadata:
                method, _, variant = self.request.method_id.partition(":")
                registered = load_method_registry().methods.get(method)
                if registered and registered.implementation:
                    links = registered.variant(variant or None).charts
                    tables = {link.table for link in links if self.rules.registry.get(link.chart).id == item.id
                              and link.roles.keys() == (view.roles or {}).keys()}
                    if len(tables) == 1:
                        view = replace(view, metadata=self.rules.handover["tables"].get(tables.pop(), {}))
            shape = self.shape(view)
            fields = dict(view.roles or {})
            contract = self.rules.archetypes.get(item.draw_function) if item.draw_function else None
            # Some specialist items describe the raw variable, whereas the
            # linked method already supplies the archetype's computed axes.
            required_fields = [role.name for role in item.roles if role.required]
            if contract and item.tier == "specialist" and contract.table == "data":
                required_fields = [role.name for role in contract.fields if role.required]
            missing = [name for name in required_fields if name not in fields]
            matched = self.matched_rows(shape, view)
            grade, rows = self.grade(item.id, matched, shape)
            required = item.tier == "specialist" or item.placement == "appendix"
            domain = next((s.domain for s in self.rules.domain_signals if holds(s.when, shape) is True), None)
            options = dict(item.draw_options)
            for row in matched:
                match = next((ref for ref in row.recommend if ref.chart == item.id and holds(ref.when, shape)), None)
                if match:
                    options.update(match.options)
                    break
            entries.append(_Entry(item=item, grade=grade, rows=rows, options=options, view=view,
                                  fields=None if missing else fields,
                                  problem=f"the method's table has no column for {', '.join(missing)}" if missing else "",
                                  order=order, required=required, domain_match=item.domain is not None and item.domain == domain))
        return entries

    def intent_entries(self, view: ChartTable) -> tuple[list[_Entry], list[DecisionRow]]:
        shape = self.shape(view)
        rows = self.matched_rows(shape, view)
        entries = {}
        for row in rows:
            for grade, refs in ((0, row.recommend), (1, row.alternative)):
                for ref in refs:
                    item = self.rules.registry.get(ref.chart)
                    options = {**item.draw_options, **ref.options}
                    key = item.id, ref.panel, repr(sorted(options.items()))
                    fields, problem = fill_roles(item, view, self.rules)
                    if ref.panel and item.draw_function == "small_multiples":
                        axis, series, measures = read_columns(view, self.rules)
                        if axis and not series and len(measures) > 1:
                            fields = {"x": axis, "y": measures[0]}
                            fields.update({f"y{n}": c for n, c in enumerate(measures[1:], 2)})
                            options.update(panel_measure="different", value_axes="independent")
                            problem = ""
                    candidate = _Entry(item=item, grade=grade, rows=[row.id], options=options, view=view,
                                       fields=fields, problem=problem, panel=ref.panel, order=len(entries))
                    if ref.when and holds(ref.when, shape) is not True:
                        self.note(candidate, f"REF-WHEN:{row.id}")
                    elif key in entries:
                        known = entries[key]
                        known.grade = min(grade, known.grade)
                        known.rows.append(row.id)
                    else:
                        entries[key] = candidate
        return list(entries.values()), rows

    def practice_shape(self, entry: _Entry, conditions: dict) -> bool:
        if not conditions:
            return True
        shape = self.shape(entry.view)
        frame, fields = entry.prepared[5:7]
        for name, expected in conditions.items():
            value = shape.get(name)
            if name == "category_colors":
                color = fields.get("color") or semantics(entry.view).get("color")
                value = bool(color and frame[color].nunique() == shape.get("n_categories"))
            elif name == "missing_slices":
                value = bool(frame[[fields["category"], fields["value"]]].isna().any().any())
            elif name == "unequal_bins":
                centers = frame[fields["value"]].dropna().sort_values().unique()
                value = bool("count" in fields and len(centers) > 2
                             and not np.allclose(np.diff(centers), centers[1] - centers[0]))
            elif name == "crowded_legend":
                value = bool("series" in fields and shape.get("n_series", 0) >= self.rules.handover["legend_limit"]
                             and not entry.options.get("direct_labels") and entry.options.get("highlight") in (None, "none"))
            if value != expected:
                return False
        return True

    def forbidden(self, entry: _Entry, rows: list[DecisionRow], asked=False) -> str | None:
        matched = {row.id for row in rows}
        for row in self.rules.table.rows_for(self.request.intent):
            for ban in row.forbid:
                outright = ban.chart == entry.item.id and not ban.practice and not ban.options
                practice = self.rules.handover["proposed_practices"].get(ban.practice, {})
                # Structural exclusions must also fire when their own
                # row requires the opposite shape (e.g. C2 even spacing).
                if (asked or row.id not in matched) and not practice.get("shape"):
                    continue
                applies = ban.chart in (None, entry.item.id) and (
                    not practice.get("archetypes") or entry.item.draw_function in practice["archetypes"])
                options = ban.options or practice.get("options", {})
                conditions = practice.get("shape", {})
                if outright or (applies and (options or conditions)
                                and all(entry.options.get(k) == v for k, v in options.items())
                                and self.practice_shape(entry, conditions)):
                    return f"FORBID:{row.id}"
        return None

    # -- choosing

    def run(self) -> ChartDecision | Rejection:
        request, rules = self.request, self.rules
        intent_view = self.base_view
        decisive: list[str] = []

        for key in request.requested:
            item = rules.registry.get(key)
            linked = next((view for chart, view in request.linked if rules.registry.get(chart).id == item.id), None)
            if linked is not None:
                entry = _Entry(item=item, grade=0, rows=[], options=dict(item.draw_options), view=linked, fields=dict(linked.roles or {}))
            elif intent_view is not None:
                fields, problem = fill_roles(item, intent_view, rules)
                entry = _Entry(item=item, grade=0, rows=[], options=dict(item.draw_options), view=intent_view, fields=fields, problem=problem)
            else:
                continue
            removed = self.removal(entry, asked=True)
            self.note(entry, removed)
            if removed is None:
                return self.finish(entry, "requested", ["PATH-REQUESTED"], [entry],
                                   f"asked for by name ({key}); the engine's own choice was not made")

        survivors: list[_Entry] = []
        path = "method"
        if request.linked:
            for entry in self.method_entries():
                if request.intent not in entry.item.intents and not entry.required:
                    removed = "INTENT-CONFLICT"
                elif not entry.required and entry.grade == 2 and any(
                        ref.chart == entry.item.id for row in rules.table.rows_for(request.intent)
                        if row.id not in rules.base_guards     # these rows read declared observations, not method output
                        for ref in [*row.recommend, *row.alternative]):
                    removed = "REF-WHEN"
                else:
                    removed = self.removal(entry, method=True)
                self.note(entry, removed)
                if removed is None:
                    survivors.append(entry)
            survivors.sort(key=lambda e: (not e.domain_match, e.grade, self.priority_rank(e), e.order, e.item.id))
        rows: list[DecisionRow] = []
        intents = [request.intent, *[i for i in request.other_intents if i != request.intent]]
        while not survivors and intent_view is not None and intents:
            path, request.intent = "intent", intents.pop(0)
            active = intent_view
            if request.intent == "RANKING":
                axis, _, _ = read_columns(active, rules)
                if axis and active.types[axis] == "T":
                    frame = active.frame.copy()
                    frame[axis] = frame[axis].astype(str)
                    # Keep the temporal shape for row matching, treating periods as labels for ranking.
                    active = replace(active, frame=frame, types={**active.types, axis: "O"}, shape=self.shape(active))
            entries, rows = self.intent_entries(active)
            for entry in entries:
                removed = self.removal(entry)
                self.note(entry, removed)
                if removed is None:
                    survivors.append(entry)
            survivors.sort(key=lambda e: (e.grade, self.row_priority(e), self.priority_rank(e), e.item.id, -len(e.options)))
        if not survivors:
            why = "no chart is left: " + ("no decision row matched the intent and the data" if path == "intent" and not rows
                                          else "every candidate was removed")
            return Rejection(chart_id=request.chart_id, reason=why, candidates=list(self.candidates))

        decisive.append("PATH-METHOD" if path == "method" else "PATH-INTENT")
        chosen = survivors[0]
        if len(survivors) == 1:
            decisive.append("RANK-ONLY")
        else:
            first, second = survivors[0], survivors[1]
            if path == "method" and first.domain_match != second.domain_match:
                decisive.append("RANK-DOMAIN")
            elif first.grade != second.grade:
                decisive.append("RANK-GRADE")
            elif path == "intent" and self.row_priority(first) != self.row_priority(second):
                decisive.append("RANK-SCHEMA" if self.row_priority(first) < 0 else "RANK-STANDARD")
            elif self.priority_rank(first) != self.priority_rank(second):
                decisive.append("RANK-TYPE-PRIORITY")
            elif first.item.id == second.item.id and len(first.options) != len(second.options):
                decisive.append("RANK-VARIANT")
            else:
                decisive.append("RANK-ORDER")
        decisive += [row_id for row_id in chosen.rows if row_id not in decisive]

        signature = self.signature(chosen)
        anchor = self.context.anchors.get(signature)
        if anchor is not None and anchor.registry_id != chosen.item.id:
            same = next((e for e in survivors if e.item.id == anchor.registry_id), None)
            if same is not None and self.signature(same) == signature:
                chosen = same
                decisive = [decisive[0], "DK-1", *chosen.rows]
        if path == "method":
            decisive.append("METHOD-REQUIRED" if chosen.required and request.intent not in chosen.item.intents else "METHOD-MATCH")
        if request.intent != self.read_intent:
            decisive.append("INTENT-FALLBACK")
        why = self.why_chosen(chosen, path, survivors, anchor if "DK-1" in decisive else None)
        return self.finish(chosen, path, decisive, survivors, why)

    def row_priority(self, entry: _Entry) -> int:
        # Only a passing recommendation for the full declared structure guards the base rows.
        if any(row in self.rules.base_guards for row in entry.rows):
            return -1
        return int(all(row in self.rules.extensions for row in entry.rows))

    def priority_rank(self, entry: _Entry) -> int:
        rank = self.rules.priority.rank(self.request.intent, entry.item.id)
        return _UNRANKED if rank is None else rank

    def why_chosen(self, entry: _Entry, path: str, survivors: list[_Entry], anchor: Anchor | None) -> str:
        item = entry.item
        if path == "method":
            text = f"standard output chart of method {self.request.method_id} ({_alias(item)})"
        else:
            text = f"decision row(s) {', '.join(entry.rows)} for intent {self.request.intent} name it as " \
                   f"{'recommended' if entry.grade <= 0 else 'an alternative'}"
        if anchor is not None:
            return text + f"; taken instead of {survivors[0].item.id} to keep the form of chart {anchor.chart_id}, which makes the same kind of comparison"
        if len(survivors) > 1:
            text += f"; first of {len(survivors)} that passed the rules"
        return text

    def signature(self, entry: _Entry) -> tuple:
        return comparison_signature(self.request.intent, self.shape(entry.view), entry.transform, self.rules.deck["DK-1"])

    # -- the five points

    def transform_rule(self) -> tuple[str, str, str]:
        """(transform, rule id, reason) by the title fact's type (decision point 1)."""
        shape = self.shape(self.base_view) if self.base_view is not None else {}
        for rule in self.rules.transforms:
            if rule.fact_types and self.lead.type not in rule.fact_types:
                continue
            if rule.when and holds(rule.when, shape) is not True:
                continue
            return rule.transform, rule.id, rule.reason
        raise ValueError("selection.yaml transforms: no rule matched; the list needs a last rule with no conditions")

    def audience(self, entry: _Entry, survivors: list[_Entry]) -> tuple[_Entry, str | None, ChartItem | None]:
        """(entry to draw, how-to-read note, the chart it replaced) for the audience (complexity.yaml)."""
        rules, audience = self.rules, self.context.inputs.audience
        rule = rules.audiences[audience]

        def level(item: ChartItem) -> str:
            return getattr(item, rule.read) or (getattr(item, rule.fallback) if rule.fallback else None) or item.familiarity

        item = entry.item

        def note_for(chart: ChartItem) -> str:
            return rules.how_to_read.get(chart.draw_options.get("transform", "")) \
                or rules.how_to_read.get(chart.draw_function or "") or rules.how_to_read_fallback.format(
                name=chart.name_en, elements="; ".join(chart.required_elements[:3]) or "the marks named on the axes")

        if level(item) in rule.substitute and self.request.placement == "body" and item.placement != "appendix":
            # A chart the audience does not know leaves the body: first an alternative that needs nothing, else the
            # first alternative that only needs a how-to-read note. The original stays as an appendix candidate.
            view = with_kinds(entry.view, rules)
            # Use the source contract to distinguish an ordered subgroup
            # index from a second quantitative measure.
            source = rules.archetypes.get(item.draw_function)
            for role, column in (view.roles or {}).items():
                field = source.field(role)
                if (field and "O" in field.types and "Q" not in field.types
                        and pd.api.types.is_numeric_dtype(view.frame[column]) and view.frame[column].is_monotonic_increasing):
                    view = replace(view, types={**view.types, column: "O"}, kinds={**view.kinds, column: "axis"})
            usable: list[_Entry] = []
            for key in item.alternatives:
                other = rules.registry.get(key)
                fields, problem = fill_roles(other, view, rules)
                candidate = _Entry(item=other, grade=entry.grade, rows=[], options=dict(other.draw_options), view=view,
                                   fields=fields, problem=problem)
                removed = "AUD-UNFAMILIAR" if level(other) in rule.substitute else self.removal(candidate, method=entry.required)
                self.note(candidate, removed)
                if removed is None:
                    usable.append(candidate)
            plain_ones = [c for c in usable if level(c.item) not in rule.explain]
            if usable:
                candidate = (plain_ones or usable)[0]
                for alternative in usable:
                    if alternative is not candidate:
                        survivors.append(alternative)
                entry.candidate.removed_by = "AUD-SUBSTITUTE"
                entry.candidate.passed_hard_rules = False
                other = candidate.item
                self.adjustments.append(ComplexityAdjustment(
                    dial="chart_vocabulary", changed_from=item.id, changed_to=other.id,
                    because=f"audience {audience}: {item.name_en} has {rule.read} {level(item)}; {other.name_en} "
                            f"({rule.read} {level(other)}) is its first alternative that fits the table; the original is an "
                            "appendix candidate"))
                if not plain_ones:
                    self.adjustments.append(ComplexityAdjustment(
                        dial="annotation", changed_from="none", changed_to="how_to_read",
                        because=f"audience {audience}: {other.name_en} has {rule.read} {level(other)}"))
                return candidate, (None if plain_ones else note_for(other)), item
        if level(item) in rule.substitute or level(item) in rule.explain:
            self.adjustments.append(ComplexityAdjustment(
                dial="annotation", changed_from="none", changed_to="how_to_read",
                because=f"audience {audience}: {item.name_en} has {rule.read} {level(item)}"
                        + "; kept with an explanation"))
            return entry, note_for(item), None
        return entry, None, None

    def prepare(self, entry: _Entry, asked: bool):
        request, rules, lead = self.request, self.rules, self.lead
        item, shape = entry.item, self.shape(entry.view)
        archetype = rules.archetypes.get(item.draw_function) if item.draw_function else None
        # point 3 first: the options, because the transform may consume one of them
        options: dict[str, Any] = {}
        arrangement_rules: list[str] = []
        for rule in rules.arrangement:
            if rule.applies_to is not None and not _target_matches(rule.applies_to, item, {}):
                continue
            if holds(rule.when, shape) is True:
                fresh = {k: v for k, v in rule.options.items() if k not in entry.options
                         and (archetype is None or rules.archetypes.knows_option(archetype.name, k))}
                if fresh:
                    options.update(fresh)
                    arrangement_rules.append(rule.id)
        options.update(entry.options)
        for rule in rules.candidate_rules:
            if rule.effect == "set_options" and _target_matches(rule.applies_to, item, options) \
                    and (not rule.intents or request.intent in rule.intents) and (not rule.when or holds(rule.when, shape) is True):
                options.update(rule.options)
                arrangement_rules.append(rule.id)
        # point 1: the transform, applied to the table
        transform, transform_id, transform_reason = self.transform_rule()
        own_step = options.get("transform")
        item_transform = rules.item_transforms.get(own_step)
        if item_transform and item_transform != "passthrough":
            transform, transform_id = item_transform, "ITEM-TRANSFORM"
            transform_reason = f"the chart is defined on this form of the data (its data step `{own_step}`)"
            options.pop("transform")
        if (transform != "share" and options.get("value_axis") == "percent"
                and request.intent == "PART_WHOLE" and item.draw_function == "bar"):
            transform, transform_id = "share", "ITEM-TRANSFORM"
            transform_reason = "the selected bar uses a percentage axis"
        if item.draw_function in ("pareto", "ecdf") and transform == "cumulative":
            transform, transform_id = "raw", "TR-0"
            transform_reason = "the drawing function accumulates the original amounts"
            if item.draw_function == "ecdf":
                options["curve"] = "lorenz"
        frame, fields, value_column, applied, how = self.apply_transform(entry, transform)
        if not applied and transform != "raw":
            transform_reason = f"{how}, so the values are shown as they are"
            transform, transform_id = "raw", "TR-0"
        elif transform != "raw":
            transform_reason += f"; {how}"

        entry.transform = transform
        signature = self.signature(entry)
        anchor = self.context.anchors.get(signature)
        if anchor is not None and anchor.registry_id == item.id and not asked:
            inherited = {k: anchor.options[k] for k in rules.deck["DK-1"].inherit_options
                         if k in anchor.options and options.get(k) != anchor.options[k]}
            if inherited:
                options.update(inherited)
                arrangement_rules.append("DK-1")

        dropped = sorted(k for k in options if archetype is not None and not rules.archetypes.knows_option(archetype.name, k))
        options = {k: v for k, v in options.items() if k not in dropped}
        if entry.panel and archetype is not None and "panel" in archetype.options:
            inner = rules.registry.get(entry.panel).draw_function
            options["panel"] = inner if inner in archetype.option_values.get("panel", ()) else archetype.options["panel"]
        if archetype is not None and value_column is not None and _holds_number(frame[value_column], lead.value.number):
            options.setdefault("value_unit", "%" if transform == "share" else lead.value.unit)
            options.setdefault("value_decimals", lead.value.display_decimals)

        before = dict(options)
        if not frame.empty and archetype and not entry.problem:
            panel = rules.registry.get(entry.panel) if entry.panel else None
            entry.problem = drawing_inputs(panel, archetype, frame, fields, options, entry.view.metadata,
                                           request.facts, self.context.inputs, rules, transform, semantics(entry.view),
                                           boundary=lambda: self.context.boundary, size=request.size)
        if before != options:
            arrangement_rules.append("DRAW-OPTIONS")
        return options, arrangement_rules, transform, transform_id, transform_reason, frame, fields, value_column, dropped

    def finish(self, entry: _Entry, path: str, decisive: list[str], survivors: list[_Entry], why: str) -> ChartDecision:
        request, rules, lead = self.request, self.rules, self.lead
        first_choice = entry
        how_to_read, replaced = None, None
        if path != "requested":
            entry, how_to_read, replaced = self.audience(entry, survivors)
            if replaced is not None:
                decisive.append("AUD-SUBSTITUTE")
            elif how_to_read:
                decisive.append("AUD-EXPLAIN")
        item, shape = entry.item, self.shape(entry.view)
        archetype = rules.archetypes.get(item.draw_function) if item.draw_function else None

        signature = self.signature(entry)
        options, arrangement_rules, transform, transform_id, transform_reason, frame, fields, value_column, dropped = entry.prepared
        generated = register_values(self.context.ledger, request, entry.view, frame, value_column, transform,
                                    options, rules, item.draw_function, fields)
        if self.read_intent != request.intent:
            why += f"; {self.read_intent} had no usable candidate, fell back to {request.intent}"
        if "METHOD-REQUIRED" in decisive:
            why += f"; field-required output despite the read intent {self.read_intent}"

        # point 4: the emphasis
        labels = {str(v) for column in fields.values() if entry.view.types.get(column, "Q") != "Q"
                  for v in frame[column].dropna().unique()}
        named = [value for value in self.focus if value in labels]
        if not named and lead.type == "F05":
            # The leading categories whose share the title states. Beyond the limit a color would mark only some of them.
            leading = [str(value) for value in lead.params.get("categories") or ()]
            named = leading if len(leading) <= rules.emphasis_max and labels.issuperset(leading) else []
        subjects = emphasised_groups(named, fields, frame, self.context.ledger.facts)
        targets = subjects[: rules.emphasis_max]
        means = rules.emphasis_means.get(lead.type, rules.emphasis_means["default"])
        if targets:
            asked = [f.value for f in self.context.spec.focus if f.value in named]
            emphasis_reason = (f"the question singles out {', '.join(asked)}" if asked
                               else f"the title fact is about {', '.join(named[: rules.emphasis_max])}")
            if baselines := [value for value in named if value not in subjects]:
                emphasis_reason += f"; {', '.join(baselines)} is the baseline, so the group set against it is emphasised"
            emphasis_reason += f"; at most {rules.emphasis_max} targets"
        else:
            emphasis_reason = "neither the question nor the title fact names an item that is a mark of this chart"

        # point 5: title and annotations
        from ..config import load_limits
        cap = min(rules.annotation_max[self.context.inputs.audience], load_limits()["evidence_slide"]["max_annotations"])
        annotations = [fid for fid in request.annotation_fact_ids if fid != lead.id][:cap]
        title_text = f"title: {lead.id}; annotations: {', '.join(annotations) if annotations else 'none'}"

        arrangement_text = "; ".join(f"{k}={v}" for k, v in sorted(_plain(options).items())) or "drawing defaults"
        arrangement_reason = f"final options on the {path} path"
        if dropped:
            arrangement_reason += f"; unsupported and omitted: {', '.join(dropped)}"
        emphasis_reason += f"; means={means}"

        ranked = [entry] + [s for s in survivors if s is not entry and not s.candidate.removed_by]
        for rank, candidate in enumerate(ranked, start=1):
            candidate.candidate.rank = rank
        if replaced is not None:
            why += f"; replaced for the audience: {replaced.id} -> {item.id}"

        points = [
            DecisionPoint(name="transform", chosen=transform, reason=transform_reason, rules=[transform_id]),
            DecisionPoint(name="chart", chosen=f"{item.id} {item.name_en}", reason=why, rules=list(decisive)),
            DecisionPoint(name="arrangement", chosen=arrangement_text, reason=arrangement_reason, rules=arrangement_rules),
            DecisionPoint(name="emphasis", chosen=", ".join(targets) if targets else "none", reason=emphasis_reason,
                          rules=["EMP-FOCUS" if targets else "EMP-NONE", "EMP-MEANS"]),
            DecisionPoint(name="title_annotation", chosen=title_text,
                          reason=f"lead fact and selected annotations, capped at {cap} for {self.context.inputs.audience}",
                          rules=["TTL-LEAD", "TTL-CAP"]),
        ]
        intent = self.read_intent
        record = ChartDecisionRecord(
            slide_id=request.slide_id, chart_id=request.chart_id, question_span=request.question_span,
            sub_question_id=request.sub_question_id, fact_id=lead.id, path=path, intent=intent,
            read_mode=self.context.spec.read_mode, method_id=request.method_id if path == "method" else None,
            profile_snapshot=_snapshot({**shape, "candidate_variants": self.variants}, rules.setting("snapshot_significant_digits")),
            candidates=list(self.candidates), chosen=item.id,
            decisive_rules=list(decisive), points=points, complexity_adjustments=list(self.adjustments))
        spec = ChartSpec(
            id=request.chart_id, registry_id=item.id, draw_function=item.draw_function or "", options=_plain(options),
            fields=dict(fields), fact_ids=[lead.id, *annotations, *generated], transform=transform,
            emphasis=Emphasis(targets=targets, means=means), how_to_read=how_to_read, size=request.size)
        original = None
        if replaced is not None:
            for column in first_choice.prepared[5]:
                if column not in frame:
                    frame[column] = first_choice.prepared[5][column]
            original = ChartSpec(id=f"{request.chart_id}_original", registry_id=replaced.id,
                                 draw_function=replaced.draw_function or "", options=_plain(first_choice.prepared[0]),
                                 fields=first_choice.prepared[6], transform=first_choice.prepared[2], fact_ids=[lead.id], size=request.size)
        self.context.anchors.setdefault(signature, Anchor(chart_id=request.chart_id, registry_id=item.id, options=dict(options)))
        return ChartDecision(spec=spec, table=frame, record=record, title_fact_id=lead.id, annotation_fact_ids=annotations,
                             shape=shape, signature=signature, survivors=[s.item.id for s in ranked],
                             value_column=value_column, original=original)

    def holds_percentages(self, view: ChartTable, frame: pd.DataFrame, column: str) -> bool:
        """Whether the plotted column itself is a rate. The unit of the title fact says nothing about it: a share of
        62.0% is often stated over a table of raw amounts."""
        rate_units, units = self.rules.rate_units, frame.attrs.get("units", {})
        if column in units:
            return units[column] in rate_units
        if view.metadata.get("unit_from_measure"):
            return view.metadata.get("unit") in rate_units
        if unit := column_unit(column, self.context.inputs.labels.get(column, "")):
            return unit in rate_units
        if _RATE_WORDS & set(column.casefold().split("_")):
            return True
        # A table made of the facts themselves: every row is the number of a rate fact of this exhibit.
        rates = [f.value.number for f in self.request.facts if f.value.unit in rate_units]
        values = frame[column].dropna().astype(float)
        return bool(rates) and len(values) > 0 and all(np.isclose(rates, v, rtol=1e-9, atol=0.0).any() for v in values)

    def apply_transform(self, entry: _Entry, transform: str) -> tuple[pd.DataFrame, dict[str, str], str | None, bool, str]:
        """(table, fields, value column, applied, how). The table gets a new column when the transform has to be
        computed; when the method's table already holds the transformed value, the value field points at that column."""
        rules, view = self.rules, with_kinds(entry.view, self.rules)
        frame, fields = view.frame.reset_index(drop=True), dict(entry.fields or {})
        skip = set(rules.interval_roles) | set(rules.target_roles) | set(rules.context_roles) | set(rules.series_roles)
        value_role = next((role for role, column in fields.items()
                           if role not in skip and view.kinds.get(column) not in ("axis", "series") and view.types.get(column) == "Q"), None)
        if value_role is None:
            if view.form == transform:
                return frame, fields, None, True, "the table is already in this form"
            return frame, fields, None, False, "the chart has no value field"
        if frame.empty:
            return frame, fields, fields[value_role], transform == "raw", "the table has no rows"
        column = fields[value_role]
        if transform == "raw":
            return frame, fields, column, True, ""
        if transform == "share" and view.form != transform and self.holds_percentages(view, frame, column):
            return frame, fields, column, True, "the supplied rate is already a percentage"
        if view.form == transform:
            return frame, fields, column, True, f"the table is already in this form (column {column})"
        # Numeric coincidence is not evidence of a unit or a calculation.
        axis, series, _ = read_columns(view, rules)
        if transform in ("index", "cumulative") and axis:
            keys = list(dict.fromkeys(c for c in (series, axis, column) if c))
            frame = frame.sort_values(keys, kind="stable", ignore_index=True)
        values = frame[column].astype(float)
        name = f"{column}_{transform}"
        while name in frame:
            name += "_derived"
        if transform == "difference":
            if entry.options.get("fill_between") == "by_sign":
                return frame, fields, column, False, "the source series define the two edges of the shaded difference"
            reference = next((c for c in frame.columns if view.kinds.get(c) == "reference"), None)
            if reference is None:
                return frame, fields, column, False, "the table has no reference column to subtract"
            units = frame.attrs.get("units", {})
            if units.get(column) != units.get(reference):
                entry.problem = "incompatible reference units"
                return frame, fields, column, False, entry.problem
            baseline = frame[reference].astype(float)
            delta = values - baseline
            if entry.options.get("transform") == "percent_difference_to_reference":
                if baseline.eq(0).any():
                    entry.problem = "a percentage difference requires nonzero references"
                    return frame, fields, column, False, entry.problem
                delta = 100 * delta / baseline
                frame.attrs["percent_difference_to_reference"] = reference
            frame = frame.assign(**{name: delta})
            fields = {role: c for role, c in fields.items() if role not in rules.target_roles}
        elif transform == "share":
            whole = frame.groupby(axis, sort=False)[column].transform("sum") if axis and series else values.sum()
            frame = frame.assign(**{name: 100 * values / whole})
        elif transform == "cumulative":
            frame = frame.assign(**{name: frame.groupby(series, sort=False)[column].cumsum() if series else values.cumsum()})
        elif transform == "index":
            base = frame.groupby(series, sort=False)[column].transform("first") if series else values.iloc[0]
            frame = frame.assign(**{name: 100 * values / base})
        else:       # rank
            ranked = frame.groupby(axis, sort=False)[column].rank(ascending=False, method="min") if axis and series \
                else values.rank(ascending=False, method="min")
            frame = frame.assign(**{name: ranked})
        if not np.isfinite(frame.loc[values.notna(), name]).all():
            entry.problem = "non-finite transformed value"
        fields[value_role] = name
        return frame, fields, name, True, f"computed from {column} into the new column {name}"


def decide(request: ChartRequest, context: SelectionContext) -> ChartDecision | Rejection:
    return _Decision(request, context).run()


def decide_for_shape(intent: str, shape: dict[str, Any], columns: dict[str, tuple[str, str]], *, rules: SelectionRules,
                     audience: str = "practitioner", fact_type: str = "F01", read_mode: str = "summary",
                     focus: list[str] | None = None, requested: list[str] | None = None,
                     require_drawable: bool = False, size: Size | None = None) -> ChartDecision | Rejection:
    """The intent path for a stated situation instead of a real table: an intent, a data shape and the columns
    (name -> (field type, kind)). Used by the golden cases of the decision table and to ask 'which chart would
    the engine draw for data like this'."""
    from ..specs import FactValue
    from ..specs.question import FieldValue, Measure

    empty = {"T": "datetime64[ns]", "Q": "float64"}
    frame = pd.DataFrame({name: pd.Series(dtype=empty.get(kind[0], "object")) for name, kind in columns.items()})
    view = ChartTable(frame=frame, types={name: kind[0] for name, kind in columns.items()},
                      kinds={name: kind[1] for name, kind in columns.items()}, shape=dict(shape))
    lead = Fact(id="case", type=fact_type, definition="stated case", value=FactValue(number=0.0), code_ref="-",
                focus=[FieldValue(field="item", value=value) for value in focus or []])
    spec = QuestionSpec(raw="stated case", question_type="W1", intent=intent, read_mode=read_mode,
                        measures=[Measure(field="value")])
    inputs = RunInputs(question="stated case", data_path="case.csv", out_dir="out", audience=audience)
    profile = DataProfile(source="stated case", n_rows=int(shape.get("n_rows", 0)), n_cols=len(columns), columns=[])
    request = ChartRequest(chart_id="C01", slide_id="case", facts=[lead], intent=intent, view=view,
                           size=size or Size(width=1000, height=500), requested=list(requested or []))
    return decide(request, SelectionContext(spec=spec, profile=profile, inputs=inputs, rules=rules,
                                            require_drawable=require_drawable))


# ---------------------------------------------------------------- helpers

def table_view(frame: pd.DataFrame, profile: DataProfile | None = None, kinds: dict[str, str] | None = None,
               roles: dict[str, str] | None = None, form: str = "raw") -> ChartTable:
    return ChartTable(frame=frame, types=column_types(frame, profile), kinds=dict(kinds or {}), roles=roles, form=form)


def _holds_number(values: pd.Series, number: float) -> bool:
    if not pd.api.types.is_numeric_dtype(values):
        return False
    return bool(np.isclose(values.dropna().astype(float), number, rtol=1e-9, atol=0.0).any())


def _alias(item: ChartItem) -> str:
    return f"{item.id}, {item.aliases[0]}"


def _plain(value: Any) -> Any:
    from ..insight.model import plain
    return plain(value)


def _snapshot(shape: dict[str, Any], digits: int) -> dict[str, Any]:
    """The data conditions as they go into a record: plain values, floats at a fixed number of significant digits."""
    return {name: min(float(f"{value:.{digits}g}"), float(np.finfo(float).max)) if isinstance(value, float) else value
            for name, value in sorted(_plain(shape).items())}
