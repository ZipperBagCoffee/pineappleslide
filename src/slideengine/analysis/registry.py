"""Analysis method registry: the method catalog, the decision table, the premise
diagnostics and the limits, read from `registry/methods/*.yaml`.

Everything that decides which method runs, when a check fires and which number is
a threshold is data in those files. This module only gives the data a checked form.
"""

from __future__ import annotations

import importlib
from functools import lru_cache
from typing import Any, Callable, Literal

from pydantic import Field, field_validator, model_validator

from ..config import read_registry_yaml
from ..specs import Spec, SpecError, load_spec
from ..specs.fact import IntervalKind

METHOD_ID = r"^MTH-\d{3}$"
Status = Literal["implemented", "not_yet"]
QuestionKind = Literal["descriptive", "exploratory", "inferential", "predictive", "causal", "diagnostic"]
Operator = Literal["==", "!=", ">=", "<=", ">", "<", "in", "not_in", "any_in", "none_in"]


# ---------------------------------------------------------------- conditions

class Condition(Spec):
    """One testable requirement on a named value: a decision-table variable (`var`)
    or a statistic a method reports (`stat`). `value` is a literal, {limit: path} or {stat: name}."""

    var: str | None = None
    stat: str | None = None
    op: Operator
    value: Any

    @model_validator(mode="after")
    def _one_name(self) -> "Condition":
        if (self.var is None) == (self.stat is None):
            raise ValueError("a condition names exactly one of `var` or `stat`")
        if self.op in ("in", "not_in", "any_in", "none_in") and not isinstance(self.value, list):
            raise ValueError(f"op {self.op!r} needs a list value")
        if isinstance(self.value, dict) and set(self.value) not in ({"limit"}, {"stat"}):
            raise ValueError("a value written as a mapping is {limit: <path>} or {stat: <name>}")
        return self

    @property
    def name(self) -> str:
        return self.var or self.stat or ""


def holds(condition: Condition, values: dict[str, Any], limits: "Limits") -> bool:
    """Is the condition true for these values? A missing value is an error, not a silent False."""
    if condition.name not in values:
        raise SpecError(f"condition on {condition.name!r}: no such value (known: {', '.join(sorted(values))})")
    left, right = values[condition.name], condition.value
    if isinstance(right, dict):
        right = limits.get(right["limit"]) if "limit" in right else values[right["stat"]]
    op = condition.op
    if op == "==":
        return left == right
    if op == "!=":
        return left != right
    if op in ("in", "not_in"):
        return (left in right) == (op == "in")
    if op in ("any_in", "none_in"):
        return bool(set(left) & set(right)) == (op == "any_in")
    if left is None or right is None:
        return False
    return {">=": left >= right, "<=": left <= right, ">": left > right, "<": left < right}[op]


# ---------------------------------------------------------------- limits

class LimitValue(Spec):
    value: Any
    source: str = Field(min_length=1)
    proposed: bool = False


class Limits:
    """Thresholds and defaults by dotted path, e.g. `two_groups.skew_abs_min`."""

    def __init__(self, entries: dict[str, LimitValue]):
        self.entries = entries

    def get(self, path: str) -> Any:
        if path not in self.entries:
            raise SpecError(f"registry/methods/limits.yaml has no value {path!r}")
        return self.entries[path].value

    def group(self, prefix: str) -> dict[str, Any]:
        """Every value under a prefix, keyed by the rest of its path."""
        found = {path[len(prefix) + 1:]: entry.value for path, entry in self.entries.items()
                 if path.startswith(prefix + ".")}
        if not found:
            raise SpecError(f"registry/methods/limits.yaml has no group {prefix!r}")
        return found


def _flatten_limits(node: Any, path: str, out: dict[str, LimitValue]) -> None:
    if isinstance(node, dict) and "value" in node and "source" in node:
        out[path] = load_spec(LimitValue, node, f"limits.yaml {path}")
        return
    if not isinstance(node, dict):
        raise SpecError(f"limits.yaml {path}: expected a group or an entry with `value` and `source`")
    for key, child in node.items():
        _flatten_limits(child, f"{path}.{key}" if path else str(key), out)


# ---------------------------------------------------------------- catalog

class MethodRef(Spec):
    """A method named by a decision row or a diagnostic, optionally one of its variants."""

    id: str = Field(pattern=METHOD_ID)
    variant: str | None = None
    when: list[Condition] = Field(default_factory=list)   # extra conditions for a cross-check
    needs: str | None = None        # an input the engine cannot get yet: the cross-check never runs by itself
    uses: str | None = None         # a table of the main result the cross-check works on

    @model_validator(mode="before")
    @classmethod
    def _from_text(cls, data: Any) -> Any:
        return {"id": data} if isinstance(data, str) else data

    @property
    def key(self) -> str:
        return f"{self.id}:{self.variant}" if self.variant else self.id


class ReportRule(Spec):
    interval_kind: IntervalKind | Literal["none"]
    must_report: str


class TableContract(Spec):
    """A table a method hands to the drawing stage: its columns, in order."""

    columns: list[str] = Field(min_length=1)
    description: str
    optional: bool = False          # given only when the data allows it


class ChartLink(Spec):
    """A standard output chart of a method: which table feeds it and which column fills which chart role."""

    chart: str = Field(pattern=r"^(SPC|GEN|CMP)-\d{2,3}$")
    table: str
    roles: dict[str, str] = Field(default_factory=dict)   # chart role -> table column
    note: str | None = None
    # A separate companion picture led by a fact of this run, independent of numeric cell matches.
    lead_fact: str | None = None
    # Drawn only when the data gives none of the method's other tables (or not their columns): see `usable_links`.
    fallback: bool = False


def usable_links(links: list[ChartLink], tables: dict[str, Any]) -> list[ChartLink]:
    """The links of one method run. A fallback link takes part only when no ordinary link can be drawn from the tables
    this run gave, so that a comparison without its effect or its intervals still shows every group."""
    def bound(link: ChartLink) -> bool:
        table = tables.get(link.table)
        return table is not None and not table.empty and set(link.roles.values()) <= set(table.columns)

    if not any(link.fallback for link in links):
        return list(links)
    if any(bound(link) for link in links if not link.fallback and not link.lead_fact):
        return [link for link in links if not link.fallback]
    return [link for link in links if bound(link)]


class Implementation(Spec):
    function: str = Field(pattern=r"^[\w.]+:\w+$")        # "module:function"
    tables: dict[str, TableContract] = Field(default_factory=dict)
    charts: list[ChartLink] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)   # limits that always go with the method's facts

    @model_validator(mode="after")
    def _charts_use_own_tables(self) -> "Implementation":
        for link in self.charts:
            if link.table not in self.tables:
                raise ValueError(f"chart {link.chart} names table {link.table!r}, which the method does not give")
            unknown = [col for col in link.roles.values() if col not in self.tables[link.table].columns]
            if unknown:
                raise ValueError(f"chart {link.chart}: column(s) {unknown} are not in table {link.table!r}")
        return self


class ImplementedMethod(Implementation):
    id: str = Field(pattern=METHOD_ID)
    variants: dict[str, Implementation] = Field(default_factory=dict)


class MethodItem(Spec):
    """A doc 18 method or a proposed extension, with its implementation if available."""

    id: str = Field(pattern=METHOD_ID)
    proposed: bool = False
    name_en: str = Field(min_length=1)
    name_ko: str = Field(min_length=1)
    family: str
    question_types: list[QuestionKind] = Field(min_length=1)
    question_types_note: str
    data_conditions: str
    assumptions: str
    fallback: str
    fallback_method_ids: list[str] = Field(default_factory=list)
    output_facts: str
    standard_chart: str
    chart_ids: list[str] = Field(default_factory=list)
    report: ReportRule
    misuse: str
    python: str
    matlab: str
    sources: str = Field(min_length=1)
    status: Status = "not_yet"
    implementation: ImplementedMethod | None = None

    @model_validator(mode="after")
    def _status_matches(self) -> "MethodItem":
        if (self.status == "implemented") != (self.implementation is not None):
            raise ValueError("status is `implemented` exactly when an implementation is given")
        return self

    def variant(self, name: str | None) -> Implementation:
        if self.implementation is None:
            raise SpecError(f"method {self.id} is not implemented")
        if name is None:
            return self.implementation
        if name not in self.implementation.variants:
            raise SpecError(f"method {self.id} has no variant {name!r} "
                            f"(variants: {', '.join(self.implementation.variants) or 'none'})")
        return self.implementation.variants[name]

    def function_name(self, variant: str | None = None) -> str | None:
        return self.variant(variant).function if self.implementation else None


# ---------------------------------------------------------------- decision table and diagnostics

class DecisionTableInfo(Spec):
    id: str
    name: str
    source: str


class DecisionRow(Spec):
    id: str = Field(pattern=r"^[A-Z]\d{2}[a-z]?$")
    table: str
    kind: Literal["primary", "additive"] = "primary"
    question: str = Field(min_length=1)
    methods: list[MethodRef] = Field(min_length=1)
    checks: list[MethodRef] = Field(default_factory=list)
    cross_checks: list[MethodRef] = Field(default_factory=list)
    when: list[Condition] = Field(default_factory=list)
    auto: bool = True
    needs: str | None = None
    note: str | None = None
    source: str = Field(min_length=1)
    proposed: bool = False

    @model_validator(mode="after")
    def _selectable_or_explained(self) -> "DecisionRow":
        if self.auto and not self.when:
            raise ValueError("a row the engine may fire needs `when` conditions")
        if not self.auto and not self.needs:
            raise ValueError("a row with auto: false says in `needs` what the engine is missing")
        if any(c.var is None for c in self.when):
            raise ValueError("`when` conditions test decision variables (`var`)")
        return self


class DecisionTable(Spec):
    variables: dict[str, str]
    operators: list[str]
    tables: list[DecisionTableInfo]
    rows: list[DecisionRow]

    @model_validator(mode="after")
    def _consistent(self) -> "DecisionTable":
        table_ids = [t.id for t in self.tables]
        seen: set[str] = set()
        for row in self.rows:
            if row.id in seen:
                raise ValueError(f"decision row {row.id} appears more than once")
            seen.add(row.id)
            if row.table not in table_ids or not row.id.startswith(row.table):
                raise ValueError(f"decision row {row.id}: table {row.table!r} is unknown or does not match the id")
            conditions = row.when + [c for ref in row.methods + row.cross_checks for c in ref.when]
            for condition in conditions:
                if condition.var not in self.variables:
                    raise ValueError(f"decision row {row.id}: unknown variable {condition.var!r}")
        return self

    def rows_of(self, table_id: str) -> list[DecisionRow]:
        return [row for row in self.rows if row.table == table_id]


class TrustCheckText(Spec):
    id: str
    label: str
    passed_detail: str


class Diagnostic(Spec):
    id: str = Field(pattern=r"^DX-\d{2}$")
    premise: str
    methods: list[MethodRef] = Field(min_length=1)
    trigger: list[Condition] = Field(min_length=1)
    add_methods: list[MethodRef] = Field(default_factory=list)
    limitation: str = Field(min_length=1)
    trust_check: TrustCheckText | None = None
    source: str = Field(min_length=1)
    proposed: bool = False

    @field_validator("trigger")
    @classmethod
    def _stats_only(cls, trigger: list[Condition]) -> list[Condition]:
        if any(c.stat is None for c in trigger):
            raise ValueError("a diagnostic trigger tests statistics the method reports (`stat`)")
        return trigger


class DiagnosticsFile(Spec):
    diagnostics: list[Diagnostic]


# ---------------------------------------------------------------- the registry

class MethodRegistry:
    def __init__(self, methods: list[MethodItem], decision: DecisionTable,
                 diagnostics: list[Diagnostic], limits: Limits):
        self.methods = {m.id: m for m in methods}
        if len(self.methods) != len(methods):
            raise SpecError("method catalog: a method id appears more than once")
        self.decision = decision
        self.diagnostics = diagnostics
        self.limits = limits
        self._check_references()

    def get(self, method_id: str) -> MethodItem:
        if method_id not in self.methods:
            raise SpecError(f"method catalog: no method {method_id!r}")
        return self.methods[method_id]

    def is_implemented(self, ref: MethodRef) -> bool:
        item = self.get(ref.id)
        return item.implementation is not None and (ref.variant is None or ref.variant in item.implementation.variants)

    def implemented(self) -> list[MethodItem]:
        return [m for m in self.methods.values() if m.status == "implemented"]

    def automatic_keys(self) -> set[str]:
        """Reachable implementations, keeping variants and disabled cross-checks distinct."""
        pending = [ref for row in self.decision.rows if row.auto
                   for ref in row.methods + row.checks + row.cross_checks]
        reached = set()
        while pending:
            ref = pending.pop()
            if ref.needs or ref.key in reached or not self.is_implemented(ref):
                continue
            reached.add(ref.key)
            for diagnostic in self.diagnostics_for(ref):
                pending.extend(diagnostic.add_methods)
        return reached

    def not_yet(self) -> list[MethodItem]:
        return [m for m in self.methods.values() if m.status == "not_yet"]

    def function(self, ref: MethodRef) -> Callable[..., Any]:
        """The Python function behind a method (variant). A wrong name in the data is an error."""
        name = self.get(ref.id).variant(ref.variant).function
        module_name, _, function_name = name.partition(":")
        try:
            return getattr(importlib.import_module(module_name), function_name)
        except (ImportError, AttributeError) as exc:
            raise SpecError(f"method {ref.key}: function {name!r} cannot be loaded ({exc})") from None

    def diagnostics_for(self, ref: MethodRef) -> list[Diagnostic]:
        return [d for d in self.diagnostics if any(m.id == ref.id and m.variant == ref.variant for m in d.methods)]

    def _check_references(self) -> None:
        """Every method id a rule names is in the catalog; every limit a condition names exists."""
        refs = [(f"decision row {row.id}", ref) for row in self.decision.rows
                for ref in row.methods + row.checks + row.cross_checks]
        refs += [(f"diagnostic {d.id}", ref) for d in self.diagnostics for ref in d.methods + d.add_methods]
        for where, ref in refs:
            if ref.id not in self.methods:
                raise SpecError(f"{where}: method {ref.id} is not in the catalog")
        conditions = [(f"decision row {row.id}", c) for row in self.decision.rows
                      for c in row.when + [c for ref in row.methods + row.cross_checks for c in ref.when]]
        conditions += [(f"diagnostic {d.id}", c) for d in self.diagnostics for c in d.trigger]
        for where, condition in conditions:
            if isinstance(condition.value, dict) and "limit" in condition.value:
                try:
                    self.limits.get(condition.value["limit"])
                except SpecError as exc:
                    raise SpecError(f"{where}: {exc}") from None
        for diagnostic in self.diagnostics:
            for ref in diagnostic.methods + diagnostic.add_methods:
                if not self.is_implemented(ref):
                    raise SpecError(f"diagnostic {diagnostic.id}: method {ref.key} is not implemented")


@lru_cache(maxsize=None)
def load_method_registry() -> MethodRegistry:
    """Read the doc 18 catalog first, then proposed methods (D004, MTH-201 onward)."""
    implemented = {entry["id"]: entry for entry in read_registry_yaml("methods", "implemented.yaml")["methods"]}
    methods = []
    for filename in ("catalog.yaml", "extensions.yaml"):
        rows = read_registry_yaml("methods", filename)
        if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
            raise SpecError(f"{filename}: expected a list of methods")
        for raw in rows:
            entry = implemented.pop(raw.get("id"), None)
            data = {**raw, "status": "implemented" if entry else "not_yet", "implementation": entry}
            method = load_spec(MethodItem, data, f"{filename} {raw.get('id')}")
            if filename == "extensions.yaml":
                if not method.proposed or int(method.id[4:]) < 201:
                    raise SpecError(f"{filename}: {method.id} requires proposed: true and an id from MTH-201 onward")
            elif method.proposed:
                raise SpecError(f"{filename}: proposed method {method.id} belongs in extensions.yaml")
            methods.append(method)
    if implemented:
        raise SpecError(f"implemented.yaml names method(s) not in the catalog: {', '.join(sorted(implemented))}")
    decision = load_spec(DecisionTable, read_registry_yaml("methods", "decision_table.yaml"), "method decision table")
    diagnostics = load_spec(DiagnosticsFile, read_registry_yaml("methods", "diagnostics.yaml"), "method diagnostics")
    flat: dict[str, LimitValue] = {}
    _flatten_limits(read_registry_yaml("methods", "limits.yaml"), "", flat)
    return MethodRegistry(methods, decision, diagnostics.diagnostics, Limits(flat))
