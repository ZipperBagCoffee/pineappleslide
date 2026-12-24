"""Diagram rules as data: catalog, selection table, checklist, layout values, grounding rules, wording.

The files live in `registry/diagrams/`. This module is the one place that reads them; each
file is validated once when first read, and a broken file stops with the wrong fields named.
Research doc 11 (kinds, selection table, checks), docs 12 and 13 (layout, grounding).
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any, Literal, get_args

from pydantic import Field, model_validator

from ..config import read_registry_yaml
from ..draw.diagram import ICONS
from ..specs import ClaimStatus, Spec, SpecError, load_spec
from ..specs.figure import DiagramTemplate

Family = Literal["flow", "time", "tree", "matrix", "causal", "system", "study", "image", "illustration"]
InputShape = Literal["ordered_list", "graph", "hierarchy", "time", "grid", "sets", "flow_counts", "image", "views"]
Status = Literal["implemented", "not_yet"]
JudgedBy = Literal["A", "L", "H"]

TEMPLATES: tuple[str, ...] = get_args(DiagramTemplate)
N_KINDS = 35               # research doc 11, section 1 (ids counted by the parent, D001 plan Values)
N_SELECTION_ROWS = 30      # research doc 11, section 2.2
N_REJECT_RULES = 6         # research doc 11, section 2.4
N_CHECKS = 38              # research doc 11, section 6
N_AUTO_CHECKS = 31         # research doc 11, section 7 item 11


# ---------------------------------------------------------------- catalog

class DiagramItem(Spec):
    id: str = Field(pattern=r"^(FLOW|TIME|TREE|MAT|CAUS|SYS|STUDY|IMG|ILL)-\d+$")
    name_en: str = Field(min_length=1)
    name_ko: str = Field(min_length=1)
    family: Family
    conveys: str = Field(min_length=1)
    use_when: str = Field(min_length=1)
    input_shape: InputShape
    input_fields: str = Field(min_length=1)
    input_source: str = Field(min_length=1)
    required_elements: list[str] = Field(min_length=1)
    convention: str
    limit: str = Field(min_length=1)
    limit_proposed: bool
    misuse: list[str] = Field(min_length=1)
    status: Status
    template: DiagramTemplate | None
    sources: list[str] = Field(min_length=1)

    @model_validator(mode="after")
    def _implemented_names_its_template(self) -> "DiagramItem":
        if (self.status == "implemented") != (self.template is not None):
            raise ValueError("status 'implemented' needs a template, and 'not_yet' must have none")
        return self


class DiagramCatalog(Spec):
    source: str
    items: list[DiagramItem]                                        # the kinds of the research document
    additions: list[DiagramItem] = Field(default_factory=list)      # kinds the engine added later

    @property
    def every_item(self) -> list[DiagramItem]:
        return [*self.items, *self.additions]

    @model_validator(mode="after")
    def _whole_and_unique(self) -> "DiagramCatalog":
        ids = [item.id for item in self.every_item]
        if len(set(ids)) != len(ids):
            raise ValueError("diagram ids must be unique")
        if len(self.items) != N_KINDS:
            raise ValueError(f"the catalog must hold the {N_KINDS} kinds of research doc 11, found {len(self.items)}")
        templates = [item.template for item in self.every_item if item.template]
        if len(set(templates)) != len(templates):
            raise ValueError("a layout template draws exactly one diagram kind")
        return self

    def get(self, diagram_id: str) -> DiagramItem:
        for item in self.every_item:
            if item.id == diagram_id:
                return item
        raise SpecError(f"no diagram kind {diagram_id!r} in the catalog")

    def for_template(self, template: str) -> DiagramItem:
        for item in self.every_item:
            if item.template == template:
                return item
        raise SpecError(f"no diagram kind in the catalog is drawn by template {template!r}")


# ---------------------------------------------------------------- selection table

class SelectionVariant(Spec):
    when: str
    diagram: str


class SelectionRow(Spec):
    n: int = Field(ge=1)
    conveys: str = Field(pattern=r"^[a-z_]+$")
    conveys_en: str
    conveys_ko: str
    input_shape: InputShape
    input_en: str
    diagram: str | None
    chart: str | None = None
    variants: list[SelectionVariant] = Field(default_factory=list)
    otherwise: str | None

    @model_validator(mode="after")
    def _leads_somewhere(self) -> "SelectionRow":
        if self.diagram is None and self.chart is None:
            raise ValueError("a row names a diagram or the chart it sends the content to")
        return self


class RejectRule(Spec):
    id: str = Field(pattern=r"^J\d$")
    condition: str
    action: str
    enforced_by: str | None


class SelectionTable(Spec):
    source: str
    proposed: bool
    order: list[str] = Field(min_length=1)
    rows: list[SelectionRow]                                         # the rows of the research document
    additions: list[SelectionRow] = Field(default_factory=list)      # rows for the kinds the engine added later
    reject_rules: list[RejectRule]

    @model_validator(mode="after")
    def _whole_and_unique(self) -> "SelectionTable":
        if [row.n for row in self.rows] != list(range(1, N_SELECTION_ROWS + 1)):
            raise ValueError(f"rows must be numbered 1 to {N_SELECTION_ROWS} in order")
        if [row.n for row in self.additions] != list(range(N_SELECTION_ROWS + 1, len(self.every_row) + 1)):
            raise ValueError(f"additions must be numbered from {N_SELECTION_ROWS + 1} on in order")
        keys = [row.conveys for row in self.every_row]
        if len(set(keys)) != len(keys):
            raise ValueError("each row needs its own 'conveys' key")
        if [rule.id for rule in self.reject_rules] != [f"J{i}" for i in range(1, N_REJECT_RULES + 1)]:
            raise ValueError(f"reject rules must be J1 to J{N_REJECT_RULES} in order")
        return self

    @property
    def every_row(self) -> list[SelectionRow]:
        return [*self.rows, *self.additions]

    def row(self, n: int) -> SelectionRow:
        return self.every_row[n - 1]

    def row_for(self, conveys: str) -> SelectionRow:
        for row in self.every_row:
            if row.conveys == conveys:
                return row
        raise SpecError(f"no selection row conveys {conveys!r} (known: {', '.join(r.conveys for r in self.every_row)})")

    def row_for_diagram(self, diagram_id: str) -> SelectionRow:
        """The first row whose own diagram is this kind."""
        for row in self.every_row:
            if row.diagram == diagram_id:
                return row
        raise SpecError(f"no selection row leads to diagram kind {diagram_id!r}")

    def rule(self, rule_id: str) -> RejectRule:
        for rule in self.reject_rules:
            if rule.id == rule_id:
                return rule
        raise SpecError(f"no reject rule {rule_id!r}")


# ---------------------------------------------------------------- checklist

class CheckItem(Spec):
    id: str = Field(pattern=r"^G\d+$")
    section: Literal["kind", "components", "placement", "encoding"]
    judged_by: list[JudgedBy] = Field(min_length=1)
    rule: str
    text_en: str = Field(min_length=1)
    text_ko: str = Field(min_length=1)
    implemented_in: str | None
    note: str | None = None

    @property
    def automatic(self) -> bool:
        return "A" in self.judged_by


class CheckList(Spec):
    source: str
    checks: list[CheckItem]

    @model_validator(mode="after")
    def _whole(self) -> "CheckList":
        if [check.id for check in self.checks] != [f"G{i}" for i in range(1, N_CHECKS + 1)]:
            raise ValueError(f"checks must be G1 to G{N_CHECKS} in order")
        automatic = sum(check.automatic for check in self.checks)
        if automatic != N_AUTO_CHECKS:
            raise ValueError(f"research doc 11 marks {N_AUTO_CHECKS} checks as automatic, the file marks {automatic}")
        for check in self.checks:
            if check.implemented_in and not check.automatic:
                raise ValueError(f"{check.id} is not an automatic check but names code that computes it")
        return self


# ---------------------------------------------------------------- layout values

class Value(Spec):
    """One layout number with where it comes from. proposed = not a sourced threshold."""

    value: float
    source: str = Field(min_length=1)
    proposed: bool


class LayoutData(Spec):
    source: str
    operators: dict[Literal["sum", "product"], str]
    slots: dict[Literal["count_flow", "reference_text", "driver_tree"], tuple[str, str]]
    common: dict[str, Value]
    templates: dict[DiagramTemplate, dict[str, Value]]

    @model_validator(mode="after")
    def _every_template(self) -> "LayoutData":
        missing = [name for name in TEMPLATES if name not in self.templates]
        if missing:
            raise ValueError(f"no layout values for template(s) {missing}")
        return self

    def get(self, template: str, name: str) -> float:
        """A value of the template, or the common one of that name."""
        for group in (self.templates[template], self.common):          # type: ignore[index]
            if name in group:
                return group[name].value
        raise SpecError(f"registry/diagrams/layout.yaml has no value {name!r} for template {template!r}")

    def source_of(self, template: str, name: str) -> Value:
        for group in (self.templates[template], self.common):          # type: ignore[index]
            if name in group:
                return group[name]
        raise SpecError(f"registry/diagrams/layout.yaml has no value {name!r} for template {template!r}")


# ---------------------------------------------------------------- grounding rules

class QuoteMatch(Spec):
    collapse_whitespace: bool
    ignore_case: bool
    replace: dict[str, str]
    proposed: bool


class CauseEdgeRule(Spec):
    needs_randomized: bool
    needs_evidence_kind: Literal["text_span", "fact", "data"]
    needs_fact_causal_language: bool
    lowered_to: ClaimStatus


class ClaimStatusRules(Spec):
    dashed: list[ClaimStatus]
    cause_edge: CauseEdgeRule


class StatusWords(Spec):
    """How texts say where a result comes from: regular expressions, one per status."""

    recorded: str
    recalculated: str
    simulated: str
    untested: str


class ProposalRules(Spec):
    max_format_retries: int = Field(ge=0)
    evidence_ref: str = Field(min_length=1)


class GroundingRules(Spec):
    quote_match: QuoteMatch
    profile_counts: dict[str, str]
    claim_status: ClaimStatusRules
    status_words: StatusWords
    line_words: str = Field(min_length=1)            # regular expression: the text speaks of a line, slope or trend
    denied_before: str = Field(min_length=1)
    denied_after: str = Field(min_length=1)
    above_words: str = Field(min_length=1)           # the judged item looks to be above the reference
    below_words: str = Field(min_length=1)
    opposite_words: tuple[str, str]                  # two sides, but which of them is up depends on what is measured
    number_words: dict[int, str]                    # number -> regular expression of the words for it
    proposal: ProposalRules

    @model_validator(mode="after")
    def _known_counts(self) -> "GroundingRules":
        if set(self.profile_counts) != {"@rows_in_file", "@rows_analysed", "@rows_removed"}:
            raise ValueError("profile_counts must define @rows_in_file, @rows_analysed and @rows_removed")
        return self


# ---------------------------------------------------------------- readers

def _load(model: type[Any], name: str) -> Any:
    return load_spec(model, read_registry_yaml("diagrams", name), f"registry/diagrams/{name}")


@lru_cache(maxsize=None)
def load_catalog() -> DiagramCatalog:
    return _load(DiagramCatalog, "catalog.yaml")


@lru_cache(maxsize=None)
def load_selection_table() -> SelectionTable:
    table: SelectionTable = _load(SelectionTable, "selection.yaml")
    known = {item.id for item in load_catalog().every_item}
    named = [(row.n, d) for row in table.every_row for d in [row.diagram, *(v.diagram for v in row.variants)] if d]
    unknown = [f"row {n}: {diagram}" for n, diagram in named if diagram not in known]
    if unknown:
        raise SpecError("registry/diagrams/selection.yaml names diagram kinds that are not in the catalog: "
                        + ", ".join(unknown))
    return table


@lru_cache(maxsize=None)
def load_checks() -> CheckList:
    return _load(CheckList, "checks.yaml")


@lru_cache(maxsize=None)
def load_layout() -> LayoutData:
    return _load(LayoutData, "layout.yaml")


@lru_cache(maxsize=None)
def load_grounding() -> GroundingRules:
    return _load(GroundingRules, "grounding.yaml")


@lru_cache(maxsize=None)
def load_icons() -> dict[str, str]:
    """Pictogram name -> what it depicts. The shapes are in draw/diagram.py (ICONS)."""
    depicts = read_registry_yaml("diagrams", "icons.yaml")["icons"]
    if set(depicts) != set(ICONS):
        raise SpecError("registry/diagrams/icons.yaml and draw/diagram.py do not name the same pictograms: "
                        + ", ".join(sorted(set(depicts) ^ set(ICONS))))
    return {name: str(text) for name, text in depicts.items()}


@lru_cache(maxsize=None)
def load_prompts() -> dict[str, Any]:
    data = read_registry_yaml("diagrams", "prompts.yaml")
    missing = [key for key in ("diagram_structure", "diagram_structure_retry", "structures") if key not in data]
    unknown = [name for name in data.get("structures", {}) if name not in TEMPLATES]
    if missing or unknown:
        raise SpecError(f"registry/diagrams/prompts.yaml: missing {missing}, unknown templates {unknown}")
    return data


def wording(language: str, *keys: str) -> str:
    """One fixed phrase the engine puts into a diagram. An unknown language is an error, not a silent fallback."""
    data = read_registry_yaml("diagrams", "wording.yaml")
    if language not in data:
        raise SpecError(f"registry/diagrams/wording.yaml has no wording for language {language!r} "
                        f"(available: {', '.join(sorted(data))})")
    value: Any = data[language]
    for key in keys:
        if not isinstance(value, dict) or key not in value:
            raise SpecError(f"registry/diagrams/wording.yaml: {language}.{'.'.join(keys)} is missing")
        value = value[key]
    return str(value)
