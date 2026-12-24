"""Decides whether a diagram goes into the deck, for the three cases of the D001 plan.

    count_flow      the checks slide shows how the data was filtered: rows in the file ->
                    rows removed -> rows analysed, plus any later filtering steps of the analysis
    reference_text  the person gave a reference text, and an order, structure or relation in it
                    helps to answer the question (the model reads the text; the table decides the kind)
    driver_tree     the analysis found a metric that is the sum or the product of other facts

and for a report of several sections (compose.py):

    explanation     its reader would have to piece a relation together from sentences (the model says which and where)

Each decision records which row of the selection table (registry/diagrams/selection.yaml) fired,
and when no diagram is made, why and under which reject rule. A decision that includes a
diagram carries its structure (a DiagramSpec without coordinates); grounding and placement
come after (ground.py, layout.py).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

from ..specs import DataProfile, DiagramSpec, Fact, FactLedger, RunInputs, SpecError, load_spec
from ..specs.figure import Size
from .propose import Explanation, Proposal, explanation_templates, text_templates
from .registry import load_catalog, load_layout, load_selection_table, wording

Case = Literal["count_flow", "reference_text", "driver_tree", "explanation"]
PARTS_KEY = "parts"         # Fact.params key that states a decomposition: {"operator": "sum" | "product", "of": [fact ids]}


@dataclass
class Decision:
    case: Case
    include: bool
    reason: str                              # why a diagram is made, or why not
    selection_row: int | None = None         # row of the selection table that fired
    reject_rule: str | None = None           # J1..J6 when a reject rule stopped it
    registry_id: str | None = None           # diagram kind (catalog id)
    spec: DiagramSpec | None = None

    def line(self) -> str:
        row = f"selection row {self.selection_row}" if self.selection_row else "no selection row"
        kind = f" -> {self.registry_id}" if self.registry_id else ""
        rule = f", rule {self.reject_rule}" if self.reject_rule else ""
        return f"{self.case}: {'diagram' if self.include else 'no diagram'} ({row}{kind}{rule}): {self.reason}"


@dataclass(frozen=True)
class FlowStage:
    """One filtering step of the analysis after the profile's rows: what was left, and what was taken out."""

    label: str                               # name of what remains, e.g. "Weeks with a value"
    remaining_fact_id: str                   # fact holding the count that remains
    excluded: tuple[tuple[str, str], ...] = ()      # (reason shown on the exclusion box, fact id of its count)


@dataclass(frozen=True)
class Decomposition:
    """A metric that is the sum or the product of other facts."""

    parent_fact_id: str
    operator: Literal["sum", "product"]
    part_fact_ids: tuple[str, ...]
    labels: dict[str, str] = field(default_factory=dict)      # fact id -> label, where the default is not wanted


def _row_and_kind(template: str) -> tuple[int, str]:
    kind = load_catalog().for_template(template)
    return load_selection_table().row_for_diagram(kind.id).n, kind.id


# ---------------------------------------------------------------- (a) count flow on the checks slide

def decide_count_flow(profile: DataProfile, ledger: FactLedger | None = None, stages: list[FlowStage] | None = None, *,
                      language: str = "en", size: Size, diagram_id: str = "D_count_flow") -> Decision:
    row, kind = _row_and_kind("count_flow")
    if profile.n_rows_in_file is None:
        return Decision("count_flow", False, "the data profile does not record how many rows the file had", row, None, kind)

    def data(ref: str) -> dict[str, str]:
        return {"kind": "data", "ref": ref}

    def fact(fact_id: str) -> dict[str, str]:
        return {"kind": "fact", "ref": fact_id}

    nodes: list[dict[str, Any]] = [{"id": "file", "label": wording(language, "count_flow", "rows_in_file"),
                                    "group": "stage", "evidence": data("@rows_in_file")}]
    edges: list[dict[str, Any]] = []
    last = "file"
    removed = profile.n_rows_in_file - profile.n_rows
    if removed > 0:
        nodes += [{"id": "removed", "label": wording(language, "count_flow", "rows_removed"), "group": "excluded",
                   "evidence": data("@rows_removed")},
                  {"id": "analysed", "label": wording(language, "count_flow", "rows_analysed"), "group": "stage",
                   "evidence": data("@rows_analysed")}]
        edges += [{"source": "file", "target": "removed", "kind": "flow", "evidence": data("@rows_removed")},
                  {"source": "file", "target": "analysed", "kind": "flow", "evidence": data("@rows_analysed")}]
        last = "analysed"
    for i, stage in enumerate(stages or [], start=1):
        for k, (reason, fact_id) in enumerate(stage.excluded, start=1):
            nodes.append({"id": f"out{i}_{k}", "label": reason, "group": "excluded", "evidence": fact(fact_id),
                          "value_fact_id": fact_id})
            edges.append({"source": last, "target": f"out{i}_{k}", "kind": "flow", "evidence": fact(fact_id)})
        nodes.append({"id": f"stage{i}", "label": stage.label, "group": "stage", "evidence": fact(stage.remaining_fact_id),
                      "value_fact_id": stage.remaining_fact_id})
        edges.append({"source": last, "target": f"stage{i}", "kind": "flow", "evidence": fact(stage.remaining_fact_id)})
        last = f"stage{i}"
    if len(nodes) < load_layout().get("count_flow", "min_nodes"):
        return Decision("count_flow", False,
                        f"no row was removed between the file and the analysis ({profile.n_rows_in_file:,} rows): "
                        "one sentence says this", row, "J2", kind)
    spec = load_spec(DiagramSpec, {"id": diagram_id, "registry_id": kind, "template": "count_flow", "nodes": nodes,
                                   "edges": edges, "options": {}, "size": size.model_dump()}, "count flow structure")
    return Decision("count_flow", True, f"{removed:,} of {profile.n_rows_in_file:,} rows were removed before the analysis"
                    + (f"; the analysis filtered in {len(stages)} more step(s)" if stages else ""), row, None, kind, spec)


# ---------------------------------------------------------------- (c) driver tree from the fact ledger

def decompositions_in(ledger: FactLedger) -> list[Decomposition]:
    """Decompositions the ledger itself states: a fact whose params hold {"parts": {"operator", "of"}}."""
    found = []
    for fact in ledger.facts:
        parts = fact.params.get(PARTS_KEY)
        if parts is None:
            continue
        if (not isinstance(parts, dict) or parts.get("operator") not in ("sum", "product")
                or not isinstance(parts.get("of"), list) or not all(isinstance(item, str) for item in parts["of"])):
            raise SpecError(f"fact {fact.id!r}: params[{PARTS_KEY!r}] must be "
                            '{"operator": "sum" or "product", "of": [fact ids]}, got ' + repr(parts)[:120])
        found.append(Decomposition(fact.id, parts["operator"], tuple(parts["of"])))
    return found


def _fact_label(fact: Fact) -> str:
    if fact.focus:
        return ", ".join(str(pair.value) for pair in fact.focus)
    return fact.measure or fact.definition


def decide_driver_tree(ledger: FactLedger, decompositions: list[Decomposition] | None = None, *,
                       size: Size, diagram_id: str = "D_driver_tree") -> Decision:
    row, kind = _row_and_kind("driver_tree")
    relations = [*(decompositions or []), *decompositions_in(ledger)]
    if not relations:
        return Decision("driver_tree", False, "the fact ledger states no metric as the sum or the product of other facts",
                        row, None, kind)
    facts = {fact.id: fact for fact in ledger.facts}
    named = list(dict.fromkeys(i for r in relations for i in (r.parent_fact_id, *r.part_fact_ids)))
    missing = [fact_id for fact_id in named if fact_id not in facts]
    if missing:
        return Decision("driver_tree", False, f"the decomposition names fact(s) that are not in the ledger: {', '.join(missing)}",
                        row, "J1", kind)
    parts = {part for r in relations for part in r.part_fact_ids}
    labels = {fact_id: label for r in relations for fact_id, label in r.labels.items()}
    order = sorted(named, key=lambda fact_id: fact_id in parts)             # top metrics first; the rest keep their order
    nodes = [{"id": fact_id, "label": labels.get(fact_id) or _fact_label(facts[fact_id]), "value_fact_id": fact_id,
              "evidence": {"kind": "fact", "ref": fact_id}} for fact_id in order]
    edges = [{"source": r.parent_fact_id, "target": part, "kind": "contains", "evidence": {"kind": "fact", "ref": part}}
             for r in relations for part in r.part_fact_ids]
    spec = load_spec(DiagramSpec, {
        "id": diagram_id, "registry_id": kind, "template": "driver_tree", "nodes": nodes, "edges": edges,
        "options": {"operators": {r.parent_fact_id: r.operator for r in relations}}, "size": size.model_dump(),
    }, "driver tree structure")
    return Decision("driver_tree", True, f"{len(relations)} metric(s) are given as the sum or product of other facts",
                    row, None, kind, spec)


# ---------------------------------------------------------------- (b) reference text

def read_reference_text(inputs: RunInputs) -> str | None:
    """The reference text, or None when none was given. A path that does not open is an error."""
    path = inputs.reference_text_path
    if path is None:
        return None
    if not path.is_file():
        raise SpecError(f"reference text not found: {path}")
    try:
        return path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError:
        raise SpecError(f"reference text {path} is not UTF-8 text") from None


def decide_from_proposal(proposal: Proposal, *, size: Size, diagram_id: str = "D_reference") -> Decision:
    """Turn the model's reading of the text into a decision: the selection table, not the model, names the kind."""
    if not proposal.relevant:
        return Decision("reference_text", False, f"the model found nothing in the text that helps to answer the question: {proposal.reason}")
    return _decide_structure(proposal, "reference_text", text_templates(), size, diagram_id)


def decide_explanation(proposal: Explanation, *, size: Size, diagram_id: str) -> Decision:
    """The same for a drawing that explains a report: the table names the kind, the report's words are the evidence."""
    return _decide_structure(proposal, "explanation", explanation_templates(), size, diagram_id)


def _decide_structure(proposal: Proposal, case: Case, templates: dict[str, str], size: Size, diagram_id: str) -> Decision:
    table, catalog = load_selection_table(), load_catalog()
    row = table.row_for(proposal.conveys or "")
    if row.diagram is None:
        return Decision(case, False, f"the text conveys {row.conveys_en.lower()!r}; the table sends this to a chart: {row.chart}",
                        row.n, "J4")
    kind = catalog.get(row.diagram)
    if kind.status != "implemented":
        return Decision(case, False,
                        f"the text conveys {row.conveys_en.lower()!r}, which is drawn as {kind.id} ({kind.name_en}); "
                        "this kind cannot be drawn yet", row.n, None, kind.id)
    if proposal.conveys not in templates:
        return Decision(case, False,
                        f"{kind.id} ({kind.name_en}) shows computed values and is drawn from the fact ledger, not from a text",
                        row.n, "J1", kind.id)
    try:
        spec = load_spec(DiagramSpec, {
            "id": diagram_id, "registry_id": kind.id, "template": kind.template,
            "nodes": [node.model_dump() for node in proposal.nodes], "edges": [edge.model_dump() for edge in proposal.edges],
            "options": proposal.options, "size": size.model_dump(),
        }, "diagram structure from the reference text")
    except SpecError as exc:
        return Decision(case, False, f"the proposed structure is not valid: {exc}", row.n, None, kind.id)
    return Decision(case, True, proposal.reason, row.n, None, kind.id, spec)
