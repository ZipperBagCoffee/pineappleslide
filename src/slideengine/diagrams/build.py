"""Entry points: one structure -> one placed diagram, and the three cases -> the deck's diagrams.

    build_diagram(spec, style, ...)   -> DiagramScene        (structure check, grounding, numbers, placement)
    plan_diagrams(inputs, profile, ledger, client, ...) -> DiagramPlan

A diagram is drawn only when its structure fits its template, every element has found
evidence, its numbers add up and it fits its picture. Otherwise it is not drawn and the
plan says why; nothing is drawn in a weaker form instead. The plan keeps, for every case,
the decision (with the selection table row), the structure, the scene, and the evidence
record (element -> evidence -> claim status).
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

from .. import config
from ..question.llm import LlmClient
from ..render.style import make_style
from ..specs import DataProfile, DiagramScene, DiagramSpec, FactLedger, RunInputs, SceneBasis, SpecError
from ..specs.figure import Size
from .decide import (
    Decision,
    Decomposition,
    FlowStage,
    decide_count_flow,
    decide_driver_tree,
    decide_from_proposal,
    read_reference_text,
)
from .ground import GroundingError, GroundingReport, ground, node_values
from .layout import layout_diagram
from .propose import ProposalError, propose_structure
from .registry import load_layout
from .structure import read_structure


def _build(spec: DiagramSpec, style: dict, *, reference_text: str | None, ledger: FactLedger | None,
           profile: DataProfile | None, randomized: bool | None, language: str) -> tuple[DiagramSpec, DiagramScene, GroundingReport]:
    structure = read_structure(spec)
    grounded, report = ground(spec, reference_text=reference_text, ledger=ledger, profile=profile, randomized=randomized)
    if not report.ok:
        raise GroundingError(f"diagram {spec.id!r} is not drawn: evidence is missing or numbers do not add up:\n"
                             + report.failure(), report)
    values, _missing = node_values(grounded, ledger, profile)
    structure = read_structure(grounded)                       # same structure, with the statuses the rules left
    scene = layout_diagram(structure, style, value_lines={node_id: value.text() for node_id, value in values.items()},
                           language=language)
    drawn = {node.id for node in scene.nodes}
    report.records = [replace(r, text="", note="left out: no room for it") if r.element.startswith("pictogram ") and r.text
                      and f"_icon_{r.element.removeprefix('pictogram ')}" not in drawn else r for r in report.records]
    report.records = [replace(r, note=f"{r.note}; drawn once, with the same unknown of the other ways".removeprefix("; "))
                      if r.element.startswith("node ") and r.element.removeprefix("node ") not in drawn else r for r in report.records]
    scene.basis = [SceneBasis(element=r.element, text=r.text, evidence=r.evidence + (f" ({r.note})" if r.note else ""),
                              claim_status=r.claim_status) for r in report.records]
    return grounded, scene, report


def build_diagram(spec: DiagramSpec, style: dict, *, reference_text: str | None = None, ledger: FactLedger | None = None,
                  profile: DataProfile | None = None, randomized: bool | None = None, language: str = "en") -> DiagramScene:
    """Place one diagram structure into a picture of `spec.size`, drawn with `style` (render.make_style).

    Raises StructureError (the structure is not what the template implies), GroundingError (an element
    without found evidence, or numbers that do not add up) or LayoutError (above the template's limits,
    or it does not fit with text of at least the theme's smallest chart size). All are SpecError.
    """
    return _build(spec, style, reference_text=reference_text, ledger=ledger, profile=profile, randomized=randomized,
                  language=language)[1]


# ---------------------------------------------------------------- the deck's diagrams

@dataclass
class PlannedDiagram:
    decision: Decision
    spec: DiagramSpec | None = None             # the structure, with claim statuses after the rules
    scene: DiagramScene | None = None           # set when the diagram is drawn
    evidence: GroundingReport | None = None     # element -> evidence -> claim status
    rejected: str | None = None                 # why it is not drawn; None when it is

    @property
    def drawn(self) -> bool:
        return self.scene is not None


@dataclass
class DiagramPlan:
    diagrams: list[PlannedDiagram] = field(default_factory=list)

    @property
    def scenes(self) -> list[DiagramScene]:
        return [item.scene for item in self.diagrams if item.scene is not None]

    @property
    def rejections(self) -> list[str]:
        """One line per case that gave no diagram, for the run's record and its needs-attention list."""
        return [f"{item.decision.case}: {item.rejected}" for item in self.diagrams if item.rejected]

    def evidence_markdown(self) -> str:
        """The evidence record of every diagram that reached grounding, readable by a person."""
        parts = ["# Diagram evidence\n",
                 "Each element of a diagram, the evidence it rests on, and how strongly it may be stated. "
                 "A quote marked grounded was found in the reference text word for word; whether the words "
                 "support the element was not checked by the engine.\n"]
        for item in self.diagrams:
            parts.append(f"- {item.decision.line()}" + (f"\n  Not drawn: {item.rejected.splitlines()[0]}" if item.rejected and item.decision.include else ""))
        parts.append("")
        parts.extend(item.evidence.to_markdown() for item in self.diagrams if item.evidence is not None)
        return "\n".join(parts)


def _slot_size(case: str) -> Size:
    layout_name, slot_name = load_layout().slots[case]            # type: ignore[index]
    box = config.slot(layout_name, slot_name)
    return Size(width=round(box.width), height=round(box.height))


def plan_diagrams(inputs: RunInputs, profile: DataProfile, ledger: FactLedger, client: LlmClient | None, *,
                  stages: list[FlowStage] | None = None, decompositions: list[Decomposition] | None = None,
                  sizes: dict[str, Size] | None = None, theme: str = "default") -> DiagramPlan:
    """Decide, propose, ground and place the diagrams of one run.

    `stages`: later filtering steps of the analysis for the count flow. `decompositions`: metrics that are
    sums or products of other facts, beyond those the ledger states itself. `sizes`: picture size per case
    ("count_flow", "reference_text", "driver_tree"); default is the slide slot named in registry/diagrams/layout.yaml.
    A model call that fails (LlmError) stops the run; an unusable or ungrounded proposal only stops that diagram.
    """
    sizes = sizes or {}

    def size_of(case: str) -> Size:
        return sizes.get(case) or _slot_size(case)

    reference_text = read_reference_text(inputs)
    decisions = [decide_count_flow(profile, ledger, stages, language=inputs.language, size=size_of("count_flow"))]
    if reference_text is None:
        decisions.append(Decision("reference_text", False, "no reference text was given"))
    elif not reference_text.strip():
        decisions.append(Decision("reference_text", False, "the reference text is empty"))
    elif client is None:
        decisions.append(Decision("reference_text", False,
                                  "a reference text was given but this run uses no language model, so it was not read"))
    else:
        try:
            proposal = propose_structure(inputs.question, reference_text, client)
            decisions.append(decide_from_proposal(proposal, size=size_of("reference_text")))
        except ProposalError as exc:
            decisions.append(Decision("reference_text", False, str(exc)))
    decisions.append(decide_driver_tree(ledger, decompositions, size=size_of("driver_tree")))

    plan = DiagramPlan()
    for decision in decisions:
        if not decision.include or decision.spec is None:
            plan.diagrams.append(PlannedDiagram(decision, rejected=decision.reason))
            continue
        spec = decision.spec
        style = make_style(theme, inputs.language, spec.size.width, spec.size.height)
        try:
            grounded, scene, report = _build(spec, style, reference_text=reference_text, ledger=ledger, profile=profile,
                                             randomized=inputs.randomized, language=inputs.language)
            plan.diagrams.append(PlannedDiagram(decision, grounded, scene, report))
        except GroundingError as exc:
            plan.diagrams.append(PlannedDiagram(decision, spec, None, exc.report, str(exc)))
        except SpecError as exc:                                  # StructureError, LayoutError
            plan.diagrams.append(PlannedDiagram(decision, spec, None, None, str(exc)))
    return plan
