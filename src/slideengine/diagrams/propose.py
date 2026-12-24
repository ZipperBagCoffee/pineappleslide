"""Asks the language model for the structure a reference text holds (never for coordinates).

The model names what the text conveys with one key of the selection table and lists nodes,
lines and labels, each with the exact words of the text it rests on. Its answer is outside
input: it is validated here once (format, known key, lines between listed nodes, evidence
that cites the reference text). An answer that breaks the format is asked for again as many
times as registry/diagrams/grounding.yaml allows; then ProposalError says what is wrong.
Whether the quoted words are really in the text is checked afterwards by ground.py.

Research I002 synthesis 2; doc 13 section 7.2.

`propose_explanations` asks the same kind of question about a whole report (D018_T001): which relations a reader would have
to piece together from its sentences, and the structure of a drawing for each. One unusable proposal costs only itself.
"""

from __future__ import annotations

import json
from string import Template
from typing import Any, Iterable

from pydantic import Field

from ..config import load_limits
from ..question.llm import LlmClient, LlmError
from ..specs import Edge, Node, Spec, SpecError, load_spec
from . import registry
from .ground import normalise, unsupported_statuses
from .registry import load_catalog, load_grounding, load_prompts, load_selection_table

TASK = "diagram_structure"
EXPLAIN_TASK = "report_explanations"


class ProposalError(SpecError):
    """The model's answer is not a usable structure proposal. The message lists why."""


class Proposal(Spec):
    """The model's answer, as asked for in registry/diagrams/prompts.yaml."""

    relevant: bool
    reason: str = Field(min_length=1)
    conveys: str | None
    nodes: list[Node] = Field(default_factory=list)
    edges: list[Edge] = Field(default_factory=list)
    options: dict[str, Any] = Field(default_factory=dict)


class Explanation(Proposal):
    """One drawing the model proposes for a report: a structure, where it helps, and what it saves the reader."""

    relevant: bool = True
    reason: str = Field(min_length=1, alias="helps")
    places: list[str] = Field(min_length=1)
    name: str = Field(min_length=1)         # a heading above the drawing
    says: str = Field(min_length=1)         # the relation as one sentence, the title where the drawing has its own slide

    def quotes(self) -> list[str]:
        """The words of the report it rests on."""
        def inside(value: Any) -> list[str]:
            if isinstance(value, dict):
                return [value["quote"]] if isinstance(value.get("quote"), str) else [q for v in value.values() for q in inside(v)]
            return [q for v in value for q in inside(v)] if isinstance(value, list) else []

        own = [part.evidence.quote or "" for part in (*self.nodes, *self.edges)]
        return list(dict.fromkeys([*filter(None, own), *inside(self.options)]))

    def relations(self) -> list[str]:
        """The words that state what the drawing shows: its lines and its views, and not where a mere name was taken from."""
        views = self.options.get("views")
        seen = [view.get("evidence") for view in views if isinstance(view, dict)] if isinstance(views, list) else []
        return list(dict.fromkeys(filter(None, [*(edge.evidence.quote for edge in self.edges),
                                                *(e.get("quote") for e in seen if isinstance(e, dict))])))

    def without_shared_unknown(self) -> tuple["Explanation", str] | None:
        """(the drawing without it, its name) when every lane ends in the same thing that is not there. It tells the lanes
        apart in nothing, so words can say it once. None when there is no such end, or when a lane would be left empty."""
        lanes, missing = self.options.get("lanes") or [], set(self.options.get("missing") or [])
        steps = [[node for node in self.nodes if node.group == lane.get("id")] for lane in lanes if isinstance(lane, dict)]
        if len(steps) < 2 or any(len(lane) < 2 or lane[-1].id not in missing for lane in steps):
            return None
        rules, ends = load_grounding(), [lane[-1] for lane in steps]
        if len({normalise(end.label, rules) for end in ends}) > 1:
            return None
        gone = {end.id for end in ends}
        return self.model_copy(update={
            "nodes": [node for node in self.nodes if node.id not in gone],
            "edges": [edge for edge in self.edges if not gone & {edge.source, edge.target}],
            "options": {**self.options, "missing": sorted(missing - gone)}}), ends[0].label


def _structures(group: str) -> dict[str, str]:
    catalog, table = load_catalog(), load_selection_table()
    return {table.row_for_diagram(catalog.for_template(template).id).conveys: " ".join(str(text).split())
            for template, text in load_prompts()[group].items()}


def text_templates() -> dict[str, str]:
    """conveys key -> how to write its structure, for the templates that can be drawn from a text alone."""
    return _structures("structures")


def explanation_templates() -> dict[str, str]:
    """The same for a drawing that explains a report: these templates and those that only a report is offered."""
    return {**text_templates(), **_structures("explanation_structures")}


def build_prompt(question: str, reference_text: str) -> str:
    table = load_selection_table()
    # Only the rows of the research document. A changed prompt would lose every recorded answer to it, so the kinds added
    # later are offered where a report is explained.
    conveys = "\n".join(f"{row.conveys}: {row.conveys_en} (input: {row.input_en})" for row in table.rows)
    structures = "\n".join(f"{key}: {text}" for key, text in text_templates().items())
    return Template(load_prompts()["diagram_structure"]).substitute(
        question=question.strip(), reference_text=reference_text.strip(), conveys=conveys, structures=structures,
        evidence_ref=load_grounding().proposal.evidence_ref,
    )


def _check(answer: dict[str, Any]) -> tuple[Proposal | None, list[str]]:
    try:
        proposal = load_spec(Proposal, answer, "diagram structure proposal")
    except SpecError as exc:
        return None, str(exc).splitlines()[1:] or [str(exc)]
    keys = [row.conveys for row in load_selection_table().rows]
    return proposal, _structure_problems(proposal, keys, text_templates()) if proposal.relevant else []


def _structure_problems(proposal: Proposal, keys: Iterable[str], templates: dict[str, str]) -> list[str]:
    """What is wrong with a structure. `keys` may be named; for those in `templates` a structure can be written down."""
    problems: list[str] = []
    if proposal.conveys not in keys:
        problems.append(f"conveys: {proposal.conveys!r} is not one of the keys ({', '.join(keys)})")
    ids = [node.id for node in proposal.nodes]
    if len(set(ids)) != len(ids):
        problems.append("nodes: ids must be unique")
    for edge in proposal.edges:
        for end in (edge.source, edge.target):
            if end not in ids:
                problems.append(f"edges: {edge.source} -> {edge.target}: {end!r} is not a node id")
    ref = load_grounding().proposal.evidence_ref
    elements = [(f"node {node.id}", node.evidence) for node in proposal.nodes]
    elements += [(f"edge {edge.source} -> {edge.target}", edge.evidence) for edge in proposal.edges]
    for name, evidence in elements:
        if evidence.kind != "text_span" or evidence.ref != ref:
            problems.append(f"{name}: evidence must be kind 'text_span' with ref {ref!r} and a quote from the reference text")
    if proposal.conveys in templates and not proposal.nodes:
        problems.append(f"nodes: empty, but a structure for {proposal.conveys!r} can be written down")
    return problems


def propose_structure(question: str, reference_text: str, client: LlmClient) -> Proposal:
    """One validated proposal for the text. Raises ProposalError when the model's answers stay unusable."""
    prompt = build_prompt(question, reference_text)
    retries = load_grounding().proposal.max_format_retries
    asked = prompt
    for attempt in range(retries + 1):
        answer = client.complete_json(TASK, asked)
        proposal, problems = _check(answer)
        if proposal is not None and not problems:
            return proposal
        if attempt < retries:
            asked = Template(load_prompts()["diagram_structure_retry"]).substitute(
                prompt=prompt, previous=json.dumps(answer, ensure_ascii=False, indent=2),
                problems="\n".join(f"- {problem.strip()}" for problem in problems))
    raise ProposalError(
        f"the model's diagram structure was rejected {retries + 1} time(s); the last answer is wrong in:\n"
        + "\n".join(f"  - {problem.strip().removeprefix('- ')}" for problem in problems)
    )


# ---------------------------------------------------------------- the drawings that explain a report

def build_explanation_prompt(report_text: str, shown: list[str], places: dict[str, str], max_slides: int | None = None) -> str:
    """`shown`: what the slides show already, one line each. `places`: section id -> what stands on its slide. `max_slides`:
    how many slides the report may have, None when nobody said."""
    prompts, table = load_prompts(), load_selection_table()
    structures = "\n".join(f"{key}: {table.row_for(key).conveys_en}. {text}" for key, text in explanation_templates().items())
    icons = "\n".join(f"{name}: {what}" for name, what in registry.load_icons().items())
    return Template(prompts["explanations"]).substitute(
        report_text=report_text.strip(), shown="\n".join(f"- {line}" for line in shown) or "- nothing yet",
        places="\n".join(f"- {name}: {what}" for name, what in places.items()), structures=structures,
        length=Template(prompts["explanation_length"]).substitute(max_slides=max_slides) if max_slides else "",
        icons=Template(prompts["explanation_icons"]).substitute(icons=icons) if icons else "",
        name_words=prompts["explanation_name_words"], says_words=load_limits()["title"]["max_words"]["en"], evidence_ref=load_grounding().proposal.evidence_ref)


def _way_problems(proposal: Explanation) -> list[str]:
    """What keeps a reader from telling the compared ways apart, or from seeing how far each was really carried out."""
    options, rules = proposal.options, load_grounding()
    lanes = [lane for lane in options.get("lanes") or [] if isinstance(lane, dict)]
    if not lanes:
        return []
    marks, done = options.get("marks") or {}, []
    for lane in lanes:
        steps = [node for node in proposal.nodes if node.group == lane.get("id")]
        counted = [{k: v for k, v in marks[n.id].items() if k != "evidence"} if isinstance(marks.get(n.id), dict) else None for n in steps]
        done.append((lane.get("status"), [normalise(node.label, rules) for node in steps], counted))
    found = []
    if len(lanes) > 1 and all(way == done[0] for way in done):
        found.append("the lanes hold the same steps, so the drawing shows no difference between them: say in every lane what is "
                     "done differently there, in the words of the report, or leave the drawing out")
    for node in proposal.nodes:
        if loose := unsupported_statuses(node.label, node.evidence.quote or "", rules):
            found.append(f"node {node.id}: the label says {' and '.join(loose)}, but its quote does not")
    return found


def _check_explanations(answer: dict[str, Any], places: dict[str, str]) -> tuple[list[Explanation], list[str]]:
    """The usable proposals, and what is wrong with the others, each problem with the drawing it is about."""
    items = answer.get("explanations")
    if not isinstance(items, list):
        return [], ['"explanations" must be a list (empty when no drawing is needed)']
    good, problems = [], []
    for i, item in enumerate(items, 1):
        try:
            proposal = load_spec(Explanation, item, f"drawing {i}")
        except SpecError as exc:
            problems += [f"drawing {i}: {line.strip().removeprefix('- ')}" for line in str(exc).splitlines()[1:] or [str(exc)]]
            continue
        offered = explanation_templates()
        wrong = _structure_problems(proposal, offered, offered)
        if unknown := [name for name in proposal.places if name not in places]:
            wrong.append(f"places: {', '.join(unknown)} not in the list of section ids")
        left_out = set(proposal.options.get("missing") or ())
        lanes = {node.group for node in proposal.nodes if node.id in left_out} - {node.group for node in proposal.nodes if node.id not in left_out}
        if lanes:
            wrong.append(f"lane {', '.join(map(str, lanes))}: nothing is done in it, so it is no way to compare with the others")
        wrong += _way_problems(proposal)
        if numbered := [node.id for node in proposal.nodes if node.value_fact_id]:
            wrong.append(f"nodes: {', '.join(numbered)}: a drawing shows no computed value")
        problems += [f"drawing {i} ({proposal.name}): {text}" for text in wrong]
        if not wrong:
            good.append(proposal)
    return good, problems


def propose_explanations(report_text: str, shown: list[str], places: dict[str, str], client: LlmClient,
                         max_slides: int | None = None) -> tuple[list[Explanation], list[str]]:
    """(usable proposals, why others were dropped). A model that cannot be reached raises LlmError; one that fails only when
    it is asked again costs the unusable proposals and not the others."""
    prompt = asked = build_explanation_prompt(report_text, shown, places, max_slides)
    retries = load_grounding().proposal.max_format_retries
    for attempt in range(retries + 1):
        try:
            answer = client.complete_json(EXPLAIN_TASK, asked)
        except LlmError:
            if not attempt:
                raise
            break
        good, problems = _check_explanations(answer, places)
        if not problems or attempt == retries:
            break
        asked = Template(load_prompts()["diagram_structure_retry"]).substitute(
            prompt=prompt, previous=json.dumps(answer, ensure_ascii=False, indent=2),
            problems="\n".join(f"- {problem}" for problem in problems))
    return good, problems
