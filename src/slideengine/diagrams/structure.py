"""Checks that a diagram's structure is the one its template implies, before anything is placed.

A DiagramSpec is the same shape for every template; what the template needs beyond nodes and
edges travels in `spec.options` and is validated here once (the option models below).
`read_structure` returns the structure in the form the layout uses, or raises StructureError
listing every problem. A shape must not imply a relation the input does not hold
(research doc 11, section 2.4 rule J5 and check G2; doc 13, section 4.5: structure rules are
checked by algorithm, not by a model).

How each template reads a spec:

    process      nodes in list order are the steps; one edge from each step to the next;
                 any other edge must run from a later step back to an earlier one (a return path)
    driver_tree  edges of kind "contains" run from parent to child and form one tree;
                 options.operators names how each parent is made of its children (sum, product);
                 every node shows a value (value_fact_id)
    matrix_2x2   nodes are items, node.group is the quadrant; options name both axes and the four quadrants
    timeline     nodes are events; options.dates gives each a date (YYYY, YYYY-MM or YYYY-MM-DD)
    count_flow   nodes with group "stage" form the main flow, joined by "flow" edges in order;
                 nodes with group "excluded" hang off a stage by one "flow" edge; every node shows a count
    reference_change   nodes are the items, in order; each of options.views names the one or two items taken as
                 the reference and the items judged against it. No edges, no values: the positions are invented
    alternatives nodes with group "shared" are what every lane starts from, the others belong to the lane their
                 group names; "sequence" edges join the steps of a lane and the last shared step to each lane

options.missing (process, alternatives) names last steps that the text says are not there or not checked.
options.icons names pictograms; one that is unknown or cannot be placed is left out and noted, never an error.
"""

from __future__ import annotations

import datetime as dt
import re
from dataclasses import dataclass, field
from typing import Any, Literal

from pydantic import Field, model_validator

from ..specs import ClaimStatus, DiagramSpec, Edge, Evidence, Node, Spec, SpecError, load_spec
from .registry import load_grounding, load_icons, load_layout

Quadrant = Literal["top_left", "top_right", "bottom_left", "bottom_right"]
QUADRANTS: tuple[str, ...] = ("top_left", "top_right", "bottom_left", "bottom_right")
Operator = Literal["sum", "product"]
ICON_TEMPLATES = ("process", "alternatives")               # templates with room for a pictogram beside a name
_DATE = re.compile(r"^(\d{4})(?:-(\d{2})(?:-(\d{2}))?)?$")


class StructureError(SpecError):
    """The structure does not fit its template. The message lists every reason."""


# ---------------------------------------------------------------- options of each template

class _Options(Spec):
    emphasis: list[str] = Field(default_factory=list)       # node ids drawn in the accent style
    icons: dict[str, str] = Field(default_factory=dict)     # node or lane id -> pictogram (registry/diagrams/icons.yaml)


class Labelled(Spec):
    """A piece of text on the picture that is not a node, with its own evidence."""

    label: str = Field(min_length=1)
    evidence: Evidence
    claim_status: ClaimStatus = "observed"


class Axis(Labelled):
    low: str = Field(min_length=1)                          # label at the low end
    high: str = Field(min_length=1)                         # label at the high end (top, right)


class ProcessOptions(_Options):
    missing: list[str] = Field(default_factory=list)        # the last step, when the text says it was not done


class CountFlowOptions(_Options):
    pass


class DriverTreeOptions(_Options):
    operators: dict[str, Operator] = Field(default_factory=dict)   # parent node id -> how its children combine


class MatrixOptions(_Options):
    x_axis: Axis
    y_axis: Axis
    quadrants: dict[Quadrant, Labelled]

    @model_validator(mode="after")
    def _four_quadrants(self) -> "MatrixOptions":
        missing = [name for name in QUADRANTS if name not in self.quadrants]
        if missing:
            raise ValueError(f"a 2x2 names all four quadrants; missing: {', '.join(missing)}")
        return self


class TimelineOptions(_Options):
    dates: dict[str, str]                                   # node id -> YYYY, YYYY-MM or YYYY-MM-DD

    @model_validator(mode="after")
    def _real_dates(self) -> "TimelineOptions":
        for node_id, text in self.dates.items():
            parse_date(text, f"date of {node_id!r}")
        return self


class View(Labelled):
    """One look at the items: what is taken as the reference, and what is held against it."""

    basis: list[str] = Field(min_length=1, max_length=2)    # one item = its level, two items = the line through both
    judged: list[str] = Field(min_length=1)
    result: str | None = None                               # what the judged items then look like


class ReferenceChangeOptions(_Options):
    views: list[View] = Field(min_length=2)
    gap: Labelled | None = None                             # the text's word for the distance to the reference
    axis: Labelled | None = None                            # the text's word for what is measured


LaneStatus = Literal["recorded", "recalculated", "simulated", "untested"]


class Lane(Labelled):
    id: str
    status: LaneStatus | None = None


class Marks(Spec):
    """How many of the same things a step uses, as a short row of marks."""

    label: str | None = None                                # what is counted, in the text's words
    total: int = Field(ge=1)
    used: int = Field(ge=0)
    maybe: int = Field(default=0, ge=0)                     # used in some cases only
    evidence: Evidence

    @model_validator(mode="after")
    def _within_total(self) -> "Marks":
        if self.used + self.maybe > self.total:
            raise ValueError(f"{self.used} used and {self.maybe} sometimes used are more than the total of {self.total}")
        return self


class AlternativesOptions(_Options):
    lanes: list[Lane] = Field(min_length=2)
    missing: list[str] = Field(default_factory=list)
    marks: dict[str, Marks] = Field(default_factory=dict)   # node id -> marks


OPTION_MODELS: dict[str, type[_Options]] = {
    "process": ProcessOptions, "driver_tree": DriverTreeOptions, "matrix_2x2": MatrixOptions,
    "timeline": TimelineOptions, "count_flow": CountFlowOptions,
    "reference_change": ReferenceChangeOptions, "alternatives": AlternativesOptions,
}


def parse_date(text: str, what: str = "date") -> dt.date:
    """YYYY, YYYY-MM or YYYY-MM-DD; a missing month or day counts as the first."""
    match = _DATE.match(text)
    if not match:
        raise ValueError(f"{what} {text!r} is not written YYYY, YYYY-MM or YYYY-MM-DD")
    year, month, day = (int(part) if part else 1 for part in match.groups())
    try:
        return dt.date(year, month, day)
    except ValueError:
        raise ValueError(f"{what} {text!r} is not a real date") from None


def labelled_options(options: _Options) -> list[tuple[str, Labelled]]:
    """Every labelled option with a name for reports, e.g. ("x_axis", Axis)."""
    if isinstance(options, ReferenceChangeOptions):
        named = [("gap", options.gap), ("axis", options.axis)]
        return [(f"view {i}", view) for i, view in enumerate(options.views, 1)] + [(k, item) for k, item in named if item]
    if isinstance(options, AlternativesOptions):
        return [(f"lane {lane.id}", lane) for lane in options.lanes]
    if not isinstance(options, MatrixOptions):
        return []
    return [("x_axis", options.x_axis), ("y_axis", options.y_axis),
            *((f"quadrant {name}", options.quadrants[name]) for name in QUADRANTS)]     # type: ignore[index]


def stated_sides(spec: DiagramSpec, options: ReferenceChangeOptions) -> tuple[list[int], list[int]]:
    """For each view the side of the reference the judged items lie on by the text's words: 1 above, -1 below, 0 not said.
    Two lists: the second one with the sides turned round that the words leave open. Both are the same when none is.

    "high" and "low" say which side is up. "fast" and "slow" say only that the two sides differ: up or down depends on
    what is measured, which no word list can know. There stated levels decide, and without them either way is drawn.
    """
    rules, levels = load_grounding(), {node.id for node in spec.nodes if node.group}

    def side(words: tuple[str, str], text: str) -> int:
        first, second = (re.search(pattern, text, re.IGNORECASE) is not None for pattern in words)
        return int(first) - int(second)

    sides, turned = [], []
    for view in options.views:
        fixed = side((rules.above_words, rules.below_words), view.result or "")
        open_side = 0 if fixed or levels.issuperset([*view.basis, *view.judged]) else side(rules.opposite_words, view.result or "")
        sides.append(fixed or open_side)
        turned.append(fixed or -open_side)
    return sides, turned


def usable_icons(spec: DiagramSpec, options: _Options) -> tuple[dict[str, str], list[str]]:
    """The pictograms that are drawn, and a note for each one that is left out."""
    places = {node.id for node in spec.nodes} if spec.template in ICON_TEMPLATES else set()
    if isinstance(options, AlternativesOptions):
        places |= {lane.id for lane in options.lanes}
    icons, notes = {}, []
    for place, name in options.icons.items():
        if name not in load_icons():
            notes.append(f"{place}: there is no pictogram {name!r}")
        elif spec.template not in ICON_TEMPLATES:
            notes.append(f"{place}: {spec.template} draws no pictograms")
        elif place not in places:
            notes.append(f"{place}: nothing in the diagram has this id")
        else:
            icons[place] = name
    return icons, notes


# ---------------------------------------------------------------- the structure, as the layout reads it

@dataclass
class Structure:
    spec: DiagramSpec
    options: Any
    order: list[Node] = field(default_factory=list)              # process steps, timeline events (by date), stages
    forward: dict[int, Edge] = field(default_factory=dict)       # process, count_flow: index of step -> edge to the next
    back: list[tuple[int, int, Edge]] = field(default_factory=list)      # process: (from index, to index, edge)
    root: Node | None = None                                     # driver_tree
    children: dict[str, list[Node]] = field(default_factory=dict)       # driver_tree: parent id -> children
    child_edges: dict[str, Edge] = field(default_factory=dict)   # driver_tree: child id -> edge from its parent
    depth: int = 0                                               # driver_tree: levels, the root counted
    quadrants: dict[str, list[Node]] = field(default_factory=dict)      # matrix_2x2
    dates: dict[str, dt.date] = field(default_factory=dict)      # timeline
    excluded: dict[str, list[tuple[Node, Edge]]] = field(default_factory=dict)   # count_flow: stage id -> exclusions
    icons: dict[str, str] = field(default_factory=dict)          # process, alternatives: node or lane id -> pictogram
    missing: set[str] = field(default_factory=set)               # process, alternatives: steps that are not there
    lanes: dict[str, list[Node]] = field(default_factory=dict)   # alternatives: lane id -> its steps; order = shared steps


def read_structure(spec: DiagramSpec) -> Structure:
    """Validate the options and the structure for the spec's template; raise StructureError with every problem."""
    try:
        options = load_spec(OPTION_MODELS[spec.template], spec.options, f"options of diagram {spec.id!r}")
    except SpecError as exc:
        raise StructureError(str(exc)) from None
    structure = Structure(spec=spec, options=options, icons=usable_icons(spec, options)[0],
                          missing=set(getattr(options, "missing", [])))
    layout = load_layout()
    problems: list[str] = []
    ids = {node.id for node in spec.nodes}

    if len(spec.nodes) < layout.get(spec.template, "min_nodes"):
        problems.append(f"{len(spec.nodes)} element(s): fewer than {layout.get(spec.template, 'min_nodes'):g} "
                        "are written as a sentence, not drawn (selection rule J2)")
    unknown = [node_id for node_id in options.emphasis if node_id not in ids]
    if unknown:
        problems.append(f"emphasis names node(s) that do not exist: {', '.join(unknown)}")
    if len(options.emphasis) > layout.get(spec.template, "max_emphasis"):
        problems.append(f"{len(options.emphasis)} emphasised nodes; at most {layout.get(spec.template, 'max_emphasis'):g}")
    pairs = [(edge.source, edge.target) for edge in spec.edges]
    for source, target in sorted(set(pairs)):
        if source == target:
            problems.append(f"edge {source} -> {target} joins a node to itself")
        if pairs.count((source, target)) > 1:
            problems.append(f"edge {source} -> {target} is given more than once")

    _READERS[spec.template](structure, problems)
    if problems:
        raise StructureError(
            f"diagram {spec.id!r} does not have the structure of template {spec.template!r}:\n"
            + "\n".join(f"  - {problem}" for problem in problems)
        )
    return structure


def _read_process(s: Structure, problems: list[str]) -> None:
    s.order = list(s.spec.nodes)
    index = {node.id: i for i, node in enumerate(s.order)}
    for edge in s.spec.edges:
        a, b = index[edge.source], index[edge.target]
        if b == a + 1:
            s.forward[a] = edge
        elif b < a:
            s.back.append((a, b, edge))
        elif b > a + 1:
            problems.append(f"edge {edge.source} -> {edge.target} skips steps: a process is one chain of steps; "
                            "a structure with branches is a flowchart (selection row 2)")
    _check_missing(s, s.order[-1:], problems)
    for i in range(len(s.order) - 1):
        if i not in s.forward:
            problems.append(f"no edge from step {s.order[i].id!r} to the next step {s.order[i + 1].id!r}: "
                            "the order of two steps needs its own evidence")


def _read_driver_tree(s: Structure, problems: list[str]) -> None:
    layout = load_layout()
    by_id = {node.id: node for node in s.spec.nodes}
    parents: dict[str, list[str]] = {node.id: [] for node in s.spec.nodes}
    s.children = {node.id: [] for node in s.spec.nodes}
    for edge in s.spec.edges:
        if edge.kind != "contains":
            problems.append(f"edge {edge.source} -> {edge.target} is of kind {edge.kind!r}: a driver tree joins "
                            "a metric to its parts with kind 'contains'")
        if edge.label:
            problems.append(f"edge {edge.source} -> {edge.target} has a label: the lines of a driver tree carry none")
        parents[edge.target].append(edge.source)
        s.child_edges[edge.target] = edge
    for node in s.spec.nodes:                                   # children in node list order
        for parent in parents[node.id][:1]:
            s.children[parent].append(node)
    roots = [node for node in s.spec.nodes if not parents[node.id]]
    several = [node_id for node_id, found in parents.items() if len(found) > 1]
    if several:
        problems.append(f"node(s) with more than one parent: {', '.join(several)}")
    if len(roots) != 1:
        problems.append(f"a driver tree has exactly one top metric; found {len(roots)}: "
                        f"{', '.join(node.id for node in roots) or 'none (the edges form a loop)'}")
        return
    s.root = roots[0]
    seen: set[str] = set()
    level = [s.root]
    while level:
        s.depth += 1
        seen |= {node.id for node in level}
        level = [child for node in level for child in s.children[node.id] if child.id not in seen]
    if seen != set(by_id):
        problems.append(f"node(s) not reached from the top metric: {', '.join(sorted(set(by_id) - seen))}")
    low, high = layout.get("driver_tree", "min_children"), layout.get("driver_tree", "max_children")
    for node in s.spec.nodes:
        count = len(s.children[node.id])
        if count and not low <= count <= high:
            problems.append(f"{node.id!r} has {count} part(s); a parent has {low:g} to {high:g}")
        if count and node.id not in s.options.operators:
            problems.append(f"options.operators does not say how {node.id!r} is made of its parts (sum or product)")
        if not count and node.id in s.options.operators:
            problems.append(f"options.operators names {node.id!r}, which has no parts")
        if node.value_fact_id is None:
            problems.append(f"{node.id!r} shows no value: every metric of a driver tree needs value_fact_id")
    for name in s.options.operators:
        if name not in by_id:
            problems.append(f"options.operators names a node that does not exist: {name!r}")


def _read_matrix(s: Structure, problems: list[str]) -> None:
    if s.spec.edges:
        problems.append(f"{len(s.spec.edges)} edge(s) given: a 2x2 places items in quadrants and draws no lines")
    s.quadrants = {name: [] for name in QUADRANTS}
    for node in s.spec.nodes:
        if node.group not in s.quadrants:
            problems.append(f"item {node.id!r}: group {node.group!r} is not a quadrant ({', '.join(QUADRANTS)})")
        else:
            s.quadrants[node.group].append(node)
    most = load_layout().get("matrix_2x2", "max_per_quadrant")
    for name, items in s.quadrants.items():
        if len(items) > most:
            problems.append(f"quadrant {name} holds {len(items)} items; at most {most:g} are drawn in one quadrant")


def _read_timeline(s: Structure, problems: list[str]) -> None:
    if s.spec.edges:
        problems.append(f"{len(s.spec.edges)} edge(s) given: a timeline shows order by place on the time axis "
                        "and draws no lines between events")
    ids = {node.id for node in s.spec.nodes}
    for node in s.spec.nodes:
        if node.id not in s.options.dates:
            problems.append(f"event {node.id!r} has no date in options.dates")
        else:
            s.dates[node.id] = parse_date(s.options.dates[node.id])
    for name in s.options.dates:
        if name not in ids:
            problems.append(f"options.dates names a node that does not exist: {name!r}")
    if not problems:
        s.order = sorted(s.spec.nodes, key=lambda node: s.dates[node.id])       # stable: same date keeps list order


def _read_count_flow(s: Structure, problems: list[str]) -> None:
    by_id = {node.id: node for node in s.spec.nodes}
    for node in s.spec.nodes:
        if node.group not in ("stage", "excluded"):
            problems.append(f"node {node.id!r}: group {node.group!r} is neither 'stage' nor 'excluded'")
    s.order = [node for node in s.spec.nodes if node.group == "stage"]
    index = {node.id: i for i, node in enumerate(s.order)}
    s.excluded = {node.id: [] for node in s.order}
    hung: set[str] = set()
    for edge in s.spec.edges:
        source, target = by_id[edge.source], by_id[edge.target]
        if edge.kind != "flow":
            problems.append(f"edge {edge.source} -> {edge.target} is of kind {edge.kind!r}: counts move along 'flow' edges")
        if edge.label:
            problems.append(f"edge {edge.source} -> {edge.target} has a label: the reason belongs on the exclusion box")
        if source.group != "stage":
            problems.append(f"edge {edge.source} -> {edge.target} starts at an exclusion box: nothing flows on from there")
        elif target.group == "stage":
            if index[target.id] == index[source.id] + 1:
                s.forward[index[source.id]] = edge
            else:
                problems.append(f"edge {edge.source} -> {edge.target} does not join a stage to the next one")
        elif target.group == "excluded":
            if target.id in hung:
                problems.append(f"exclusion box {target.id!r} hangs off more than one stage")
            hung.add(target.id)
            s.excluded[source.id].append((target, edge))
    for i in range(len(s.order) - 1):
        if i not in s.forward:
            problems.append(f"no flow edge from stage {s.order[i].id!r} to the next stage {s.order[i + 1].id!r}")
    if s.order and s.excluded[s.order[-1].id]:
        problems.append(f"the last stage {s.order[-1].id!r} has exclusion boxes but no stage after it")
    for node in s.spec.nodes:
        if node.group == "excluded" and node.id not in hung:
            problems.append(f"exclusion box {node.id!r} hangs off no stage")
    if len(s.order) < 2:
        problems.append(f"a count flow has at least 2 stages; found {len(s.order)}")


def _check_missing(s: Structure, last_steps: list[Node], problems: list[str]) -> None:
    """Nothing can follow a step that is not there, so only a last step may be missing."""
    allowed = {node.id for node in last_steps}
    for node_id in sorted(s.missing):
        if node_id not in allowed:
            problems.append(f"options.missing names {node_id!r}, which is not the last step")


def _names(text: str, items: list[Node]) -> set[str]:
    """Ids of the items a text names, whole words only."""
    return {node.id for node in items if re.search(rf"(?<!\w){re.escape(node.label)}(?![A-Za-z0-9])", text, re.IGNORECASE)}


def _read_reference_change(s: Structure, problems: list[str]) -> None:
    o, items = s.options, list(s.spec.nodes)
    s.order = items
    ids = {node.id for node in items}
    if s.spec.edges:
        problems.append(f"{len(s.spec.edges)} edge(s) given: the views say what is judged against what")
    if any(node.value_fact_id for node in items):
        problems.append("an item shows a value: the positions are invented, so no measured number may stand beside them")
    for node in items:
        if node.group not in (None, "low", "middle", "high"):
            problems.append(f"item {node.id!r}: group {node.group!r} is not low, middle or high")
    if len({len(set(view.basis)) for view in o.views}) > 1:
        problems.append("the views take different numbers of items as their reference")
    if len({frozenset(view.basis) for view in o.views}) < len(o.views):
        problems.append("two views take the same reference: nothing changes between them")
    for i, view in enumerate(o.views, 1):
        named = [*view.basis, *view.judged]
        unknown = [name for name in named if name not in ids]
        if unknown:
            problems.append(f"view {i} names item(s) that do not exist: {', '.join(unknown)}")
        if len(set(named)) < len(named):
            problems.append(f"view {i} names an item twice: nothing is judged against itself")
        # The words of a view must be about the items it draws, or the picture shows the opposite of its caption.
        in_label, in_result = _names(view.label, items), _names(view.result or "", items)
        if in_label and len(in_label) == len(view.basis) and in_label not in (set(view.basis), ids - set(view.basis)):
            problems.append(f"view {i}: the label {view.label!r} names other items than its reference")
        if in_result and not in_result & set(view.judged):
            problems.append(f"view {i}: the result {view.result!r} names none of the items that are judged")


def _read_alternatives(s: Structure, problems: list[str]) -> None:
    lanes = [lane.id for lane in s.options.lanes]
    if len(set(lanes)) < len(lanes) or "shared" in lanes:
        problems.append("lane ids must be unique and none may be 'shared'")
    s.order = [node for node in s.spec.nodes if node.group == "shared"]
    s.lanes = {lane: [node for node in s.spec.nodes if node.group == lane] for lane in lanes}
    for node in s.spec.nodes:
        if node.group != "shared" and node.group not in s.lanes:
            problems.append(f"step {node.id!r}: group {node.group!r} is neither 'shared' nor a lane")
    for lane, steps in s.lanes.items():
        if not steps:
            problems.append(f"lane {lane!r} has no step")
    wanted = {(a.id, b.id) for steps in [s.order, *s.lanes.values()] for a, b in zip(steps, steps[1:])}
    if s.order:
        wanted |= {(s.order[-1].id, steps[0].id) for steps in s.lanes.values() if steps}
    given = {(edge.source, edge.target) for edge in s.spec.edges}
    problems += [f"no edge from {a!r} to {b!r}: the order of two steps needs its own evidence" for a, b in sorted(wanted - given)]
    problems += [f"edge {a} -> {b} does not join a step to the next one of its lane" for a, b in sorted(given - wanted)]
    for edge in s.spec.edges:
        if edge.kind not in ("sequence", "flow"):
            problems.append(f"edge {edge.source} -> {edge.target} is of kind {edge.kind!r}: steps follow one another ('sequence')")
        if edge.label:
            problems.append(f"edge {edge.source} -> {edge.target} has a label: say it in the step")
    _check_missing(s, [steps[-1] for steps in s.lanes.values() if steps], problems)
    ids = {node.id for node in s.spec.nodes}
    for node_id, marks in s.options.marks.items():
        if node_id not in ids:
            problems.append(f"options.marks names a node that does not exist: {node_id!r}")
        if marks.total > load_layout().get("alternatives", "max_marks"):
            problems.append(f"options.marks of {node_id!r}: {marks.total} marks are too many to be seen at a glance")


_READERS = {
    "process": _read_process, "driver_tree": _read_driver_tree, "matrix_2x2": _read_matrix,
    "timeline": _read_timeline, "count_flow": _read_count_flow,
    "reference_change": _read_reference_change, "alternatives": _read_alternatives,
}
