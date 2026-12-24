"""Chart and diagram specs: what to draw. Drawing itself is done by the generated script.

Chart: research doc 17 section 10.2. Diagram: research I002 synthesis 1-4, doc 12 section 6.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import Field, model_validator

from .base import ClaimStatus, Spec

Transform = Literal["raw", "difference", "share", "index", "cumulative", "rank"]
EmphasisMeans = Literal["color", "opacity", "stroke", "line", "band"]
DiagramTemplate = Literal["process", "driver_tree", "matrix_2x2", "timeline", "count_flow", "reference_change", "alternatives"]
EdgeKind = Literal["sequence", "flow", "cause", "contains"]
PlacedEdgeKind = Literal["sequence", "flow", "cause", "contains", "reference", "gap"]   # the last two: drawn by reference_change


class Size(Spec):
    """Picture size in slide pixels; equals the slide slot it goes into."""

    width: int = Field(gt=0, le=1280)
    height: int = Field(gt=0, le=720)


class Emphasis(Spec):
    targets: list[str] = Field(default_factory=list, max_length=2)   # category or series names
    means: EmphasisMeans = "color"


class Annotation(Spec):
    anchor: Literal["point", "title", "axis", "side"] = "side"
    text: str
    fact_id: str | None = None


class ChartSpec(Spec):
    id: str                                 # e.g. "S04_C1"; also the xlsx sheet name
    registry_id: str                        # chart registry item
    draw_function: str                      # drawing archetype in slideengine.draw
    options: dict[str, Any] = Field(default_factory=dict)   # archetype options (sort, orientation, ...)
    fields: dict[str, str] = Field(default_factory=dict)    # role in the chart -> column of the sheet
    fact_ids: list[str] = Field(default_factory=list)
    transform: Transform = "raw"
    emphasis: Emphasis = Field(default_factory=Emphasis)
    annotations: list[Annotation] = Field(default_factory=list)
    how_to_read: str | None = None          # set when the chart is unfamiliar to the audience
    size: Size


class Evidence(Spec):
    """Where a diagram element comes from. Every element needs one (project goal G11)."""

    kind: Literal["text_span", "fact", "data"]
    ref: str                                # reference text location, fact id, or data column
    quote: str | None = None                # for text_span: the exact words, checked by string match

    @model_validator(mode="after")
    def _text_needs_quote(self) -> "Evidence":
        if self.kind == "text_span" and not self.quote:
            raise ValueError("evidence of kind text_span needs the quoted words")
        return self


class Node(Spec):
    id: str
    label: str = Field(min_length=1)
    evidence: Evidence
    claim_status: ClaimStatus = "observed"
    value_fact_id: str | None = None        # number shown in the node comes from this fact
    group: str | None = None                # e.g. quadrant, lane, level


class Edge(Spec):
    source: str
    target: str
    kind: EdgeKind = "sequence"
    label: str | None = None
    evidence: Evidence
    claim_status: ClaimStatus = "observed"


class DiagramSpec(Spec):
    """Structure only: no coordinates. The engine's layout places it."""

    id: str
    registry_id: str
    template: DiagramTemplate
    nodes: list[Node] = Field(min_length=1)
    edges: list[Edge] = Field(default_factory=list)
    options: dict[str, Any] = Field(default_factory=dict)   # e.g. axis labels of a 2x2
    size: Size

    @model_validator(mode="after")
    def _edges_point_at_nodes(self) -> "DiagramSpec":
        ids = [n.id for n in self.nodes]
        if len(set(ids)) != len(ids):
            raise ValueError("node ids must be unique")
        for edge in self.edges:
            for end in (edge.source, edge.target):
                if end not in ids:
                    raise ValueError(f"edge end {end!r} is not a node id")
        return self


class PlacedNode(Spec):
    id: str
    x: float
    y: float
    width: float
    height: float
    lines: list[str]                        # label already broken into lines
    font_size_pt: float
    style: str = "box"


class PlacedEdge(Spec):
    source: str
    target: str
    points: list[tuple[float, float]] = Field(min_length=2)
    kind: PlacedEdgeKind = "sequence"
    dashed: bool = False                    # hypotheses, missing steps and gaps are drawn dashed
    label: str | None = None
    label_xy: tuple[float, float] | None = None


class PlacedText(Spec):
    text: str
    x: float
    y: float
    font_size_pt: float
    align: Literal["left", "center", "right"] = "center"
    bold: bool = False


class SceneBasis(Spec):
    """What one element of a diagram rests on, in words. The picture does not depend on it."""

    element: str                            # "node n1", "edge n1 -> n2"
    text: str = ""                          # the label shown
    evidence: str                           # the quoted words, the fact or the data column
    claim_status: str = ""                  # observed, example, ... as checked against the evidence


class DiagramScene(Spec):
    """A placed diagram: coordinates in pixels of its own picture. Goes to xlsx sheets."""

    id: str
    template: DiagramTemplate
    size: Size
    nodes: list[PlacedNode]
    edges: list[PlacedEdge] = Field(default_factory=list)
    texts: list[PlacedText] = Field(default_factory=list)
    basis: list[SceneBasis] = Field(default_factory=list)   # element -> evidence, for the reader of the workbook
