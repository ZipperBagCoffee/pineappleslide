"""Deck spec: one fixed-canvas description that html and pptx are both drawn from.

Coordinates are pixels on a 1280x720 canvas.
Text lines are already broken by the engine, so both formats show the same breaks.
"""

from __future__ import annotations

from typing import Annotated, Literal, Union

from pydantic import Field, model_validator

from .base import FORMAT_VERSION, Spec

CANVAS_WIDTH = 1280
CANVAS_HEIGHT = 720

SlideKind = Literal["cover", "section", "conclusion", "checks", "evidence", "limits", "next_steps", "appendix"]
TextRole = Literal[
    "cover_title", "cover_subtitle", "kicker", "title", "subtitle", "body", "action", "bullets", "annotation",
    "label", "status", "kpi_label", "kpi_value", "table_header", "table_cell", "source", "page_number",
]
Align = Literal["left", "center", "right"]


class Box(Spec):
    x: float = Field(ge=0)
    y: float = Field(ge=0)
    width: float = Field(gt=0)
    height: float = Field(gt=0)

    @model_validator(mode="after")
    def _inside_canvas(self) -> "Box":
        if self.x + self.width > CANVAS_WIDTH + 1e-6 or self.y + self.height > CANVAS_HEIGHT + 1e-6:
            raise ValueError(
                f"box ({self.x}, {self.y}, {self.width}x{self.height}) reaches outside the "
                f"{CANVAS_WIDTH}x{CANVAS_HEIGHT} canvas"
            )
        return self


class NumberSpan(Spec):
    """One number of a text and the ledger value it states. `start` and `end` index the characters of the text."""

    start: int = Field(ge=0)
    end: int = Field(gt=0)
    fact_id: str
    field: Literal["number", "ci_low", "ci_high", "ci_level", "n"] = "number"

    @model_validator(mode="after")
    def _not_empty(self) -> "NumberSpan":
        if self.end <= self.start:
            raise ValueError(f"a number span must end after it starts (got {self.start} to {self.end})")
        return self


class TextElement(Spec):
    kind: Literal["text"] = "text"
    id: str
    role: TextRole
    box: Box
    text: str                               # the text as written, before line breaking
    lines: list[str] = Field(default_factory=list)   # filled by the renderer's text fitting
    # Indexes into `lines` where a paragraph of `text` begins; filled together with `lines`.
    # A bullet is drawn at each of these lines, so html and pptx agree on which line carries it.
    paragraph_starts: list[int] = Field(default_factory=list)
    bullet: bool = False                    # each paragraph (split on "\n" in text) is a bullet
    font_size_pt: float = Field(gt=0)
    bold: bool = False
    color: str = Field(pattern=r"^#[0-9A-Fa-f]{6}$")
    align: Align = "left"
    fact_ids: list[str] = Field(default_factory=list)   # facts this text states
    # Which number states which fact, for a text about several facts. When given, every number needs its own span.
    spans: list[NumberSpan] = Field(default_factory=list)
    table: str | None = None                # the table of the slide this is a cell of: PowerPoint gets one table, the others the cells as they stand


class FigureElement(Spec):
    kind: Literal["figure"] = "figure"
    id: str
    box: Box
    figure_id: str                          # chart or diagram id; picture file is figures/<figure_id>.png
    alt_text: str = ""


class ShapeElement(Spec):
    kind: Literal["shape"] = "shape"
    id: str
    shape: Literal["rect", "line", "icon"] = "rect"
    box: Box
    icon: str | None = None                 # the pictogram of an "icon", which fills its box in the color `fill`
    fill: str | None = Field(default=None, pattern=r"^#[0-9A-Fa-f]{6}$")
    line: str | None = Field(default=None, pattern=r"^#[0-9A-Fa-f]{6}$")
    table: str | None = None                # the table whose row it ends (line) or fills (rect)

    @model_validator(mode="after")
    def _has_its_pictogram(self) -> "ShapeElement":
        if (self.shape == "icon") != (self.icon is not None) or self.shape == "icon" and not self.fill:
            raise ValueError("a shape is an \"icon\" exactly when it names one, and then it has a color in `fill`")
        return self


Element = Annotated[Union[TextElement, FigureElement, ShapeElement], Field(discriminator="kind")]


class Slide(Spec):
    id: str                                 # "S01", "S02", ...
    kind: SlideKind
    layout: str                             # name in registry/layouts.yaml; "authored" for a page of `run`
    elements: list[Element]
    sub_question_id: str | None = None
    fact_ids: list[str] = Field(default_factory=list)
    notes: str = ""

    @model_validator(mode="after")
    def _element_ids_unique(self) -> "Slide":
        ids = [e.id for e in self.elements]
        if len(set(ids)) != len(ids):
            raise ValueError(f"slide {self.id}: element ids must be unique")
        return self

    def title(self) -> TextElement | None:
        return next((e for e in self.elements if isinstance(e, TextElement) and e.role in ("title", "cover_title")), None)

    def title_text(self) -> str:
        title = self.title()
        return title.text if title else ""


class DeckSpec(Spec):
    format_version: int = FORMAT_VERSION
    language: str = "en"
    title: str
    theme: str = "default"
    slides: list[Slide] = Field(min_length=1)
    # Names with digits that the author declared ("Only 2", "2-counter"). The number check reads them as names, not values.
    names: list[Annotated[str, Field(min_length=1)]] = Field(default_factory=list)

    @model_validator(mode="after")
    def _slide_ids_unique(self) -> "DeckSpec":
        ids = [s.id for s in self.slides]
        if len(set(ids)) != len(ids):
            raise ValueError("slide ids must be unique")
        return self
