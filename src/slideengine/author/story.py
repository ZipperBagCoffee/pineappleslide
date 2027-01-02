"""The pages of a report as the model writes them: what each page says and what the reader looks at.

A page is a stack of bands; a band is a row of columns on a 12-part grid; a column is a stack of blocks. Texts take the
height their words need and pictures share the rest, so nothing has to be measured by the model and edges line up.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from dataclasses import replace
from typing import Annotated, Any, Literal, Union

from pydantic import BeforeValidator, Field, StringConstraints, ValidationError, model_validator

from ..draw.icons import ICONS
from ..specs import Spec
from .ask import Unusable, settings
from .evidence import YEARS, Evidence, Known, fill

NAME = r"^[a-z][a-z0-9_]{1,39}$"        # of a page or a picture
GRID = 12
Said = Annotated[str, StringConstraints(strip_whitespace=True)]         # blanks are no words, however many there are


def _no_yes(value: Any) -> Any:
    """To Python `true` is 1: a table with `"rows": true` would lose all but its first row."""
    if isinstance(value, bool):
        raise ValueError("a number is wanted, not true or false")
    return value


def _bare(names: Any) -> Any:
    """In the texts of a page a number is written {name}, and writers often put it so where its bare name is wanted. It is clear which one they mean."""
    if not isinstance(names, list) or not all(isinstance(name, str) for name in names):
        return names
    return [one for name in names for one in ([slot.partition(":")[0].strip() for slot in re.findall(r"\{([^{}]*)\}", name)] or [name])]


Count = Annotated[int, BeforeValidator(_no_yes)]
Share = Annotated[float, BeforeValidator(lambda share: 1 if share == 0 else share), Field(gt=0)]       # writers put 0 where nothing is to be shared


class Sample(Spec):
    """How many of one thing there are, with the pictogram that stands for it."""

    icon: str
    says: Said = Field(min_length=1)            # the number and what it counts, "{name} patients"


class Counted(Sample):
    """One of the numbers of the whole sample, on the page that shows nothing else."""

    note: str | None = None                     # which ones they are, or how many of them were used


class PictureBlock(Spec):
    """A picture: a chart, a drawing of a thing or a process, or both in one. One with `counts` is drawn by the engine, every other by the model."""

    kind: Literal["picture"]
    name: str = Field(pattern=NAME)
    shows: str = Field(min_length=1)            # what the reader sees and concludes
    form: str = Field(min_length=1)             # what is drawn and how
    tables: list[str] = Field(default_factory=list)
    facts: Annotated[list[str], BeforeValidator(_bare)] = Field(default_factory=list)
    share: Share = 1                            # its part of the height left in the column
    counts: list[Counted] = Field(default_factory=list, max_length=3)

    @model_validator(mode="before")
    @classmethod
    def _said_by_its_counts(cls, given: Any) -> Any:
        """What a picture of counts shows and looks like stands in the counts, so it cannot say anything else."""
        counts = given.get("counts") if isinstance(given, dict) else None
        if not counts or not isinstance(counts, list) or not all(isinstance(one, dict) for one in counts):
            return given
        return {**given, "shows": "; ".join(": ".join(filter(None, [str(one.get("says") or ""), str(one.get("note") or "")])) for one in counts),
                "form": f"numbers with pictograms: {', '.join(str(one.get('icon')) for one in counts)}"}


class TextBlock(Spec):
    kind: Literal["text"]
    text: str = Field(min_length=1)
    heading: str | None = None
    tone: Literal["plain", "key", "small"] = "plain"    # key: the one sentence to take along; small: a note


class BulletsBlock(Spec):
    kind: Literal["bullets"]
    items: list[str] = Field(min_length=1)
    heading: str | None = None


class NumberBlock(Spec):
    kind: Literal["number"]
    value: str                                  # one fact, "{name}"
    label: str = Field(min_length=1)
    of: str | None = None                       # the thing of `look` it belongs to: the number takes its color


class TableColumn(Spec):
    column: str = ""                            # of the table of the data; empty where the cells are written
    title: str
    unit: str = ""
    digits: Annotated[Count | None, Field(ge=0, le=6)] = None


class TableBlock(Spec):
    kind: Literal["table"]
    table: str | None = None                    # the cells come from this table of the data
    cells: list[list[str]] | None = Field(default=None, min_length=1)     # or they are written, row by row, with facts as {name}
    columns: list[TableColumn] = Field(min_length=1)
    rows: Annotated[Count, Field(ge=1)] = 8
    strong: str | None = None                   # rows whose first shown column holds this value are set bold
    heading: str | None = None

    @model_validator(mode="after")
    def _one_source(self) -> "TableBlock":
        if (self.table is None) == (self.cells is None):
            raise ValueError("a table names either a `table` of the data or its `cells`")
        if self.cells is not None and any(len(row) != len(self.columns) for row in self.cells):
            raise ValueError(f"every row of `cells` needs {len(self.columns)} texts, one for each column")
        return self


class LegendBlock(Spec):
    """What the colors of the picture beside it stand for. Names and colors are those of `look`, so it cannot differ from the pictures."""

    kind: Literal["legend"]
    things: list[str] = Field(min_length=1)


Block = Annotated[Union[PictureBlock, TextBlock, BulletsBlock, NumberBlock, TableBlock, LegendBlock], Field(discriminator="kind")]


class Column(Spec):
    width: int = Field(ge=2, le=GRID)
    blocks: list[Block] = Field(min_length=1)
    panel: bool = False                         # a light ground that holds the column together
    middle: bool = False                        # center the blocks on the height of the band. Such columns of words side by side begin at one height


class Band(Spec):
    columns: list[Column] = Field(min_length=1)
    share: Share = 1                            # its part of the height left on the page, for a band with pictures


UNSEEN = {"id": True, "part": True, "notes": True, "bands": {"__all__": {"columns": {"__all__": {"blocks": {"__all__": {"shows", "form", "tables", "facts"}}}}}}}      # of a page: what no reader finds on it


class Page(Spec):
    id: str = Field(pattern=NAME)
    title: Said = Field(min_length=1)
    context: Said = ""                          # the line under the title: what one has to know to read the page
    bands: list[Band] = Field(min_length=1)
    sample: Sample | None = None                # what the numbers on it are out of the whole, set small at its foot
    source: str = ""                            # where it comes from
    notes: str = ""                             # what to say while showing the page
    kicker: Said = ""                           # words above the title, and what kind of page it is: only reports of earlier versions have these two
    part: list[str] = Field(default_factory=list)

    def blocks(self) -> Iterator[Any]:
        for band in self.bands:
            for column in band.columns:
                yield from column.blocks

    def pictures(self) -> list[PictureBlock]:
        return [block for block in self.blocks() if isinstance(block, PictureBlock)]

    def draws_data(self) -> bool:
        """Whether numbers of the data are drawn or listed on it. The page of the whole sample says itself how many there are."""
        return any(isinstance(block, TableBlock) and block.table or isinstance(block, PictureBlock) and not block.counts and (block.tables or block.facts) for block in self.blocks())

    def seen(self) -> str:
        """The page as far as a reader sees it, its pictures by their names."""
        return self.model_dump_json(exclude=UNSEEN)


class Entity(Spec):
    name: str
    color: str
    drawn_as: str = ""


COVER = ("title", "answer")
FORMER = {"subtitle", "question", "numbers", "keeps", "asks", "options", "because", "terms"}      # what a kept report of an earlier version may still hold


class Story(Spec):
    title: Said = Field(min_length=1)           # of the talk; with the date it makes the cover
    answer: Said = Field(min_length=1)          # for the summary, and for whoever shows the cover
    look: list[Entity] = Field(default_factory=list)     # the same thing has the same color and shape everywhere
    pages: list[Page]

    def cover(self) -> dict[str, Any]:
        return self.model_dump(include=set(COVER), exclude_none=True)

    def pictures(self) -> list[tuple[Page, PictureBlock]]:
        return [(page, picture) for page in self.pages for picture in page.pictures()]


def read_story(answer: dict[str, Any]) -> Story:
    try:
        return Story.model_validate(_without_former(answer))
    except ValidationError as error:
        lines = [f"- {'.'.join(str(step) for step in item['loc'])}: {item['msg']} (got {str(item.get('input'))[:80]!r})" for item in error.errors()[:20]]
        raise Unusable("These fields are wrong:\n" + "\n".join(lines)) from None


def _without_former(part: Any) -> Any:
    if isinstance(part, list):
        return [_without_former(item) for item in part]
    return {key: _without_former(value) for key, value in part.items() if key not in FORMER} if isinstance(part, dict) else part


def written_texts(page: Page) -> list[tuple[str, str]]:
    """(where, text) of every text that reaches the files outside the pictures, the speaker's notes included."""
    found = [("title", page.title), ("context", page.context), ("kicker", page.kicker), ("source", page.source), ("notes", page.notes)]
    found += [("sample", page.sample.says)] if page.sample else []
    found += [("what the picture shows", picture.shows) for picture in page.pictures()]
    for block in page.blocks():
        if isinstance(block, TextBlock):
            found += [("text", block.text)] + ([("heading", block.heading)] if block.heading else [])
        elif isinstance(block, BulletsBlock):
            found += [("bullet", item) for item in block.items] + ([("heading", block.heading)] if block.heading else [])
        elif isinstance(block, NumberBlock):
            found += [("number", block.value), ("label", block.label)]
        elif isinstance(block, TableBlock):
            found += [("column title", text) for column in block.columns for text in (column.title, column.unit)]
            found += [("cell", text) for row in block.cells or [] for text in row]
            found += [("heading", block.heading)] if block.heading else []
        elif isinstance(block, LegendBlock):
            found += [("legend", thing) for thing in block.things]
    return found


def seen_texts(page: Page) -> list[str]:
    """The texts of a page that its reader sees outside the pictures."""
    return [text for where, text in written_texts(page) if where not in ("notes", "what the picture shows")]


def story_problems(story: Story, evidence: Evidence, known: Known | None = None) -> list[str]:
    """What the engine cannot accept in these pages. With `known`, typed numbers are judged too."""
    wrong: list[str] = []
    in_source = known and replace(known, alone=known.alone.union(map(str, YEARS)))         # when a book came out stands in no data
    things = [entity.name for entity in story.look]

    def number_faults(where: str, number: NumberBlock) -> list[str]:
        faults = [] if re.fullmatch(r"\{[^{}]+\}", number.value.strip()) else [f"{where}: a large number is one fact, written as {{name}}; got {number.value!r}"]
        if number.of is not None and number.of not in things:
            faults.append(f"{where}: the number {number.value} is of {number.of!r}, but `look` names only: {', '.join(things) or 'nothing'}")
        return faults
    wrong += [f"look: {entity.name!r} has the color {entity.color!r}; choose one of {', '.join(settings()['look'])}" for entity in story.look
              if entity.color not in settings()["look"]]
    names = [page.id for page in story.pages]
    wrong += [f"page id {name!r} is used twice" for name in sorted({name for name in names if names.count(name) > 1})]
    drawn = [picture.name for _, picture in story.pictures()]
    wrong += [f"picture name {name!r} is used twice; every picture is drawn once" for name in sorted({name for name in drawn if drawn.count(name) > 1})]
    said = [("title", story.title), ("answer", story.answer), ]
    wrong += [f"report {where}: {problem}" for where, text in said for problem in fill(text, evidence, known).wrong]
    for page in story.pages:
        where = f"page {page.id}"
        for place, text in written_texts(page):
            wrong += [f"{where}, {place} {text[:50]!r}: {problem}"
                      for problem in fill(text, evidence, in_source if place == "source" else known, formulas=True).wrong]
        if page.sample and page.sample.icon not in ICONS:
            wrong.append(f"{where}, sample: there is no pictogram {page.sample.icon!r}; choose one of {', '.join(sorted(ICONS))}")
        for band in page.bands:
            total = sum(column.width for column in band.columns)
            if total != GRID:
                wrong.append(f"{where}: the column widths of a band add up to {total}; they must add up to {GRID}")
        for block in page.blocks():
            wrong += number_faults(where, block) if isinstance(block, NumberBlock) else []
            tables = block.tables if isinstance(block, PictureBlock) else [block.table] if isinstance(block, TableBlock) and block.table else []
            wrong += [f"{where}: there is no table {name!r} (tables: {', '.join(evidence.tables)})" for name in tables if name not in evidence.tables]
            if isinstance(block, LegendBlock):
                wrong += [f"{where}: the legend names {thing!r}, but `look` names only: {', '.join(things) or 'nothing'}" for thing in block.things if thing not in things]
            if isinstance(block, PictureBlock):
                wrong += [f"{where}, picture {block.name}: there is no fact {name!r}" for name in block.facts if name not in evidence.facts]
                wrong += [f"{where}, picture {block.name}: there is no pictogram {one.icon!r}; choose one of {', '.join(sorted(ICONS))}" for one in block.counts if one.icon not in ICONS]
            if isinstance(block, TableBlock):
                wrong += [f"{where}: the unit {column.unit!r} of a table column is plain words, not a fact" for column in block.columns if "{" in column.unit]
            if isinstance(block, TableBlock) and block.table in evidence.tables:
                wrong += [f"{where}: table {block.table} has no column {column.column!r}" for column in block.columns
                          if column.column not in evidence.tables[block.table].frame.columns]
    return list(dict.fromkeys(wrong))
