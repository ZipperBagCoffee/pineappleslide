"""The pages of a report as the model writes them: what each page says and what the reader looks at.

A page is a stack of bands; a band is a row of columns on a 12-part grid; a column is a stack of blocks. Texts take the
height their words need and pictures share the rest, so nothing has to be measured by the model and edges line up.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Iterator
from typing import Annotated, Any, Literal, Union

from pydantic import BeforeValidator, Field, StringConstraints, ValidationError

from ..specs import Spec
from .ask import Unusable, settings
from .evidence import Evidence, Known, fill, unit_of_another

Part = Literal["answer", "background", "mechanism", "evidence", "comparison", "trust", "limits", "next", "method"]
NEEDED: tuple[str, ...] = ("evidence", "trust", "limits", "method")        # the answer stands on the cover
NAME = r"^[a-z][a-z0-9_]{1,39}$"        # of a page or a picture
_LABEL = re.compile(r"\"([^\"]+)\"|“([^”]+)”|‘([^’]+)’|「([^」]+)」|«([^»]+)»|(?<!\w)'((?:[^']|(?<=\w)'(?=\w))+)'(?!\w)")        # in quotation marks; an apostrophe is none
GRID = 12
Said = Annotated[str, StringConstraints(strip_whitespace=True)]         # blanks are no words, however many there are
def _no_yes(value: Any) -> Any:
    """To Python `true` is 1: a table with `"rows": true` would lose all but its first row."""
    if isinstance(value, bool):
        raise ValueError("a number is wanted, not true or false")
    return value


Count = Annotated[int, BeforeValidator(_no_yes)]
Share = Annotated[float, BeforeValidator(lambda share: 1 if share == 0 else share), Field(gt=0, le=10)]       # writers put 0 where nothing is to be shared


class Form(Spec):
    form: str
    why: str


class PictureBlock(Spec):
    """A picture: a chart, a drawing of a thing or a process, or both in one."""

    kind: Literal["picture"]
    name: str = Field(pattern=NAME)
    shows: str = Field(min_length=20)           # what the reader sees and concludes, one or two sentences
    options: list[Form] = Field(min_length=2, max_length=4)     # forms that were weighed
    form: str = Field(min_length=10)            # the one that was chosen, described so that it can be drawn
    tables: list[str] = Field(default_factory=list)
    facts: list[str] = Field(default_factory=list)
    share: Share = 1                            # its part of the height left in the column


class TextBlock(Spec):
    kind: Literal["text"]
    text: str = Field(min_length=1)
    heading: str | None = None
    tone: Literal["plain", "key", "small"] = "plain"    # key: the one sentence to take along; small: a note


class BulletsBlock(Spec):
    kind: Literal["bullets"]
    items: list[str] = Field(min_length=2)
    heading: str | None = None


class NumberBlock(Spec):
    kind: Literal["number"]
    value: str                                  # one fact, "{name}"
    label: str = Field(min_length=3)
    of: str | None = None                       # the thing of `look` it belongs to: the number takes its color


class TableColumn(Spec):
    column: str
    title: str
    unit: str = ""
    digits: Annotated[Count | None, Field(ge=0, le=6)] = None


class TableBlock(Spec):
    kind: Literal["table"]
    table: str
    columns: list[TableColumn] = Field(min_length=2, max_length=7)
    rows: Annotated[Count, Field(ge=1, le=12)] = 8
    strong: str | None = None                   # rows whose first shown column holds this value are set bold
    heading: str | None = None


Block = Annotated[Union[PictureBlock, TextBlock, BulletsBlock, NumberBlock, TableBlock], Field(discriminator="kind")]


class Column(Spec):
    width: int = Field(ge=2, le=GRID)
    blocks: list[Block] = Field(min_length=1, max_length=6)
    panel: bool = False                         # a light ground that holds the column together
    middle: bool = False                        # center the blocks on the height of the band. Such columns of words side by side begin at one height


class Band(Spec):
    columns: list[Column] = Field(min_length=1, max_length=5)
    share: Share = 1                            # its part of the height left on the page, for a band with pictures


class Kept(Spec):
    """Words without which a statement of a page would be false, or claim more than is shown: an objection was answered with them. Whoever makes
    the page shorter may say them in another way, or take the whole statement off, but should not leave it there without them. (In D024 nine of
    thirteen late objections had been answered before, and the answer was taken off the page again.)"""

    words: str = Field(min_length=1)
    because: str = ""
    instead_of: str = Field(default="", exclude=True)       # the words on the list for which these stand now: whoever makes the page shorter says so. It is read once and kept nowhere


UNSEEN = {"id": True, "asks": True, "part": True, "notes": True, "keeps": True,                # of a page: what no reader finds on it
          "bands": {"__all__": {"columns": {"__all__": {"blocks": {"__all__": {"shows", "options", "form", "tables", "facts"}}}}}}}


class Page(Spec):
    id: str = Field(pattern=NAME)
    asks: str = Field(min_length=5)             # the reader's question this page settles
    part: list[Part] = Field(min_length=1)
    kicker: Said = Field(min_length=2, max_length=48)
    title: Said = Field(min_length=10)
    bands: list[Band] = Field(min_length=1, max_length=4)
    source: str = ""                            # where it comes from, and what is a general principle or an assumption
    notes: str = ""                             # what to say while showing the page
    keeps: list[Kept] = Field(default_factory=list)

    def blocks(self) -> Iterator[Any]:
        for band in self.bands:
            for column in band.columns:
                yield from column.blocks

    def pictures(self) -> list[PictureBlock]:
        return [block for block in self.blocks() if isinstance(block, PictureBlock)]

    def seen(self) -> str:
        """The page as far as a reader sees it, its pictures by their names."""
        return self.model_dump_json(exclude=UNSEEN)

    def arrangement(self) -> str:
        """What stands beside and below what. A picture with words beside it is one arrangement, whatever the widths and the side."""
        def holds(column: Column) -> str:
            drawn = [isinstance(block, PictureBlock) for block in column.blocks]
            return "picture" if all(drawn) else "picture and words" if any(drawn) else "words"
        return ", below it ".join(" beside ".join(sorted(map(holds, band.columns))) for band in self.bands)


class Entity(Spec):
    name: str
    color: str
    drawn_as: str = ""


class Term(Spec):
    term: str = Field(min_length=2)
    means: str = Field(min_length=5)


COVER = ("title", "answer")
FORMER = ("subtitle", "question", "numbers")    # stood on the cover once, too much for one look (D024); a kept report may still hold them


class Story(Spec):
    title: Said = Field(min_length=5)           # the question in a few words; with the answer it makes the cover
    answer: Said = Field(min_length=20)
    look: list[Entity] = Field(default_factory=list, max_length=8)      # the same thing has the same color and shape everywhere
    terms: list[Term] = Field(default_factory=list)                     # ... and a word has the same meaning on every page and in every picture
    keeps: list[Kept] = Field(default_factory=list)                     # of the cover
    pages: list[Page]

    def cover(self) -> dict[str, Any]:
        return self.model_dump(include=set(COVER), exclude_none=True)

    def pictures(self) -> list[tuple[Page, PictureBlock]]:
        return [(page, picture) for page in self.pages for picture in page.pictures()]


def read_story(answer: dict[str, Any]) -> Story:
    try:
        return Story.model_validate({key: value for key, value in answer.items() if key not in FORMER})
    except ValidationError as error:
        lines = [f"- {'.'.join(str(step) for step in item['loc'])}: {item['msg']} (got {str(item.get('input'))[:80]!r})" for item in error.errors()[:20]]
        raise Unusable("These fields are wrong:\n" + "\n".join(lines)) from None


def written_texts(page: Page) -> list[tuple[str, str]]:
    """(where, text) of every text that reaches the files outside the pictures, the speaker's notes included."""
    found = [("title", page.title), ("kicker", page.kicker), ("source", page.source), ("notes", page.notes)]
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
            found += [("heading", block.heading)] if block.heading else []
    return found


def seen_texts(page: Page) -> list[str]:
    """The texts of a page that its reader sees outside the pictures."""
    return [text for where, text in written_texts(page) if where not in ("notes", "what the picture shows")]


def bare(text: str) -> str:
    """The words and digits of a text without the signs, breaks and capitals between them, to look for one text in another."""
    return f" {' '.join(re.findall(r'[^\W\d_]+|\d+|[%°]', text.casefold()))} "


def labels(form: str) -> list[str]:
    """What a picture is to say: the words in quotation marks. The rest of its form tells how it is drawn, and stood in two pictures as if it were a label."""
    return [next(filter(None, found)) for found in _LABEL.findall(form)]


def says(texts: Iterable[str], words: str) -> bool:
    """Whether these words stand in one of the texts."""
    wanted = bare(words)
    return bool(wanted.strip()) and any(wanted in bare(text) for text in texts)


def as_said(words: str, texts: Iterable[str], evidence: Evidence) -> str:
    """These words with their numbers, as they stand in one of the texts; empty where none of them says them. Behind a fact its unit is left out where the text
    says it itself ("{fits} tested fits"), and words that end right there do not show that."""
    texts, without = list(texts), re.sub(r"\{([^{}:]*)\}(?=[^{}]*\Z)", r"{\1:number}", words)
    return next((said for each in (words, without) if says(texts, said := fill(each, evidence).text)), "")


def told_on(story: Story, evidence: Evidence) -> dict[str, list[str]]:
    """What the cover and every page say, their pictures included, with the numbers in it."""
    places = {"cover": [story.title, story.answer]}
    places |= {page.id: [*seen_texts(page), *(label for picture in page.pictures() for label in labels(picture.form))] for page in story.pages}
    return {name: [fill(text, evidence).text for text in texts] for name, texts in places.items()}


def kept_on(story: Story) -> dict[str, list[Kept]]:
    """The words that answered an objection, by the cover and the pages."""
    return {"cover": story.keeps, **{page.id: page.keeps for page in story.pages}}


def lost_words(story: Story, evidence: Evidence) -> dict[str, list[Kept]]:
    """Words that answered an objection and that their page no longer says, by the page."""
    told = told_on(story, evidence)
    lost = {name: [kept for kept in kepts if not as_said(kept.words, told[name], evidence)] for name, kepts in kept_on(story).items()}
    return {name: kepts for name, kepts in lost.items() if kepts}


def without_lost(story: Story, evidence: Evidence) -> Story:
    """The story with no words noted that are not there any more: what they answered went with them, or an expert will say that it did not."""
    lost = lost_words(story, evidence)
    pages = [page.model_copy(update={"keeps": [kept for kept in page.keeps if kept not in lost[page.id]]}) if page.id in lost else page for page in story.pages]
    return story.model_copy(update={"keeps": [kept for kept in story.keeps if kept not in lost.get("cover", [])], "pages": pages})


def words_for(page: Page, picture: PictureBlock, evidence: Evidence) -> list[str]:
    """Words that answered an objection and that this picture has to carry: they are a label in its form and stand in no text of the page."""
    texts, drawn = ([fill(text, evidence).text for text in found] for found in (seen_texts(page), labels(picture.form)))
    return [said for kept in page.keeps if not as_said(kept.words, texts, evidence) and (said := as_said(kept.words, drawn, evidence))]


def alike(story: Story) -> list[str]:
    """A remark when most pages are arranged in one way. Worth asking for once; no reason to stop a report. A page that is one picture
    is arranged by its picture: a wish to vary these would only bring words back to them."""
    kinds = [page.arrangement() for page in story.pages]
    usual = max((kind for kind in kinds if kind != "picture"), key=kinds.count, default="")
    if kinds.count(usual) <= max(settings()["pages"]["alike"] * len(kinds), 3):
        return []
    return [f"{kinds.count(usual)} of {len(kinds)} pages have one arrangement ({usual}): "
            f"{', '.join(page.id for page, kind in zip(story.pages, kinds) if kind == usual)}. At most half should be alike. Find the pages whose content "
            "reads better otherwise: a sequence or a long series over the full width with its words below, two things compared side by side, "
            "key numbers in a row above the picture, one picture that says it all"]


def story_problems(story: Story, evidence: Evidence, known: Known | None = None, *, whole: bool = True) -> list[str]:
    """What the engine cannot accept in these pages. With `known`, typed numbers are judged too; `whole` also judges what the
    pages must hold together."""
    limits, wrong = settings()["pages"], []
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
    said = [("title", story.title), ("answer", story.answer), *((f"term {term.term!r}", term.means) for term in story.terms)]
    wrong += [f"report {where}: {problem}" for where, text in said for problem in fill(text, evidence, known).wrong]
    if whole:
        if not limits["least"] <= len(story.pages) <= limits["most"]:
            wrong.append(f"{len(story.pages)} pages: write between {limits['least']} and {limits['most']}")
        held = {part for page in story.pages for part in page.part}
        wrong += [f"no page has the part {part!r}: {limits['needed'][part]}" for part in NEEDED if part not in held]
    for page in story.pages:
        where = f"page {page.id}"
        for place, text in written_texts(page):
            wrong += [f"{where}, {place} {text[:50]!r}: {problem}" for problem in fill(text, evidence, known, formulas="method" in page.part).wrong]
        for band in page.bands:
            total = sum(column.width for column in band.columns)
            if total != GRID:
                wrong.append(f"{where}: the column widths of a band add up to {total}; they must add up to {GRID}")
        for block in page.blocks():
            wrong += number_faults(where, block) if isinstance(block, NumberBlock) else []
            tables = block.tables if isinstance(block, PictureBlock) else [block.table] if isinstance(block, TableBlock) else []
            wrong += [f"{where}: there is no table {name!r} (tables: {', '.join(evidence.tables)})" for name in tables if name not in evidence.tables]
            if isinstance(block, PictureBlock):
                wrong += [f"{where}, picture {block.name}: there is no fact {name!r}" for name in block.facts if name not in evidence.facts]
            if isinstance(block, TableBlock):
                wrong += [f"{where}: the unit {column.unit!r} of a table column is plain words, not a fact" for column in block.columns if "{" in column.unit]
            if isinstance(block, TableBlock) and block.table in evidence.tables:
                wrong += [f"{where}: table {block.table} has no column {column.column!r}" for column in block.columns
                          if column.column not in evidence.tables[block.table].frame.columns]
        if not page.pictures() and not set(page.part) & {"trust", "limits", "next", "method"}:
            wrong.append(f"{where}: it has no picture; only a page about trust, limits, next steps or the method may do without one")
    return list(dict.fromkeys(wrong + unit_problems(story, evidence) * whole))


def unit_problems(story: Story, evidence: Evidence) -> list[str]:
    """Tables and big numbers of the pages that say another unit than the one their values are in: 547 kW stood on a slide as 547 MW."""
    wrong = []
    for page in story.pages:
        for block in page.blocks():
            fact = evidence.facts.get(block.value.strip()[1:-1].removesuffix(":number")) if isinstance(block, NumberBlock) else None
            if fact and (unit := unit_of_another([block.label], [fact.unit])):
                wrong.append(f"page {page.id}: the label {block.label!r} says {unit!r} of a number in {fact.unit!r}: nobody converts it. Write the unit it is in, or none")
            elif fact and block.value.strip().endswith(":number}") and not re.match(r"[A-Z]\b", block.label):         # the label goes on where the number ends; "A year earlier" does not
                wrong += [f"page {page.id}: {line}" for line in fill(f"{block.value.strip()} {block.label}", evidence).wrong]
            if not isinstance(block, TableBlock) or block.table not in evidence.tables:
                continue
            about = {column.column: evidence.tables[block.table].columns.get(column.column, "") for column in block.columns}
            found = [(column.column, unit) for column in block.columns if (unit := unit_of_another([column.title], [about[column.column]], column.unit))]
            found += [("heading", unit)] * bool(unit := unit_of_another([block.heading or ""], list(about.values())))
            wrong += [f"page {page.id}: the table {block.table} says {unit!r} of its {name!r}, whose values are {about.get(name) or '; '.join(filter(None, about.values()))!r}: nobody "
                      "converts them. Write the unit the values are in, or none" for name, unit in found]
    return wrong
