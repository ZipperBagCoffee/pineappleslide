"""Has every picture drawn. The model writes the code, the engine draws it and measures it, and the model reads the page with
the picture in it and draws it again where something is worth changing. Pictures are independent, so several are drawn at the same time.
"""

from __future__ import annotations

import shutil
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, NamedTuple

from PIL import Image

from .. import config
from ..draw.icons import ICONS
from ..render import html, textfit
from ..specs import CANVAS_HEIGHT, CANVAS_WIDTH, DeckSpec, FigureElement
from ..verify import shots
from . import sandbox
from .ask import GaveUp, Model, Unusable, need, prompt, settings, together
from .brief import Brief
from .evidence import Evidence, Known, describe_facts, describe_tables, fill, known_numbers, unbacked
from .pages import build_deck
from .story import BulletsBlock, LegendBlock, NumberBlock, Page, PictureBlock, Story, TextBlock

SHOWN_FAULTS = 8
COUNTED = """def picture(kit, tables, facts):
    counts = [
{counts}
    ]
    wide, size = kit.width / len(counts), 100
    top = kit.height
    longest = max(kit.measure(says, 26, bold=True) for icon, says, note in counts)
    large = 26 if longest > 1.2 * (wide - 40) else min(26, 26 * (wide - 40) / longest)       # a little smaller where that saves a second line
    ends = []
    for place, (icon, says, note) in enumerate(counts):
        kit.icon(icon, (place + 0.5) * wide, top - size, size, "ink", anchor="bottom")
        ends.append(kit.text((place + 0.5) * wide, top - size - 32, says, large, bold=True, align="center", anchor="top", width=wide - 40).y0)
    lows = [min(ends)]
    for place, (icon, says, note) in enumerate(counts):
        if note:
            lows.append(kit.text((place + 0.5) * wide, lows[0] - 14, note, 17, "muted", align="center", anchor="top", width=wide - 40).y0)
    down = min(lows) / 2                # all of it stands in the middle of the height
    kit.front.set_ylim(down, kit.height + down)
"""


@dataclass
class Picture:
    """One version of a picture: its code, and what the engine measured on it."""

    name: str
    code: str
    size: tuple[int, int]
    path: Path | None = None            # the drawn version that is looked at
    error: str = ""                     # why it could not be drawn
    faults: list[str] = field(default_factory=list)         # must be corrected
    remarks: list[str] = field(default_factory=list)        # for the model to judge
    unbacked: list[str] = field(default_factory=list)       # texts with a number worked out in the code of the picture
    used: dict[str, list[str]] = field(default_factory=dict)        # facts, tables and icons the code drew from
    words: str = ""                     # all it shows in words and numbers
    labels: list[str] = field(default_factory=list)         # the same without what stands at the ticks of an axis: a tick at 50 is not about the 50 of a table
    drawings: int = 1
    form: str = ""                      # what is drawn, where whoever drew it took another form than the planned one, ...
    shows: str = ""                     # ... and what it shows
    old: bool = False                   # another one was asked for and could not be drawn: it is still what it was before

    @property
    def flaws(self) -> tuple[bool, int]:
        """How far it is from a sound drawing, whatever it shows."""
        return bool(self.error), len(self.faults)


class Drawing(NamedTuple):
    """What the model answers when it draws; without code where nothing is worth changing."""

    code: str
    form: str = ""                      # only of a form that is not the planned one
    shows: str = ""


def picture_style(language: str) -> dict[str, Any]:
    chosen = settings()
    return {"fonts": config.fonts_for(language), "colors": dict(chosen["colors"]), "series": list(chosen["series"]), "icons": ICONS}


def draw_all(model: Model, brief: Brief, story: Story, evidence: Evidence, sizes: dict[str, tuple[int, int]], record: Path,
             wanted: dict[str, str] | None = None, before: dict[str, Picture] | None = None) -> dict[str, Picture]:
    """The pictures of the story by name. `wanted` limits the work to these pictures and says what a reader found wrong with
    each; `before` holds their earlier versions."""
    jobs = [(page, block) for page, block in story.pictures() if wanted is None or block.name in wanted]
    known = known_numbers(brief.question, brief.context, brief.sources, evidence)
    deck = build_deck(story, evidence, brief.language)[0]
    placed = {page.id: deck.model_copy(update={"slides": [slide]}) for page, slide in zip(story.pages, deck.slides[1:])}        # the first is the cover

    def work(job: tuple[Page, PictureBlock]) -> Picture:
        page, block = job
        picture = _Drawer(model, brief, story, evidence, known, page, block, sizes[block.name], placed[page.id], record).draw(
            (before or {}).get(block.name), (wanted or {}).get(block.name, ""))
        model.say(f"  picture {block.name}: {picture.drawings} drawings" + (f", still {len(picture.faults)} faults" if picture.faults else ""))
        return picture

    return {picture.name: picture for picture in together([partial(work, job) for job in jobs], settings()["parallel"])}


def run_picture(code: str, evidence: Evidence, language: str, size: tuple[int, int], path: Path) -> dict[str, Any]:
    given = {"facts": evidence.for_code(), "tables": {table.name: table.frame for table in evidence.tables.values()}}
    return sandbox.run("picture", code, given, settings()["sandbox"], entry="picture", picture=path, style=picture_style(language), size=list(size))


def measured(name: str, code: str, size: tuple[int, int], evidence: Evidence, known: Known, language: str, path: Path, number: int = 1) -> Picture:
    """The picture this code draws, with what the engine finds on it."""
    done = run_picture(code, evidence, language, size, path)
    picture = Picture(name, code, size, path if done["ok"] else None, drawings=number)
    if not done["ok"]:
        picture.error = done["error"]
        return picture
    found, texts = done["result"], [item["text"] for item in done["result"]["texts"] if not item["tick"]]
    picture.used, picture.words, picture.labels = found["used"], found["words"], texts
    picture.used["tables"] = [table for table in found["used"]["tables"] if table in evidence.tables]          # and none the code put there itself: the story names them
    if found["charts"]:
        picture.faults.append(f"These charts lie on each other, so that one hides the other. Give each a place of its own, or draw both sets of data on one scale: {_some(found['charts'])}")
    for words, items in (("These words touch each other", [" / ".join(pair) for pair in found["overlap"]]), ("These words leave the picture", found["outside"]),
                         ("A line, a dot or an edge runs through these words", found["over_marks"]),
                         ("These words are smaller than 12 pt", found["small"]), ("No font has these signs; write them another way", found["missing"])):
        if items:
            picture.faults.append(f"{words}: {_some(items)}")
    if found["blank"]:
        picture.faults.append("The picture is empty")
    if found["cut"]:
        places = [f"{side} edge, {'x' if side in ('top', 'bottom') else 'y'} {start} to {end}" for side, stretches in found["cut"].items() for start, end in stretches]
        picture.remarks.append(f"Shapes are cut off by the edge of the picture or lie beyond it; bring them in unless it is meant so: {_some(places)}")
    drew_from = Evidence({name: evidence.facts[name] for name in found["used"]["facts"]}, evidence.tables)      # elsewhere a number like it means something else
    picture.unbacked = unbacked(texts, drew_from, found["used"]["tables"], known)
    if picture.unbacked:
        picture.remarks.append("These numbers are neither facts nor in the tables this picture draws from, so nobody can look them up. Show a fact that exists "
                               "(facts[\"name\"].text) or leave the number out, unless one sees in the picture itself what it is, such as a count of what is drawn: "
                               + _some(picture.unbacked))
    return picture


def on_its_page(page: DeckSpec, picture: Picture) -> Path:
    """The page with this drawing in it, as its readers will see it, at twice its size. The place of another picture stays empty: that one is being drawn."""
    path = picture.path.with_name(f"{picture.path.stem}_page.png")
    with TemporaryDirectory(prefix="slideengine_page_") as name:
        folder, figures = Path(name), [element.figure_id for element in page.slides[0].elements if isinstance(element, FigureElement)]
        for figure in figures:
            if figure == picture.name:
                shutil.copyfile(picture.path, folder / f"{figure}.png")
            else:
                Image.new("RGB", (1, 1), "white").save(folder / f"{figure}.png")
        html.write_html(textfit.fit_deck(page, "present", frozenset(figures))[0], folder, folder / "page.html")
        shutil.copyfile(shots.screenshot_slides(folder / "page.html", folder, 1, CANVAS_WIDTH, CANVAS_HEIGHT, scale=2)[0], path)
    return path


class _Drawer:
    def __init__(self, model: Model, brief: Brief, story: Story, evidence: Evidence, known: Known, page: Page, block: PictureBlock,
                 size: tuple[int, int], placed: DeckSpec, record: Path) -> None:
        self.model, self.brief, self.evidence, self.known, self.block, self.size, self.placed, self.record = model, brief, evidence, known, block, size, placed, record
        self.task = _task(brief, story, evidence, page, block, size)

    def draw(self, before: Picture | None, complaint: str) -> Picture:
        if self.block.counts:                               # nothing to choose, unless its words do not fit the place they have
            before = self._run(Drawing(counted(self.block, self.evidence)), 1)
            if not (complaint := "; ".join(filter(None, [before.error, *before.faults]))):
                return before
        with self.model.step():
            picture = self._drawn(before, complaint, 1)
            if picture.error:                               # begun anew once: more corrections of the same plan would not help
                self.task += f"\n\nAn earlier plan for this picture could not be drawn ({picture.error}). Draw it in a way that is sure to work, from the same data."
                self.task += f"\nWhat was wrong with the version before it: {complaint}" if complaint else ""
                picture = self._drawn(None, "", picture.drawings + 1)
            if picture.error:
                raise GaveUp(f"picture {self.block.name} could not be drawn in {picture.drawings} tries: {picture.error}")
            return picture

    def _drawn(self, before: Picture | None, complaint: str, number: int) -> Picture:
        """The soundest version after the model has looked at its own drawing as often as it may, or finds nothing worth changing in it. With a `complaint` the one from `before` is
        replaced by the first that can be drawn, however sound it was: it showed the wrong thing."""
        rounds, asked = settings()["rounds"], complaint
        if before is None:
            latest = self._run(self.model.ask("picture", self.task, self._read_code), number)
        else:                                               # the finished page was read, or its picture has another size now
            latest = self._run(Drawing(before.code), before.drawings)
            if not complaint and latest.flaws <= before.flaws and len(latest.remarks) <= len(before.remarks):
                return latest                               # judged before, and just as sound at its new size
            if complaint:
                latest.remarks.insert(0, f"It has to change: {complaint}")
        best, first = latest, latest.drawings
        while latest.drawings - first + 1 < rounds["picture"] + (rounds["repair"] if best.error or best.faults or complaint and latest.error else 0):
            stays = asked if not complaint else ""                              # who looks at it now did not hear why it was drawn anew, and would take that away
            try:
                again = self.model.ask("picture", self._look_prompt(latest, stays), lambda answer: self._read_again(answer, latest, complaint), [("the page", on_its_page(self.placed, latest))] if latest.path else ())
            except GaveUp:                                  # what is drawn stays; one that could not be drawn is begun anew
                break
            if not again.code:
                break
            latest = self._run(again if again.form else again._replace(form=latest.form, shows=latest.shows), latest.drawings + 1)
            if complaint and not latest.error or latest.flaws <= best.flaws:      # of two equally sound versions the later one, which answers the criticism
                best, complaint = latest, "" if not latest.error else complaint
        best.drawings, best.old = latest.drawings, bool(complaint)
        return best

    # -- the engine's part

    def _run(self, drawing: Drawing, number: int) -> Picture:
        path = self.record / f"{self.block.name}_{number}.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.with_suffix(".py").write_text(drawing.code, encoding="utf-8")
        picture = measured(self.block.name, drawing.code, self.size, self.evidence, self.known, self.brief.language, path, number)
        picture.form, picture.shows = drawing.form, drawing.shows
        return picture

    # -- the model's part

    def _read_code(self, answer: dict[str, Any]) -> Drawing:
        code = need(answer, "code", str)
        if problems := sandbox.problems_in(code, "picture"):
            raise Unusable("The code may not run:\n" + "\n".join(f"- {problem}" for problem in problems))
        other = need(answer, "other_form", dict, optional=True)
        if not other:
            return Drawing(code)
        form, shows = need(other, "form", str).strip(), str(other.get("shows") or "").strip() or self.block.shows
        if wrong := fill(shows, self.evidence, self.known).wrong + ["`form` is empty"] * (not form):
            raise Unusable("`other_form` is null, or says what is drawn instead: " + "; ".join(wrong))
        return Drawing(code, form, shows)

    def _read_again(self, answer: dict[str, Any], latest: Picture, complaint: str) -> Drawing:
        if answer.get("code"):
            return self._read_code(answer)
        if latest.error or latest.faults or complaint:
            raise Unusable("The picture must be changed: " + "; ".join([*filter(None, [latest.error, complaint]), *latest.faults]) + ". Answer with the whole corrected code.")
        return Drawing("")

    def _look_prompt(self, latest: Picture, stays: str = "") -> str:
        seen = f"IT DID NOT RUN\n{latest.error}" if latest.error else "The page with the picture it drew is above, under the name [the page], at twice its size."
        measured = "\n".join([*(f"- Must be corrected: {fault}" for fault in latest.faults), *(f"- {remark}" for remark in latest.remarks),
                              *([f"- It was drawn anew for this, which has to stay: {stays}"] if stays else [])])
        return prompt("picture_again", before=self.task, code=latest.code, seen=seen, measured=measured or "- nothing")


def counted(block: PictureBlock, evidence: Evidence) -> str:
    """The code that draws up to three counts side by side, each under its pictogram. The numbers in it are read from the facts, as in every picture."""
    def words(text: str) -> str:
        filled, parts, last = fill(text, evidence), [], 0
        for start, end, name in filled.spans:
            shown = "text" if filled.text[start:end] == evidence.facts[name].text else "number"
            parts += [repr(filled.text[last:start]), f"facts[{name!r}].{shown}"]
            last = end
        return " + ".join(part for part in [*parts, repr(filled.text[last:])] if part != "''") or "''"
    return COUNTED.replace("{counts}", "\n".join(f"        ({one.icon!r}, {words(one.says)}, {words(one.note or '')})," for one in block.counts))


def _task(brief: Brief, story: Story, evidence: Evidence, page: Page, block: PictureBlock, size: tuple[int, int]) -> str:
    def said(text: str) -> str:
        return fill(text, evidence).text

    around = _around(page, block)
    named = [fact for text in [*(words for _, words in around), block.shows, block.form] for _, _, fact in fill(text, evidence).spans]
    chosen = list(dict.fromkeys([*block.facts, *named]))
    more = "\n".join(f'"{table.name}": {table.means} Columns: {", ".join(map(str, table.frame.columns))}' for table in evidence.tables.values() if table.name not in block.tables)
    rest = [name for name, fact in evidence.facts.items() if name not in chosen and fact.basis != "recalled"]        # a bare name does not say that nobody looked it up
    asked = {key: said for key, said in brief.words().items() if key != "context"}
    return prompt("picture", **asked, look="\n".join(f"- {entity.name}: {entity.color}. {entity.drawn_as}" for entity in story.look) or "(free)",
                  page="\n".join(f"- {place}: {said(words)}" if words else f"- {place}" for place, words in around),
                  shows=said(block.shows), form=said(block.form), width=size[0], height=size[1], icons=", ".join(sorted(ICONS)),
                  facts=describe_facts(evidence, chosen) + (f"\nAlso there, if needed: {', '.join(rest)}" if rest else ""),
                  tables=describe_tables(evidence, block.tables) + (f"\nAlso there, if another form needs them:\n{more}" if more else ""))


def _around(page: Page, block: PictureBlock) -> list[tuple[str, str]]:
    """What a reader of the page meets, in that order: where it stands, and its words. This picture has none here."""
    around, passed = [("the title", page.title), *([("the line under the title", page.context)] if page.context else [])], False
    for band in page.bands:
        here = any(one is block for column in band.columns for one in column.blocks)
        for column in band.columns:
            aside = here and not any(one is block for one in column.blocks)
            for one in column.blocks:
                if one is block:
                    around.append(("your picture", ""))
                    passed = True
                    continue
                words = ([one.text] if isinstance(one, TextBlock) else one.items if isinstance(one, BulletsBlock) else [f"{one.value} {one.label}"] if isinstance(one, NumberBlock)
                         else [f"the legend, which names {', '.join(one.things)}"] if isinstance(one, LegendBlock)
                         else [f"another picture, which shows: {one.shows}"] if isinstance(one, PictureBlock) else [])
                around += [("beside it" if aside else "under it" if passed else "over it", line) for line in words]
    return around + ([("at the foot of the page, small, beside a pictogram", page.sample.says)] if page.sample else [])


def _some(items: list[str]) -> str:
    shown = "; ".join(repr(" ".join(item.split())) for item in items[:SHOWN_FAULTS])
    return shown + (f" and {len(items) - SHOWN_FAULTS} more" if len(items) > SHOWN_FAULTS else "")
