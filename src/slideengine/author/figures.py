"""Has every picture drawn. The model writes the code, the engine draws it and measures it, and the model looks at what came
out and draws it again until nothing is worth changing. Pictures are independent, so several are drawn at the same time.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import Any, NamedTuple

from pydantic import ValidationError

from .. import config
from ..draw.icons import ICONS
from . import sandbox
from .ask import Doubtful, GaveUp, Model, Unusable, lines, need, prompt, settings, together
from .brief import Brief
from .evidence import Evidence, Known, describe_facts, describe_tables, fill, known_numbers, unbacked
from .forms import charts
from .story import BulletsBlock, NumberBlock, Page, PictureBlock, Story, TextBlock, labels, says, words_for

SHOWN_FAULTS = 8
NOBODY = "(nobody was asked)"
EMPTY = "The picture is empty"
CAME = ("at once", "with effort", "not at all")         # how somebody came to what a picture says who saw nothing else
AT_ONCE, _, NOT_SEEN = (f"They came to it {way}." for way in CAME)              # begins what is noted of them
BEFORE_THAT = "Of the version before this one: "        # begins what they said of that, where they had come to it at once and only small things have changed since
OTHER_FORM = "Nobody objected to this picture, but it is described otherwise now. Where it shows this already, leave `problems` empty: "       # begins what is said of it then


@dataclass
class Picture:
    """One version of a picture: its code, and what the engine measured on it."""

    name: str
    code: str
    size: tuple[int, int]
    idea: str = ""
    path: Path | None = None            # the drawn version that is looked at
    error: str = ""                     # why it could not be drawn
    faults: list[str] = field(default_factory=list)         # must be corrected
    remarks: list[str] = field(default_factory=list)        # for the model to judge
    unbacked: list[str] = field(default_factory=list)       # texts with a number worked out in the code of the picture
    used: dict[str, list[str]] = field(default_factory=dict)        # facts, tables and icons the code drew from
    words: str = ""                     # all it shows in words and numbers
    labels: list[str] = field(default_factory=list)         # the same without what stands at the ticks of an axis: a tick at 50 is not about the 50 of a table
    drawings: int = 1
    alone: str = ""                     # what somebody took from it who saw nothing else
    form: str = ""                      # what is drawn, where whoever drew it took another form than the planned one, ...
    because: str = ""                   # ... what one compares in it ...
    shows: str = ""                     # ... and what it shows
    missed: bool = False                # they did not take from it what it is to say
    old: bool = False                   # a new one was asked for, and none as good could be drawn: it is still what it was before

    @property
    def flaws(self) -> tuple[bool, int]:
        """How far it is from a sound drawing, whatever it shows."""
        return bool(self.error), len(self.faults)

    @property
    def rank(self) -> tuple[bool, int, int]:
        """The same, and then how somebody came to what it says who saw nothing else: at once; with effort, or nobody has seen it; not at all."""
        return *self.flaws, 0 if self.at_once else 2 if self.alone.startswith(NOT_SEEN) else 1

    @property
    def at_once(self) -> bool:
        return self.alone.removeprefix(BEFORE_THAT).startswith(AT_ONCE)

    @property
    def puzzled(self) -> bool:
        """Somebody saw it alone and did not come to what it says at once."""
        return bool(self.alone) and not self.at_once


class Drawing(NamedTuple):
    """What the model answers when it draws."""

    code: str
    idea: str = ""
    form: str = ""                      # only of a form that is not the planned one
    because: str = ""
    shows: str = ""
    missed: bool = False                # whether somebody who saw only the version before did not come to its point


def picture_style(language: str) -> dict[str, Any]:
    chosen = settings()
    return {"fonts": config.fonts_for(language), "colors": dict(chosen["colors"]), "series": list(chosen["series"]), "icons": ICONS}


def draw_all(model: Model, brief: Brief, story: Story, evidence: Evidence, sizes: dict[str, tuple[int, int]], record: Path,
             wanted: dict[str, str] | None = None, before: dict[str, Picture] | None = None) -> dict[str, Picture]:
    """The pictures of the story by name. `wanted` limits the work to these pictures and says what a reader found wrong with
    each; `before` holds their earlier versions."""
    jobs = [(page, block) for page, block in story.pictures() if wanted is None or block.name in wanted]
    known = known_numbers(brief.question, brief.context, brief.sources, evidence)

    def work(job: tuple[Page, PictureBlock]) -> Picture:
        page, block = job
        picture = _Drawer(model, brief, story, evidence, known, page, block, sizes[block.name], record).draw(
            (before or {}).get(block.name), (wanted or {}).get(block.name, ""))
        model.say(f"  picture {block.name}: {picture.drawings} drawings" + (f", still {len(picture.faults)} faults" if picture.faults else ""))
        return picture

    return {picture.name: picture for picture in together([partial(work, job) for job in jobs], settings()["parallel"])}


def run_picture(code: str, evidence: Evidence, language: str, size: tuple[int, int], path: Path) -> dict[str, Any]:
    given = {"facts": evidence.for_code(), "tables": {table.name: table.frame for table in evidence.tables.values()}}
    return sandbox.run("picture", code, given, settings()["sandbox"], entry="picture", picture=path, style=picture_style(language), size=list(size))


def measured(name: str, code: str, idea: str, size: tuple[int, int], evidence: Evidence, known: Known, language: str, path: Path, number: int = 1) -> Picture:
    """The picture this code draws, with what the engine finds on it."""
    done = run_picture(code, evidence, language, size, path)
    picture = Picture(name, code, size, idea, path if done["ok"] else None, drawings=number)
    if not done["ok"]:
        picture.error = done["error"]
        return picture
    found, texts = done["result"], [item["text"] for item in done["result"]["texts"] if not item["tick"]]
    picture.used, picture.words, picture.labels = found["used"], found["words"], texts
    picture.used["tables"] = [table for table in found["used"]["tables"] if table in evidence.tables]          # and none the code put there itself: the story names them
    for words, items in (("These words touch each other", [" / ".join(pair) for pair in found["overlap"]]), ("These words leave the picture", found["outside"]),
                         ("These words are smaller than 12 pt", found["small"]), ("No font has these signs; write them another way", found["missing"])):
        if items:
            picture.faults.append(f"{words}: {_some(items)}")
    if found["blank"]:
        picture.faults.append(EMPTY)
    if found["over_marks"]:
        picture.remarks.append(f"These words lie over drawn marks; move them where they are hard to read: {_some(found['over_marks'])}")
    if found["tight"]:
        picture.remarks.append(f"A line or the edge of a shape touches these words at the side; give them air: {_some(found['tight'])}")
    if found["cut"]:
        places = [f"{side} edge, {'x' if side in ('top', 'bottom') else 'y'} {start} to {end}" for side, stretches in found["cut"].items() for start, end in stretches]
        picture.remarks.append(f"Shapes are cut off by the edge of the picture or lie beyond it; bring them in unless it is meant so: {_some(places)}")
    if found["empty_edges"]:
        picture.remarks.append("Empty edges: " + ", ".join(f"{side} {room} px" for side, room in found["empty_edges"].items()))
    drew_from = Evidence({name: evidence.facts[name] for name in found["used"]["facts"]}, evidence.tables)      # elsewhere a number like it means something else
    picture.unbacked = unbacked(texts, drew_from, found["used"]["tables"], known)
    if picture.unbacked:
        picture.remarks.append("These numbers are neither facts nor in the tables this picture draws from, so nobody can look them up. Show a fact that exists "
                               "(facts[\"name\"].text) or leave the number out, unless one sees in the picture itself what it is, such as a count of what is drawn: "
                               + _some(picture.unbacked))
    return picture


class _Drawer:
    def __init__(self, model: Model, brief: Brief, story: Story, evidence: Evidence, known: Known, page: Page, block: PictureBlock,
                 size: tuple[int, int], record: Path) -> None:
        self.model, self.brief, self.evidence, self.known, self.block, self.size = model, brief, evidence, known, block, size
        self.record, self.keeps, self.terms = record, words_for(page, block, evidence), _terms(story, evidence)
        self.task = _task(brief, story, evidence, page, block, size, self.keeps)
        self.said_title = self._said(page.title)

    def _said(self, text: str) -> str:
        return fill(text, self.evidence).text

    def draw(self, before: Picture | None, complaint: str) -> Picture:
        with self.model.step():
            return self._accepted(before, complaint)

    def _accepted(self, before: Picture | None, complaint: str) -> Picture:
        picture = self._drawn(before, complaint, 1)
        if picture.error:                                   # begun anew once: more corrections of the same plan would not help
            self.task += f"\n\nAn earlier plan for this picture could not be drawn ({picture.error}). Choose a simpler form that is sure to work."
            self.task += f"\nA reader said of the version before it: {complaint}" if complaint else ""
            picture = self._drawn(None, "", picture.drawings + 1)
        if picture.error:
            raise GaveUp(f"picture {self.block.name} could not be drawn in {picture.drawings} tries: {picture.error}")
        return picture

    def _drawn(self, before: Picture | None, complaint: str, number: int) -> Picture:
        """The soundest version after the model has looked at its own drawing as often as it may, and has heard what somebody took from it who saw nothing else. A version
        a reader objected to, or whose point they missed, is replaced by the first that answers them, however sound it was drawn: it showed the wrong thing. One that is to show
        something else now is replaced by one that is drawn as well, though that takes an effort to read: under the new words of its page the old one would show the wrong thing."""
        rounds = settings()["rounds"]
        if before is None:
            latest = self._run(self.model.ask("picture", self.task, self._read_code), number)
            self._show(latest)
        else:                                               # the finished page was read, or its picture has another size now
            latest = self._run(Drawing(before.code, before.idea), before.drawings)
            latest.alone = before.alone
            if not complaint and latest.rank <= before.rank and _kinds(latest) <= _kinds(before):
                return latest                               # judged before, and just as sound at its new size
            if complaint:
                latest.remarks.insert(0, complaint if complaint.startswith(OTHER_FORM) else f"A reader of the finished page says: {complaint}")
        best, earlier, first, asked, sound, missed, again = latest, latest, latest.drawings, "", complaint.startswith(OTHER_FORM), False, ()
        past = latest if sound and before.shows != self.block.shows else None       # nobody objected to it, but its page says something else now
        while latest.drawings - first + 1 < rounds["picture"] + (rounds["repair"] if best.error or best.faults or missed or best is past else 0):
            try:
                again = self.model.ask("picture", self._look_prompt(latest), lambda answer: self._read_again(answer, latest, "" if sound else complaint),
                                       [("your picture", latest.path)] if latest.path else ())
            except GaveUp:                                  # what is drawn stays; one that could not be drawn is begun anew
                self._unseen(best)
                break
            if not again.code:                              # nothing is worth changing in it, but it may have been said to show something else
                if again.form:
                    latest.form, latest.because, latest.shows = again.form, again.because, again.shows
                again = None
                break
            latest.missed = again.missed
            earlier, latest = latest, self._run(again if again.form else again._replace(form=latest.form, because=latest.because, shows=latest.shows), latest.drawings + 1)
            latest.idea = latest.idea or earlier.idea
            if again.missed or again.form or complaint or not earlier.at_once:
                self._show(latest)
            else:                                           # what could not be drawn takes nothing over, so that somebody sees the one after it
                latest.alone = "" if latest.error else BEFORE_THAT + earlier.alone.removeprefix(BEFORE_THAT)
            missed = missed or again.missed and earlier is best     # until there is a drawing that can take the place of the one whose point was missed
            nothing = bool(latest.error) or EMPTY in latest.faults
            as_good = latest.flaws <= best.flaws if best is past else latest.rank <= best.rank      # of two equally good versions the later one, which answers the criticism
            if complaint and not sound or missed and not nothing or as_good:
                best, missed = latest, missed and nothing
            asked, complaint = complaint.removeprefix(OTHER_FORM) or asked, ""       # answered by a new drawing, which is judged like any other
            if asked:
                latest.remarks.insert(0, f"It was drawn to answer this, and must still do so: {asked}")
        else:                                               # the last drawing has not been looked at yet
            if best is latest and earlier.rank == latest.rank and not (earlier.error or earlier.faults or again and again.missed or earlier.drawings == first and asked):
                best = self._better(earlier, latest)
        best.drawings = latest.drawings                     # that the old one shows what is asked for now, somebody says of that one alone
        best.old = before is not None and best.code == before.code and (again is not None or best is not latest)
        return best

    def _better(self, earlier: Picture, latest: Picture) -> Picture:
        """The one of two sound versions that explains better, as the model sees it with both before it."""
        if earlier is latest:
            return latest

        def read(answer: dict[str, Any]) -> Picture:
            if answer.get("better") not in ("A", "B"):
                raise Unusable("'better' must be A or B")
            return earlier if answer["better"] == "A" else latest
        a, b = ([self._said(getattr(picture, name) or getattr(self.block, name)) for name in ("because", "shows")] for picture in (earlier, latest))
        because, shows = (one if one == other else f"in A: {one} In B: {other}" for one, other in zip(a, b))
        words = prompt("picture_choice", title=self.said_title, shows=shows, because=because or "(nobody said)", remarks_a=_listed(earlier.remarks),
                       remarks_b=_listed(latest.remarks), alone_a=earlier.alone or NOBODY, alone_b=latest.alone or NOBODY)
        try:
            return self.model.ask("picture_choice", words, read, [("A", earlier.path), ("B", latest.path)])
        except GaveUp:
            self._unseen(latest)
            return latest

    def _unseen(self, picture: Picture) -> None:
        if not picture.error:
            self.model.told.append(f"Nobody has looked at the last version of the picture {picture.name}: no usable answer came")

    def _show(self, picture: Picture) -> None:
        """Notes what somebody takes from the picture who sees neither its title nor its plan. With the title before them a reader finds in it what that says."""
        if picture.error or not picture.path:
            return

        def read(answer: dict[str, Any]) -> str:
            if answer.get("came") not in CAME:
                raise Unusable(f"'came' must be one of: {', '.join(CAME)}")
            stopped = [line for line in lines(answer, "stopped") if line.strip()]
            told = [f"They came to it {answer['came']}. It says: {answer.get('says') or '(nothing)'}", f"They compared: {answer.get('compared') or '(nothing)'}",
                    f"They saw first: {answer.get('first') or '(nothing)'}", *([f"They stopped at: {'; '.join(stopped)}"] if stopped else [])]
            return "\n  ".join(told)
        try:
            picture.alone = self.model.ask("picture_alone", prompt("picture_alone", question=self.brief.question, terms=self.terms), read, [("the picture", picture.path)])
        except GaveUp:                                      # whoever drew it looks at it all the same, and so do the readers of the page
            return

    # -- the engine's part

    def _run(self, drawing: Drawing, number: int) -> Picture:
        path = self.record / f"{self.block.name}_{number}.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.with_suffix(".py").write_text(drawing.code, encoding="utf-8")
        picture = measured(self.block.name, drawing.code, drawing.idea, self.size, self.evidence, self.known, self.brief.language, path, number)
        picture.form, picture.because, picture.shows = drawing.form, drawing.because, drawing.shows
        if not picture.error and (missing := lacking(picture, self.keeps)):
            picture.faults.append(f"These words answer an objection to the page and have to stand in the picture, word for word: {_some(missing)}")
        return picture

    # -- the model's part

    def _read_code(self, answer: dict[str, Any], shown: str = "") -> Drawing:
        code = need(answer, "code", str)
        if problems := sandbox.problems_in(code, "picture"):
            raise Unusable("The code may not run:\n" + "\n".join(f"- {problem}" for problem in problems))
        return Drawing(code, str(answer.get("idea") or ""), *self._other_form(answer, shown), missed=answer.get("point") == "missed")

    def _other_form(self, answer: dict[str, Any], shown: str) -> tuple[str, str, str]:
        """The form, its reason and what it shows, where it is not the planned one. The story takes them over, so they have to be such as a story may hold.
        `shown` is what the version before it was said to show, where that was no longer what had been planned."""
        other = answer.get("other_form")
        if not other:
            return "", "", ""
        form, because, shows = (said.strip() if isinstance(other, dict) and isinstance(said := other.get(key), str) else "" for key in ("form", "because", "shows"))
        shows = shows or shown or self.block.shows
        wrong = fill(shows, self.evidence, self.known).wrong + ([] if form and because else ["`form` and `because` are both needed"])
        try:
            PictureBlock.model_validate({**self.block.model_dump(), "form": form, "because": because, "shows": shows})
        except ValidationError as error:
            wrong += [f"`{item['loc'][-1]}`: {item['msg']}" for item in error.errors()]
        if wrong:
            raise Unusable("`other_form` is null, or says what is drawn instead: " + "; ".join(wrong))
        if missing := [words for words in self.keeps if not says(map(self._said, labels(form)), words)]:       # else they would be looked for in vain on the page later
            form += " It says " + ", ".join(f'"{words}"' for words in missing) + "."
        return form, because, shows

    def _read_again(self, answer: dict[str, Any], latest: Picture, complaint: str) -> Drawing:
        """What is drawn next; without code where nothing is worth changing."""
        if answer.get("point", "" if latest.alone.startswith(NOT_SEEN) else "seen") not in ("seen", "missed"):
            raise Unusable("'point' must be 'seen' or 'missed', by whoever saw only the picture")
        if answer.get("code"):
            return self._read_code(answer, latest.shows)
        if not isinstance(answer.get("problems"), list):
            raise Unusable("Answer with \"problems\" and \"code\", or with an empty list of problems when nothing is worth changing.")
        if answer.get("point") == "missed" and latest.alone:
            raise Unusable("Whoever saw only the picture missed its point, as you say, so it must be changed: answer with the whole code, of another form where it is the form.")
        if latest.error or latest.faults or complaint:
            raise Unusable("The picture must be changed: " + "; ".join([*filter(None, [latest.error, complaint]), *latest.faults]) + ". Answer with the whole corrected code.")
        stays = Drawing("", "", *self._other_form(answer, latest.shows))
        if latest.puzzled:                                  # asked back once: what stopped them may be nothing that another drawing could spare them
            raise Doubtful("Whoever saw only the picture did not come to its point at once, so it is not finished. Answer with the whole code: of another form where they first had to find "
                           "out how it is read, else with what stopped them put right. Only where nothing in a picture could have spared them that, answer the same again.", stays)
        return stays                                        # a new `form` that the old picture fulfils too: asking for another picture would bring only a paler grey or slimmer bars

    def _look_prompt(self, latest: Picture) -> str:
        seen = f"IT DID NOT RUN\n{latest.error}" if latest.error else "The picture it drew is above, under the name [your picture], at twice its size on the page."
        seen += (f"\nIt has another form than the planned one: {self._said(latest.form)}\nWhat has to be compared in it: {self._said(latest.because)}\nWhat it shows: {self._said(latest.shows)}"
                 if latest.form else "")
        measured = "\n".join([*(f"- Must be corrected: {fault}" for fault in latest.faults), *(f"- {remark}" for remark in latest.remarks)])
        return prompt("picture_again", before=self.task, code=latest.code, seen=seen, measured=measured or "- nothing", alone=latest.alone or NOBODY, charts=charts() if latest.puzzled else "")


def lacking(picture: Picture, words: list[str]) -> list[str]:
    """Those of the words that the picture does not show. A line break in them does no harm."""
    shown = [" ".join(picture.words.split())]
    return [each for each in words if not says(shown, each)]


def _kinds(picture: Picture) -> set[str]:
    """What is said about a picture, without the words and places it is said of."""
    return {remark.split(":")[0] for remark in picture.remarks}


def _task(brief: Brief, story: Story, evidence: Evidence, page: Page, block: PictureBlock, size: tuple[int, int], keeps: list[str]) -> str:
    def said(text: str) -> str:
        return fill(text, evidence).text

    words = []
    for other in page.blocks():
        words += ([other.text] if isinstance(other, TextBlock) else other.items if isinstance(other, BulletsBlock)
                  else [f"{other.value} {other.label}"] if isinstance(other, NumberBlock) else [])
    others = [f"{picture.name} (page {home.title!r}): {picture.form}" for home, picture in story.pictures() if picture.name != block.name]
    named = [fact for text in [page.title, *words, block.shows, block.form] for _, _, fact in fill(text, evidence).spans]
    chosen = list(dict.fromkeys([*block.facts, *named]))
    more = "\n".join(f'"{table.name}": {table.means} Columns: {", ".join(map(str, table.frame.columns))}' for table in evidence.tables.values() if table.name not in block.tables)
    rest = [name for name, fact in evidence.facts.items() if name not in chosen and fact.basis != "recalled"]      # by its name nobody sees that it was not looked up
    return prompt("picture", answer=said(story.answer), titles="\n".join(f"- {said(each.title)}" for each in story.pages),
                  look="\n".join(f"- {entity.name}: {entity.color}. {entity.drawn_as}" for entity in story.look) or "(free)",
                  terms=_terms(story, evidence),
                  others="\n".join(f"- {said(other)}" for other in others) or "(none)", title=said(page.title), words=" | ".join(map(said, words)) or "(none)",
                  shows=said(block.shows), form=said(block.form), because=said(block.because) or "(nobody said)",
                  weighed="\n".join(f"- {said(option.form)}: {said(option.why)}" for option in block.options), keeps="; ".join(map(repr, keeps)) or "(none)", width=size[0], height=size[1],
                  icons=", ".join(sorted(ICONS)), facts=describe_facts(evidence, chosen) + (f"\nAlso there, if needed: {', '.join(rest)}" if rest else ""),
                  tables=describe_tables(evidence, block.tables) + (f"\nAlso there, if another form needs them:\n{more}" if more else ""), question=brief.question, language=brief.words()["language"])


def _terms(story: Story, evidence: Evidence) -> str:
    return "\n".join(f"- {term.term}: {fill(term.means, evidence).text}" for term in story.terms) or "(none fixed)"


def _listed(remarks: list[str]) -> str:
    return "\n".join(f"- {remark}" for remark in remarks) or "- nothing"


def _some(items: list[str]) -> str:
    shown = "; ".join(repr(" ".join(item.split())) for item in items[:SHOWN_FAULTS])
    return shown + (f" and {len(items) - SHOWN_FAULTS} more" if len(items) > SHOWN_FAULTS else "")
