"""Checks the pages and corrects them: once in words, before anything is drawn, then as a reader sees them.

First somebody who does not know the code takes the pages at their word and counts in the raw data, and somebody who does lays them side by side:
do they all count the same cases by the same rule (bases.py)? An expert judges what that says about the pages, and an editor corrects them (`recount`). Then the pages are drawn and read (`improve`). A newcomer gets the pages and the question,
nothing else, so what they cannot say is what the pages do not tell. The expert has the facts, the code and the counts as well and looks for
what is false. The editor knows everything and decides what to change; a number that the right statement needs and nobody has worked out is
worked out then. Only changed pages and pictures are made again. The first edit answers to all remarks, every later one only to what is
false, missing or cannot be followed.

What an edit added without need is taken off again, and words that answer an objection are not lost by an oversight (story.Kept). What was called
false stays open until an expert who reads the pages later says that it is settled. The last change is read as well, by the expert, who sees every changed page
before and after it and decides which of the two goes out. An answer that cannot be used costs its change and not the report: the pages stay as
they were read, and the person is told.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from pathlib import Path
from textwrap import shorten
from typing import Any
from unicodedata import normalize

from .analysis import NO_TESTS, PRINTED, Findings, extended, next_entry, tested
from .ask import Doubtful, GaveUp, Model, Unusable, lines, need, prompt, settings, together
from .bases import Bases, lay_side_by_side
from .brief import Brief, describe
from .evidence import describe_facts, describe_tables, fill, known_numbers
from .figures import draw_all, lacking
from .output import Report, look_at
from .pages import build_deck
from .sheets import COVER_NAME, Claim, changed_pages, in_words, new_names, sheets, taken_off
from .story import Kept, Story, says, told_on, without_lost, words_for
from .writing import as_json, explained, faults_in, merged, settle, shortened_again, story_task, unexplained

# What a problem weighs, the worst first. The reader: could not follow, got it with effort, dislikes the look. The expert: false, not shown,
# not said. What only slows the reader is answered once: a reader who is asked finds it on every page, 17 to 34 times in each of
# thirteen readings of four reports, and as often after the pages were changed for it as before (2026-12-22).
READER, EXPERT = ("blocks", "slows", "looks"), ("wrong", "unsupported", "missing")
GRAVE, FALSE = {"blocks", *EXPERT}, {"wrong", "unsupported"}
WAYS = ("now", "corrected", "before")   # how a page that was changed last can go out
NOBODY = "(nobody has read them yet)"
BASES_AGAIN = 2                         # the reading before which the pages are laid side by side once more: most of what an edit changes has changed by then
BECAUSE = 220                           # characters of an objection that are noted beside the words that answer it


@dataclass
class Reading:
    """What a first-time reader took from the pages and what an expert objects to. Before the pages are drawn only the expert reads them."""

    checked: dict[str, Any]
    problems: list[dict[str, Any]] = field(default_factory=list)        # page, weight, what
    said: dict[str, Any] | None = None

    @property
    def flawless(self) -> bool:
        said = self.said or {}
        return not (self.problems or said.get("could_not_say") or said.get("whole") or any(page.get("spare") for page in said.get("pages", [])))

    @property
    def faults(self) -> list[dict[str, Any]]:
        return self.checked["faults"]

    @property
    def whole(self) -> list[dict[str, Any]]:
        return self.said["whole"] if self.said else []

    def only(self, weights: set[str]) -> Reading:
        """The same with nothing but problems of these weights: for an editor who is to change as little as possible."""
        def kept(problems: list[dict[str, Any]]) -> list[dict[str, Any]]:
            return [problem for problem in problems if problem["weight"] in weights]
        said = None
        if self.said:
            pages = [{"page": page["page"], "took": page["took"], "spare": page.get("spare") or [], "problems": kept(page["problems"])} for page in self.said["pages"]]
            said = {**{key: self.said[key] for key in ("answer", "why", "how_known", "when_different")}, "pages": [page for page in pages if page["problems"]],
                    "whole": kept(self.said["whole"])}
        return Reading({**self.checked, "faults": kept(self.faults)}, kept(self.problems), said)

    def with_earlier(self, faults: list[dict[str, Any]]) -> Reading:
        """The same with what was called false in an earlier reading and still is."""
        return Reading({**self.checked, "faults": [*self.faults, *faults]}, [*self.problems, *({key: fault[key] for key in ("page", "weight", "what")} for fault in faults)], self.said)

    def line(self) -> str:
        weights = [problem["weight"] for problem in self.problems]
        counts = [", ".join(f"{weights.count(name)} {name}" for name in kinds if name in weights) or "nothing" for kinds in (READER, EXPERT)]
        return (f"the newcomer met {counts[0]}; " if self.said else "") + f"the expert found {counts[1]}"

    def newcomer(self) -> str:
        return json.dumps(self.said, ensure_ascii=False, indent=1) if self.said else NOBODY

    def expert(self) -> str:
        """What the expert says, with a number for every remark that has to be answered."""
        rest = {key: said for key, said in self.checked.items() if key not in ("pages", "faults", "earlier")}
        return json.dumps({**rest, "remarks": [{"remark": number, **fault} for number, fault in enumerate(self.faults, start=1)]}, ensure_ascii=False, indent=1)


class Review:
    """The pages of one report on their way from the first draft to what goes out."""

    def __init__(self, model: Model, brief: Brief, findings: Findings, report: Report, record: Path) -> None:
        self.model, self.brief, self.findings, self.report, self.record = model, brief, findings, report, record
        self.data, self.words = describe(brief.sources), brief.words()
        self.decided: list[str] = []                        # what was changed so far, and why
        self.claims: list[Claim] = []                       # what was called false in any reading
        self.last: list[Claim] = []                         # what else must not stay of the last one
        self.changed: list[str] = []                        # the pages the last edit changed
        self.counted, self.gone = NO_TESTS, "(nothing)"
        self.bases: Bases | None = None                     # what every page counts
        self.told = model.told                              # what else the person who gets the report has to know about its pages

    # -- the three steps

    def recount(self) -> None:
        """The pages are counted again in the raw data and corrected while nothing is drawn yet."""
        folder = self.record / "pages_0"
        folder.mkdir(parents=True, exist_ok=True)
        counted, _laid = together([lambda: self._count(folder, "Count what all of them say."), lambda: self._lay(folder)])
        if not counted:
            self.told.append("Nobody counted again in the raw data what the pages say: the tests that were to do it did not run")
        try:
            reading = self._noted(folder, Reading(*self._judge(None)))
        except GaveUp:                                      # they are read three times yet
            self.model.say("  the expert who was to check the pages gave no usable answer")
            return
        self.model.say(f"  the pages against the raw data: {reading.line()}")
        if not reading.flawless:
            self._answer(folder, reading, None)             # what is not answered now stays noted

    def draw(self) -> None:
        self.report = self._drawn(self.report, self.report.story, {})

    def improve(self) -> None:
        """The drawn pages are read and changed, round by round, and the last change is read too."""
        rounds, whole = settings()["rounds"]["review"], []
        for number in range(1, rounds + 1):
            folder, before = self.record / f"pages_{number}", self.report
            pages = look_at(before, folder)
            if (reading := self._read(pages, number)) is None:
                self.told.append("Nobody read the finished pages: no usable answer came" if number == 1 else f"Nobody read what was changed after reading {number - 1}: no usable answer came")
                break
            reading = self._noted(folder, reading)
            self.model.say(f"  reading {number}: {reading.line()}")
            told, whole = reading if number == 1 else reading.only(GRAVE), reading.whole
            if told.flawless:
                break
            changed = self._answer(folder, told, pages)
            if changed is None:
                self.told.append(f"What reading {number} found was not answered: no usable correction came, and the pages are as they were read")
            if not changed:
                break
            if number == rounds:
                self._look_back(before, pages)
        self.report = replace(self.report, left=self._left(whole))

    def _left(self, whole: list[dict[str, Any]]) -> list[str]:
        """What the person has to know: what was objected to and nobody has called settled, by the number its slide has now, and what was not checked."""
        def told(claim: Claim) -> str:
            place = self._place(claim)
            return ((f"slide {place}" if place else "a slide that is gone") + f", {claim.problem['weight']}: {claim.problem['what']}"
                    + (f" The editor's answer: {claim.answer}" if claim.answer else "") + (f" The expert who read it last: {claim.why}" if claim.why else "")
                    + " An expert had settled it; its page has changed since, and nobody has ruled on it again." * claim.again)
        overall = [f"the report as a whole, {item['weight']}: {item['what']}" for item in whole if item["weight"] in GRAVE]
        return list(dict.fromkeys([*overall, *(told(claim) for claim in [*self.claims, *self.last] if not claim.settled), *self.told]))

    def _names(self) -> list[str]:
        """The pages as they are numbered now, the cover first."""
        return [COVER_NAME, *(page.id for page in self.report.story.pages)]

    def _place(self, claim: Claim) -> int:
        """The number of its page now; 0 when that page is gone."""
        return self._names().index(claim.page) + 1 if claim.page in self._names() else 0

    def _numbered(self, claims: list[Claim]) -> str:
        """Objections as somebody reads them who has to rule on each."""
        return "\n".join(f"{number}. [{f'page {place}' if (place := self._place(claim)) else 'a page that is gone'}, {claim.problem['weight']}] {claim.problem['what']}\n"
                         f"   The editor: {claim.answer or '(did not answer)'}" + "\n   It was settled; its page has changed since." * claim.again
                         for number, claim in enumerate(claims, start=1)) or "(nothing)"

    # -- somebody reads or counts

    def _count(self, folder: Path, which: str) -> bool:
        """Whether somebody took the pages at their word and counted in the raw data; what they found is in `counted`."""
        words = prompt("recount", question=self.brief.question, context=self.words["context"], data=self.data, pages=in_words(self.report), which=which)
        try:
            self.counted = tested(self.model, "recount", words, self.brief, folder / "count")
        except GaveUp:
            self.model.say("  the count of what the pages say does not run")
            return False
        return True

    def _lay(self, folder: Path) -> None:
        """The pages side by side. What does not go together is an objection that the expert rules on next."""
        before = "\n".join(f"- {claim.problem['what']}\n  " + (f"Settled: {claim.why or claim.answer}" if claim.settled else f"Open. The editor: {claim.answer or '(did not answer)'}")
                           for claim in self.claims) or "(nothing)"
        try:
            self.bases = lay_side_by_side(self.model, self.report, self.brief, self.findings, self._notes(), before, folder)
        except GaveUp:
            self.model.say("  nobody could lay the pages side by side")
            self.told.append("Nobody checked" + " after the last corrections" * (self.bases is not None) + " whether all pages count the same cases, times and costs: no usable answer came")
            return
        names, problems = self._names(), self.bases.problems()
        self.claims = [*self.claims, *(Claim(names[problem["page"] - 1], problem, moved=tuple(names[page - 1] for page in pages)) for problem, pages in problems)]      # a change of any of them may bring it back
        self.told += [f"The report counts in more than one way ({self.bases.ways[number - 1]['what']}), and nobody counted by the other one what slide {page} says"
                      for number, page in self.bases.uncounted()]
        self.model.say(f"  the pages side by side: {len(problems) or 'nothing'} to look at")

    def _notes(self) -> str:
        pages = enumerate(self.report.story.pages, start=2)
        return "\n".join(f"[page {number}] {fill(page.notes, self.findings.evidence).text}" for number, page in pages if page.notes.strip()) or "(nothing)"

    def _side_by_side(self) -> str:
        return self.bases.in_words() if self.bases else "(nobody did)"

    def _judge(self, pages: list[Path] | None, lay: Path | None = None) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        """What the expert says, and what they object to. They are told what the notes hold, or every detail that was left to them would be asked for on the page.
        `lay`: where the pages are laid side by side before."""
        if lay:
            self._lay(lay)
        story, findings, asked = self.report.story, self.findings, self._to_rule_on()
        shown = prompt("pages_drawn") if pages else prompt("pages_in_words", pages=in_words(self.report))
        words = prompt("expert", shown=shown.strip(), question=self.brief.question, context=self.words["context"], data=self.data, findings=findings.in_words(),
                       facts=describe_facts(findings.evidence), tables=describe_tables(findings.evidence), code=findings.code, tests=findings.tested,
                       counted=self.counted, bases=self._side_by_side(), notes=self._notes(), gone=self.gone, earlier=self._numbered(asked))
        return self.model.ask("expert", words, lambda answer: _read_expert(answer, len(story.pages) + 1, len(asked)), _named(pages))

    def _to_rule_on(self) -> list[Claim]:
        """What is open. What was settled is open again when its page has changed since: it may be back."""
        return [claim for claim in self.claims if not claim.settled]

    def _read(self, pages: list[Path], number: int) -> Reading | None:
        """Both readings at the same time: neither knows of the other, and one goes on without it. None when neither gave a usable answer."""
        def heard(ask: Callable[[], Any]) -> Any:
            try:
                return ask()
            except GaveUp:
                return None
        newcomer, expert = together([
            lambda: heard(lambda: self.model.ask("reader", prompt("reader", question=self.brief.question), lambda answer: _read_reader(answer, len(pages)), _named(pages))),
            lambda: heard(lambda: self._judge(pages, self.record / f"pages_{number}" if number == BASES_AGAIN else None))])
        if missing := [who for who, answer in (("newcomer", newcomer), ("expert", expert)) if answer is None]:
            if len(missing) == 2:
                return None
            self.told.append(f"In reading {number} of the finished pages no usable answer came from the {missing[0]}")
        (reader, stops), (checked, faults) = newcomer or (None, []), expert or ({"checked": [], "faults": []}, [])
        return Reading(checked, stops + faults, reader)

    def _noted(self, folder: Path, reading: Reading) -> Reading:
        """The reading, kept in the record, with what was called false before and is not settled: that goes to the editor again."""
        (folder / "reading.json").write_text(json.dumps({"reader": reading.said, "expert": reading.checked}, ensure_ascii=False, indent=1), encoding="utf-8")
        names, asked = self._names(), self._to_rule_on()
        ruled = _ruled(asked, reading.checked, names)
        new = [Claim(names[problem["page"] - 1], problem) for problem in reading.problems if problem["weight"] in GRAVE]
        self.claims = [*(claim for claim in self.claims if claim not in asked), *ruled, *(claim for claim in new if claim.problem["weight"] in FALSE)]
        self.last = [claim for claim in new if claim.problem["weight"] not in FALSE]
        again = [claim for claim in ruled if not claim.settled] if reading.checked.get("earlier") else []          # nobody ruled on them where the expert is missing
        return reading.with_earlier([{**claim.problem, "page": self._place(claim), "instead": claim.why, "answered before": claim.answer} for claim in again])

    # -- somebody changes them

    def _answer(self, folder: Path, reading: Reading, pages: list[Path] | None) -> bool | None:
        """Whether an editor changed anything for what was said about the pages. None when no answer could be used: then they stay as they were read."""
        before = self.report, self.findings, self.decided, self.claims, self.last
        try:
            changed = self._edit(folder, reading, pages)
        except GaveUp as error:
            self.report, self.findings, self.decided, self.claims, self.last = before
            self.model.say(f"  what was said about the pages could not be answered, they stay as they were read ({' '.join(error.problem.split())[:300]})")
            return None
        if changed:
            self.gone, self.changed = "\n".join(taken_off(before[0], self.report)) or "(nothing)", changed_pages(before[0], self.report)
            was, now = ({page.id: page.notes for page in told.story.pages} for told in (before[0], self.report))        # no reader finds them on the page, but the speaker says them
            renamed = new_names(before[0], self.report)
            touched = {*self.changed, *(renamed.get(name, name) for name, notes in was.items() if now.get(renamed.get(name, name), notes) != notes)}
            self.claims, self.last = ([claim.after(renamed, touched) for claim in claims] for claims in (self.claims, self.last))
        return changed

    def _edit(self, folder: Path, reading: Reading, pages: list[Path] | None) -> bool:
        said, after, redraw = self._decide(reading, pages)
        came = after
        (folder / "edit.json").write_text(json.dumps(said, ensure_ascii=False, indent=1), encoding="utf-8")
        before, decisions = self.report, _decisions(said, reading)
        answered = {(reading.faults[number - 1]["page"], reading.faults[number - 1]["what"]): change for number, change in _answers(said, reading).items()}
        self.claims, self.last = ([replace(claim, answer=answered.get((self._place(claim), claim.problem["what"]), claim.answer)) for claim in claims] for claims in (self.claims, self.last))
        if after == before.story and not redraw:
            self.decided = [*self.decided, *decisions]
            return False
        task, wishes = story_task(self.brief, self.findings), [f"The picture {name} is drawn again: {what}" for name, what in redraw.items()]
        after, gone = shortened_again(self.model, before.story, after, self.brief, self.findings.evidence, [*self.decided, *decisions, *wishes])
        self.decided = [*self.decided, *decisions, *(f"Taken off the page again, because its reader can do without it there: {line}" for line in gone)]
        after = without_lost(settle(self.model, after, self.brief, self.findings, task), self.findings.evidence)
        if silent := unexplained(before.story, came, said):
            self.told.append(f"An editor took off {', '.join(silent)} and gave no reason; the readers after them saw the pages without")
        self.model.say(f"  the editor changes {sum(page not in before.story.pages for page in after.pages) + (after.cover() != before.story.cover())} pages")
        self.report = self._drawn(before, after, redraw) if pages else replace(before, story=after)
        return True

    def _decide(self, reading: Reading, pages: list[Path] | None) -> tuple[dict[str, Any], Story, dict[str, str]]:
        """What the editor changes. Numbers the editor asks for are worked out first, and the editor is asked again with them."""
        left, gave = int(settings()["rounds"]["numbers"]), ""
        while True:
            offer = prompt("editor_code", entry=next_entry(self.findings.code), code=self.findings.code) if left else "No more numbers can be worked out now: answer by the facts there are."
            story = self.report.story
            words = prompt("editor", before=story_task(self.brief, self.findings), ids=", ".join(page.id for page in story.pages), story=as_json(story),
                           shown=prompt("editor_sees" if pages else "editor_reads").strip(), reading=reading.newcomer(), faults=reading.expert(),
                           counted=self.counted.rpartition(PRINTED)[2], bases=self._side_by_side(),
                           earlier="\n".join(f"- {line}" for line in self.decided) or "(nothing yet)", numbers=prompt("editor_numbers", gave=gave, more=offer) if gave else offer)
            said = self.model.ask("editor", words, lambda answer: self._added(answer, left) or self._changes(answer, reading, drawn=bool(pages)), _named(pages))
            if len(said) == 3:
                return said
            self._know(said[0])
            gave, left = said[1], left - 1
            self.model.say(f"  the editor has more worked out: {len(self.findings.evidence.facts)} facts now")

    def _added(self, answer: dict[str, Any], left: int) -> tuple[Findings, str] | None:
        if not answer.get("code"):
            return None
        if not left:
            raise Unusable("No more numbers can be worked out now. Answer with the decisions and the pages, by the facts there are.")
        return extended(self.findings, need(answer, "code", str), self.brief, self.record)

    def _know(self, findings: Findings) -> None:
        self.findings = findings
        self.report = replace(self.report, evidence=findings.evidence, analysis=findings.code,
                              known=known_numbers(self.brief.question, self.brief.context, self.brief.sources, findings.evidence))

    def _changes(self, answer: dict[str, Any], reading: Reading, *, drawn: bool) -> tuple[dict[str, Any], Story, dict[str, str]]:
        story, redraw = self.report.story, answer.get("redraw") or {}
        if not isinstance(redraw, dict) or not all(isinstance(value, str) for value in redraw.values()):
            raise Unusable("'redraw' maps picture names to what has to change")
        redraw = {name: what for name, what in redraw.items() if what.strip() and drawn}         # an empty entry asks for nothing, and before the first drawing nothing is drawn anew
        after = came = merged(story, answer)
        if unknown := set(redraw) - {picture.name for _, picture in after.pictures()}:
            raise Unusable(f"there is no picture {', '.join(sorted(unknown))} (pictures: {', '.join(sorted(picture.name for _, picture in after.pictures()))})")
        after, nowhere = self._kept(without_lost(after, self.findings.evidence), answer, reading)
        unsaid = ("These words are to answer the expert, but stand in no text of a page and in no label, in quotes, of a `form`:\n" + "\n".join(nowhere) + "\nPut them where the "
                  "statement or the number stands, or give the words as they stand there. If the page is right without them, leave 'words' empty") if nowhere else ""
        explained(story, came, answer, value=(answer, after, redraw), also=unsaid)
        if unsaid:
            raise Doubtful(unsaid, (answer, after, redraw))
        return answer, after, redraw

    def _kept(self, after: Story, answer: dict[str, Any], reading: Reading) -> tuple[Story, list[str]]:
        """The story with the words that answer the expert noted on the pages that say them, and those that no page says. Every remark of the expert has its answer."""
        decided, faults, names = need(answer, "decisions", list), reading.faults, [COVER_NAME, *(page.id for page in self.report.story.pages)]
        if not all(isinstance(item, dict) and isinstance(item.get("change"), str) and item["change"].strip() and isinstance(item.get("words") or "", str) for item in decided):
            raise Unusable("every decision needs 'change', what you do about it or why nothing, and 'words' is a text")
        said = [(number, (item.get("words") or "").strip()) for item in decided if 0 < (number := _number(item.get("remark"))) <= len(faults)]
        if open_ := [str(number) for number in range(1, len(faults) + 1) if number not in dict(said)]:
            raise Unusable(f"'decisions' needs an entry for remark {', '.join(open_)} of the expert too, with its number under 'remark': what you do about it, or why nothing")
        evidence, places = self.findings.evidence, told_on(after, self.findings.evidence)
        keeps, nowhere = {COVER_NAME: list(after.keeps), **{page.id: list(page.keeps) for page in after.pages}}, []
        for number, words in said:
            if words:
                fault = faults[number - 1]
                home = names[fault["page"] - 1]
                where = next((name for name in (home, *places) if says(places.get(name, []), fill(words, evidence).text)), None)
                if where is None:
                    nowhere.append(f"- remark {number}: {words!r}")
                elif words not in [kept.words for kept in keeps[where]]:
                    keeps[where].append(Kept(words=words, because=shorten(fault["what"], BECAUSE, placeholder=" …")))
        return after.model_copy(update={"keeps": keeps[COVER_NAME], "pages": [page.model_copy(update={"keeps": keeps[page.id]}) for page in after.pages]}), nowhere

    def _drawn(self, before: Report, after: Story, redraw: dict[str, str]) -> Report:
        """The report with these pages. Drawn again is what is new, was objected to, has to show or say something else now, or has another size."""
        evidence, language = self.findings.evidence, self.brief.language
        sizes, blocks = build_deck(after, evidence, language)[1], {block.name: block for _, block in before.story.pictures() if block.name in before.pictures}
        # A color must mean the same thing in every picture. A new thing, or other words for how one is drawn, changes none that was drawn already: that was the
        # only reason for 32 drawings in three of seven reports, and no color had changed (D024).
        colors = {entity.name: entity.color for entity in before.story.look}
        looks = "; ".join(f"{entity.name}: {entity.color}. {entity.drawn_as}" for entity in after.look if colors.get(entity.name, entity.color) != entity.color)
        wanted = {}
        for page, block in after.pictures():
            if (name := block.name) not in blocks:
                wanted[name] = ""
                continue
            other, missing = _drawing(block) != _drawing(blocks[name]), lacking(before.pictures[name], words_for(page, block, evidence))
            why = [redraw.get(name), looks and f"The report now shows these things so, in every picture that has them: {looks}",
                   other and f"It must show something else now: {block.shows} Form: {block.form}", missing and not other and f"These words have to stand in it: {'; '.join(map(repr, missing))}"]
            if any(why) or sizes[name] != tuple(before.pictures[name].size):
                wanted[name] = "; ".join(filter(None, why))
        if before.pictures and wanted:
            self.model.say(f"  {len(wanted)} pictures are drawn again")
        drawn = draw_all(self.model, self.brief, after, evidence, sizes, self.record / "pictures", wanted, before.pictures)
        return replace(before, story=after, pictures={name: drawn.get(name) or before.pictures[name] for name in sizes})

    # -- the last change is read too

    def _look_back(self, before: Report, read: list[Path]) -> None:
        """The expert sees every page of the last change as it was read and as it is now, and decides which goes out. Of eight pages that were called false after
        the last edit of seventeen reports three had been made false by it or after it, and nobody had read them (2026-12-23)."""
        old, new = sheets(before), sheets(self.report)
        changed = {name: number for number, name in enumerate(new, start=1) if name in self.changed}
        if not changed:
            return
        folder, earlier, images = self.record / "pages_last", dict(zip(old, read)), []
        now = look_at(self.report, folder)
        for name, number in changed.items():
            images += [(f"page {number} before", earlier[name])] if name in earlier else []
            images += [(f"page {number} now", now[number - 1])]
        listed = ", ".join(map(str, changed.values()))
        if any(name not in old or (new[name].numbers(), new[name].drawn) != (old[name].numbers(), old[name].drawn) for name in changed) \
                and not self._count(folder, f"Only these have changed since they were counted last: page {listed}. Count what they say; the others are there so that you know what they rest on."):
            self.counted = f"(This is the count of the pages as they were before. Nobody could count what they say now.)\n{self.counted}"
            self.told.append(f"Nobody counted again in the raw data what slide {listed} says after the last change: the tests that were to do it did not run")
        evidence, story = self.findings.evidence, self.report.story
        written = as_json(story.model_copy(update={"pages": [page for page in story.pages if page.id in changed]}))
        asked = [*self._to_rule_on(), *self.last]
        words = prompt("last_look", question=self.brief.question, context=self.words["context"], data=self.data, facts=describe_facts(evidence), code=self.findings.code,
                       tests=self.findings.tested, counted=self.counted, bases=self._side_by_side(), pages=in_words(self.report), story=written, reasons="\n".join(f"- {line}" for line in self.decided),
                       gone=self.gone, earlier=self._numbered(asked))
        try:
            chosen, after, said = self.model.ask("last_look", words, lambda answer: self._chosen(answer, before, changed, len(asked)), images)
            self.report = self._drawn(chosen, after, {})
        except GaveUp:
            self.told.append(f"Nobody read the last changes, on slide {listed}: no usable answer came")
            return
        (folder / "look.json").write_text(json.dumps(said, ensure_ascii=False, indent=1), encoding="utf-8")
        ways, open_ = [item["goes_out"] for item in said["pages"]], said.get("open") or []
        self.claims, self.last = [*(claim for claim in self.claims if claim not in asked), *_ruled(asked, said, list(new))], []
        self.model.say(f"  the last changes are read: {', '.join(f'{ways.count(way)} {way}' for way in WAYS if way in ways)}, {sum(not claim.settled for claim in self.claims) + len(open_)} still open")
        self.told += [f"slide {item['page']}, {item['weight']}: {item['what']}" for item in open_]
        back = {way: [str(item["page"]) for item in said["pages"] if (item["goes_out"] == "before") is way] for way in (True, False)}
        if all(back.values()):
            self.told.append(f"slide {', '.join(back[True])} goes out as it was before the last change, and slide {', '.join(back[False])} as changed: look whether they say the same")
        for name, picture in self.report.pictures.items():
            if (other := picture.code != chosen.pictures[name].code) or picture.size != chosen.pictures[name].size:
                self.told.append(f"The picture {name} was drawn {'anew' if other else 'at another size'} after the last look, because its page was corrected")

    def _chosen(self, answer: dict[str, Any], before: Report, changed: dict[str, int], asked: int) -> tuple[Report, Story, dict[str, Any]]:
        """The report with the pages that go back, and the story with what the expert corrected on top of that."""
        now, names, said = self.report, {number: name for name, number in changed.items()}, need(answer, "pages", list)
        if not all(isinstance(item, dict) and item.get("goes_out") in WAYS for item in said) or sorted(_number(item.get("page")) for item in said) != sorted(names):
            raise Unusable(f"'pages' needs one entry for each of the pages {', '.join(map(str, names))}, each once, with 'goes_out': \"now\", \"corrected\" or \"before\"")
        ways = {names[_number(item["page"])]: item["goes_out"] for item in said}
        _problems(need(answer, "open", list, optional=True) or [], EXPERT, len(now.story.pages) + 1)
        _check_rulings(answer, asked, len(now.story.pages) + 1)
        back, old = [name for name, way in ways.items() if way == "before"], {page.id: page for page in before.story.pages}
        if stay := [str(changed[name]) for name in back if name != COVER_NAME and (name not in old or before.story.look != now.story.look)]:
            raise Unusable(f"Page {', '.join(stay)} cannot go back: it is new, or its colors mean something else now. Choose \"now\" or \"corrected\", and name under `open` what misleads")
        cover = {key: getattr(before.story, key) for key in ("title", "answer", "keeps")} if COVER_NAME in back else {}
        story = now.story.model_copy(update={**cover, "pages": [old[page.id] if page.id in back else page for page in now.story.pages]})
        pictures = {**now.pictures, **{block.name: before.pictures[block.name] for page in story.pages if page.id in back for block in page.pictures()}}
        after = merged(story, {"pages": answer.get("corrected"), "title": answer.get("title"), "answer": answer.get("answer")})
        touched = {page.id for page, one in zip(story.pages, after.pages) if page != one} | ({COVER_NAME} if after.cover() != story.cover() else set())
        if len(after.pages) != len(story.pages) or touched != {name for name, way in ways.items() if way == "corrected"}:
            raise Unusable("The pages that go out \"corrected\", and only these, stand complete and changed under 'corrected'; the cover as 'title' and 'answer'")
        if moved := [page.id for page, one in zip(story.pages, after.pages) if page.pictures() != one.pictures()]:
            raise Unusable(f"{', '.join(moved)}: pictures stay as they are; of each only its \"kind\" and \"name\" is given. Correct the words, let the page go back, or name it under `open`")
        if problems := faults_in(after, self.brief, self.findings.evidence, now.known):
            raise Unusable("The pages you chose cannot go out so:\n" + "\n".join(f"- {line}" for line in problems))
        chosen = replace(now, story=story, pictures=pictures), after, answer
        if back and len(back) < len(ways):                  # the one was changed because of the other, and now only one of them goes back
            told = told_on(after, self.findings.evidence)
            listed = "\n".join(f"- page {number}, {ways[name]}: {' / '.join(told[name])}" for name, number in changed.items())
            raise Doubtful(f"Some of the changed pages go back and others do not. So they would go out together:\n{listed}\nWhere two of them disagree, or one of them and another page, choose "
                           "again. Where they agree, give the same answer once more", chosen)
        return chosen


def _named(pages: list[Path] | None) -> list[tuple[str, Path]]:
    return [(f"page {place}", path) for place, path in enumerate(pages or [], start=1)]


def _number(value: Any) -> int:
    """The number of a remark or a page, also where it was written as a text or with other digits, such as ² or ①; 0 when there is none: -1 and ⅟ are none."""
    if isinstance(value, bool) or not isinstance(value, (int, str)):
        return 0
    found = re.findall(r"(?:(?<!\w)[-−])?\d+⁄?", normalize("NFKC", str(value)))
    return int(found[0]) if len(found) == 1 and found[0].isdigit() else 0


def _answers(answer: dict[str, Any], reading: Reading) -> dict[int, str]:
    """What the editor does about each numbered remark of the expert, all of it where one is decided on twice."""
    said: dict[int, list[str]] = {}
    for item in answer["decisions"]:
        if 0 < (number := _number(item.get("remark"))) <= len(reading.faults):
            said.setdefault(number, []).append(item["change"].strip())
    return {number: " ".join(dict.fromkeys(changes)) for number, changes in said.items()}


def _decisions(answer: dict[str, Any], reading: Reading) -> list[str]:
    """What was decided, line by line: for the next editor, and for whoever takes off what was added without need."""
    numbered = [f"{reading.faults[number - 1]['what']} -> {change}" for number, change in _answers(answer, reading).items()]
    return numbered + [f"{item.get('problem') or '(not said)'} -> {item['change']}" for item in answer["decisions"] if not 0 < _number(item.get("remark")) <= len(reading.faults)]


def _drawing(block: Any) -> tuple:
    return block.form, block.shows, tuple(block.tables), tuple(block.facts)


# ---------------------------------------------------------------- reading the answers

def _read_reader(answer: dict[str, Any], count: int) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    found, pages = [], need(answer, "pages", list)
    if not all(isinstance(page, dict) for page in pages) or sorted(str(page.get("page")) for page in pages) != sorted(map(str, range(1, count + 1))):
        raise Unusable(f"'pages' must hold one entry for each of the pages 1 to {count}, with page, took and problems")
    for page in pages:
        need(page, "took", str)
        page["spare"] = lines(page, "spare")
        found += _problems([{**problem, "page": page["page"]} if isinstance(problem, dict) else problem for problem in need(page, "problems", list)], READER, count)
    for key in ("answer", "why", "how_known", "when_different"):
        need(answer, key, str)
    return {**answer, "whole": _weighed(need(answer, "whole", list), READER)}, found


def _read_expert(answer: dict[str, Any], count: int, asked: int) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """What the expert says, with a remark for every count by which a statement of a page does not hold. Under `checked` alone nobody has to answer it: twice an
    expert counted 113 against 72 by the walking distance another page uses, beside a page that said 96 against 86 and called it a tie, noted that this was another
    rule, and the page went out as it was (cholera, D027)."""
    need(answer, "pages", list, optional=True)              # what is counted beside what is said: to make the expert look, and for the record
    _check_rulings(answer, asked, count)
    faults, checked = need(answer, "faults", list), answer.get("checked") or []
    checked = checked if isinstance(checked, list) else [checked]                               # one alone is a list of one
    _problems(faults, EXPERT, count)
    faults = [{**item, "page": _number(item["page"])} for item in faults]
    fit = [item for item in checked if isinstance(item, dict) and isinstance(item.get("what"), str) and isinstance(item.get("otherwise"), str)
           and (not item["otherwise"].strip() or _is_page(item.get("page"), count))]
    faults = [*faults, *({"page": _number(item["page"]), "weight": "unsupported", "what": f"Counted another way: {item['what'].strip()} By this count it would have to read: {item['otherwise'].strip()}"}
                         for item in fit if item["otherwise"].strip())]
    read = {**answer, "faults": faults}, _problems(faults, EXPERT, count)
    if len(fit) < len(checked):
        raise Unusable(f"every entry of 'checked' needs 'what' and 'otherwise', which is empty where the page still holds; where it is not, also the 'page', 1 to {count}", read)
    return read


def _check_rulings(answer: dict[str, Any], asked: int, count: int) -> None:
    """Whether the expert rules on every one of the objections that were made before."""
    def ruled(item: Any) -> bool:
        return isinstance(item, dict) and (item.get("settled") is True or item.get("settled") is False and _is_page(item.get("page"), count)
                                           and isinstance(item.get("why"), str) and bool(item["why"].strip()))
    said = need(answer, "earlier", list) if asked else []
    if not all(map(ruled, said)) or sorted(_number(item.get("claim")) for item in said) != list(range(1, asked + 1)):
        raise Unusable(f"'earlier' needs one entry for each of the objections 1 to {asked}: its number as 'claim', 'settled' true or false, and 'why'; for one that is not settled "
                       f"also the 'page' on which it stands, 1 to {count}")


def _ruled(claims: list[Claim], answer: dict[str, Any], names: list[str]) -> list[Claim]:
    """The claims with what the expert says of each now. Where no expert answered they stay as they were."""
    said = {_number(item["claim"]): item for item in answer.get("earlier") or []} if claims else {}

    def now(claim: Claim, item: dict[str, Any]) -> Claim:
        return claim.ruled(item["settled"], str(item.get("why") or ""), names[_number(item["page"]) - 1] if _is_page(item.get("page"), len(names)) else claim.page)
    return [now(claim, said[number]) if number in said else claim for number, claim in enumerate(claims, start=1)]


def _is_page(value: Any, count: int) -> bool:
    """Whether this is the number of a page, also written as a text."""
    return 0 < _number(value) <= count


def _problems(items: list[Any], weights: tuple[str, ...], count: int) -> list[dict[str, Any]]:
    weighed = _weighed(items, weights)
    if not all(_is_page(item.get("page"), count) for item in items):
        raise Unusable(f"every problem of a page needs its number, 1 to {count}")
    return [{"page": _number(item["page"]), **problem} for item, problem in zip(items, weighed)]


def _weighed(items: list[Any], weights: tuple[str, ...]) -> list[dict[str, Any]]:
    if not all(isinstance(item, dict) and item.get("weight") in weights and isinstance(item.get("what"), str) for item in items):
        raise Unusable(f"every problem needs 'what' and a weight out of {', '.join(weights)}")
    return [{key: item[key] for key in ("weight", "what")} for item in items]
