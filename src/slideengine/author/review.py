"""Checks the pages and corrects them: once in words, before anything is drawn, then as a reader sees them.

First somebody who does not know the code takes the pages at their word and counts in the raw data, and somebody who does lays them side by side:
do they all count the same cases by the same rule (bases.py)? An expert judges what that says about the pages, and an editor corrects them (`recount`). Then the pages are drawn and read (`improve`). A newcomer gets the pages and the question,
nothing else, so what they cannot say is what the pages do not tell. The expert has the facts, the code and the counts as well and looks for
what is false. The editor knows everything and decides what to change; a number that the right statement needs and nobody has worked out is
worked out then. Only changed pages and pictures are made again. The first edit answers to all remarks, every later one to what is
false, missing or cannot be followed and to what the reader did not need. From the last reading but one on an edit is followed by all pages being made anew, not only by those it changed: what every
edit leaves on them adds up, and the last newcomer reads them about as light as they go out. Before that last reading they are counted in the raw data once
more: what comes out otherwise then can still be drawn. And somebody sets the speaker notes beside the pages: do they hold anything by which a reader
would do something else, or without which nobody can do what the pages advise?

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
from itertools import islice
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
from .story import Kept, Story, as_said, bare, told_on, without_lost, words_for
from .writing import as_json, explained, faults_in, merged, settle, shortened_again, story_task, unexplained

# What a problem weighs, the worst first. The reader: could not follow or took it wrongly at first, got it with effort, dislikes the look. The expert: false, not shown,
# not said. What only slows the reader is answered once: a reader who is asked finds it on every page, 17 to 34 times in each of
# thirteen readings of four reports, and as often after the pages were changed for it as before (2026-12-22). What a reader could do without is another
# matter: it makes a page lighter. It went on with the first reading only, needed no answer there, and every remark of the expert did. So the pages grew
# with each edit, from 442 words to 541, and a page that two readers in turn did not need went out (cholera, D029).
READER, EXPERT = ("blocks", "slows", "looks"), ("wrong", "unsupported", "missing")
GRAVE, FALSE = {"blocks", *EXPERT}, {"wrong", "unsupported"}
WAYS = ("now", "corrected", "before")   # how a page that was changed last can go out
NOBODY = "(nobody has read them yet)"
BASES_AGAIN = 2                         # the reading before which the pages are laid side by side once more: most of what an edit changes has changed by then
BECAUSE = 220                           # characters of an objection that are noted beside the words that answer it
WHOLE = "the report as a whole"         # stands for the page of what is said about all of them
STOPPED = "Its reader could not go on: "   # how a decision begins that answers what the newcomer could not follow after the first reading
COUNTED_BEFORE = "(This is the count of the pages as they were before. Nobody could count what they say now.)"
ONLY_NOTES = "Only the notes say it: "  # how an objection begins that names what the pages keep from their reader


@dataclass
class Reading:
    """What a first-time reader took from the pages and what an expert objects to. Before the pages are drawn only the expert reads them."""

    checked: dict[str, Any]
    problems: list[dict[str, Any]] = field(default_factory=list)        # page, weight, what
    said: dict[str, Any] | None = None

    @property
    def flawless(self) -> bool:
        said = self.said or {}
        return not (self.problems or said.get("could_not_say") or said.get("whole") or said.get("fewer") or any(page.get("spare") for page in said.get("pages", [])))

    @property
    def faults(self) -> list[dict[str, Any]]:
        return self.checked["faults"]

    @property
    def whole(self) -> list[dict[str, Any]]:
        return self.said["whole"] if self.said else []

    @property
    def spare(self) -> list[dict[str, Any]]:
        """What the newcomer did not need: single things in the order of the pages, then groups of pages of which one would have done. Its place here is the number
        under which an editor answers it. Asked which pages they took the answer from, a reader leaves out others each time and may leave out all that make one point. Asked
        for pages that could be one, they name nearly all, and the page they become is a full one. Asked where one page as it stands was enough, they name the same each
        time (hotels and cholera, D030); the editor chooses which of them stays."""
        said = self.said or {}
        return [*({"page": _number(page["page"]), "what": what} for page in said.get("pages", []) for what in page.get("spare") or []),
                *({"pages": group["pages"], "what": group["enough"]} for group in said.get("fewer") or [])]

    def only(self, weights: set[str]) -> Reading:
        """The same with nothing but problems of these weights, and what the reader did not need: for an editor who is to add as little as possible."""
        def kept(problems: list[dict[str, Any]]) -> list[dict[str, Any]]:
            return [problem for problem in problems if problem["weight"] in weights]
        said = None
        if self.said:
            pages = [{"page": page["page"], "took": page["took"], "spare": page.get("spare") or [], "problems": kept(page["problems"])} for page in self.said["pages"]]
            said = {**{key: self.said[key] for key in ("answer", "why", "how_known", "when_different")}, "pages": [page for page in pages if page["problems"] or page["spare"]],
                    "fewer": self.said.get("fewer") or [], "whole": kept(self.said["whole"])}
        return Reading({**self.checked, "faults": kept(self.faults)}, kept(self.problems), said)

    def with_earlier(self, faults: list[dict[str, Any]]) -> Reading:
        """The same with what was called false in an earlier reading and still is."""
        return Reading({**self.checked, "faults": [*self.faults, *faults]}, [*self.problems, *({key: fault[key] for key in ("page", "weight", "what")} for fault in faults)], self.said)

    def line(self) -> str:
        weights = [problem["weight"] for problem in self.problems]
        counts = [", ".join(f"{weights.count(name)} {name}" for name in kinds if name in weights) or "nothing" for kinds in (READER, EXPERT)]
        return (f"the newcomer met {counts[0]}; " if self.said else "") + f"the expert found {counts[1]}"

    def newcomer(self) -> str:
        """What the newcomer says, with a number for everything they did not need: that has to be answered too."""
        if not self.said:
            return NOBODY
        numbered = iter(enumerate((one["what"] for one in self.spare), start=1))
        pages = [{**page, "spare": [{"item": number, "what": what} for number, what in islice(numbered, len(page.get("spare") or []))]} for page in self.said.get("pages", [])]
        fewer = [{"item": number, **group} for (number, _what), group in zip(numbered, self.said.get("fewer") or [])]
        return json.dumps({**self.said, "pages": pages, "fewer": fewer}, ensure_ascii=False, indent=1)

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
        self.whole: list[Claim] = []                        # what the newcomer could not follow in the last one as a whole
        self.changed: list[str] = []                        # the pages the last edit changed
        self.counted, self.gone = NO_TESTS, "(nothing)"
        self.behind = False                                 # whether that count is of the pages as they were before, because a later one did not run
        self.uncounted: list[str] = []                      # that nobody counted what the pages say as they are now
        self.bases: Bases | None = None                     # what every page counts
        self.unlaid: list[str] = []                         # what nobody could say of that when they were laid side by side last
        self.unkept: list[str] = []                         # that nobody could set the notes beside the pages as they are now
        self.told = model.told                              # what else the person who gets the report has to know about its pages

    # -- the three steps

    def recount(self) -> None:
        """The pages are counted again in the raw data and corrected while nothing is drawn yet."""
        folder = self.record / "pages_0"
        folder.mkdir(parents=True, exist_ok=True)
        together([lambda: self._count_all(folder), lambda: self._lay(folder)])
        try:
            judged, kept_back = together([lambda: self._judge(None), lambda: self._kept_back(folder)])
            reading = self._noted(folder, _with(kept_back, *judged))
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
        rounds = settings()["rounds"]["review"]
        for number in range(1, rounds + 1):
            folder, before = self.record / f"pages_{number}", self.report
            pages = look_at(before, folder)
            if (reading := self._read(pages, number, last=number == rounds)) is None:
                self.told.append("Nobody read the finished pages: no usable answer came" if number == 1 else f"Nobody read what was changed after reading {number - 1}: no usable answer came")
                break
            reading = self._noted(folder, reading)
            self.model.say(f"  reading {number}: {reading.line()}")
            told = reading if number == 1 else reading.only(GRAVE)
            if told.flawless:
                break
            changed = self._answer(folder, told, pages, whole=number >= rounds - 1)
            if changed is None:
                self.told.append(f"What reading {number} found was not answered: no usable correction came, and the pages are as they were read")
            if not changed:
                break
            if number == rounds:
                self._look_back(before, pages)
        self.report = replace(self.report, left=self._left())

    def _left(self) -> list[str]:
        """What the person has to know: what was objected to and nobody has called settled, by the number its slide has now, and what was not checked."""
        def told(claim: Claim) -> str:
            return (f"{self._where(claim, 'slide')}, {claim.problem['weight']}: {claim.problem['what']}"
                    + (f" The editor's answer: {claim.answer}" if claim.answer else "") + (f" The expert who read it last: {claim.why}" if claim.why else "")
                    + " An expert had settled it; its page has changed since, and nobody has ruled on it again." * claim.again)
        return list(dict.fromkeys([*(told(claim) for claim in [*self.whole, *self.claims, *self.last] if not claim.settled), *self.told, *self.uncounted, *self.unlaid, *self.unkept]))

    def _names(self) -> list[str]:
        """The pages as they are numbered now, the cover first."""
        return [COVER_NAME, *(page.id for page in self.report.story.pages)]

    def _place(self, claim: Claim) -> int:
        """The number of its page now; 0 when that page is gone."""
        return self._names().index(claim.page) + 1 if claim.page in self._names() else 0

    def _where(self, claim: Claim, page: str) -> str:
        """The page of a claim as one says it; `page` is what the reader of this calls one."""
        return WHOLE if claim.page == WHOLE else f"{page} {place}" if (place := self._place(claim)) else f"a {page} that is gone"

    def _numbered(self, claims: list[Claim]) -> str:
        """Objections as somebody reads them who has to rule on each."""
        return "\n".join(f"{number}. [{self._where(claim, 'page')}{', its pages numbered as when it was read' * (claim.page == WHOLE)}, {claim.problem['weight']}] {claim.problem['what']}\n"
                         f"   The editor: {claim.answer or ('(among the reasons above)' if claim.problem['weight'] in READER else '(did not answer)')}" + "\n   It was settled; its page has changed since." * claim.again
                         for number, claim in enumerate(claims, start=1)) or "(nothing)"

    # -- somebody reads or counts

    def _count(self, folder: Path, which: str, what: str) -> bool:
        """Whether somebody took the pages at their word and counted in the raw data; what they found is in `counted`. Where that does not run, the count from
        before stays and is named as that wherever it is shown, and the person is told that nobody counted `what`."""
        words = prompt("recount", question=self.brief.question, context=self.words["context"], data=self.data, pages=in_words(self.report), which=which)
        try:
            self.counted, self.behind, self.uncounted = tested(self.model, "recount", words, self.brief, folder / "count"), False, []
        except GaveUp:
            self.model.say("  the count of what the pages say does not run")
            self.behind, self.uncounted = self.counted != NO_TESTS, [f"Nobody counted again in the raw data what {what}: the tests that were to do it did not run"]
            return False
        return True

    def _count_all(self, folder: Path) -> bool:
        """All pages as they are now."""
        if self.counted == NO_TESTS:
            return self._count(folder, "Count what all of them say.", "the pages say")
        return self._count(folder, "They were counted last before they were drawn. Count what all of them say now.", "the pages say since they were drawn")

    def _counts(self, *, code: bool = True) -> str:
        """What the last count gave, as somebody reads it who has the pages of now before them."""
        return f"{COUNTED_BEFORE}\n" * self.behind + (self.counted if code else self.counted.rpartition(PRINTED)[2])

    def _lay(self, folder: Path) -> None:
        """The pages side by side. What does not go together is an objection that the expert rules on next."""
        before = "\n".join(f"- {claim.problem['what']}\n  " + (f"Settled: {claim.why or claim.answer}" if claim.settled else f"Open. The editor: {claim.answer or '(did not answer)'}")
                           for claim in self.claims) or "(nothing)"
        try:
            self.bases = lay_side_by_side(self.model, self.report, self.brief, self.findings, self._notes(), before, folder)
        except GaveUp:
            self.model.say("  nobody could lay the pages side by side")
            self.unlaid = [*self.unlaid, "Nobody checked" + " after the last corrections" * (self.bases is not None) + " whether all pages count the same cases, times and costs: no usable answer came"]
            return
        names, problems = self._names(), self.bases.problems()
        self.claims = [*self.claims, *(Claim(names[problem["page"] - 1], problem, moved=tuple(names[page - 1] for page in pages)) for problem, pages in problems)]      # a change of any of them may bring it back
        self.unlaid = [f"The report counts in more than one way ({self.bases.ways[number - 1]['what']}), and nobody gave a number by the other one for what slide {page} says"
                       for number, page in self.bases.uncounted()] + ["Nobody could tell for sure what the report counts in more than one way: no usable answer came"] * self.bases.unread
        self.model.say(f"  the pages side by side: {len(problems) or 'nothing'} to look at")

    def _notes(self) -> str:
        pages = enumerate(self.report.story.pages, start=2)
        return "\n".join(f"[page {number}] {fill(page.notes, self.findings.evidence).text}" for number, page in pages if page.notes.strip()) or "(nothing)"

    def _side_by_side(self) -> str:
        return self.bases.in_words() if self.bases else "(nobody did)"

    def _judge(self, pages: list[Path] | None) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        """What the expert says, and what they object to. They are told what the notes hold, or every detail that was left to them would be asked for on the page."""
        story, findings, asked = self.report.story, self.findings, self._to_rule_on()
        shown = prompt("pages_drawn") if pages else prompt("pages_in_words", pages=in_words(self.report))
        words = prompt("expert", shown=shown.strip(), question=self.brief.question, context=self.words["context"], data=self.data, findings=findings.in_words(),
                       facts=describe_facts(findings.evidence), tables=describe_tables(findings.evidence), code=findings.code, tests=findings.tested,
                       counted=self._counts(), bases=self._side_by_side(), notes=self._notes(), gone=self.gone, earlier=self._numbered(asked))
        return self.model.ask("expert", words, lambda answer: _read_expert(answer, len(story.pages) + 1, len(asked)), _named(pages))

    def _kept_back(self, folder: Path) -> list[dict[str, Any]] | None:
        """What only the notes, or the conditions of the answer, hold and without which a reader of the pages does or tells something else, as objections; None when
        nobody could say. It is asked anew of the pages as they are, so nobody has to rule on what was named before."""
        conditions, story, notes, self.unkept = self.findings.conditions, self.report.story, self._notes(), []
        if not conditions and not any(page.notes.strip() for page in story.pages):
            return []
        words = prompt("kept_back", question=self.brief.question, context=self.words["context"], pages=in_words(self.report), notes=notes,
                       hangs="\n".join(f"- {fill(line, self.findings.evidence).text}" for line in conditions) or "(nothing)",
                       earlier="\n".join(f"- {line}" for line in self.decided if line.startswith(ONLY_NOTES)) or "(nothing)")
        try:
            said = self.model.ask("kept_back", words, lambda answer: _read_kept_back(answer, len(story.pages) + 1))
        except GaveUp:
            self.model.say("  nobody could set the speaker notes beside the pages")
            self.unkept = ["Nobody checked whether the speaker notes hold something without which a reader of the pages decides otherwise or cannot do what they advise: no usable answer came"]
            return None
        if lost := said["unread"]:
            self.unkept = [f"{lost} of the things that only the speaker notes say, and without which a reader of the pages decides otherwise or cannot do what they advise, could not be read: compare the notes with the pages"]
        (folder / "kept_back.json").write_text(json.dumps(said, ensure_ascii=False, indent=1), encoding="utf-8")
        return [{"page": item["page"], "weight": "missing", "what": f"{ONLY_NOTES}{item['only'].strip()} The page has: {item['there'].strip()} A reader who knew it: {item['then'].strip()}",
                 "instead": item["say"].strip()} for item in said["kept_back"]]

    def _to_rule_on(self) -> list[Claim]:
        """What is open. What was settled is open again when its page has changed since: it may be back."""
        return [claim for claim in self.claims if not claim.settled]

    def _read(self, pages: list[Path], number: int, *, last: bool) -> Reading | None:
        """All readings at the same time: none knows of the others, and it goes on without one. None when neither the newcomer nor the expert gave a usable answer.
        The expert waits for what is counted. Before the last reading all pages are counted again: the first count is of pages that three edits have changed since, and after
        the last edit no picture is drawn anew. That by another count the lead on a page was gone came out only there (hotels, D031)."""
        def heard(ask: Callable[[], Any]) -> Any:
            try:
                return ask()
            except GaveUp:
                return None
        def judged() -> tuple[dict[str, Any], list[dict[str, Any]]]:
            jobs = [lambda: self._lay(folder)] if number == BASES_AGAIN else []
            if last:
                jobs.append(lambda: self._count_all(folder))
            together(jobs)
            return self._judge(pages)
        folder = self.record / f"pages_{number}"
        newcomer, expert, kept_back = together([
            lambda: heard(lambda: self.model.ask("reader", prompt("reader", question=self.brief.question), lambda answer: _read_reader(answer, len(pages)), _named(pages))),
            lambda: heard(judged), lambda: self._kept_back(folder)])
        if missing := [who for who, answer in (("newcomer", newcomer), ("expert", expert)) if answer is None]:
            if len(missing) == 2:
                return None
            self.told.append(f"In reading {number} of the finished pages no usable answer came from the {missing[0]}")
        (reader, stops), (checked, faults) = newcomer or (None, []), expert or ({"checked": [], "faults": []}, [])
        return _with(kept_back, checked, stops + faults, reader)

    def _noted(self, folder: Path, reading: Reading) -> Reading:
        """The reading, kept in the record, with what was called false before and is not settled: that goes to the editor again."""
        (folder / "reading.json").write_text(json.dumps({"reader": reading.said, "expert": reading.checked}, ensure_ascii=False, indent=1), encoding="utf-8")
        names, asked = self._names(), self._to_rule_on()
        ruled = _ruled(asked, reading.checked, names)
        new = [Claim(names[problem["page"] - 1], problem) for problem in reading.problems if problem["weight"] in GRAVE]
        self.claims = [*(claim for claim in self.claims if claim not in asked), *ruled, *(claim for claim in new if claim.problem["weight"] in FALSE)]
        self.last = [claim for claim in new if claim.problem["weight"] not in FALSE]
        self.whole = [Claim(WHOLE, item) for item in reading.whole if item["weight"] in GRAVE]
        again = [claim for claim in ruled if not claim.settled] if reading.checked.get("earlier") else []          # nobody ruled on them where the expert is missing
        return reading.with_earlier([{**claim.problem, "page": self._place(claim), "instead": claim.why, "answered before": claim.answer} for claim in again])

    # -- somebody changes them

    def _answer(self, folder: Path, reading: Reading, pages: list[Path] | None, *, whole: bool = False) -> bool | None:
        """Whether an editor changed anything for what was said about the pages. None when no answer could be used: then they stay as they were read. `whole`: after
        the edit all of them are made shorter, and not only what changed."""
        before = self.report, self.findings, self.decided, self.claims, self.last
        try:
            changed = self._edit(folder, reading, pages, whole)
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

    def _edit(self, folder: Path, reading: Reading, pages: list[Path] | None, whole: bool) -> bool:
        said, after, redraw = self._decide(reading, pages)
        came = after
        (folder / "edit.json").write_text(json.dumps(said, ensure_ascii=False, indent=1), encoding="utf-8")
        before, decisions, spared = self.report, _decisions(said, reading, self._names(), STOPPED * whole), _spared(said, reading, self._names())
        answered = {(reading.faults[number - 1]["page"], reading.faults[number - 1]["what"]): change for number, change in _answers(said, reading).items()}
        self.claims, self.last = ([replace(claim, answer=answered.get((self._place(claim), claim.problem["what"]), claim.answer)) for claim in claims] for claims in (self.claims, self.last))
        if after == before.story and not redraw and not whole:
            self.decided = [*self.decided, *decisions]
            return False
        task, wishes = story_task(self.brief, self.findings), [f"The picture {name} is drawn again: {what}" for name, what in redraw.items()]
        reasons = self._put_right(decisions) if whole else [*self.decided, *decisions, *wishes]
        after, gone = shortened_again(self.model, before.story, after, self.brief, self.findings.evidence, reasons, whole=whole)
        self.decided = [*self.decided, *decisions, *(f"Taken off the page again, because its reader can do without it there: {line}" for line in gone)]
        after = without_lost(settle(self.model, after, self.brief, self.findings, task), self.findings.evidence)
        if after == before.story and not redraw:
            return False
        self.model.say(f"  the editor changes {sum(page not in before.story.pages for page in after.pages) + (after.cover() != before.story.cover())} pages")
        self.report = self._drawn(before, after, redraw, spared) if pages else replace(before, story=after)
        still_gone = unexplained(before.story, self.report.story, {})       # whoever made it shorter may have put it back, and where nothing could be drawn the edit is not taken
        if silent := [name for name in unexplained(before.story, came, said) if name in still_gone]:
            self.told.append(f"An editor took off {', '.join(silent)} and gave no reason; the readers after them saw the pages without")
        return True

    def _put_right(self, decisions: list[str]) -> list[str]:
        """What was false on the pages, kept from their reader or stopped them, with what an editor did about it. Told of nothing, somebody took off a footer that had been put there
        against a false statement (stroke, 2026-12-23); told of all that was ever said about the pages, they left nearly everything there for it (hotels, D031)."""
        return list(dict.fromkeys([*(f"{claim.problem['what']} -> {claim.answer}" for claim in self.claims if claim.answer and claim.problem["weight"] in FALSE),
                                   *(line for line in [*self.decided, *decisions] if line.startswith((ONLY_NOTES, STOPPED)))]))

    def _decide(self, reading: Reading, pages: list[Path] | None) -> tuple[dict[str, Any], Story, dict[str, str]]:
        """What the editor changes. Numbers the editor asks for are worked out first, and the editor is asked again with them."""
        left, gave = int(settings()["rounds"]["numbers"]), ""
        while True:
            offer = prompt("editor_code", entry=next_entry(self.findings.code), code=self.findings.code) if left else "No more numbers can be worked out now: answer by the facts there are."
            story = self.report.story
            words = prompt("editor", before=story_task(self.brief, self.findings), ids=", ".join(page.id for page in story.pages), story=as_json(story),
                           shown=prompt("editor_sees" if pages else "editor_reads").strip(), reading=reading.newcomer(), faults=reading.expert(),
                           counted=self._counts(code=False), bases=self._side_by_side(),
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
        changes, (left, doubts) = (answer, after, redraw), self._left_there(answer, reading, came, redraw)
        doubts += [("These words are to answer an objection, but stand in no text of a page and in no label, in quotes, of a `form`:\n" + "\n".join(nowhere) + "\nPut them where the "
                   "statement or the number stands, or give the words as they stand there. If the page is right without them, leave 'words' empty")] if nowhere else []
        if added := [str(_number(item.get("remark"))) for item in answer["decisions"]
                    if 0 < _number(item.get("remark")) <= len(reading.faults) and (item.get("words") or "").strip() and not str(item.get("needed") or "").strip()]:
            doubts.append(f"Remark {', '.join(added)}: words are added, and 'needed' does not say what of the answer or its reason would be missing without the statement they belong to. "
                          "Say it, or let the statement go into the notes together with them")
        there, comes = {page.id for page in story.pages}, _comes(answer)
        if len(came.pages) > len(there) and (silent := [page.id for page in came.pages if page.id not in there and not comes.get(page.id)]):
            doubts.append(f"The report gets longer by {', '.join(silent)}, and 'comes' does not say what of the answer has no reason without it, and why no page that is there can say "
                          "it in the place of something else. Say it, or answer on the pages there are, or in the notes")
        explained(story, came, answer, value=changes, also="\n".join([*left, *doubts]))
        if left:
            raise Unusable("\n".join([*left, *doubts]), changes)
        if doubts:
            raise Doubtful("\n".join(doubts), changes)
        return changes

    def _left_there(self, answer: dict[str, Any], reading: Reading, after: Story, redraw: dict[str, str]) -> tuple[list[str], list[str]]:
        """What is still to be answered of all that the newcomer did not need: each goes, or it stays and somebody says what would be lost without it. They may be
        wrong, so nothing goes by itself; but nothing stays because nobody spoke of it either. And what is said to go and shows no change, neither on its page nor,
        for a group of pages, by one page less: asked about once, for it can have gone with something else."""
        said = {_number(item.get("item")): item for item in need(answer, "spare", list, optional=True) or [] if isinstance(item, dict)}
        names, (old, new) = self._names(), ({COVER_NAME: story.cover(), **{page.id: page.model_dump(exclude={"notes", "keeps"}) for page in story.pages}} for story in (self.report.story, after))
        redrawn = {page.id for page, picture in after.pictures() if picture.name in redraw}
        same = {name for name in old if new.get(name) == old[name] and name not in redrawn}
        silent, still = [], []
        for number, one in enumerate(reading.spare, start=1):
            item, pages = said.get(number, {}), one.get("pages") or [one["page"]]
            line = f"- {number}, page {', '.join(map(str, pages))}: {one['what']}"
            if not isinstance(item.get("goes"), bool) or not item["goes"] and not str(item.get("why") or "").strip():
                silent.append(line)
            elif item["goes"] and ({names[page - 1] for page in pages} <= {*new} if "pages" in one else names[one["page"] - 1] in same):
                still.append(line)
        return ([f"The reader did not need this, and 'spare' has no answer for it: it goes, or it stays and 'why' says what would be lost without it.\n{chr(10).join(silent)}"] if silent else [],
                [f"By 'spare' this goes, but neither its page nor a picture on it changes, or all of these pages are still there:\n{chr(10).join(still)}"] if still else [])

    def _kept(self, after: Story, answer: dict[str, Any], reading: Reading) -> tuple[Story, list[str]]:
        """The story with the words that answer an objection noted on the pages that say them, and those that no page says. Every remark of the expert has its answer. What
        answered the newcomer was noted nowhere, and the next who made the page shorter took it off: 3 of 6 times in two reports (D031)."""
        decided, faults, names = need(answer, "decisions", list), reading.faults, [COVER_NAME, *(page.id for page in self.report.story.pages)]
        if not all(isinstance(item, dict) and isinstance(item.get("change"), str) and item["change"].strip() and isinstance(item.get("words") or "", str) for item in decided):
            raise Unusable("every decision needs 'change', what you do about it or why nothing, and 'words' is a text")
        said = [(_number(item.get("remark")), (item.get("words") or "").strip(), str(item.get("problem") or "")) for item in decided]
        if open_ := [str(number) for number in range(1, len(faults) + 1) if number not in {number for number, *_ in said}]:
            raise Unusable(f"'decisions' needs an entry for remark {', '.join(open_)} of the expert too, with its number under 'remark': what you do about it, or why nothing")
        evidence, places = self.findings.evidence, told_on(after, self.findings.evidence)
        keeps, nowhere = {COVER_NAME: list(after.keeps), **{page.id: list(page.keeps) for page in after.pages}}, []
        for number, words, problem in said:
            if words:
                fault = faults[number - 1] if 0 < number <= len(faults) else None
                where = next((name for name in ([names[fault["page"] - 1]] if fault else []) + [*places] if as_said(words, places.get(name, []), evidence)), None)
                if where is None:
                    nowhere.append(f"- {f'remark {number}' if fault else shorten(problem, BECAUSE, placeholder=' …')}: {words!r}")
                elif bare(words) not in [bare(kept.words) for kept in keeps[where]]:
                    keeps[where].append(Kept(words=words, because=shorten(fault["what"] if fault else problem, BECAUSE, placeholder=" …")))
        return after.model_copy(update={"keeps": keeps[COVER_NAME], "pages": [page.model_copy(update={"keeps": keeps[page.id]}) for page in after.pages]}), nowhere

    def _drawn(self, before: Report, after: Story, redraw: dict[str, str], spared: dict[str, list[str]] | None = None) -> Report:
        """The report with these pages. Drawn again is what is new, was objected to, has to show or say something else now, or has another size. `spared`: what the
        reader of a page did not need and is to go. Who draws its picture again would keep what the editor forgot to say to them, and only then it is worth a drawing."""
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
                off = (spared or {}).get(page.id)
                wanted[name] = "; ".join(filter(None, [*why, off and f"Its reader did not need this on the page, and where the picture still has it, it goes: {'; '.join(off)}"]))
        if before.pictures and wanted:
            self.model.say(f"  {len(wanted)} pictures are drawn again")
        drawn = draw_all(self.model, self.brief, after, evidence, sizes, self.record / "pictures", wanted, before.pictures)
        return replace(before, story=after, pictures={name: drawn.get(name) or before.pictures[name] for name in sizes})

    # -- the last change is read too

    def _look_back(self, before: Report, read: list[Path]) -> None:
        """The expert sees every page of the last change as it was read and as it is now, and decides which goes out. Of eight pages that were called false after
        the last edit of seventeen reports three had been made false by it or after it, and nobody had read them (2026-12-23). A page that went may have held what
        a reader has to know, so the notes are set beside the pages once more, and a page that this names is among those the expert can correct."""
        folder, old, new = self.record / "pages_last", sheets(before), sheets(self.report)
        now, names, found = look_at(self.report, folder), list(new), self._kept_back(folder)
        kept_back = [Claim(names[item["page"] - 1], {key: item[key] for key in ("page", "weight", "what")}) for item in found or []]
        if found is not None:                               # asked anew, what was named before is there again or is no more
            self.last = [*(claim for claim in self.last if not claim.problem["what"].startswith(ONLY_NOTES)), *kept_back]
        changed = {name: number for number, name in enumerate(new, start=1) if name in self.changed}
        seen = {name: number for number, name in enumerate(new, start=1) if name in changed or name in {claim.page for claim in kept_back}}
        if not seen:
            if left := [name for name in old if name not in new and name not in new_names(before, self.report)]:
                self.told.append(f"{', '.join(left)} left the report after its last reading, and nobody read it without")
            return
        earlier, images = dict(zip(old, read)), []
        for name, number in seen.items():
            images += [(f"page {number} before", earlier[name])] if name in earlier and name in changed else []
            images += [(f"page {number} {'now' if name in changed else 'unchanged'}", now[number - 1])]
        listed = ", ".join(map(str, changed.values()))
        if any(name not in old or (new[name].numbers(), new[name].drawn) != (old[name].numbers(), old[name].drawn) for name in changed):
            whole = "" if self.behind or self.counted == NO_TESTS else self._counts(code=False)
            if not whole:
                self._count_all(folder)
            elif self._count(folder, f"Only these have changed since they were counted last: page {listed}. Count what they say; the others are there so that you know what they rest on.",
                             f"slide {listed} says after the last change"):
                self.counted = f"All pages, before the last change and by their numbers of then:\n{whole}\n\nPage {listed} after it:\n{self.counted}"
        evidence, story = self.findings.evidence, self.report.story
        written = as_json(story.model_copy(update={"pages": [page for page in story.pages if page.id in seen]}))
        asked = [*self._to_rule_on(), *self.last, *self.whole]
        words = prompt("last_look", question=self.brief.question, context=self.words["context"], data=self.data, facts=describe_facts(evidence), code=self.findings.code,
                       tests=self.findings.tested, counted=self._counts(), bases=self._side_by_side(), pages=in_words(self.report), story=written, reasons="\n".join(f"- {line}" for line in self.decided),
                       gone=self.gone, earlier=self._numbered(asked))
        try:
            chosen, after, said = self.model.ask("last_look", words, lambda answer: self._chosen(answer, before, seen, changed, len(asked)), images)
            self.report = self._drawn(chosen, after, {})
        except GaveUp:
            self.told.append(f"Nobody read the last changes, on slide {listed}: no usable answer came" if changed else "Nobody read the pages after the last change: no usable answer came")
            return
        (folder / "look.json").write_text(json.dumps(said, ensure_ascii=False, indent=1), encoding="utf-8")
        ways, open_ = [item["goes_out"] for item in said["pages"]], said.get("open") or []
        self.claims, self.last, self.whole = [*(claim for claim in self.claims if claim not in asked), *_ruled(asked, said, list(new))], [], []
        self.model.say(f"  the last changes are read: {', '.join(f'{ways.count(way)} {way}' for way in WAYS if way in ways)}, {sum(not claim.settled for claim in self.claims) + len(open_)} still open")
        self.told += [f"slide {item['page']}, {item['weight']}: {item['what']}" for item in open_]
        back = {way: [str(item["page"]) for item in said["pages"] if (item["goes_out"] == "before") is way and _number(item["page"]) in changed.values()] for way in (True, False)}
        if all(back.values()):
            self.told.append(f"slide {', '.join(back[True])} goes out as it was before the last change, and slide {', '.join(back[False])} as changed: look whether they say the same")
        for name, picture in self.report.pictures.items():
            if (other := picture.code != chosen.pictures[name].code) or picture.size != chosen.pictures[name].size:
                self.told.append(f"The picture {name} was drawn {'anew' if other else 'at another size'} after the last look, because its page was corrected")

    def _chosen(self, answer: dict[str, Any], before: Report, seen: dict[str, int], changed: dict[str, int], asked: int) -> tuple[Report, Story, dict[str, Any]]:
        """The report with the pages that go back, and the story with what the expert corrected on top of that. Of what they saw only what `changed` can go back."""
        now, names, said = self.report, {number: name for name, number in seen.items()}, need(answer, "pages", list)
        if not all(isinstance(item, dict) and item.get("goes_out") in WAYS for item in said) or sorted(_number(item.get("page")) for item in said) != sorted(names):
            raise Unusable(f"'pages' needs one entry for each of the pages {', '.join(map(str, names))}, each once, with 'goes_out': \"now\", \"corrected\" or \"before\"")
        ways = {names[_number(item["page"])]: item["goes_out"] for item in said}
        _problems(need(answer, "open", list, optional=True) or [], EXPERT, len(now.story.pages) + 1)
        _check_rulings(answer, asked, len(now.story.pages) + 1)
        back, old = [name for name, way in ways.items() if way == "before"], {page.id: page for page in before.story.pages}
        if same := [str(seen[name]) for name in back if name not in changed]:
            raise Unusable(f"Page {', '.join(same)} is unchanged and has nothing to go back to. Choose \"now\" or \"corrected\"")
        if stay := [str(seen[name]) for name in back if name != COVER_NAME and (name not in old or before.story.look != now.story.look)]:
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
        if back and len(back) < len(changed):               # the one was changed because of the other, and now only one of them goes back
            told = told_on(after, self.findings.evidence)
            listed = "\n".join(f"- page {number}, {ways[name]}: {' / '.join(told[name])}" for name, number in changed.items())
            raise Doubtful(f"Some of the changed pages go back and others do not. So they would go out together:\n{listed}\nWhere two of them disagree, or one of them and another page, choose "
                           "again. Where they agree, give the same answer once more", chosen)
        return chosen


def _named(pages: list[Path] | None) -> list[tuple[str, Path]]:
    return [(f"page {place}", path) for place, path in enumerate(pages or [], start=1)]


def _number(value: Any) -> int:
    """The number of a remark or a page, also where it was written as a text or with other digits, such as ² or ①; 0 when there is none: -1 and ⅟ are none. With more
    than one word it is a sentence, and "the last 2 pages" are not page 2."""
    if isinstance(value, bool) or not isinstance(value, (int, str)):
        return 0
    text = normalize("NFKC", str(value))
    found = re.findall(r"(?:(?<!\w)[-−])?\d+⁄?", text)
    return int(found[0]) if len(found) == 1 and found[0].isdigit() and len(re.findall(r"[^\W\d_]+", text)) < 2 else 0


def _answers(answer: dict[str, Any], reading: Reading) -> dict[int, str]:
    """What the editor does about each numbered remark of the expert, all of it where one is decided on twice."""
    said: dict[int, list[str]] = {}
    for item in answer["decisions"]:
        if 0 < (number := _number(item.get("remark"))) <= len(reading.faults):
            said.setdefault(number, []).append(item["change"].strip())
    return {number: " ".join(dict.fromkeys(changes)) for number, changes in said.items()}


def _spare_answers(answer: dict[str, Any], reading: Reading) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    """Everything the newcomer did not need, with what the editor answers; nothing where no answer came."""
    said = {_number(item.get("item")): item for item in answer.get("spare") or [] if isinstance(item, dict)}
    return [(one, said.get(number, {})) for number, one in enumerate(reading.spare, start=1)]


def _spared(answer: dict[str, Any], reading: Reading, names: list[str]) -> dict[str, list[str]]:
    """What is to go from a page and is no page itself, by the page."""
    found: dict[str, list[str]] = {}
    for one, item in _spare_answers(answer, reading):
        if item.get("goes") is True and "page" in one:
            found.setdefault(names[one["page"] - 1], []).append(one["what"])
    return found


def _comes(answer: dict[str, Any]) -> dict[str, str]:
    """The pages that are said to be new, each with what the answer needs it for."""
    return {str(item.get("page")): str(item.get("why") or "").strip() for item in need(answer, "comes", list, optional=True) or [] if isinstance(item, dict)}


def _decisions(answer: dict[str, Any], reading: Reading, names: list[str], begins: str = "") -> list[str]:
    """What was decided, line by line: for the next editor, and for whoever takes off what was added without need. `begins`: how one begins that is about no remark of the expert."""
    numbered = [f"{reading.faults[number - 1]['what']} -> {change}" for number, change in _answers(answer, reading).items()]
    spare = [(f"Fewer pages than {', '.join(names[page - 1] for page in one['pages'])} would do for their reader" if "pages" in one else f"Its reader did not need this on page {one['page']}")
             + f": {one['what']} -> {'it goes' if item.get('goes') else 'it stays: ' + str(item.get('why') or '(no reason given)')}" for one, item in _spare_answers(answer, reading)]
    spare += [f"The page {name} is new: {why}" for name, why in _comes(answer).items() if why]
    return numbered + [f"{begins}{item.get('problem') or '(not said)'} -> {item['change']}" for item in answer["decisions"] if not 0 < _number(item.get("remark")) <= len(reading.faults)] + spare


def _drawing(block: Any) -> tuple:
    return block.form, block.shows, tuple(block.tables), tuple(block.facts)


# ---------------------------------------------------------------- reading the answers

def _read_reader(answer: dict[str, Any], count: int) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    found, pages = [], need(answer, "pages", list)
    if not all(isinstance(page, dict) for page in pages) or sorted(str(page.get("page")) for page in pages) != sorted(map(str, range(1, count + 1))):
        raise Unusable(f"'pages' must hold one entry for each of the pages 1 to {count}, with page, took and problems")
    for page in pages:
        need(page, "took", str)
        page["spare"] = [line for line in lines(page, "spare") if line.strip()]
        found += _problems([{**problem, "page": page["page"]} if isinstance(problem, dict) else problem for problem in need(page, "problems", list)], READER, count)
    for key in ("answer", "why", "how_known", "when_different"):
        need(answer, key, str)
    named = need(answer, "fewer", list, optional=True) or []
    fewer = [{"pages": sorted({_number(page) for page in item["pages"]}), "enough": item["enough"].strip()} for item in named
             if isinstance(item, dict) and isinstance(item.get("pages"), list) and item["pages"] and all(_is_page(page, count) for page in item["pages"])
             and isinstance(item.get("enough"), str) and item["enough"].strip()]
    read = {**answer, "whole": _weighed(need(answer, "whole", list), READER), "fewer": fewer}, found
    if len(fewer) < len(named):
        raise Unusable(f"every entry of 'fewer' needs its 'pages', a list of numbers from 1 to {count}, and 'enough', which of them would have been enough as it stands", read)
    return read


def _with(kept_back: list[dict[str, Any]] | None, checked: dict[str, Any], problems: list[dict[str, Any]], said: dict[str, Any] | None = None) -> Reading:
    """The reading with what only the notes say among the remarks of the expert: an editor answers one like the other."""
    kept_back = kept_back or []
    return Reading({**checked, "faults": [*checked["faults"], *kept_back]}, [*problems, *({key: item[key] for key in ("page", "weight", "what")} for item in kept_back)], said)


def _read_kept_back(answer: dict[str, Any], count: int) -> dict[str, Any]:
    """What the pages keep from their reader. An entry nobody can place, or that does not say what the reader would do, helps no editor: how many of them there
    were still after asking again is under `unread`."""
    named = need(answer, "kept_back", list)
    fit = [{**item, "page": _number(item["page"])} for item in named if isinstance(item, dict) and _is_page(item.get("page"), count)
           and all(isinstance(item.get(key), str) for key in ("there", "only", "then", "say")) and item["only"].strip() and item["then"].strip()]
    if len(fit) < len(named):
        raise Unusable(f"every entry of 'kept_back' needs its 'page', 1 to {count}, and 'there', 'only', 'then' and 'say' as texts", {**answer, "kept_back": fit, "unread": len(named) - len(fit)})
    return {**answer, "kept_back": fit, "unread": 0}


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
