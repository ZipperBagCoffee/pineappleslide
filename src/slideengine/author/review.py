"""Checks the pages and corrects them: once in words, before anything is drawn, then as a reader sees them.

First somebody who does not know the code takes the pages at their word and counts in the raw data, and somebody who does lays them side by side:
do they all count the same cases by the same rule (bases.py)? An expert judges what that says about the pages, and an editor corrects them (`recount`). Then the pages are drawn and read (`improve`). A newcomer gets the pages and the question,
nothing else, so what they cannot say is what the pages do not tell. The expert has the facts, the code and the counts as well and looks for
what is false. The editor knows everything and decides what to change; a number that the right statement needs and nobody has worked out is
worked out then. Only changed pages and pictures are made again. The first edit answers to all remarks, every later one to what is
false, missing or cannot be followed and to what the reader did not need. After the last reading but one all pages are made anew, not only those that the edit changed: what every
edit leaves on them adds up, and the last newcomer still reads them so. Before that last reading they are counted in the raw data once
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
from collections.abc import Callable, Collection, Sequence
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
from .figures import OTHER_FORM, Picture, draw_all, lacking
from .output import EXPERT, FALSE, READER, WHOLE, Objection, Report, look_at
from .pages import build_deck
from .sheets import COVER_NAME, Claim, changed_pages, in_words, new_names, sheets, taken_off
from .story import Kept, Page, Story, as_said, bare, told_on, without_lost, words_for
from .writing import as_json, explained, faults_in, merged, settle, shortened_again, story_task, unexplained

# What a problem weighs, the worst first. The reader: could not follow or took it wrongly at first, was asked for two things at once, got it with effort, dislikes the look. The
# expert: false, not shown, not said. What only slows the reader is answered once: a reader who is asked finds it on every page, and
# as often after the pages were changed for it as before. What a reader could do without is another matter: it makes a page lighter, so it needs an answer after every
# reading, or the pages grow with each edit. That a page wants two things at once is no mere slowing either: the reader does not know what to do.
# And what several readers in turn meet at the same place is no longer the taste of one, such as a term that nobody explains.
# So the editor and the last look see where all readers so far had to stop, and answer what the last one and one before them met.
GRAVE = {"blocks", "crowded", *EXPERT}
WAYS = ("now", "corrected", "before")   # how a page that was changed last can go out
NOBODY = "(nobody has read them yet)"
WANTED = "Whoever asked for the report wants this changed: "      # how a remark begins that is no judgement but a wish
FIRST = "(this is the first reader, or nobody has read them yet)"
BASES_AGAIN = 2                         # the reading before which the pages are laid side by side once more: most of what an edit changes has changed by then
BECAUSE = 220                           # characters of an objection that are noted beside the words that answer it
TO_READER = "To its reader: "            # how a decision begins that answers what the newcomer could not follow after the first reading
UNREAD = "(nobody read them after the last change)"
UNSEEN = "(no editor has seen it: it was named after the last change)"
COUNTED_BEFORE = "(This is the count of the pages as they were before. Nobody could count what they say now.)"
ONLY_NOTES = "Only the notes say it: "  # how an objection begins that names what the pages keep from their reader
CROWDED = "Too much at once: "          # one that names what is in each other's way on a page
STUCK = "Who does what the pages advise gets stuck: "      # one that names where somebody has to guess who has nothing but the pages
ASKED_ANEW = (ONLY_NOTES, CROWDED, STUCK)                  # what somebody looks for afresh in the pages as they are
NEW_PAGE = "The report has a new page, "
OLD_NUMBERS = "(Slides by their numbers from before pages were taken out, added or moved.)"
PERSON = "The person who asked for the report read the plan of these pages and says: "
# How the lines begin that say what left a page, and why.
TAKEN_OFF = "Taken off the page again, because its reader can do without it there: "
NOT_NEEDED, FEWER, MAKES_ROOM = "Its reader did not need this on page ", "Fewer pages than ", "To make room for words that answer an objection: "
WENT = (TAKEN_OFF, NOT_NEEDED, FEWER, MAKES_ROOM, CROWDED)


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
        time; the editor chooses which of them stays."""
        said = self.said or {}
        return [*({"page": _number(page["page"]), "what": what} for page in said.get("pages", []) for what in page.get("spare") or []),
                *({"pages": group["pages"], "what": group["enough"]} for group in said.get("fewer") or [])]

    def only(self, weights: set[str]) -> Reading:
        """The same with nothing but problems of these weights, what the reader did not need, and what they say of the report as a whole and could not answer from it: for
        an editor who is to add as little as possible. The last two go along with an edit and start none: a reader finds some in every reading."""
        def kept(problems: list[dict[str, Any]]) -> list[dict[str, Any]]:
            return [problem for problem in problems if problem["weight"] in weights]
        said = None
        if self.said:
            pages = [{"page": page["page"], "took": page["took"], "spare": page.get("spare") or [], "problems": kept(page["problems"])} for page in self.said["pages"]]
            said = {**{key: self.said[key] for key in ("answer", "why", "how_known", "when_different", "does") if key in self.said},
                    "pages": [page for page in pages if page["problems"] or page["spare"]], "fewer": self.said.get("fewer") or [], "whole": kept(self.said["whole"])}
            if kept(self.faults) or said["pages"] or said["fewer"] or said["whole"] or kept(self.problems):
                said.update({key: self.said[key] for key in ("could_not_say", "whole") if key in self.said})
        return Reading({**self.checked, "faults": kept(self.faults)}, kept(self.problems), said)

    def with_earlier(self, faults: list[dict[str, Any]]) -> Reading:
        """The same with what was called false in an earlier reading and still is."""
        return Reading({**self.checked, "faults": [*self.faults, *faults]}, [*self.problems, *({key: fault[key] for key in ("page", "weight", "what")} for fault in faults)], self.said)

    def line(self) -> str:
        weights = [problem["weight"] for problem in self.problems]
        counts = [", ".join(f"{weights.count(name)} {name}" for name in kinds if name in weights) or "nothing" for kinds in (READER, EXPERT)]
        return (f"the newcomer met {counts[0]}; " if self.said and self.said["pages"] else "") + f"the expert found {counts[1]}"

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
        return json.dumps({**rest, "remarks": [{**fault, "remark": number} for number, fault in enumerate(self.faults, start=1)]}, ensure_ascii=False, indent=1)


class Review:
    """The pages of one report on their way from the first draft to what goes out."""

    def __init__(self, model: Model, brief: Brief, findings: Findings, report: Report, record: Path) -> None:
        self.model, self.brief, self.findings, self.report, self.record = model, brief, findings, report, record
        self.data, self.words = describe(brief.sources), brief.words()
        self.decided: list[str] = []                        # what was changed so far, and why
        self.claims: list[Claim] = []                       # what was called false in any reading
        self.last: list[Claim] = []                         # what else must not stay of the last one
        self.whole: list[Claim] = []                        # what the newcomer could not follow in the last one as a whole
        self.slowed: list[list[str]] = []                   # where each newcomer so far had to stop or search
        self.changed: list[str] = []                        # the pages the last edit changed
        self.counted, self.gone = NO_TESTS, "(nothing)"
        self.behind = False                                 # whether that count is of the pages as they were before, because a later one did not run
        self.uncounted: list[str] = []                      # that nobody counted what the pages say as they are now
        self.bases: Bases | None = None                     # what every page counts
        self.unlaid: list[str] = []                         # what nobody could say of that when they were laid side by side last
        self.unkept: list[str] = []                         # that nobody could set the notes beside the pages as they are now
        self.wanted: set[str] = set()                       # the pages a person wants changed in a finished report; while one is made, none is singled out
        self.because: dict[str, str] = {}                   # what was answered to that, and why another page had to change with them
        self.back: dict[str, str] = {}                      # the pages whose last change the expert took back, and why
        self.told = model.told                              # what else the person who gets the report has to know about its pages

    # -- the three steps

    def recount(self, asked: Sequence[dict[str, Any]] = ()) -> None:
        """The pages are counted again in the raw data and corrected while nothing is drawn yet. `asked` has to be answered with it."""
        folder = self.record / "pages_0"
        folder.mkdir(parents=True, exist_ok=True)
        together([lambda: self._count_all(folder), lambda: self._lay(folder)])
        try:
            judged, kept_back, needless = together([lambda: self._judge(None), lambda: self._kept_back(folder), self._needless])
        except GaveUp:                                      # they are read three times yet
            self.model.say("  the expert who was to check the pages gave no usable answer")
            if not asked:
                return
            judged, kept_back, needless = ({"checked": [], "faults": []}, []), [], None
        reading = self._noted(folder, _with([*asked, *(kept_back or [])], *judged, needless))
        self.model.say(f"  the pages against the raw data: {reading.line()}")
        if not reading.flawless:
            self._answer(folder, reading, None)             # what is not answered now stays noted

    def take_up(self, said: str, findings: Findings, story: Story) -> None:
        """The pages after the person read their plan and said what is to be otherwise. `findings` answer it and `story` stands on them. An editor answers it like a remark of
        the expert, who rules on it whenever the pages are read. Where the numbers are others now, all pages are counted anew first."""
        others, asked = findings.code != self.findings.code, {"page": 1, "weight": "wrong", "what": f"{PERSON}{said}", "instead": "What they ask for, on every page it is about"}
        self.words, self.report = self.brief.words(), replace(self.report, story=story)
        self._know(findings)
        if others:
            self.counted = NO_TESTS
            self.recount([asked])
        else:
            folder = self.record / "pages_0"
            self._answer(folder, self._noted(folder, _with([asked], {"checked": [], "faults": []}, [])), None)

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
            # All pages are made shorter once, and early enough to be read again: after the last reading too, it has pictures drawn anew that nobody objected to.
            changed = self._answer(folder, told, pages, whole=number == max(1, rounds - 1))
            if changed is None:
                self.told.append(f"What reading {number} found was not answered: no usable correction came, and the pages are as they were read")
            if not changed:
                break
            if number == rounds:
                self._look_back(before, pages)
        self.report = replace(self.report, open=self._open(), left=self._left())

    def change(self, wishes: dict[int, str]) -> None:
        """A finished report with these pages, by their number, changed as somebody wants them. A wish is a remark that has to be answered and is ruled on by whoever reads the pages
        last, so it is not lost, and where the data speak against it the person hears that. Any other page changes only where it would be false beside them."""
        self._know(self.findings)                           # a number of the wish may stand on a page now
        folder, before, names = self.record / "pages_1", self.report, self._names()
        self.wanted = {names[number - 1] for number in wishes}
        pages, stay = look_at(before, folder), [one for one in before.open if one.page not in self.wanted]
        self.decided = [self._only_these(stay)]
        self.claims = [Claim(one.page, {"page": names.index(one.page) + 1, "weight": one.weight, "what": one.says}) for one in before.open if one.page in self.wanted]    # the wish may be about these
        wished = [{"page": number, "weight": "wrong", "what": f"{WANTED}{wish}"} for number, wish in wishes.items()]
        known = [{**claim.problem, "instead": ""} for claim in self.claims]
        reading = self._noted(folder, Reading({"checked": [], "faults": wished}, wished)).with_earlier(known)
        self._answer(folder, reading, pages)
        answers = {names[claim.problem["page"] - 1]: claim.answer for claim in self.claims if claim.problem["what"].startswith(WANTED) and claim.answer}       # the page they named, though it went
        self.decided[0] = self._only_these(stay)            # pages may have other numbers now
        self._look_back(before, pages)                      # also where nothing changed: whether a wish is rightly refused they say, and not the editor alone
        self.because.update({page: f"What the editor had changed was taken back by the expert who read it last: {self.back[page]}" if page in self.back
                             else f"{answer} Corrected after that: {why}" if (why := self.because.get(page)) else answer for page, answer in answers.items()})
        left = before.left if self._names() == names else [line if OLD_NUMBERS in line or "slide " not in line else f"{line} {OLD_NUMBERS}" for line in before.left]
        self.report = replace(self.report, open=[*self._open(), *stay], left=list(dict.fromkeys([*self._left(), *left])))

    def _only_these(self, stay: list[Objection]) -> str:
        """Which pages a person wants changed, and what is open on the others, by the numbers the pages have now."""
        there = [str(number) for number, name in enumerate(self._names(), start=1) if name in self.wanted]
        return prompt("only_these", pages=", ".join(there + ["one that is gone"] * (len(there) < len(self.wanted))),
                      stay="\n".join(f"  - {line}" for line in replace(self.report, open=stay).still_open()) or "  (nothing)").strip()

    def _open(self) -> list[Objection]:
        """What was objected to and nobody has called settled. What a person wants is no judgement on a page until an expert has ruled on it."""
        def weight(claim: Claim) -> str:
            return "missing" if claim.problem["what"].startswith((WANTED, PERSON)) and not claim.why else claim.problem["weight"]
        return [Objection(claim.page, weight(claim), claim.problem["what"]
                          + (f" The editor's answer: {claim.answer}" if claim.answer else "") + (f" The expert who read it last: {claim.why}" if claim.why else "")
                          + " An expert had settled it; its page has changed since, and nobody has ruled on it again." * claim.again)
                for claim in [*self.whole, *self.claims, *self.last] if not claim.settled]

    def _left(self) -> list[str]:
        """What else the person has to know of how the pages were checked."""
        return list(dict.fromkeys([*self.told, *self.uncounted, *self.unlaid, *self.unkept]))

    def _names(self) -> list[str]:
        """The pages as they are numbered now, the cover first."""
        return self.report.names()

    def _place(self, claim: Claim) -> int:
        """The number of its page now; 0 when that page is gone."""
        return self._names().index(claim.page) + 1 if claim.page in self._names() else 0

    def _where(self, claim: Claim, page: str) -> str:
        """The page of a claim as one says it; `page` is what the reader of this calls one."""
        return WHOLE if claim.page == WHOLE else f"{page} {place}" if (place := self._place(claim)) else f"a {page} that is gone"

    def _numbered(self, claims: list[Claim]) -> str:
        """Objections as somebody reads them who has to rule on each."""
        numbered = "\n".join(f"{number}. [{self._where(claim, 'page')}, {claim.problem['weight']}] {claim.problem['what']}\n"
                             f"   The editor: {claim.answer or (UNSEEN if claim.late else '(among the reasons above)' if claim.problem['weight'] in READER else '(did not answer)')}"
                             + "\n   It was settled; its page has changed since." * claim.again + f"\n   Settled by an expert who had the data, the facts and the code: {claim.why}" * claim.settled
                             for number, claim in enumerate(claims, start=1))
        return f"(In brackets the page as it is numbered now; inside a text pages are numbered as when it was written.)\n{numbered}" if claims else "(nothing)"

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

    def _seen_alone(self) -> str:
        """What somebody took from each picture who saw neither its title nor its page. Whoever reads the title first finds in the picture what it says."""
        pictures = [(number, self.report.pictures.get(block.name)) for number, page in enumerate(self.report.story.pages, start=2) for block in page.pictures()]
        return "\n".join(f"- page {number}, {picture.name}: {picture.alone}" for number, picture in pictures if picture and picture.alone) or "(nobody saw one alone)"

    def _notes(self) -> str:
        pages = enumerate(self.report.story.pages, start=2)
        return "\n".join(f"[page {number}] {fill(page.notes, self.findings.evidence).text}" for number, page in pages if page.notes.strip()) or "(nothing)"

    def _stopped(self) -> str:
        """Where the readers so far had to stop or search, one after the other."""
        return "\n".join(f"- reader {number}, {line}" for number, stops in enumerate(self.slowed, start=1) for line in stops) or "(nothing)"

    def _side_by_side(self) -> str:
        return self.bases.in_words() if self.bases else "(nobody did)"

    def _judge(self, pages: list[Path] | None) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        """What the expert says, and what they object to. They are told what the notes hold, or every detail that was left to them would be asked for on the page."""
        story, findings, asked = self.report.story, self.findings, self._to_rule_on()
        shown = prompt("pages_drawn") if pages else prompt("pages_in_words", pages=in_words(self.report))
        words = prompt("expert", shown=shown.strip(), question=self.brief.question, context=self.words["context"], data=self.data, findings=findings.in_words(),
                       facts=describe_facts(findings.evidence), tables=describe_tables(findings.evidence), code=findings.code, tests=findings.tested,
                       counted=self._counts(), bases=self._side_by_side(), alone=self._seen_alone() if pages else "(no picture is drawn yet)", notes=self._notes(), gone=self.gone,
                       earlier=self._numbered(asked))
        return self.model.ask("expert", words, lambda answer: _read_expert(answer, len(story.pages) + 1, len(asked)), _named(pages))

    def _kept_back(self, folder: Path) -> list[dict[str, Any]] | None:
        """What only the notes, or the conditions of the answer, hold and without which a reader of the pages does or tells something else, as objections; None when
        nobody could say. It is asked anew of the pages as they are, so nobody has to rule on what was named before."""
        conditions, story, notes, self.unkept = self.findings.conditions, self.report.story, self._notes(), []
        if not conditions and not any(page.notes.strip() for page in story.pages):
            return []
        words = prompt("kept_back", question=self.brief.question, context=self.words["context"], pages=in_words(self.report), notes=notes,
                       hangs="\n".join(f"- {fill(line, self.findings.evidence).text}" for line in conditions) or "(nothing)",
                       earlier="\n".join(f"- {line}" for line in self.decided if line.startswith((ONLY_NOTES, *WENT))) or "(nothing)")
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
        the last edit no picture is drawn anew."""
        def judged() -> tuple[dict[str, Any], list[dict[str, Any]]]:
            jobs = [lambda: self._lay(folder)] if number == BASES_AGAIN else []
            if last:
                jobs.append(lambda: self._count_all(folder))
            together(jobs)
            return self._judge(pages)
        folder = self.record / f"pages_{number}"
        newcomer, expert, kept_back = together([lambda: self._newcomer(pages), lambda: _heard(judged), lambda: self._kept_back(folder)])
        if missing := [who for who, answer in (("newcomer", newcomer), ("expert", expert)) if answer is None]:
            if len(missing) == 2:
                return None
            self.told.append(f"In reading {number} of the finished pages no usable answer came from the {missing[0]}")
        (reader, stops, to_answer), (checked, faults) = newcomer or (None, [], []), expert or ({"checked": [], "faults": []}, [])
        return _with([*(kept_back or []), *to_answer], checked, stops + faults, reader)

    def _needless(self) -> dict[str, Any] | None:
        """The pages that a newcomer could do without, while nothing is drawn yet, as an editor hears of them after a reading: then no
        picture is drawn for a page that leaves the report after the first one. What else they say waits for the pictures: most of it is about them."""
        newcomer = self._newcomer(None)
        return {"pages": [], "whole": [], "could_not_say": [], "fewer": newcomer[0]["fewer"]} if newcomer and newcomer[0]["fewer"] else None

    def _newcomer(self, pages: list[Path] | None) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]] | None:
        """What somebody says who sees nothing but the pages, and of that what an editor has to answer like a remark of the expert. None when no usable answer came."""
        shown = prompt("pages_drawn") if pages else prompt("pages_in_words", pages=in_words(self.report))
        words = prompt("reader", question=self.brief.question, shown=shown.strip())
        return _heard(lambda: self.model.ask("reader", words, lambda answer: _read_reader(answer, len(self.report.story.pages) + 1), _named(pages)))

    def _noted(self, folder: Path, reading: Reading) -> Reading:
        """The reading, kept in the record, with what was called false before and is not settled: that goes to the editor again."""
        (folder / "reading.json").write_text(json.dumps({"reader": reading.said, "expert": reading.checked}, ensure_ascii=False, indent=1), encoding="utf-8")
        names, asked = self._names(), self._to_rule_on()
        if reading.said and reading.said["pages"]:
            self.slowed.append(_stops(reading.said, names))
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
            if self.wanted or pages is None and any(fault["what"].startswith(PERSON) for fault in reading.faults):       # pages of before would pass for the answer to what somebody said
                raise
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
        stopped = whole and any(problem["weight"] == "blocks" for problem in [*reading.problems, *reading.whole])      # else what the reader said there is light, and nothing of it has to stay
        before, decisions, spared = self.report, _decisions(said, reading, self._names(), TO_READER * stopped), _spared(said, reading, self._names())
        answered = {(reading.faults[number - 1]["page"], reading.faults[number - 1]["what"]): change for number, change in _answers(said, reading).items()}
        self.claims, self.last = ([replace(claim, answer=answered.get((self._place(claim), claim.problem["what"]), claim.answer)) for claim in claims] for claims in (self.claims, self.last))
        if after == before.story and not redraw and not whole:
            self.decided = [*self.decided, *decisions]
            return False
        task, wishes = story_task(self.brief, self.findings), [f"The picture {name} is drawn again: {what}" for name, what in redraw.items()]
        reasons = self._put_right(decisions) if whole else [*self._put_right([]), *decisions, *wishes]
        after, gone = (after, []) if self.wanted else shortened_again(self.model, before.story, after, self.brief, self.findings.evidence, reasons, whole=whole)
        self.decided = [*self.decided, *decisions, *(f"{TAKEN_OFF}{line}" for line in gone)]
        after = without_lost(settle(self.model, after, self.brief, self.findings, task), self.findings.evidence)
        after = _back(after, before.story, self._unasked(after))
        if after == before.story and not redraw:
            return False
        self.model.say(f"  the editor changes {sum(page not in before.story.pages for page in after.pages) + (after.cover() != before.story.cover())} pages")
        self.report = self._drawn(before, after, redraw, spared) if pages else replace(before, story=after)
        still_gone = unexplained(before.story, self.report.story, {})       # whoever made it shorter may have put it back, and where nothing could be drawn the edit is not taken
        if silent := [name for name in unexplained(before.story, came, said) if name in still_gone]:
            self.told.append(f"An editor took off {', '.join(silent)} and gave no reason; the readers after them saw the pages without")
        return True

    def _put_right(self, decisions: list[str]) -> list[str]:
        """What was false on the pages, kept from their reader or stopped them, with what an editor did about it, and what a new page is there for. Told of nothing, whoever makes the pages lighter takes
        off what was put there against a false statement; told of all that was ever said about the pages, they leave nearly everything there for it."""
        return list(dict.fromkeys([*(f"{claim.problem['what']} -> {claim.answer}" for claim in self.claims if claim.answer and claim.problem["weight"] in FALSE),
                                   *(line for line in [*self.decided, *decisions] if line.startswith((*ASKED_ANEW, TO_READER, NEW_PAGE)))]))

    def _decide(self, reading: Reading, pages: list[Path] | None) -> tuple[dict[str, Any], Story, dict[str, str]]:
        """What the editor changes. Numbers the editor asks for are worked out first, and the editor is asked again with them."""
        left, gave = int(settings()["rounds"]["numbers"]), ""
        while True:
            offer = prompt("editor_code", entry=next_entry(self.findings.code), code=self.findings.code) if left else "No more numbers can be worked out now: answer by the facts there are."
            story = self.report.story
            words = prompt("editor", before=story_task(self.brief, self.findings), ids=", ".join(page.id for page in story.pages), story=as_json(story),
                           shown=prompt("editor_sees" if pages else "editor_reads").strip(), reading=reading.newcomer(), faults=reading.expert(),
                           slowed=self._stopped() if len(self.slowed) > 1 else FIRST,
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
        story, redraw = self.report.story, _to_redraw(answer) if drawn else {}                   # before the first drawing nothing is drawn anew
        after = came = merged(story, answer)
        if unknown := set(redraw) - {picture.name for _, picture in after.pictures()}:
            raise Unusable(f"there is no picture {', '.join(sorted(unknown))} (pictures: {', '.join(sorted(picture.name for _, picture in after.pictures()))})")
        after, nowhere = self._kept(without_lost(after, self.findings.evidence), answer, reading)
        self.because = {name: why for name, why in {**_comes(answer), **_comes(answer, "also")}.items() if name not in self.wanted}
        if self.wanted and any(one.color != other.color for one in story.look for other in after.look if one.name == other.name):
            raise Unusable("A color of `look` is on other pages too: it stays")
        if self.wanted and (gone := [page.id for page in story.pages if page.id not in self.wanted and page.id not in {one.id for one in after.pages}]):
            raise Unusable(f"{', '.join(gone)}: nobody asked for this page to go")
        unasked = self._unasked(after, redraw)
        if unasked:                                         # asked about once; without a reason they stay as they were
            after, redraw = _back(after, story, unasked), {name: what for name, what in redraw.items() if name not in {picture.name for page in story.pages if page.id in unasked for picture in page.pictures()}}
        changes, (left, doubts) = (answer, after, redraw), self._left_there(answer, reading, came, redraw)
        doubts += [f"Nobody asked for a change of {', '.join(unasked)}, and 'also' does not say what is false there now. Say it, or leave the page as it is"] if unasked else []
        doubts += [("These words are to answer an objection, but stand in no text of a page and in no label, in quotes, of a `form`:\n" + "\n".join(nowhere) + "\nPut them where the "
                   "statement or the number stands, or give the words as they stand there. If the page is right without them, leave 'words' empty")] if nowhere else []
        there, comes = {page.id for page in story.pages}, _comes(answer)
        if len(came.pages) > len(there) and (silent := [page.id for page in came.pages if page.id not in there and not comes.get(page.id)]):
            doubts.append(f"The report gets longer by {', '.join(silent)}, and 'comes' does not say what of the answer has no reason without it, and why no page that is there can say "
                          "it in the place of something else, or which two things one page had wanted of its reader. Say it, or answer on the pages there are, or in the notes")
        explained(story, came, answer, value=changes, also="\n".join([*left, *doubts]))
        if left:
            raise Unusable("\n".join([*left, *doubts]), changes)
        if doubts:
            raise Doubtful("\n".join(doubts), changes)
        return changes

    def _unasked(self, after: Story, redraw: Collection[str] = ()) -> list[str]:
        """The pages that somebody changed though nobody wanted that, and without a reason."""
        if not self.wanted:
            return []
        old = {COVER_NAME: self.report.story.cover(), **{page.id: page.model_dump(exclude={"keeps"}) for page in self.report.story.pages}}
        new = {COVER_NAME: after.cover(), **{page.id: page.model_dump(exclude={"keeps"}) for page in after.pages}}
        drawn = {page.id for page, picture in after.pictures() if picture.name in redraw}
        return [name for name in old if name not in self.wanted and not self.because.get(name) and (new.get(name, old[name]) != old[name] or name in drawn)]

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
        answers the newcomer is noted too, or the next who makes the page shorter takes it off."""
        decided, faults, names = need(answer, "decisions", list), reading.faults, [COVER_NAME, *(page.id for page in self.report.story.pages)]
        if not all(isinstance(item, dict) and isinstance(item.get("change"), str) and item["change"].strip() and isinstance(item.get("words") or "", str) for item in decided):
            raise Unusable("every decision needs 'change', what you do about it or why nothing, and 'words' is a text")
        said = [(_number(item.get("remark")), (item.get("words") or "").strip(), str(item.get("problem") or "")) for item in decided]
        if open_ := [str(number) for number in range(1, len(faults) + 1) if number not in {number for number, *_ in said}]:
            raise Unusable(f"'decisions' needs an entry for remark {', '.join(open_)} of the expert too, with its number under 'remark': what you do about it, or why nothing")
        evidence, places = self.findings.evidence, told_on(after, self.findings.evidence)
        keeps, nowhere = {COVER_NAME: list(after.keeps), **{page.id: list(page.keeps) for page in after.pages}}, []
        for number, words, problem in said:
            fault = faults[number - 1] if 0 < number <= len(faults) else None
            if words and not (fault and fault["weight"] == "crowded"):              # that a page is too full is answered by what goes: no words have to stay for it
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
        # A color must mean the same thing in every picture. A new thing, or other words for how one is drawn, changes none that was drawn already.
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
                if other and not (off or redraw.get(name) or looks) and _drawing(block)[2:] == _drawing(blocks[name])[2:]:          # the same data, and nobody objected
                    wanted[name] = f"{OTHER_FORM}{block.shows} Form: {block.form}"
                else:
                    wanted[name] = "; ".join(filter(None, [*why, off and f"Its reader did not need this on the page, and where the picture still has it, it goes: {'; '.join(off)}"]))
        if before.pictures and wanted:
            self.model.say(f"  {len(wanted)} pictures are drawn again")
        shown = {name: replace(before.pictures[name], shows=block.shows) for name, block in blocks.items()}
        drawn = draw_all(self.model, self.brief, after, evidence, sizes, self.record / "pictures", wanted, shown)
        self.model.told += [f"The picture {name} was to be another one, but none as good could be drawn: the old one stays" for name, picture in drawn.items()
                            if picture.old and _drawing(blocks[name]) != next(_drawing(block) for _, block in after.pictures() if block.name == name)]
        return replace(before, story=_as_drawn(after, drawn, blocks), pictures={name: drawn.get(name) or before.pictures[name] for name in sizes})

    # -- the last change is read too

    def _look_back(self, before: Report, read: list[Path]) -> None:
        """The expert sees every page as it is now, and what the last change touched also as it was read, and decides which goes out: an
        edit can make a page false, and nobody would have read it. A page that went may have held what a reader has to know, so the notes are set beside the pages once more,
        and somebody new reads them all. What misleads that reader can stand on a page that did not change, so the expert can correct all of them."""
        folder, old, new = self.record / "pages_last", sheets(before), sheets(self.report)
        now, names = look_at(self.report, folder), list(new)
        changed = {name: number for number, name in enumerate(new, start=1) if name in self.changed}
        renamed, listed = new_names(before, self.report), ", ".join(map(str, changed.values()))
        left = [name for name in old if name not in new and name not in renamed]
        others = changed or [renamed.get(name, name) for name in old] != names          # where only notes have changed, the pages are those that the last reader saw, in the same order
        kept_back, newcomer, _counted = together([lambda: self._kept_back(folder), lambda: self._newcomer(now) if others else None, lambda: self._count_changed(folder, listed)])
        if others and newcomer is None:
            self.told.append("Nobody new to the subject read the pages after the last change: no usable answer came")
        named, seen = self._named_last(folder, names, kept_back, newcomer), {name: number for number, name in enumerate(new, start=1)}
        asked = [*self._to_rule_on(), *self.last, *self.whole]
        if not (changed or named or (others or self.wanted) and asked):         # a wish about the notes alone is ruled on too
            if left:
                self.told.append(f"{', '.join(left)} left the report after its last reading, and no expert read it without")
            return
        earlier, images = dict(zip(old, read)), []
        for name, number in seen.items():
            images += [(f"page {number} before", earlier[name])] if name in earlier and name in changed else []
            images += [(f"page {number} {'now' if name in changed else 'unchanged'}", now[number - 1])]
        evidence, came = self.findings.evidence, self.report
        words = prompt("last_look", question=self.brief.question, context=self.words["context"], data=self.data, facts=describe_facts(evidence), code=self.findings.code,
                       tests=self.findings.tested, counted=self._counts(), bases=self._side_by_side(), pages=in_words(self.report), story=as_json(self.report.story), reasons="\n".join(f"- {line}" for line in self.decided),
                       gone=self.gone, earlier=self._numbered(asked), alone=self._seen_alone(), reader=_taken(newcomer[0]) if newcomer else UNREAD, slowed=self._stopped())
        try:
            chosen, after, redraw, said = self.model.ask("last_look", words, lambda answer: self._chosen(answer, before, seen, changed, len(asked)), images)
        except GaveUp:
            self.told.append(f"No expert read the last changes, on slide {listed}: no usable answer came" if changed else "No expert read the pages after the last change: no usable answer came")
            return
        (folder / "look.json").write_text(json.dumps(said, ensure_ascii=False, indent=1), encoding="utf-8")
        ways = {_number(item["page"]): item["goes_out"] for item in said["pages"]}
        ruled = [*_last_words(_ruled(asked, said, names)), *(Claim(names[item["page"] - 1], item, late=True) for item in _problems(said.get("open") or [], EXPERT, len(names)))]
        self.claims, self.last, self.whole = [*(claim for claim in self.claims if claim not in asked), *ruled], [], []
        self.model.say(f"  the last changes are read: {', '.join(f'{[*ways.values()].count(way)} {way}' for way in WAYS if way in ways.values())}, {sum(not claim.settled for claim in self.claims)} still open")
        back = {way: [str(number) for number, chose in ways.items() if (chose == "before") is way and number in changed.values()] for way in (True, False)}
        if all(back.values()):
            self.told.append(f"slide {', '.join(back[True])} goes out as it was before the last change, and slide {', '.join(back[False])} as changed: look whether they say the same")
        self.report, lost = self._drawn_last(chosen, after, redraw)
        why, on = {_number(item["page"]): str(item.get("why") or "").strip() for item in said["pages"]}, {picture.name: page.id for page, picture in after.pictures()}
        wrong = {name: "; ".join(filter(None, [why[number], *(what for picture, what in redraw.items() if on[picture] == name)])) for name, number in seen.items() if ways[number] == "corrected"}
        self.told += [f"slide {seen[name]} goes out without its last correction, because a picture could not be drawn. What was to be put right: {what}" for name, what in wrong.items() if name in lost]
        if lost:                                            # what a correction had settled is open again where it does not go out
            was = {id(new): old for old, new in zip(asked, ruled) if new.settled and not {new.page, *new.moved}.isdisjoint(lost)}
            self.claims, ruled = ([was.get(id(claim), claim) for claim in claims] for claims in (self.claims, ruled))
        self.back = {name: why[number] for name, number in changed.items() if ways[number] == "before"}
        lost |= self._compare(came, now, {name: what for name, what in wrong.items() if name not in lost}, ruled)
        self.because.update({name: why[number] for name, number in seen.items() if ways[number] == "corrected" and name not in lost and name not in self.because})
        with_it = [str(number) for name, number in seen.items() if ways[number] == "corrected" and name not in lost]
        if lost and with_it:
            self.told.append(f"slide {', '.join(str(seen[name]) for name in seen if name in lost)} goes out without its last correction, and slide {', '.join(with_it)} with it: look whether they say the same")

    def _drawn_last(self, chosen: Report, after: Story, redraw: dict[str, str]) -> tuple[Report, frozenset[str]]:
        """The report with what the expert corrected last, and the pages that go out without it because a picture could not be drawn. One that fails costs no other
        page its correction: first those are left whose picture was to be another one, and only if a picture fails then too, for its new size, all."""
        on = {picture.name: page.id for page, picture in after.pictures()}
        for lost in dict.fromkeys([frozenset(), frozenset(on[name] for name in redraw)]):
            try:
                return self._drawn(chosen, _back(after, chosen.story, lost), {name: what for name, what in redraw.items() if on[name] not in lost}), lost
            except GaveUp:
                self.model.say("  a picture could not be drawn again after the last look")
        return chosen, frozenset([page.id for page, one in zip(after.pages, chosen.story.pages) if page != one] + [COVER_NAME] * (after.cover() != chosen.story.cover()) + [on[name] for name in redraw])

    def _count_changed(self, folder: Path, listed: str) -> None:
        """What the pages of the last change say is counted, whatever changed on them: a trial that is split another way can have the same numbers and the same picture."""
        whole = "" if self.behind or self.counted == NO_TESTS else self._counts(code=False)
        if listed and not whole and not self.wanted:
            self._count_all(folder)
        elif listed and self._count(folder, f"Only these have changed since they were counted last: page {listed}. Count what they say; the others are there so that you know what they rest on.",
                                    f"slide {listed} says after the last change") and whole:
            self.counted = f"All pages, before the last change and by their numbers of then:\n{whole}\n\nPage {listed} after it:\n{self.counted}"

    def _named_last(self, folder: Path, names: list[str], kept_back: list[dict[str, Any]] | None, newcomer: tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]] | None) -> set[str]:
        """The pages that somebody names who looked at them after the last edit. What they say joins what the expert rules on last. What was named before stays with it, also
        where nobody names it again: a page has up to four different things of one kind, and one that goes back has its old ones again."""
        said, stops, to_answer = newcomer or (None, [], [])
        if newcomer:
            (folder / "reading.json").write_text(json.dumps({"reader": said, "to answer": to_answer}, ensure_ascii=False, indent=1), encoding="utf-8")
            self.slowed.append(_stops(said, names))
        now = [Claim(names[item["page"] - 1], {key: item[key] for key in ("page", "weight", "what")}, late=True) for item in [*(kept_back or []), *to_answer, *stops]
               if item["weight"] in GRAVE and (not self.wanted or names[item["page"] - 1] in self.changed)]
        whole = [Claim(WHOLE, item, late=True) for item in (said or {}).get("whole", []) if item["weight"] in GRAVE and not self.wanted]
        known = {(claim.page, claim.problem["what"]) for claim in [*self.last, *self.whole]}
        self.last, self.whole = ([*before, *(claim for claim in after if (claim.page, claim.problem["what"]) not in known)] for before, after in ((self.last, now), (self.whole, whole)))
        return {claim.page for claim in now}

    def _compare(self, before: Report, shown: list[Path], wrong: dict[str, str], ruled: list[Claim]) -> set[str]:
        """The pages that go out as they were before their correction, because it made them no better. `wrong`: every page that was corrected, with what was to be put right. Whoever compares the two rules once more on
        what was objected to there: the first ruling is older than the page as it is now, and holds for none that goes back."""
        if not wrong:
            return set()
        folder, now = self.record / "pages_redrawn", look_at(self.report, self.record / "pages_redrawn")
        names = self._names()
        seen = {names.index(name) + 1: name for name in wrong}
        images = [(f"page {number} {when}", paths[number - 1]) for number in seen for when, paths in (("before", shown), ("now", now))]
        asked = [claim for claim in ruled if claim.page == WHOLE or not {claim.page, *claim.moved}.isdisjoint(seen.values())]
        words = prompt("redrawn", question=self.brief.question, wrong="\n".join(f"- page {number}: {wrong[name]}" for number, name in seen.items()), counted=self._counts(), pages=in_words(self.report), earlier=self._numbered(asked),
                       alone=self._seen_alone())
        answer = _heard(lambda: self.model.ask("redrawn", words, lambda answer: _read_compared(answer, seen, len(asked), len(names)), images))
        if answer is None:
            self.told.append(f"Nobody looked at what was corrected last, on slide {', '.join(map(str, seen))}: no usable answer came")
            return set()
        (folder / "look.json").write_text(json.dumps(answer, ensure_ascii=False, indent=1), encoding="utf-8")
        said = {_number(item["page"]): item for item in answer["pages"]}
        back = {seen[number] for number, item in said.items() if item["goes_out"] == "before"}
        self.claims = [*(claim for claim in self.claims if claim not in asked), *_last_words(_ruled(asked, answer, names))]
        self.model.say(f"  the {len(seen)} pages corrected last are read once more, {len(back)} of them go out as they were")
        if back:
            pictures = {picture.name: before.pictures[picture.name] for page, picture in before.story.pictures() if page.id in back}
            self.report = replace(self.report, story=_back(self.report.story, before.story, back), pictures={**self.report.pictures, **pictures})
        for number, item in said.items():
            if seen[number] in back:
                self.told.append(f"slide {number}: its last correction made it no better, so it goes out as it was. What was wrong: {wrong[seen[number]]}")
            if still := str(item.get("open") or "").strip():
                self.claims.append(Claim(seen[number], {"page": number, "weight": "wrong", "what": still}, late=True))
        return back

    def _chosen(self, answer: dict[str, Any], before: Report, seen: dict[str, int], changed: dict[str, int], asked: int) -> tuple[Report, Story, dict[str, str], dict[str, Any]]:
        """The report with the pages that go back, the story with what the expert corrected on top of that, and the pictures that are drawn once more. Of what they
        saw only what `changed` can go back."""
        now, names, said = self.report, {number: name for name, number in seen.items()}, need(answer, "pages", list)
        if not all(isinstance(item, dict) and item.get("goes_out") in WAYS for item in said) or sorted(_number(item.get("page")) for item in said) != sorted(names):
            raise Unusable(f"'pages' needs one entry for each of the pages {', '.join(map(str, names))}, each once, with 'goes_out': \"now\", \"corrected\" or \"before\"")
        ways, redraw = {names[_number(item["page"])]: item["goes_out"] for item in said}, _to_redraw(answer)
        _problems(need(answer, "open", list, optional=True) or [], EXPERT, len(now.story.pages) + 1)
        _check_rulings(answer, asked, len(now.story.pages) + 1)
        back, old = [name for name, way in ways.items() if way == "before"], {page.id: page for page in before.story.pages}
        if same := [str(seen[name]) for name in back if name not in changed]:
            raise Unusable(f"Page {', '.join(same)} is unchanged and has nothing to go back to. Choose \"now\" or \"corrected\"")
        if stay := [str(seen[name]) for name in back if name != COVER_NAME and (name not in old or before.story.look != now.story.look)]:
            raise Unusable(f"Page {', '.join(stay)} cannot go back: it is new, or its colors mean something else now. Choose \"now\" or \"corrected\", and name under `open` what misleads")
        story = _back(now.story, before.story, back)
        pictures = {**now.pictures, **{block.name: before.pictures[block.name] for page in story.pages if page.id in back for block in page.pictures()}}
        after = merged(story, {"pages": answer.get("corrected"), "title": answer.get("title"), "answer": answer.get("answer")})
        on = {picture.name: page.id for page, picture in after.pictures()}
        if unknown := sorted(set(redraw) - {name for name, page in on.items() if ways.get(page) == "corrected"}):
            raise Unusable(f"'redraw' names {', '.join(unknown)}, and no page that goes out \"corrected\" has such a picture. Have only a picture drawn again that itself misleads, on a page you see above")
        touched = {page.id for page, one in zip(story.pages, after.pages) if page != one} | ({COVER_NAME} if after.cover() != story.cover() else set()) | {on[name] for name in redraw}
        if len(after.pages) != len(story.pages) or touched != {name for name, way in ways.items() if way == "corrected"}:
            raise Unusable("The pages that go out \"corrected\", and only these, stand complete and changed under 'corrected'; the cover as 'title' and 'answer'")

        def as_drawn(page: Page) -> list[Any]:              # a picture that is drawn again keeps its name and its place, and may show something else
            return [picture.name if picture.name in redraw else picture for picture in page.pictures()]
        if moved := [page.id for page, one in zip(story.pages, after.pages) if as_drawn(page) != as_drawn(one)]:
            raise Unusable(f"{', '.join(moved)}: pictures stay as they are, but for those under 'redraw'; of each other only its \"kind\" and \"name\" is given. Correct the words, let the page go back, "
                           "or name it under `open`")
        if problems := faults_in(after, self.brief, self.findings.evidence, now.known):
            raise Unusable("The pages you chose cannot go out so:\n" + "\n".join(f"- {line}" for line in problems))
        chosen = replace(now, story=story, pictures=pictures), after, redraw, answer
        if back and len(back) < len(changed):               # the one was changed because of the other, and now only one of them goes back
            told = told_on(after, self.findings.evidence)
            listed = "\n".join(f"- page {number}, {ways[name]}: {' / '.join(told[name])}" for name, number in changed.items())
            raise Doubtful(f"Some of the changed pages go back and others do not. So they would go out together:\n{listed}\nWhere two of them disagree, or one of them and another page, choose "
                           "again. Where they agree, give the same answer once more", chosen)
        return chosen


def _back(story: Story, before: Story, names: Collection[str]) -> Story:
    """The story with these pages as they were before; COVER_NAME stands for its cover."""
    old = {page.id: page for page in before.pages}
    cover = {key: getattr(before, key) for key in ("title", "answer", "keeps")} if COVER_NAME in names else {}
    return story.model_copy(update={**cover, "pages": [old[page.id] if page.id in names else page for page in story.pages]})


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


def _comes(answer: dict[str, Any], key: str = "comes") -> dict[str, str]:
    """The pages that are said to be new, each with what the answer needs it for. Under `also`: those that had to change with others, each with why."""
    return {str(item.get("page")): str(item.get("why") or "").strip() for item in need(answer, key, list, optional=True) or [] if isinstance(item, dict)}


def _decisions(answer: dict[str, Any], reading: Reading, names: list[str], begins: str = "") -> list[str]:
    """What was decided, line by line: for the next editor, and for whoever takes off what was added without need. `begins`: how one begins that is about no remark of the expert.
    One that the editor marks with `not_again` is told to whoever makes all pages lighter, or what several readers had stumbled over would be back in the same round."""
    numbered = [f"{reading.faults[number - 1]['what']} -> {change}" for number, change in _answers(answer, reading).items()]
    spare = [(f"{FEWER}{', '.join(names[page - 1] for page in one['pages'])} would do for their reader" if "pages" in one else f"{NOT_NEEDED}{one['page']}")
             + f": {one['what']} -> {'it goes' if item.get('goes') else 'it stays: ' + str(item.get('why') or '(no reason given)')}" for one, item in _spare_answers(answer, reading)]
    spare += [f"{NEW_PAGE}{name}: {why}" for name, why in _comes(answer).items() if why]
    spare += [f"{MAKES_ROOM}{way.strip()}" for item in answer["decisions"] if isinstance(way := item.get("gives_way"), str) and way.strip()]

    def begin(item: dict[str, Any]) -> str:
        return TO_READER if item.get("not_again") is True else "" if item.get("not_again") is False else begins
    return numbered + [f"{begin(item)}{item.get('problem') or '(not said)'} -> {item['change']}" for item in answer["decisions"]
                       if not 0 < _number(item.get("remark")) <= len(reading.faults)] + spare


def _as_drawn(story: Story, drawn: dict[str, Picture], before: dict[str, Any]) -> Story:
    """The story with the forms that whoever drew the pictures took in the place of the planned ones, and why. With the old ones there an editor would judge, and the workbook name, a chart that is not on the page.
    `before`: the pictures as the pages had them until now, for one that is still the old one."""
    story = story.model_copy(deep=True)
    for _page, block in story.pictures():
        picture = drawn.get(block.name)
        if picture and picture.old:
            block.form, block.because, block.shows, block.tables = (getattr(before[block.name], name) for name in ("form", "because", "shows", "tables"))
        if picture and picture.form:
            block.form, block.because, block.shows, block.tables = picture.form, picture.because, picture.shows, picture.used.get("tables") or block.tables
    return story


def _drawing(block: Any) -> tuple:
    return block.form, block.shows, tuple(block.tables), tuple(block.facts)


# ---------------------------------------------------------------- reading the answers

def _read_reader(answer: dict[str, Any], count: int) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    """What the newcomer says, the problems of the pages, and as remarks that an editor answers one by one what is in each other's way on a page and where somebody
    who does what the pages advise has to guess."""
    found, to_answer, pages = [], [], need(answer, "pages", list)
    if not all(isinstance(page, dict) for page in pages) or sorted(str(page.get("page")) for page in pages) != sorted(map(str, range(1, count + 1))):
        raise Unusable(f"'pages' must hold one entry for each of the pages 1 to {count}, with page, took and problems")
    for page in pages:
        need(page, "took", str)
        page["spare"] = [line for line in lines(page, "spare") if line.strip()]
        problems = _problems([{**problem, "page": page["page"]} if isinstance(problem, dict) else problem for problem in need(page, "problems", list)], READER, count)
        to_answer += [{**problem, "what": f"{CROWDED}{problem['what'].strip()}"} for problem in problems if problem["weight"] == "crowded"]
        page["problems"] = [problem for problem in page["problems"] if problem["weight"] != "crowded"]
        found += [problem for problem in problems if problem["weight"] != "crowded"]
    for key in ("answer", "why", "how_known", "when_different"):
        need(answer, key, str)
    named = need(answer, "fewer", list, optional=True) or []
    fewer = [{"pages": sorted({_number(page) for page in item["pages"]}), "enough": item["enough"].strip()} for item in named
             if isinstance(item, dict) and isinstance(item.get("pages"), list) and item["pages"] and all(_is_page(page, count) for page in item["pages"])
             and isinstance(item.get("enough"), str) and item["enough"].strip()]
    guessed = need(answer, "stuck", list, optional=True) or []
    stuck = [item for item in guessed if isinstance(item, dict) and _is_page(item.get("page"), count) and isinstance(item.get("what"), str) and item["what"].strip()]
    to_answer += [{"page": _number(item["page"]), "weight": "missing", "what": f"{STUCK}{item['what'].strip()}"} for item in stuck]
    read = {**{key: said for key, said in answer.items() if key != "stuck"}, "whole": _weighed(need(answer, "whole", list), READER), "fewer": fewer,
            "could_not_say": lines(answer, "could_not_say")}, found, to_answer
    if len(fewer) < len(named):
        raise Unusable(f"every entry of 'fewer' needs its 'pages', a list of numbers from 1 to {count}, and 'enough', which of them would have been enough as it stands", read)
    if len(stuck) < len(guessed):
        raise Unusable(f"every entry of 'stuck' needs its 'page', 1 to {count}, and 'what', the step, the guess and what goes wrong by it", read)
    return read


def _stops(said: dict[str, Any], names: list[str]) -> list[str]:
    """Where a reader had to stop or search, line by line. A page is named by its id too, which finds it again when the numbers have moved."""
    return [*(f"page {page['page']} ({names[_number(page['page']) - 1]}): {problem['what'].strip()}" for page in said["pages"] for problem in page["problems"] if problem["weight"] != "looks"),
            *(f"the whole: {item['what'].strip()}" for item in said["whole"] if item["weight"] != "looks"), *(f"could not say: {line.strip()}" for line in said["could_not_say"])]


def _taken(said: dict[str, Any]) -> str:
    """What a reader took from the pages, for somebody who holds it against the facts."""
    return json.dumps({key: said.get(key) for key in ("answer", "why", "how_known", "when_different", "does", "could_not_say")}, ensure_ascii=False, indent=1)


def _with(others: list[dict[str, Any]] | None, checked: dict[str, Any], problems: list[dict[str, Any]], said: dict[str, Any] | None = None) -> Reading:
    """The reading with what others name among the remarks of the expert, such as what only the notes say: an editor answers one like the other."""
    others = others or []
    return Reading({**checked, "faults": [*checked["faults"], *others]}, [*problems, *({key: item[key] for key in ("page", "weight", "what")} for item in others)], said)


def _heard(ask: Callable[[], Any]) -> Any:
    """The answer, or None where no usable one came."""
    try:
        return ask()
    except GaveUp:
        return None


def _to_redraw(answer: dict[str, Any]) -> dict[str, str]:
    """The pictures that are to be drawn again, each with what has to change. An empty entry asks for nothing."""
    redraw = answer.get("redraw") or {}
    if not isinstance(redraw, dict) or not all(isinstance(value, str) for value in redraw.values()):
        raise Unusable("'redraw' maps picture names to what has to change")
    return {name: what for name, what in redraw.items() if what.strip()}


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
    """What the expert says, with a remark for every count by which a statement of a page does not hold. Under `checked` alone nobody has to answer it: an expert
    who gets another result by the rule another page uses would only note that this is another rule, and the page would go out as it is."""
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


def _read_compared(answer: dict[str, Any], seen: dict[int, str], asked: int, count: int) -> dict[str, Any]:
    """For every page with a picture that was drawn again which of the two goes out, and what holds then of the objections."""
    said = need(answer, "pages", list)
    if not all(isinstance(item, dict) and item.get("goes_out") in ("now", "before") and all(isinstance(item.get(key) or "", str) for key in ("why", "open")) for item in said) \
            or sorted(_number(item.get("page")) for item in said) != sorted(seen):
        raise Unusable(f"'pages' needs one entry for each of the pages {', '.join(map(str, seen))}, each once, with 'goes_out': \"now\" or \"before\", 'why' and 'open'")
    _check_rulings(answer, asked, count)
    return answer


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


def _last_words(ruled: list[Claim]) -> list[Claim]:
    """What is still not settled goes on in the words of whoever ruled on it last. They saw the pages that go out; the objection may speak of pages that are gone, by numbers that others have
    now. The whole way there stays in the record."""
    return [replace(claim, problem={**claim.problem, "what": claim.why}, answer="", why="", late=True) if claim.why and not claim.settled else claim for claim in ruled]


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
