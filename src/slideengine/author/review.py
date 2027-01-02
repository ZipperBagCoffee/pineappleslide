"""Checks the finished pages and corrects what is wrong on them.

Somebody who does not know the code takes the pages at their word and counts in the raw data. Somebody who knows nothing of the calculation reads the
pages as they are drawn and says each in easy words; where that cannot be done the page is wrong. An expert who has that count, those words, the facts and
the code looks at the pages too and names only what is wrong. Where that lies in the calculation it is done anew. An editor corrects the
pages or takes off what is wrong, and only what changes is made again. What changed is counted, said in easy words and looked at once more. What is wrong still, or what the answer hangs on, is tested in the raw data, corrected where
they bear it out, and looked at by somebody who did not correct it. What stands then is told to the person who gets the report, and a report whose
answer hangs on it is a draft.

An answer that cannot be used costs its change and not the report: the pages stay as they were, and the person is told.
"""

from __future__ import annotations

import json
from collections.abc import Collection
from dataclasses import replace
from pathlib import Path
from typing import Any

from .analysis import NO_TESTS, PRINTED, Findings, analyse, keep_tests, tested
from .ask import GaveUp, Model, Unusable, need, prompt
from .brief import Brief, describe
from .evidence import Evidence, describe_facts, describe_tables, differences, fill, known_numbers
from .figures import Picture, draw_all
from .output import COVER_NAME, FALSE, Objection, Report, look_at
from .pages import build_deck
from .sheets import changed_pages, in_words
from .story import Story
from .writing import as_json, merged, settle, story_task

WANTED = "Whoever asked for the report wants this changed: "      # how a remark begins that is no judgement but a wish
UNTOLD = "Somebody who read the page for the first time could not say in easy words "      # and one that says why a page is wrong though nothing on it is false
NOT_RETOLD, COULD_NOT = "(nobody did)", "could not say it"
PERSON = "The person who asked for the report read the plan of these pages and says: "
OLD_NUMBERS = "(Slides by their numbers from before pages were taken out, added or moved.)"


class Review:
    """The pages of one report on their way from the first draft to what goes out."""

    def __init__(self, model: Model, brief: Brief, findings: Findings, report: Report, record: Path) -> None:
        self.model, self.brief, self.findings, self.report, self.record = model, brief, findings, report, record
        self.data, self.words = describe(brief.sources), brief.words()
        self.counted = NO_TESTS                             # what somebody counted last of what the pages say
        self.counts: list[str] = []                         # and all that was counted of them, each with what it was about
        self.retold = NOT_RETOLD                            # what the pages last told somebody who read them for the first time
        self.stale: set[str] = set()                        # the pictures whose numbers were worked out anew and that nobody has drawn again yet
        self.anew = False                                   # whether the pages still stand on numbers from before that
        self.wanted: set[str] = set()                       # the pages a person wants changed in a finished report; while one is made, none is singled out
        self.because: dict[str, str] = {}                   # what was answered to that, and why another page had to change with them
        self.told = model.told                              # what the person who gets the report has to know about its pages

    # -- the steps

    def take_up(self, said: str, findings: Findings, story: Story) -> None:
        """The pages after the person read their plan and said what is to be otherwise. `findings` answer it and `story` stands on them."""
        self.words, self.report = self.brief.words(), replace(self.report, story=story)
        self._know(findings)
        self._edit([{"page": 1, "weight": "missing", "what": f"{PERSON}{said}", "instead": "what they ask for, on every page it is about"}], None)

    def draw(self) -> None:
        self.report = self._drawn(self.report, self.report.story, {})

    def check(self) -> None:
        """The drawn pages are held against the raw data. What is wrong is corrected once, and what became of it is looked at."""
        folder = self.record / "pages_1"
        pages = look_at(self.report, folder)
        self._count(folder, "", "the pages say")
        untold = self._retell(pages, folder, range(2, len(pages) + 1))
        try:
            faults = self._judge(pages)
        except GaveUp:
            self.told.append("No expert read the finished pages: no usable answer came")
            faults = []
        faults += untold
        self.model.say(f"  the expert finds {len(faults) or 'nothing'} wrong")
        self._put_right(faults, pages, folder)

    def change(self, wishes: dict[int, str]) -> None:
        """A finished report with these pages, by their number, changed as somebody wants them. Any other page changes only where it would be false beside them."""
        before, names, folder = self.report, self.report.names(), self.record / "pages_1"
        self._know(self.findings)                           # a number of the wish may stand on a page now
        self.wanted = {names[number - 1] for number in wishes}
        faults = [{"page": number, "weight": "missing", "what": f"{WANTED}{wish}", "instead": ""} for number, wish in wishes.items()]
        stay = [one for one in before.open if one.page not in self.wanted]
        faults += [{"page": names.index(one.page) + 1, "weight": one.weight, "what": one.says, "instead": "", "decides": one.decides} for one in before.open if one.page in self.wanted]       # the wish may be about these
        answers = self._put_right(faults, look_at(before, folder), folder, "".join(f"\n- {line} Done: nothing, for this page was not to change; the person is told of it already"
                                                                                   for line in replace(before, open=stay).still_open()))
        self.because.update({names[number - 1]: answers[place] for place, number in enumerate(wishes, start=1)})
        left = before.left if self.report.names() == names else [line if OLD_NUMBERS in line or "slide " not in line else f"{line} {OLD_NUMBERS}" for line in before.left]
        self.report = replace(self.report, open=[*self.report.open, *stay], left=list(dict.fromkeys([*self.report.left, *left])))

    # -- somebody counts and reads

    def _count(self, folder: Path, which: str, what: str) -> None:
        """Somebody takes the pages at their word and counts in the raw data. Where that does not run, the person is told that nobody counted `what`."""
        words = prompt("recount", question=self.brief.question, context=self.words["context"], data=self.data, pages=in_words(self.report), which=which)
        try:
            self.counted = tested(self.model, "recount", words, self.brief, folder / "count")
        except GaveUp:
            self.model.say("  the count of what the pages say does not run")
            self.counted = NO_TESTS
            self.told.append(f"Nobody counted again in the raw data what {what}: the tests that were to do it did not run")
        self.counts.append(f"What {what if which else 'the pages said before any correction'}:\n{self.counted.rpartition(PRINTED)[2]}")

    def _retell(self, pages: list[Path], folder: Path, numbers: Collection[int]) -> list[dict[str, Any]]:
        """Somebody who has nothing but the drawn pages says in easy words what the titles of those with these numbers say and what they found. One of which they cannot say it is wrong."""
        if not numbers:
            return []
        try:
            said = self.model.ask("retell", prompt("retell", audience=self.words["audience"], which=", ".join(map(str, numbers))), lambda answer: _retold(answer, numbers), _named(pages))
        except GaveUp:
            self.model.say("  nobody says in easy words what the pages found")
            self.retold = NOT_RETOLD
            self.told.append("Nobody who read the pages for the first time said in easy words what they found: no usable answer came")
            return []
        (folder / "retold.json").write_text(json.dumps(said, ensure_ascii=False, indent=1), encoding="utf-8")
        self.retold = "\n".join(f"page {one['page']}, its title: {one['title'] or COULD_NOT}\n  what it found: {one['found'] or COULD_NOT}" + (f"\n  unclear: {one['unclear']}" if one["unclear"] else "") for one in said)
        untold = [one for one in said if not (one["title"] and one["found"])]
        self.model.say(f"  a first reader can say in easy words what {len(said) - len(untold)} of {len(said)} pages found")
        return [{"page": one["page"], "weight": "wrong", "what": f"{UNTOLD}{'what its title says' if one['found'] else 'what it found'}. {one['unclear']}".strip(),
                 "instead": "the same in words that somebody understands who reads it for the first time", "decides": False, "calculation": False} for one in untold]

    def _judge(self, pages: list[Path]) -> list[dict[str, Any]]:
        findings, evidence = self.findings, self.findings.evidence
        words = prompt("expert", question=self.brief.question, audience=self.words["audience"], context=self.words["context"], data=self.data, findings=findings.in_words(),
                       facts=describe_facts(evidence), tables=describe_tables(evidence), code=findings.code, tests=findings.tested, counted=self.counted, retold=self.retold)
        return self.model.ask("expert", words, lambda answer: self._faults(answer, "faults"), _named(pages))

    def _still_wrong(self, before: Report, faults: list[dict[str, Any]], answers: dict[int, str], others: str, where: str = "pages_last") -> tuple[list[Objection], bool]:
        """What is wrong on the pages after they were corrected, by an expert who sees them and did not correct them, and whether one did look."""
        folder, names = self.record / where, self.report.names()
        pages, untold, self.retold = look_at(self.report, folder), [], NOT_RETOLD
        if changed := [names.index(name) + 1 for name in changed_pages(before, self.report)]:
            listed = ", ".join(map(str, changed))
            self._count(folder, f"Count only what page {listed} says, which has changed.\n", f"slide {listed} says after the last change")
            untold = self._retell(pages, folder, [number for number in changed if number > 1])
        places = {number: names.index(name) + 1 for number, name in enumerate(before.names(), start=1) if name in names}       # where a page stands now
        still = [{**fault, "page": places[fault["page"]]} for fault in faults if fault["what"].startswith(UNTOLD) and places.get(fault["page"], 0) not in (0, *changed)]       # nobody changed it
        words = prompt("last_look", question=self.brief.question, context=self.words["context"], answer=fill(self.report.story.answer, self.findings.evidence).text, data=self.data, facts=describe_facts(self.findings.evidence), code=self.findings.code,
                       tests=self.findings.tested.rpartition(PRINTED)[2], counted="\n\n".join(self.counts) or NO_TESTS, retold=self.retold,
                       earlier=_listed([{**fault, "page": places.get(fault["page"], "that is gone")} for fault in faults], answers) + others)
        try:
            found = self.model.ask("last_look", words, lambda answer: self._faults(answer, "open"), _named(pages))
        except GaveUp:
            self.told.append("No expert read the pages after the last change: no usable answer came")
            return [*self._open(before, faults, answers), *self._open(self.report, untold, {})], False
        (folder / "look.json").write_text(json.dumps(found, ensure_ascii=False, indent=1), encoding="utf-8")
        return [Objection(names[item["page"] - 1], item["weight"], item["what"], item["decides"], item["calculation"]) for item in [*found, *untold, *still]], True

    def _settle(self, found: list[Objection]) -> list[Objection]:
        """What the last look found wrong, or what the answer hangs on, tested in the raw data and corrected where they bear it out. The last look errs too, so without
        such a test nothing changes."""
        before, findings, names = self.report, self.findings, self.report.names()
        noted = [{"page": names.index(one.page) + 1, "weight": one.weight, "what": one.says, "instead": "", "decides": one.decides, "calculation": one.calculation} for one in found]
        faults = [one for one in noted if one["weight"] == "wrong" or one["decides"]]
        if not faults:
            return found
        folder = self.record / "doubted"
        pages = look_at(before, folder)
        if doubted := [one for one in faults if not one["what"].startswith(UNTOLD)]:         # what nobody could say in easy words is not false
            self.model.say(f"  {len(doubted)} statements that are still called wrong are tested in the raw data")
            self._count(folder, prompt("doubted", faults=_listed(doubted)), "the statements say that were still called wrong")
            if self.counted == NO_TESTS:
                return found
        try:
            self._work_out(faults)
            answers = self._edit(faults, pages)
        except GaveUp:
            self._know(findings, before)
            self.told.append("What was still wrong after the correction was not put right: no usable correction came")
            return found
        small = [one for one in noted if one not in faults]
        return self._still_wrong(before, [*faults, *small], {**answers, **{len(faults) + number: "nothing yet" for number in range(1, len(small) + 1)}}, "", "pages_settled")[0]

    def _faults(self, answer: dict[str, Any], key: str) -> list[dict[str, Any]]:
        said, count = need(answer, key, list), len(self.report.names())
        if not all(isinstance(item, dict) and item.get("weight") in FALSE and isinstance(item.get("what"), str) and 0 < _number(item.get("page")) <= count for item in said):
            raise Unusable(f"every entry of {key!r} needs its 'page', 1 to {count}, a 'weight', \"wrong\" or \"unsupported\", and 'what'")
        return [{"page": _number(item["page"]), "weight": item["weight"], "what": item["what"].strip(), "instead": str(item.get("instead") or "").strip(),
                 "decides": item.get("decides") is True, "calculation": item.get("calculation") is True} for item in said]

    @staticmethod
    def _open(report: Report, faults: list[dict[str, Any]], answers: dict[int, str]) -> list[Objection]:
        """These faults as nobody has settled them, each with what the editor answered. `report`: whose pages they number."""
        return [Objection(report.names()[fault["page"] - 1], fault["weight"], fault["what"] + (f" The editor's answer: {answers[number]}" if number in answers else ""), fault.get("decides", False))
                for number, fault in enumerate(faults, start=1)]

    # -- somebody changes them

    def _put_right(self, faults: list[dict[str, Any]], pages: list[Path], folder: Path, others: str = "") -> dict[int, str]:
        """The pages without these faults, and what the editor answered to each, by its number. `others`: what is open on pages that were not to change, for whoever looks last."""
        before, findings, answers, open_ = self.report, self.findings, {}, []
        (folder / "faults.json").write_text(json.dumps(faults, ensure_ascii=False, indent=1), encoding="utf-8")
        if faults:
            try:
                self._work_out(faults)
                answers = self._edit(faults, pages)
                open_, looked = self._still_wrong(before, faults, answers, others)
                if looked and not self.wanted:                       # a person who wants a page changed asked for that and for nothing after it
                    open_ = self._settle(open_)
            except GaveUp as error:
                if self.wanted:                             # pages of before would pass for the answer to what somebody said
                    raise
                self._know(findings, before)
                self.model.say(f"  what is wrong on the pages could not be put right ({' '.join(error.problem.split())[:300]})")
                self.told.append("What an expert found wrong on the finished pages was not put right: no usable correction came, and the pages are as they were read")
                open_ = self._open(before, faults, {})
        self.report = replace(self.report, open=open_, left=list(dict.fromkeys(self.told)))
        return answers

    def _work_out(self, faults: list[dict[str, Any]]) -> None:
        """What is wrong with the numbers themselves, or is missing among them, goes back to whoever worked them out: an editor can only write around it."""
        asked = [fault for fault in faults if fault.get("calculation")]
        if not asked or self.wanted:                        # who wants a page of a finished report changed has its answer already
            return
        self.model.say(f"  {len(asked)} of them lie in the calculation, which is done anew")
        try:
            better = analyse(self.model, self.brief, self.record, (self.findings, prompt("needed", faults=_listed(asked), counted=self.counted.rpartition(PRINTED)[2])))
        except GaveUp:
            self._know(self.findings, self.report)
            self.told.append("What was found wrong with the calculation could not be worked out anew: no usable answer came")
            return
        self.anew = better.code != self.findings.code
        changed = _changed(self.findings.evidence, better.evidence)
        self.stale = {name for name, picture in self.report.pictures.items() if changed & {*picture.used.get("facts", []), *picture.used.get("tables", [])}}
        self._know(better)
        became = "was done anew for this: its answer, facts and tables are those above" if self.anew else "was tested for this and stays as it is"
        for fault in asked:
            fault["instead"] = f"{fault['instead']} The calculation {became}.".strip()

    def _edit(self, faults: list[dict[str, Any]], pages: list[Path] | None) -> dict[int, str]:
        """What is wrong is corrected or taken off, by somebody who knows what the writer of the pages knew. Without `pages` nothing is drawn yet."""
        before, task = self.report, story_task(self.brief, self.findings)
        words = prompt("editor", before=task, ids=", ".join(page.id for page in before.story.pages), story=as_json(before.story), faults=_listed(faults),
                       counted=self.counted.rpartition(PRINTED)[2], only=self._only_these())
        answers, after, redraw = self.model.ask("editor", words, lambda answer: self._changes(answer, len(faults), drawn=pages is not None), _named(pages or []))
        after = settle(self.model, after, self.brief, self.findings, task, None if self.anew else before.story)         # with other numbers a page may be wrong that nobody touched
        after = _back(after, before.story, self._unasked(after))        # who made it fit may have changed another page
        if after != before.story or redraw or self.stale:
            self.model.say(f"  the editor changes {sum(page not in before.story.pages for page in after.pages) + (after.cover() != before.story.cover())} pages")
            self.report = self._drawn(before, after, redraw) if pages is not None else replace(before, story=after)
        self.anew = False
        return answers

    def _changes(self, answer: dict[str, Any], asked: int, *, drawn: bool) -> tuple[dict[int, str], Story, dict[str, str]]:
        """What the editor answers to each remark, the pages, and the pictures to draw again with what has to change in them."""
        story, said = self.report.story, need(answer, "decisions", list)
        answers = {_number(item.get("remark")): item["change"].strip() for item in said if isinstance(item, dict) and isinstance(item.get("change"), str) and item["change"].strip()}
        if silent := [str(number) for number in range(1, asked + 1) if number not in answers]:
            raise Unusable(f"'decisions' needs an entry for remark {', '.join(silent)}, with its number under 'remark' and under 'change' what you do about it, or why nothing")
        after, redraw = merged(story, answer), _to_redraw(answer) if drawn else {}
        there = {picture.name: page.id for page, picture in after.pictures()}
        if unknown := sorted(set(redraw) - set(there)):
            raise Unusable(f"there is no picture {', '.join(unknown)} (pictures: {', '.join(sorted(there))})")
        if self.wanted:
            if any(one.color != other.color for one in story.look for other in after.look if one.name == other.name):
                raise Unusable("A color of `look` is on other pages too: it stays")
            if gone := {page.id for page in story.pages} - {page.id for page in after.pages} - self.wanted:
                raise Unusable(f"{', '.join(sorted(gone))}: nobody asked for this page to go")
            also = need(answer, "also", list, optional=True) or []
            self.because = {str(item.get("page")): str(item.get("why") or "").strip() for item in also if isinstance(item, dict) and item.get("page") not in self.wanted}
            redraw = {name: what for name, what in redraw.items() if there[name] in self.wanted or self.because.get(there[name])}
        return answers, _back(after, story, self._unasked(after)), redraw

    def _only_these(self) -> str:
        """Which pages a person wants changed, for the editor of a finished report."""
        return prompt("only_these", pages=", ".join(str(number) for number, name in enumerate(self.report.names(), start=1) if name in self.wanted)) if self.wanted else ""

    def _unasked(self, after: Story) -> list[str]:
        """The pages that somebody changed though nobody wanted that, and without a reason: they stay as they were."""
        if not self.wanted:
            return []
        old, new = ({COVER_NAME: story.cover(), **{page.id: page for page in story.pages}} for story in (self.report.story, after))
        return [name for name in old if name not in self.wanted and not self.because.get(name) and new.get(name, old[name]) != old[name]]

    def _know(self, findings: Findings, report: Report | None = None) -> None:
        """These findings hold from now on. `report`: the one that was made from them, where a better one did not come about."""
        self.findings = findings
        if report:
            self.report, self.stale, self.anew = report, set(), False
            if PRINTED in findings.tested:                  # those of the calculation that is thrown away lie there now
                code, _, printed = findings.tested.rpartition(PRINTED)
                keep_tests(self.record / "tests", code, printed)
            return
        self.report = replace(self.report, evidence=findings.evidence, analysis=findings.code,
                              known=known_numbers(self.brief.question, self.brief.context, self.brief.sources, findings.evidence))

    def _drawn(self, before: Report, after: Story, redraw: dict[str, str]) -> Report:
        """The report with these pages. Drawn again is what is new, was objected to, has to show something else now, or has another size."""
        evidence, sizes = self.findings.evidence, build_deck(after, self.findings.evidence, self.brief.language)[1]
        blocks = {block.name: block for _, block in before.story.pictures() if block.name in before.pictures}
        # A color must mean the same thing in every picture. A new thing, or other words for how one is drawn, changes none that was drawn already.
        colors = {entity.name: entity.color for entity in before.story.look}
        looks = "; ".join(f"{entity.name}: {entity.color}. {entity.drawn_as}" for entity in after.look if colors.get(entity.name, entity.color) != entity.color)
        wanted = {}
        for _page, block in after.pictures():
            if (name := block.name) not in blocks:
                wanted[name] = ""
                continue
            why = [redraw.get(name), "Its numbers were worked out anew" if name in self.stale else "", looks and f"The report now shows these things so, in every picture that has them: {looks}",
                   _drawing(block) != _drawing(blocks[name]) and f"It shows something else now: {block.shows} Form: {block.form}"]
            if any(why) or sizes[name] != tuple(before.pictures[name].size):
                wanted[name] = "; ".join(filter(None, why))
        if before.pictures and wanted:
            self.model.say(f"  {len(wanted)} pictures are drawn again")
        drawn = draw_all(self.model, self.brief, after, evidence, sizes, self.record / "pictures", wanted, before.pictures)
        self.told += [f"The picture {name} was to be another one, and that could not be drawn: the old one stays" for name, picture in drawn.items() if picture.old]
        self.stale = set()
        return replace(before, story=_as_drawn(after, drawn, blocks), pictures={name: drawn.get(name) or before.pictures[name] for name in sizes})


def _changed(before: Evidence, now: Evidence) -> set[str]:
    """The facts and tables of before that are gone or not what they were."""
    def one(evidence: Evidence, name: str) -> Evidence:
        return Evidence({name: evidence.facts[name]} if name in evidence.facts else {}, {name: evidence.tables[name]} if name in evidence.tables else {})
    return {name for name in {*before.facts, *before.tables} if differences(one(before, name), one(now, name))}


def _back(story: Story, before: Story, names: Collection[str]) -> Story:
    """The story with these pages as they were before; COVER_NAME stands for its cover."""
    old = {page.id: page for page in before.pages}
    cover = {key: getattr(before, key) for key in ("title", "answer")} if COVER_NAME in names else {}
    return story.model_copy(update={**cover, "pages": [old[page.id] if page.id in names else page for page in story.pages]})


def _as_drawn(story: Story, drawn: dict[str, Picture], before: dict[str, Any]) -> Story:
    """The story with the forms that whoever drew the pictures took in the place of the planned ones: the workbook would name a chart that is not on the page.
    `before`: the pictures as the pages had them until now, for one that is still the old one."""
    story = story.model_copy(deep=True)
    for _page, block in story.pictures():
        picture = drawn.get(block.name)
        if picture and picture.old:
            block.form, block.shows, block.tables = (getattr(before[block.name], name) for name in ("form", "shows", "tables"))
        if picture and picture.form:
            block.form, block.shows, block.tables = picture.form, picture.shows, picture.used.get("tables") or block.tables
    return story


def _drawing(block: Any) -> tuple:
    return block.form, block.shows, tuple(block.tables), tuple(block.facts)


def _named(pages: list[Path]) -> list[tuple[str, Path]]:
    return [(f"page {place}", path) for place, path in enumerate(pages, start=1)]


def _listed(faults: list[dict[str, Any]], answers: dict[int, str] | None = None) -> str:
    return "\n".join(f"{number}. page {fault['page']}, {fault['weight']}: {fault['what']}" + (f" Instead: {fault['instead']}" if fault["instead"] else "")
                     + (f"\n   Done: {answers[number]}" if answers else "") for number, fault in enumerate(faults, start=1))


def _retold(answer: dict[str, Any], numbers: Collection[int]) -> list[dict[str, Any]]:
    """What a first reader says of each of these pages and of its title, and what was unclear to them."""
    given = {_number(one.get("page")): one for one in need(answer, "pages", list) if isinstance(one, dict)}
    said = [{"page": number, **{key: str(given.get(number, {}).get(key) or "").strip() for key in ("title", "found", "unclear")}} for number in numbers]
    if silent := [str(one["page"]) for one in said if not (one["unclear"] or one["title"] and one["found"])]:
        raise Unusable(f"'pages' needs an entry for page {', '.join(silent)} with 'title' and 'found', and where one of them is null, why, under 'unclear'")
    return said


def _number(value: Any) -> int:
    """The number of a remark or a page, also where it was written as a text; 0 when there is none."""
    text = "" if isinstance(value, bool) else str(value).strip()
    return int(text) if text.isdecimal() else 0


def _to_redraw(answer: dict[str, Any]) -> dict[str, str]:
    """The pictures that are to be drawn again, each with what has to change. An empty entry asks for nothing."""
    redraw = answer.get("redraw") or {}
    if not isinstance(redraw, dict) or not all(isinstance(value, str) for value in redraw.values()):
        raise Unusable("'redraw' maps picture names to what has to change")
    return {name: what for name, what in redraw.items() if what.strip()}
