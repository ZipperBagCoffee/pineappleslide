"""Lays the pages of a report side by side: whom and what each number counts, over which time and by which rule.

A page can be right for itself and still not go with another one. In the reports of D025 one page counted the day the pump handle came off as a
day after it and another as a day before; a rate that decided held records of another kind; and what one had to assume for a number stood
in the notes alone. Who counts page by page in the raw data does not meet any of this (D025_T004). So somebody who knows the code writes
down for every page what is counted there, compares these entries, and counts again on the other basis what does not go together. What they
find is ruled on like any other objection (review.py): the expert says whether a reader is misled, and the editor answers.

Left to choose what to count again, they saw that one page went by the straight line and the page before it also by the way along the streets, called
it something the page does not say, and counted nothing. The page said which line it went by, the expert was content, and by the other way its picture
showed the opposite (cholera, D028). So whatever the report counts in more than one way is listed (`ways`), and every page that goes by one of them alone
is counted by the other.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .analysis import Findings, keep_tests, run_tests
from .ask import Doubtful, Model, Unusable, need, prompt
from .brief import Brief, describe
from .evidence import describe_facts
from .output import Report
from .sheets import page_words
from .story import TableBlock, says

KINDS = ("differs", "mixed", "unsaid")          # two pages on two bases, records of another kind, an assumption no reader finds
ENTRY = ("says", "in", "out", "when", "how")    # what is written down for a number


@dataclass(frozen=True)
class Bases:
    """What every page counts, and where that does not go together."""

    pages: list[dict[str, Any]]
    findings: list[dict[str, Any]]
    printed: str = ""
    ways: list[dict[str, Any]] = field(default_factory=list)        # what is counted in more than one way, and which pages go by which
    unread: bool = False                                            # nobody could read all of that, whatever they were asked

    def problems(self) -> list[tuple[dict[str, Any], list[int]]]:
        """What does not go together as objections, each with the pages it is about. A finding is one to the last of its pages, for there a reader meets the
        difference. What came out for a page by the other way is one too, whatever it is: whether the page holds by both is for the expert to say. Where nothing came
        out there is nothing to rule on: it is told as not counted."""
        found = [({"page": max(item["pages"]), "weight": "unsupported", "what": f"Side by side, finding {number}{_places(item['pages'])}: {item['what']} {item['misleads']}".strip()}, item["pages"])
                 for number, item in enumerate(self.findings, start=1)]
        uncounted = self.uncounted()
        return found + [({"page": page, "weight": "unsupported", "what": f"Counted another way, page {page}, {self.ways[number - 1]['what']}: {_line(self.printed, number, page)}"}, [page])
                        for number, page in _one_way_only(self.ways) if (number, page) not in uncounted]

    def uncounted(self) -> list[tuple[int, int]]:
        """The entries of `ways` by their number, with the pages for which no number was printed by the way they do not go by: that it cannot be counted is no count."""
        return [(number, page) for number, page in _one_way_only(self.ways) if not re.search(r"\d", _line(self.printed, number, page))]

    def in_words(self) -> str:
        rows = "\n".join(f"[page {row['page']}] {row['says']}: in: {row['in']}; out: {row['out']}; when: {row['when']}; how: {row['how']}" for row in self.pages)
        none = "" if self.problems() or self.uncounted() else "\nNothing was found that does not go together."
        return f"{rows}\n\nWHAT THE NUMBERS ARE MADE OF, and what does not go together, counted again on the other basis\n{self.printed}{none}"


def lay_side_by_side(model: Model, report: Report, brief: Brief, findings: Findings, notes: str, earlier: str, folder: Path) -> Bases:
    """What the numbers of the pages count, and what does not go together, with both counts. All of it stays in the record."""
    pages = page_words(report)
    words = prompt("bases", question=brief.question, context=brief.words()["context"], data=describe(brief.sources), pages="\n\n".join(pages), notes=notes,
                   facts=describe_facts(findings.evidence), code=findings.code, earlier=earlier)
    code, laid = model.ask("bases", words, lambda answer: _read(answer, pages, _with_numbers(report), brief))
    keep_tests(folder / "bases", code, laid.printed)
    (folder / "bases.json").write_text(json.dumps({"pages": laid.pages, "ways": laid.ways, "findings": laid.findings}, ensure_ascii=False, indent=1), encoding="utf-8")
    return laid


def _with_numbers(report: Report) -> list[int]:
    """The pages that show a number, a table or a chart."""
    story = report.story
    pages = [(1, story.title + story.answer, [])] + [(number, page.seen(), page.pictures()) for number, page in enumerate(story.pages, start=2)]

    def counts(table: TableBlock) -> bool:
        shown = report.evidence.tables[table.table].frame[[column.column for column in table.columns]].head(table.rows)
        return bool(shown.map(lambda value: re.search(r"\d", str(value)) is not None).to_numpy().any())
    tables = {number for number, page in enumerate(story.pages, start=2) if any(isinstance(block, TableBlock) and counts(block) for block in page.blocks())}
    return [number for number, text, pictures in pages if number in tables or "{" in text.replace('{"', "") or any(picture.facts or picture.tables for picture in pictures)]


def _read(answer: dict[str, Any], pages: list[str], wanted: list[int], brief: Brief) -> tuple[str, Bases]:
    rows, found, listed = need(answer, "pages", list), need(answer, "findings", list), answer.get("ways")
    if not all(isinstance(row, dict) and _page(row.get("page"), pages) and all(isinstance(row.get(key), str) and row[key].strip() for key in ENTRY) for row in rows):
        raise Unusable(f"every entry of 'pages' needs its 'page', 1 to {len(pages)}, and as texts {', '.join(ENTRY)}; write \"none\" where nothing is left out")
    if missing := [str(number) for number in wanted if number not in [row["page"] for row in rows]]:
        raise Unusable(f"'pages' needs an entry for page {', '.join(missing)} too: each of them shows a number or a chart")
    for item in found:
        if not (isinstance(item, dict) and item.get("kind") in KINDS and isinstance(item.get("what"), str) and item["what"].strip() and isinstance(item.get("misleads"), str)
                and isinstance(item.get("pages"), list) and item["pages"] and all(_page(page, pages) for page in item["pages"])):
            raise Unusable(f"every finding needs its 'kind' ({', '.join(KINDS)}), the numbers of its 'pages', 'what' and 'misleads'")
    ways = [{"what": item["what"].strip(), "by": [{key: each[key] for key in ("way", "pages")} for each in item["by"]]} if _is_way(item, pages) else {"what": "", "by": []}
            for item in listed] if isinstance(listed, list) else []         # an entry nobody can read keeps its place: the code prints by the number of the others
    unread = not isinstance(listed, list) or not all(item["by"] for item in ways)
    code, printed = run_tests(answer, brief)
    laid = code, Bases([{key: row[key] for key in ("page", *ENTRY)} for row in rows], [{key: item[key] for key in ("kind", "pages", "what", "misleads")} for item in found], printed, ways, unread)
    if unread:                                              # what else it says is right, and stays when no better answer comes
        raise Unusable("'ways' must be a list, [] where the report counts nothing in more than one way. Every entry needs 'what' is counted in more than one way, and under 'by' "
                       "each 'way' with the numbers of the 'pages' that go by it, [] where none does", laid)
    if uncounted := laid[1].uncounted():
        raise Unusable("By 'ways' these pages go by one way only, and your code prints no line for them that begins so and gives a number:\n" + "\n".join(f"- other way {number}, page {page}" for number, page in uncounted)
                       + f"\nCount them by the other way and print it. Your code printed:\n{printed}", laid)
    if nowhere := [f"- page {row['page']}: {row['says']!r}" for row in rows if not says([pages[row["page"] - 1]], row["says"])]:
        raise Doubtful("These words do not stand on their page as you give them:\n" + "\n".join(nowhere) + "\nIn 'says' give a few words of the page, letter by letter, with the number "
                       "in them, and write down what the code counts for exactly this number", laid)
    return laid


def _is_way(item: Any, pages: list[str]) -> bool:
    """Something that is counted in more than one way, with the pages that go by each."""
    return (isinstance(item, dict) and isinstance(item.get("what"), str) and bool(item["what"].strip()) and isinstance(by := item.get("by"), list) and len(by) > 1
            and all(isinstance(each, dict) and isinstance(each.get("way"), str) and isinstance(each.get("pages"), list) and all(_page(page, pages) for page in each["pages"]) for each in by))


def _one_way_only(ways: list[dict[str, Any]]) -> list[tuple[int, int]]:
    """The entries by their number, each with the pages that go by one of its ways and not by all."""
    return [(number, page) for number, item in enumerate(ways, start=1) for page in sorted({page for each in item["by"] for page in each["pages"]})
            if not all(page in each["pages"] for each in item["by"])]


def _line(printed: str, number: int, page: int) -> str:
    """What was printed for a page by another way. A sign before a number is its own and no mark after the page: "page 2 -17%" was read as 17%. Right after the page
    it is one: "page 2-17%"."""
    found = re.search(rf"(?im)^[^\w\n]*other way {number}, page {page}\b(?:[:.,–—-]|[^\S\n]+(?::|[.,–—-](?!\S)))?[^\S\n]*(.*)$", printed)
    return found[1].strip() if found else ""


def _page(value: Any, pages: list[str]) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and 1 <= value <= len(pages)


def _places(pages: list[int]) -> str:
    return f", pages {' and '.join(map(str, sorted(set(pages))))}" if len(set(pages)) > 1 else ""

