"""Lays the pages of a report side by side: whom and what each number counts, over which time and by which rule.

A page can be right for itself and still not go with another one. In the reports of D025 one page counted the day the pump handle came off as a
day after it and another as a day before; a rate that decided held records of another kind; and what one had to assume for a number stood
in the notes alone. Who counts page by page in the raw data does not meet any of this (D025_T004). So somebody who knows the code writes
down for every page what is counted there, compares these entries, and counts again on the other basis what does not go together. What they
find is ruled on like any other objection (review.py): the expert says whether a reader is misled, and the editor answers.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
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

    def problems(self) -> list[dict[str, Any]]:
        """The findings as objections: to the last of the pages they are about, for there a reader meets the difference."""
        return [{"page": max(item["pages"]), "weight": "unsupported", "what": f"Side by side, finding {number}{_places(item['pages'])}: {item['what']} {item['misleads']}".strip()}
                for number, item in enumerate(self.findings, start=1)]

    def in_words(self) -> str:
        rows = "\n".join(f"[page {row['page']}] {row['says']}: in: {row['in']}; out: {row['out']}; when: {row['when']}; how: {row['how']}" for row in self.pages)
        none = "" if self.findings else "\nNothing was found that does not go together."
        return f"{rows}\n\nWHAT THE NUMBERS ARE MADE OF, and what does not go together, counted again on the other basis\n{self.printed}{none}"


def lay_side_by_side(model: Model, report: Report, brief: Brief, findings: Findings, notes: str, earlier: str, folder: Path) -> Bases:
    """What the numbers of the pages count, and what does not go together, with both counts. All of it stays in the record."""
    pages = page_words(report)
    words = prompt("bases", question=brief.question, context=brief.words()["context"], data=describe(brief.sources), pages="\n\n".join(pages), notes=notes,
                   facts=describe_facts(findings.evidence), code=findings.code, earlier=earlier)
    code, laid = model.ask("bases", words, lambda answer: _read(answer, pages, _with_numbers(report), brief))
    keep_tests(folder / "bases", code, laid.printed)
    (folder / "bases.json").write_text(json.dumps({"pages": laid.pages, "findings": laid.findings}, ensure_ascii=False, indent=1), encoding="utf-8")
    return laid


def _with_numbers(report: Report) -> list[int]:
    """The pages that show a number, a table or a chart."""
    story = report.story
    pages = [(1, story.title + story.answer, [])] + [(number, page.seen(), page.pictures()) for number, page in enumerate(story.pages, start=2)]
    tables = {number for number, page in enumerate(story.pages, start=2) if any(isinstance(block, TableBlock) for block in page.blocks())}
    return [number for number, text, pictures in pages if number in tables or "{" in text.replace('{"', "") or any(picture.facts or picture.tables for picture in pictures)]


def _read(answer: dict[str, Any], pages: list[str], wanted: list[int], brief: Brief) -> tuple[str, Bases]:
    rows, found = need(answer, "pages", list), need(answer, "findings", list)
    if not all(isinstance(row, dict) and _page(row.get("page"), pages) and all(isinstance(row.get(key), str) and row[key].strip() for key in ENTRY) for row in rows):
        raise Unusable(f"every entry of 'pages' needs its 'page', 1 to {len(pages)}, and as texts {', '.join(ENTRY)}; write \"none\" where nothing is left out")
    if missing := [str(number) for number in wanted if number not in [row["page"] for row in rows]]:
        raise Unusable(f"'pages' needs an entry for page {', '.join(missing)} too: each of them shows a number or a chart")
    for item in found:
        if not (isinstance(item, dict) and item.get("kind") in KINDS and isinstance(item.get("what"), str) and item["what"].strip() and isinstance(item.get("misleads"), str)
                and isinstance(item.get("pages"), list) and item["pages"] and all(_page(page, pages) for page in item["pages"])):
            raise Unusable(f"every finding needs its 'kind' ({', '.join(KINDS)}), the numbers of its 'pages', 'what' and 'misleads'")
    code, printed = run_tests(answer, brief)
    laid = code, Bases([{key: row[key] for key in ("page", *ENTRY)} for row in rows], [{key: item[key] for key in ("kind", "pages", "what", "misleads")} for item in found], printed)
    if nowhere := [f"- page {row['page']}: {row['says']!r}" for row in rows if not says([pages[row["page"] - 1]], row["says"])]:
        raise Doubtful("These words do not stand on their page as you give them:\n" + "\n".join(nowhere) + "\nIn 'says' give a few words of the page, letter by letter, with the number "
                       "in them, and write down what the code counts for exactly this number", laid)
    return laid


def _page(value: Any, pages: list[str]) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and 1 <= value <= len(pages)


def _places(pages: list[int]) -> str:
    return f", pages {' and '.join(map(str, sorted(set(pages))))}" if len(set(pages)) > 1 else ""

