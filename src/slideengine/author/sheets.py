"""What stands on the pages of a report, for whoever has to compare them.

An answer of the model says what it changes, not what gets lost by it. So the engine looks: what a reader sees of every page, what was objected to
and is not settled yet, and what is no longer there.
"""

from __future__ import annotations

import re
from collections.abc import Collection
from dataclasses import dataclass
from typing import Any

from .evidence import Evidence, fill
from .output import Report
from .story import BulletsBlock, NumberBlock, PictureBlock, TableBlock, TextBlock, bare, seen_texts

COVER_NAME = "cover"


@dataclass(frozen=True)
class Sheet:
    """A page as its reader sees it: its words with the numbers in them, how they are arranged, and its pictures."""

    texts: tuple[str, ...]
    arranged: str = ""
    planned: tuple[str, ...] = ()               # what its pictures are to be
    drawn: tuple[str, ...] | None = ()          # what they are, by their code, and the colors of its large numbers; None before they are drawn
    labels: tuple[str, ...] = ()                # the words in them

    def same(self, other: Sheet) -> bool:
        """Whether a reader would see the same. Before anything is drawn a picture is what it is to be."""
        pictures = self.planned == other.planned if None in (self.drawn, other.drawn) else (self.drawn, self.labels) == (other.drawn, other.labels)
        return (self.texts, self.arranged) == (other.texts, other.arranged) and pictures

    def numbers(self) -> list[str]:
        return sorted(re.findall(r"\d[\d.,]*", " ".join((*self.texts, *self.labels))))


def sheets(report: Report) -> dict[str, Sheet]:
    """Every page by its name, the cover first."""
    story, evidence, colors = report.story, report.evidence, {entity.name: entity.color for entity in report.story.look}

    def filled(texts: Collection[str]) -> tuple[str, ...]:
        return tuple(fill(text, evidence).text for text in texts)
    found = {COVER_NAME: Sheet(filled([story.title, story.answer]))}
    for page in story.pages:
        pictures = [report.pictures.get(block.name) for block in page.pictures()]
        painted = [colors.get(block.of or "", "") for block in page.blocks() if isinstance(block, NumberBlock)]
        drawn = None if None in pictures else (*(picture.code for picture in pictures if picture), *painted)
        labels = tuple(line for picture in pictures if picture for line in picture.words.splitlines())
        found[page.id] = Sheet(filled(seen_texts(page)), page.seen(), filled([block.form for block in page.pictures()]), drawn, labels)
    return found


def changed_pages(before: Report, after: Report) -> list[str]:
    """The pages on which a reader sees something else than on any page before."""
    old = list(sheets(before).values())
    return [name for name, sheet in sheets(after).items() if not any(sheet.same(one) for one in old)]


@dataclass(frozen=True)
class Claim:
    """Something that was objected to. It is open until an expert who has the pages before them says that it is settled, and again when its page changes
    after that: whoever changes a page has answered it, and may have answered it badly. In D024 a claim was forgotten with any change of its page, and
    of 75 that were answered by an edit 70 had their page changed."""

    page: str                                   # its name: the cover's, or the id of a page
    problem: dict[str, Any]                     # page, weight, what
    answer: str = ""                            # what an editor did about it, or why nothing
    settled: bool = False
    why: str = ""                               # what the last expert said who ruled on it


def taken_off(before: Report, after: Report) -> list[str]:
    """Statements and labels that stood on a page before a change and stand on none now. Who changes a page tells what is new on it, seldom
    what went, and a word that kept a number from being misread is easily among it."""
    now = " | ".join(bare(text) for sheet in sheets(after).values() for text in (*sheet.texts, *sheet.labels))
    lines = []
    for number, sheet in enumerate(sheets(before).values(), start=1):
        parts = [part for text in (*sheet.texts, *sheet.labels) for part in re.split(r"(?<=[.!?;:])\s+|\n", text)]
        gone = [part for part in dict.fromkeys(parts) if bare(part).strip() and bare(part) not in now]
        lines += [f"page {number}: " + "; ".join(repr(part) for part in gone)] if gone else []
    return lines


def in_words(report: Report) -> str:
    """The pages as somebody would read them out who cannot show the pictures. The notes are left out: the reader does not see them."""
    story, evidence = report.story, report.evidence

    def said(text: str) -> str:
        return " ".join(fill(text, evidence).text.split())
    parts = [f"[page 1] the cover\n  {said(story.title)}\n  {said(story.answer)}"]
    for number, page in enumerate(story.pages, start=2):
        lines = [f"[page {number}] {said(page.title)}"]
        for block in page.blocks():
            if isinstance(block, PictureBlock):
                drawn = report.pictures.get(block.name)
                lines.append(f"picture, {f'with the words: {_joined(drawn.words)}' if drawn else f'to be drawn so: {said(block.form)}'} It shows: {said(block.shows)}")
            elif isinstance(block, NumberBlock):
                lines.append(f"{said(block.value)} {said(block.label)}")
            elif isinstance(block, TableBlock):
                lines += [*([said(block.heading)] if block.heading else []), _rows(block, evidence)]
            elif isinstance(block, (TextBlock, BulletsBlock)):
                lines += [said(text) for text in [block.heading, *([block.text] if isinstance(block, TextBlock) else block.items)] if text]
        parts.append("\n  ".join(lines + ([f"source: {said(page.source)}"] if page.source.strip() else [])))
    return "\n\n".join(parts)


def _joined(words: str) -> str:
    return "; ".join(repr(line) for line in words.splitlines() if line.strip())


def _rows(block: TableBlock, evidence: Evidence) -> str:
    frame = evidence.tables[block.table].frame[[column.column for column in block.columns]].head(block.rows)
    frame.columns = [" ".join(filter(None, [column.title, column.unit])) for column in block.columns]
    return "table:\n    " + "\n    ".join(frame.to_csv(index=False, float_format="%.6g").splitlines())
