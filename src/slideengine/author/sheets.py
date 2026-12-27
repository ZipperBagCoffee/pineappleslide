"""What stands on the pages of a report, for whoever has to compare them.

An answer of the model says what it changes, not what gets lost by it. So the engine looks: what a reader sees of every page, what was objected to
and is not settled yet, and what is no longer there.
"""

from __future__ import annotations

import re
from collections.abc import Collection
from dataclasses import dataclass, replace
from typing import Any

import pandas as pd

from .evidence import Evidence, fill
from .output import COVER_NAME, Report
from .pages import cells_of
from .story import BulletsBlock, NumberBlock, PictureBlock, TableBlock, TextBlock, bare, seen_texts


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
        tables = ["\n".join(_rows(block, evidence)) for block in page.blocks() if isinstance(block, TableBlock) and block.table]        # a reader sees their cells too, not only the titles
        found[page.id] = Sheet((*filled(seen_texts(page)), *tables), page.seen(), filled([block.form for block in page.pictures()]), drawn, labels)
    return found


def changed_pages(before: Report, after: Report) -> list[str]:
    """The pages on which a reader sees something else than on any page before."""
    old = list(sheets(before).values())
    return [name for name, sheet in sheets(after).items() if not any(sheet.same(one) for one in old)]


@dataclass(frozen=True)
class Claim:
    """Something that was objected to. It is open until an expert who has the pages before them says that it is settled, and again when its page changes
    after that, or one on which it stood in between: whoever changes a page has answered it, and may have answered it badly. In one report a claim was
    forgotten with any change of its page, and of 75 that were answered by an edit 70 had their page changed."""

    page: str                                   # its name: the cover's, or the id of a page
    problem: dict[str, Any]                     # page, weight, what
    answer: str = ""                            # what an editor did about it, or why nothing
    settled: bool = False
    why: str = ""                               # what the last expert said who ruled on it
    moved: tuple[str, ...] = ()                 # the pages it is about or has stood on, and the one on which it was put right
    again: bool = False                         # it was settled, one of these has changed since, and nobody has ruled on it after that
    late: bool = False                          # it was named after the last edit: no editor has seen it

    def ruled(self, settled: bool, why: str, page: str) -> Claim:
        """The claim after somebody ruled on it who names this page."""
        return replace(self, page=self.page if settled else page, settled=settled, why=why, moved=tuple(dict.fromkeys([*self.moved, self.page, page])), again=False)

    def after(self, renamed: dict[str, str], touched: Collection[str]) -> Claim:
        """The claim after an edit: under the new names of its pages, and open again when one of them was touched."""
        here, there = renamed.get(self.page, self.page), tuple(renamed.get(name, name) for name in self.moved)
        back = self.settled and not {here, *there}.isdisjoint(touched)
        return replace(self, page=here, moved=there, settled=self.settled and not back, again=self.again or back)


def new_names(before: Report, after: Report) -> dict[str, str]:
    """The pages that have another name now, by their old one. Such a page reads the same; or it is a new one under the old title or with most of the old words, for an
    edit changes a page together with its name."""
    old, new, names = sheets(before), sheets(after), {}
    for name in [name for name in old if name not in new]:
        words = set(old[name].texts)
        fresh = {other: len(words & set(sheet.texts)) + len(words) * (sheet.texts[0] == old[name].texts[0]) for other, sheet in new.items() if other not in old}
        same = next((other for other, sheet in new.items() if sheet.same(old[name])), max(fresh, key=fresh.get, default=None))
        if same is not None and (same not in fresh or 2 * fresh[same] >= len(words)):
            names[name] = same
    return names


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
    return "\n\n".join(page_words(report))


def page_words(report: Report) -> list[str]:
    """Every page in words, the cover first."""
    story, evidence = report.story, report.evidence

    def said(text: str) -> str:
        return " ".join(fill(text, evidence).text.split())
    parts = [f"[page 1] the cover\n  {said(story.title)}\n  {said(story.answer)}"]
    for number, page in enumerate(story.pages, start=2):
        lines = [f"[page {number}] {said(page.title)}", f"above the title: {said(page.kicker)}"]
        for block in page.blocks():
            if isinstance(block, PictureBlock):
                drawn = report.pictures.get(block.name)
                lines.append(f"picture, {f'with the words: {_joined(drawn.words)}' if drawn else f'to be drawn so: {said(block.form)}'} It shows: {said(block.shows)}")
            elif isinstance(block, NumberBlock):
                lines.append(f"{said(block.value)} {said(block.label)}")
            elif isinstance(block, TableBlock):
                lines += [*([said(block.heading)] if block.heading else []), "\n    ".join(["table:", *_rows(block, evidence)])]
            elif isinstance(block, (TextBlock, BulletsBlock)):
                lines += [said(text) for text in [block.heading, *([block.text] if isinstance(block, TextBlock) else block.items)] if text]
        parts.append("\n  ".join(lines + ([f"source: {said(page.source)}"] if page.source.strip() else [])))
    return parts


def _joined(words: str) -> str:
    return "; ".join(repr(line) for line in words.splitlines() if line.strip())


def _rows(block: TableBlock, evidence: Evidence) -> list[str]:
    """The lines of a table with its values as the page writes them, only the unit stands in the title: who compares the pages must not see 12.49 where a reader sees 12%."""
    shown = pd.DataFrame(dict(enumerate([[text if block.table else fill(text, evidence).text for text in texts] for texts in cells_of(block, evidence, units=False)])))
    titles = [" ".join(filter(None, [fill(column.title, evidence).text, column.unit])) for column in block.columns]
    return shown.to_csv(index=False, header=titles).splitlines()
