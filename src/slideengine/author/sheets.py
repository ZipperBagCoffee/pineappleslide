"""What stands on the pages of a report, for whoever has to compare them.

An answer of the model says what it changes. So the engine looks: what a reader sees of every page, and which pages are others now.
"""

from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass

import pandas as pd

from .evidence import Evidence, fill
from .output import COVER_NAME, Report
from .pages import cells_of
from .story import BulletsBlock, LegendBlock, NumberBlock, PictureBlock, TableBlock, TextBlock, seen_texts


@dataclass(frozen=True)
class Sheet:
    """A page as its reader sees it: its words with the numbers in them, how they are arranged, and its pictures."""

    texts: tuple[str, ...]
    arranged: str = ""
    planned: tuple[str, ...] = ()               # what its pictures are to be
    drawn: tuple[str, ...] | None = ()          # what they are, by their code, and the colors of its large numbers and its legend; None before they are drawn
    labels: tuple[str, ...] = ()                # the words in them

    def same(self, other: Sheet) -> bool:
        """Whether a reader would see the same. Before anything is drawn a picture is what it is to be."""
        pictures = self.planned == other.planned if None in (self.drawn, other.drawn) else (self.drawn, self.labels) == (other.drawn, other.labels)
        return (self.texts, self.arranged) == (other.texts, other.arranged) and pictures


def sheets(report: Report) -> dict[str, Sheet]:
    """Every page by its name, the cover first."""
    story, evidence, colors = report.story, report.evidence, {entity.name: entity.color for entity in report.story.look}

    def filled(texts: Collection[str]) -> tuple[str, ...]:
        return tuple(fill(text, evidence).text for text in texts)
    found = {COVER_NAME: Sheet(filled([story.title, story.answer]))}
    for page in story.pages:
        pictures = [report.pictures.get(block.name) for block in page.pictures()]
        painted = [colors.get(name or "", "") for block in page.blocks() for name in ([block.of] if isinstance(block, NumberBlock) else block.things if isinstance(block, LegendBlock) else [])]
        drawn = None if None in pictures else (*(picture.code for picture in pictures if picture), *painted)
        labels = tuple(line for picture in pictures if picture for line in picture.words.splitlines())
        tables = ["\n".join(_rows(block, evidence)) for block in page.blocks() if isinstance(block, TableBlock) and block.table]        # a reader sees their cells too, not only the titles
        found[page.id] = Sheet((*filled(seen_texts(page)), *tables), page.seen(), filled([block.form for block in page.pictures()]), drawn, labels)
    return found


def changed_pages(before: Report, after: Report) -> list[str]:
    """The pages on which a reader sees something else than on any page before."""
    old = list(sheets(before).values())
    return [name for name, sheet in sheets(after).items() if not any(sheet.same(one) for one in old)]


def in_words(report: Report) -> str:
    """The pages as somebody would read them out who cannot show the pictures. The notes are left out: the reader does not see them."""
    return "\n\n".join(page_words(report))


def page_words(report: Report) -> list[str]:
    """Every page in words, the cover first."""
    story, evidence, colors = report.story, report.evidence, {entity.name: entity.color for entity in report.story.look}

    def said(text: str) -> str:
        return " ".join(fill(text, evidence).text.split())
    parts = [f"[page 1] the cover\n  {said(story.title)}\n  the speaker says: {said(story.answer)}"]
    for number, page in enumerate(story.pages, start=2):
        lines = [f"[page {number}] {said(page.title)}", *([said(page.context)] if page.context else [])]
        for block in page.blocks():
            if isinstance(block, PictureBlock):
                drawn = report.pictures.get(block.name)
                lines.append(f"picture, {f'with the words: {_joined(drawn.words)}' if drawn else f'to be drawn so: {said(block.form)}'} It shows: {said(block.shows)}")
            elif isinstance(block, NumberBlock):
                lines.append(f"{said(block.value)} {said(block.label)}")
            elif isinstance(block, LegendBlock):
                lines.append("legend: " + ", ".join(f"{said(thing)} ({colors.get(thing, '')})" for thing in block.things))
            elif isinstance(block, TableBlock):
                lines += [*([said(block.heading)] if block.heading else []), "\n    ".join(["table:", *_rows(block, evidence)])]
            elif isinstance(block, (TextBlock, BulletsBlock)):
                lines += [said(text) for text in [block.heading, *([block.text] if isinstance(block, TextBlock) else block.items)] if text]
        lines += [f"at its foot, what the numbers on it are out of the whole: {said(page.sample.says)}"] if page.sample else []
        parts.append("\n  ".join(lines + ([f"source: {said(page.source)}"] if page.source.strip() else [])))
    return parts


def _joined(words: str) -> str:
    return "; ".join(repr(line) for line in words.splitlines() if line.strip())


def _rows(block: TableBlock, evidence: Evidence) -> list[str]:
    """The lines of a table with its values as the page writes them, only the unit stands in the title: who compares the pages must not see 12.49 where a reader sees 12%."""
    shown = pd.DataFrame(dict(enumerate([[text if block.table else fill(text, evidence).text for text in texts] for texts in cells_of(block, evidence, units=False)])))
    titles = [" ".join(filter(None, [fill(column.title, evidence).text, column.unit])) for column in block.columns]
    return shown.to_csv(index=False, header=titles).splitlines()
