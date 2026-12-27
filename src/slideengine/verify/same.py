"""Which pages of two versions of a report are the same: by what a reader sees and by what lies in the PowerPoint file."""

from __future__ import annotations

import hashlib
import re
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pypdfium2
from pptx import Presentation
from pptx.exc import PackageNotFoundError

NUMBER = "page_number"
WIDTH = 1280                                # pixels of a page: those of a slide


def same_pages(old: Path, new: Path, pairs: list[tuple[int, int]]) -> set[int]:
    """The numbers in the new report of those pages that are the same as in the old one: every pixel of the pdf and everything on the slide. A page that has
    another number now is the same without that number, which stands on it too, so only its slide is compared."""
    seen, made = ((_pdf(folder / "deck.pdf"), _slides(folder / "deck.pptx", _whole)) for folder in (old, new))
    same = set()
    for was, now in pairs:
        before, after = ([part for part in slides[number - 1] if was == now or part[0] != NUMBER] for slides, number in ((seen[1], was), (made[1], now)))
        if before == after and (was != now or seen[0][was - 1] == made[0][now - 1]):
            same.add(now)
    return same


def _pdf(path: Path) -> list[str]:
    """Every page by its pixels."""
    document = pypdfium2.PdfDocument(str(path))
    try:
        return [hashlib.sha256(page.render(scale=WIDTH / page.get_width()).to_pil().convert("RGB").tobytes()).hexdigest() for page in document]
    finally:
        document.close()


def _slides(path: Path, seen: Callable[[Any], Any]) -> list[list[tuple[str, Any]]]:
    """Every shape of every slide by what is `seen` of it, and the notes."""
    return [[*((shape.name, seen(shape)) for shape in slide.shapes), ("notes", slide.notes_slide.notes_text_frame.text if slide.has_notes_slide else "")] for slide in Presentation(str(path)).slides]


def _whole(shape: Any) -> tuple[str, str]:
    """Its place, its text and its look, a picture by its content."""
    return re.sub(r'r:embed="[^"]*"', "", shape._element.xml), _picture(shape)


def _shown(shape: Any) -> tuple[Any, ...]:
    """What somebody sees of it who opens the file. PowerPoint writes all of a file anew when it saves it, so the rest is no sign of a hand."""
    words = [cell.text for row in shape.table.rows for cell in row.cells] if getattr(shape, "has_table", False) else [shape.text_frame.text] if shape.has_text_frame else []
    return shape.left, shape.top, shape.width, shape.height, words, _picture(shape)


def _picture(shape: Any) -> str:
    return hashlib.sha256(shape.image.blob).hexdigest() if hasattr(shape, "image") else ""


def _by_hand(old: Path, written: Path) -> list[int]:
    """The slides of the old PowerPoint file that show something else than the engine writes there. None where the file is gone: then nobody misses anything."""
    ours = _slides(written / "deck.pptx", _shown)
    try:
        theirs = _slides(old / "deck.pptx", _shown)
    except (OSError, KeyError, ValueError, PackageNotFoundError):
        return []
    return [number for number, slide in enumerate(ours, start=1) if theirs[number - 1:number] != [slide]]


def what_changed(old: Path, new: Path, before: Any, after: Any, wanted: dict[str, str], because: dict[str, str], again: Callable[[Path], Any]) -> list[str]:
    """What became of every page of a finished report, for the person who wanted some of them changed. `before` and `after` are the two reports, `old` and `new` their folders.
    `wanted`: the pages they named, with the answer to that; `because`: why another one had to change. `again` writes the old report once more: its files may have been
    edited by hand or written by another version of the engine, and then a page looks different though nothing on it was changed."""
    was, now = before.names(), after.names()
    pairs = [(was.index(name) + 1, number) for number, name in enumerate(now, start=1) if name in was]
    with tempfile.TemporaryDirectory(prefix="slideengine-same-") as folder:
        written = Path(folder) / "old"
        again(written)
        same, others = same_pages(written, new, pairs), _by_hand(old, written)
    lines = []
    for number, name in enumerate(now, start=1):
        moved = f" It was slide {was.index(name) + 1}." if name in was and was[number - 1:number] != [name] else ""
        if name in wanted:
            lines.append(" ".join(filter(None, [f"slide {number}: " + ("nothing changed on it." if number in same else "changed.") + moved, wanted[name],
                                                'Something on it is still open, see "Still open".' * any(one.page == name for one in after.open)])))
        elif name not in was:
            lines.append(f"slide {number}: new. {because.get(name, '')}".strip())
        elif number not in same:
            lines.append(f"slide {number}: changed too.{moved} {because.get(name, '')}".strip())
    lines += [f"the old slide {number} is gone. {wanted.get(name, '')}".strip() for number, name in enumerate(was, start=1) if name not in now]
    kept = {number: was.index(name) + 1 for number, name in enumerate(now, start=1) if number in same and name not in wanted}

    def listed(edited: bool) -> str:
        return ", ".join(f"{number}" + f" (it was slide {before}, and only its number is another one)" * (before != number) for number, before in kept.items() if (before in others) is edited)
    if rest := listed(False):
        lines.append(f"the same as before, every pixel and everything in the PowerPoint file: slide {rest}")
    if others:
        lines.append(f"the old PowerPoint file shows something else than the engine had written on its slide {', '.join(map(str, others))}: it was edited by hand or written by another version of the "
                     "engine. The new report does not have that" + f". Nothing else was changed on slide {listed(True)}" * bool(listed(True)))
    return lines
