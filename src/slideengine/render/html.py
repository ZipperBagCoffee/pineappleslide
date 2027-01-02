"""deck.html: one self-contained file, every slide a fixed 1280x720 canvas.

Elements sit at absolute pixel positions. Text is written line by line exactly as
the engine broke it: every line is placed at its own pixel offset (fixed line
pitch), with wrapping and kerning off, so the browser cannot re-flow it, and its
baseline is put where PowerPoint puts it. Pictures are embedded as base64 PNG.
Printing gives one page per slide at the slide's size (deck.pdf is this print).
`deck.html#slide-3` shows slide 3 alone at the top left (used for screenshots).
"""

from __future__ import annotations

import base64
import re
from html import escape
from pathlib import Path

from .. import config
from ..specs import CANVAS_HEIGHT, CANVAS_WIDTH, DeckSpec, FigureElement, ShapeElement, SpecError, TextElement
from . import pictogram
from .style import PT_PER_PX, baseline_offset_px, line_height_px, text_layout
from .textfit import bullet_indent_px, line_tops_px

_CSS = """
html, body { margin: 0; padding: 0; }
body { background: #E6E6E6; }
.slide {
  position: relative; width: %(width)dpx; height: %(height)dpx; margin: 24px auto; overflow: hidden;
  background: %(surface)s;
  font-kerning: none; font-variant-ligatures: none; font-synthesis: none;
  text-rendering: geometricPrecision; -webkit-text-size-adjust: none;
}
.slide > * { position: absolute; box-sizing: border-box; margin: 0; }
.slide img { display: block; }
.ln { position: absolute; left: 0; white-space: pre; line-height: 0; }
.st { display: inline-block; width: 0; }
.word { display: inline-block; }
.ln.center { width: 100%%; text-align: center; }
.ln.right { width: 100%%; text-align: right; }
body:has(.slide:target) { background: none; }
body:has(.slide:target) .slide { display: none; margin: 0; }
body:has(.slide:target) .slide:target { display: block; }
body:has(.slide:target) .notes { display: none; }
.notes { width: %(width)dpx; margin: -12px auto 24px; font: 16px/1.5 %(fonts)s; color: %(ink)s; }
.notes summary { cursor: pointer; }
.notes p { margin: 8px 0 0; max-width: 960px; white-space: pre-line; }
@page { size: %(width)dpx %(height)dpx; margin: 0; }
@media print {
  body { background: none; }
  .slide { margin: 0; break-after: page; break-inside: avoid; }
  .slide:last-of-type { break-after: auto; }
  .notes { display: none; }
  * { -webkit-print-color-adjust: exact; print-color-adjust: exact; }
}
"""


def _px(value: float) -> str:
    return f"{value:.4f}".rstrip("0").rstrip(".") + "px"


def _box_style(box) -> str:
    return f"left:{_px(box.x)};top:{_px(box.y)};width:{_px(box.width)};height:{_px(box.height)}"


def _font_family(fonts: list[str]) -> str:
    return ",".join(f"'{name}'" for name in fonts)


def _text_html(element: TextElement, fonts: list[str], theme: str) -> str:
    """Each line is its own box. An empty strut of the baseline height stands first in the line,
    so the baseline sits exactly that far below the line top, whatever the font's own metrics are."""
    pitch = line_height_px(element.font_size_pt, theme)
    strut = f'<i class="st" style="height:{_px(baseline_offset_px(pitch))}"></i>'
    indent = bullet_indent_px(element.font_size_pt, theme) if element.bullet else 0.0
    starts = set(element.paragraph_starts)
    layout = text_layout(theme)
    parts = []
    for index, (line, top) in enumerate(zip(element.lines, line_tops_px(element, theme))):
        if element.bullet and index in starts:
            parts.append(
                f'<div class="ln" style="top:{_px(top)}">{strut}<span '
                f'style="font-family:\'{layout["bullet_font"]}\'">{escape(layout["bullet_char"])}</span></div>'
            )
        align = "" if element.align == "left" else f" {element.align}"
        left = f";left:{_px(indent)}" if indent else ""
        content = escape(line)
        if element.role in ("cover_title", "cover_subtitle", "kpi_value"):
            # Separate word origins prevent cumulative screen/print advance
            # differences across long lines of large display text in Chromium.
            content = re.sub(r"\S+ *", r'<span class="word">\g<0></span>', content)
        parts.append(f'<div class="ln{align}" style="top:{_px(top)}{left}">{strut}{content}</div>')
    style = (
        f"{_box_style(element.box)};font-family:{_font_family(fonts)};"
        f"font-size:{_px(element.font_size_pt / PT_PER_PX)};font-weight:{700 if element.bold else 400};"
        f"color:{element.color}"
    )
    return f'<div class="text" data-id="{escape(element.id)}" data-role="{element.role}" style="{style}">{"".join(parts)}</div>'


def _figure_html(element: FigureElement, figures_dir: Path) -> str:
    png = figures_dir / f"{element.figure_id}.png"
    if not png.is_file():
        raise SpecError(f"picture for figure {element.figure_id!r} is missing: {png}")
    data = base64.b64encode(png.read_bytes()).decode("ascii")
    return (
        f'<img data-id="{escape(element.id)}" data-chart-id="{escape(element.figure_id)}" '
        f'alt="{escape(element.alt_text or element.figure_id)}" style="{_box_style(element.box)}" '
        f'src="data:image/png;base64,{data}">'
    )


def _shape_html(element: ShapeElement, theme: str) -> str:
    """Same reading of a shape as the pptx writer (render/pptx.py, _add_shape)."""
    if element.shape == "icon":
        data = base64.b64encode(pictogram.png(element.icon, element.box.width, element.box.height, element.fill, theme)).decode("ascii")
        return f'<img data-id="{escape(element.id)}" alt="" style="{_box_style(element.box)}" src="data:image/png;base64,{data}">'
    fill = (element.line or element.fill) if element.shape == "line" else element.fill
    outline = None if element.shape == "line" else element.line
    style = _box_style(element.box)
    if fill:
        style += f";background:{fill}"
    if outline:
        style += f";border:{_px(float(text_layout(theme)['shape_outline_px']))} solid {outline}"
    return f'<div class="shape" data-id="{escape(element.id)}" style="{style}"></div>'


def write_html(deck: DeckSpec, figures_dir: Path, path: Path) -> Path:
    """Write the fitted deck (every text element has its lines) as one html file."""
    fonts = config.fonts_for(deck.language, deck.theme)
    slides = []
    for number, slide in enumerate(deck.slides, start=1):
        body = []
        for element in slide.elements:
            if isinstance(element, TextElement):
                body.append(_text_html(element, fonts, deck.theme))
            elif isinstance(element, FigureElement):
                body.append(_figure_html(element, Path(figures_dir)))
            else:
                body.append(_shape_html(element, deck.theme))
        slides.append(
            f'<section class="slide" id="slide-{number}" data-slide="{escape(slide.id)}" '
            f'data-kind="{slide.kind}">\n' + "\n".join(body) + "\n</section>"
        )
        if slide.notes.strip():         # under the slide, closed; neither printed nor on the slide shown alone
            slides.append(f'<details class="notes"><summary>{escape(config.phrase(deck.language, "deck", "notes"))}</summary><p>{escape(slide.notes.strip())}</p></details>')
    css = _CSS % {"width": CANVAS_WIDTH, "height": CANVAS_HEIGHT, "surface": config.color("surface", deck.theme),
                  "ink": config.color("text_primary", deck.theme), "fonts": _font_family(fonts)}
    document = (
        f'<!DOCTYPE html>\n<html lang="{escape(deck.language)}">\n<head>\n<meta charset="utf-8">\n'
        f'<meta name="viewport" content="width={CANVAS_WIDTH}">\n<title>{escape(deck.title)}</title>\n'
        f"<style>{css}</style>\n</head>\n<body>\n" + "\n".join(slides) + "\n</body>\n</html>\n"
    )
    Path(path).write_text(document, encoding="utf-8")
    return Path(path)
