"""deck.pptx: the same boxes as the html, with text that stays editable.

Every text box has word wrap off, autofit off, no inner margin and top
anchoring; the engine's line breaks are written as breaks inside the paragraph
(a:br), the line pitch is exact (points), and every run names its language and
both its Latin and its East Asian font. Pictures are the PNG files the
generated script drew. python-pptx has no call for several of these, so the
text body is written as XML.
"""

from __future__ import annotations

from io import BytesIO
from itertools import groupby
from pathlib import Path
from unicodedata import east_asian_width
from xml.sax.saxutils import escape, quoteattr

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.oxml import parse_xml
from pptx.oxml.ns import qn
from pptx.util import Emu

from .. import config
from ..specs import CANVAS_HEIGHT, CANVAS_WIDTH, DeckSpec, FigureElement, ShapeElement, Slide, SpecError, TextElement
from . import pictogram
from .style import EMU_PER_PX, PT_PER_PX, language_setting, line_height_px, text_layout
from .textfit import bullet_indent_px, faces, paragraph_gap_px

_EAST_ASIAN_PROBE = "가"      # a font that has this Hangul syllable can be the East Asian font
_NAMESPACES = (
    'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
    'xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main"'
)
_TITLE_LAYOUT, _BLANK_LAYOUT = 5, 6            # python-pptx default template: "Title Only", and the layout without a title
_NO_STYLE = "{2D5ABB26-0587-4C30-8999-92F81FD0307C}"      # the table style "No Style, No Grid" of Office


def _emu(pixels: float) -> Emu:
    return Emu(round(pixels * EMU_PER_PX))


def _hundredths_pt(pixels: float) -> int:
    return round(pixels * PT_PER_PX * 100)


def language_tag(language: str) -> str:
    """Language tag written on every run; PowerPoint breaks and proofs text by it.
    It is a setting of the language's wording file."""
    return language_setting(language, "office_language_tag")


def east_asian_font(fonts: list[str]) -> str:
    """First font of the fallback list that has Hangul; pptx names it separately from the Latin font."""
    for face in faces(tuple(fonts), False):
        if face.has(_EAST_ASIAN_PROBE):
            return face.name
    return fonts[0]


def _run_properties(tag: str, element: TextElement, fonts: list[str], language: str) -> str:
    latin, east_asian = quoteattr(fonts[0]), quoteattr(east_asian_font(fonts))
    return (
        f'<a:{tag} lang="{language_tag(language)}" sz="{round(element.font_size_pt * 100)}" '
        f'b="{int(element.bold)}" kern="0" dirty="0">'
        f'<a:solidFill><a:srgbClr val="{element.color[1:].upper()}"/></a:solidFill>'
        f'<a:latin typeface={latin}/><a:ea typeface={east_asian}/><a:cs typeface={latin}/>'
        f'</a:{tag}>'
    )


def _paragraphs_xml(element: TextElement, fonts: list[str], language: str, theme: str) -> str:
    layout = text_layout(theme)
    pitch = _hundredths_pt(line_height_px(element.font_size_pt, theme))
    indent = round(bullet_indent_px(element.font_size_pt, theme) * EMU_PER_PX) if element.bullet else 0
    gap = _hundredths_pt(paragraph_gap_px(element.font_size_pt, theme)) if element.bullet else 0
    align = {"left": "l", "center": "ctr", "right": "r"}[element.align]
    if element.bullet:
        bullet = f'<a:buFont typeface={quoteattr(layout["bullet_font"])}/><a:buChar char={quoteattr(layout["bullet_char"])}/>'
    else:
        bullet = "<a:buNone/>"
    run = _run_properties("rPr", element, fonts, language)

    measured = faces(tuple(fonts), element.bold)

    def own_font(char):
        """The font a sign was measured with, where Office would take another: it can route signs such as × through a:ea inside
        English text, and it looks for a font of its own for a sign the first font lacks, such as the minus in Malgun Gothic."""
        width = east_asian_width(char)
        font = next((face.name for face in measured if face.has(char)), None)
        return None if width in ("W", "F", "H") or (font == fonts[0] and width != "A") else font

    def line_xml(line):
        chunks = []
        for font, chars in groupby(line, own_font):
            props = _run_properties("rPr", element, [font], language) if font else run
            chunks.append(f'<a:r>{props}<a:t>{escape("".join(chars))}</a:t></a:r>')
        return "".join(chunks) or f"<a:r>{run}<a:t/></a:r>"

    starts = list(element.paragraph_starts) or [0]
    paragraphs = []
    for number, start in enumerate(starts):
        end = starts[number + 1] if number + 1 < len(starts) else len(element.lines)
        runs = f"<a:br>{run}</a:br>".join(
            line_xml(line) for line in element.lines[start:end]
        )
        paragraphs.append(
            f'<a:p><a:pPr marL="{indent}" indent="{-indent}" algn="{align}" eaLnBrk="1" latinLnBrk="0">'
            f'<a:lnSpc><a:spcPts val="{pitch}"/></a:lnSpc>'
            f'<a:spcBef><a:spcPts val="{gap if number else 0}"/></a:spcBef>'
            f'<a:spcAft><a:spcPts val="0"/></a:spcAft>{bullet}</a:pPr>'
            f'{runs}{_run_properties("endParaRPr", element, fonts, language)}</a:p>'
        )
    return "".join(paragraphs)


def _text_body_xml(element: TextElement, fonts: list[str], language: str, theme: str) -> str:
    return (
        f'<p:txBody {_NAMESPACES}>'
        '<a:bodyPr wrap="none" lIns="0" tIns="0" rIns="0" bIns="0" rtlCol="0" anchor="t"><a:noAutofit/></a:bodyPr>'
        f'<a:lstStyle/>{_paragraphs_xml(element, fonts, language, theme)}</p:txBody>'
    )


def _check_text(element: TextElement, slide_id: str) -> None:
    bad = sorted({c for line in element.lines for c in line if ord(c) < 0x20})
    if bad:
        raise SpecError(
            f"slide {slide_id}, text {element.id}: control character(s) {[hex(ord(c)) for c in bad]} cannot go into a pptx"
        )


def _add_text(slide, element: TextElement, fonts: list[str], language: str, theme: str, slide_id: str, title: bool) -> None:
    """A text box; the title of the slide goes into the title of its layout, at the same place and with nothing taken over from there."""
    _check_text(element, slide_id)
    box = element.box
    if title:
        shape = slide.shapes.title
        slide.shapes._spTree.append(shape._element)         # in its turn: the ground of a cover lies below it
        shape.left, shape.top, shape.width, shape.height = _emu(box.x), _emu(box.y), _emu(box.width), _emu(box.height)
    else:
        shape = slide.shapes.add_textbox(_emu(box.x), _emu(box.y), _emu(box.width), _emu(box.height))
    shape.name = element.id
    old = shape._element.find(qn("p:txBody"))
    shape._element.replace(old, parse_xml(_text_body_xml(element, fonts, language, theme)))


def tables_of(slide: Slide) -> dict[str, list[list[TextElement]]]:
    """The cells of every table of a slide, row by row."""
    found: dict[str, dict[float, list[TextElement]]] = {}
    for element in slide.elements:
        if isinstance(element, TextElement) and element.table:
            found.setdefault(element.table, {}).setdefault(element.box.y, []).append(element)
    return {name: [sorted(rows[y], key=lambda cell: cell.box.x) for y in sorted(rows)] for name, rows in found.items()}


def _add_table(slide, name: str, rows: list[list[TextElement]], marks: list[ShapeElement], fonts: list[str], language: str, theme: str, slide_id: str) -> None:
    """A table that looks like its cells and lines placed one by one: every text begins where its box does, a line is the lower border
    of its row, a rect the ground of the row it holds. Columns meet halfway between two texts. No row is lower than its text, or PowerPoint would make it higher."""
    first = rows[0]
    left, right = min(mark.box.x for mark in marks), max(mark.box.x + mark.box.width for mark in marks)
    across = [left, *((a.box.x + a.box.width + b.box.x) / 2 for a, b in zip(first, first[1:])), right]
    ends = sorted(mark.box.y + mark.box.height / (2 if mark.shape == "line" else 1) for mark in marks)
    down = [min(part.box.y for part in [*first, *marks]), *(min(end for end in ends if end > row[0].box.y) for row in rows)]
    frame = slide.shapes.add_table(len(rows), len(first), _emu(left), _emu(down[0]), _emu(right - left), _emu(down[-1] - down[0]))
    frame.name = name
    table = frame.table
    table.horz_banding = False
    table._tbl.tblPr.find(qn("a:tableStyleId")).text = _NO_STYLE
    for held, edges in ((table.columns, across), (table.rows, down)):
        for part, start, end in zip(held, edges, edges[1:]):
            setattr(part, "width" if held is table.columns else "height", _emu(end) - _emu(start))
    for r, row in enumerate(rows):
        line = next((mark for mark in marks if mark.shape == "line" and down[r] < mark.box.y + mark.box.height / 2 <= down[r + 1]), None)
        ground = next((mark for mark in marks if mark.shape == "rect" and mark.box.y <= row[0].box.y < mark.box.y + mark.box.height), None)
        for c, cell in enumerate(row):
            _check_text(cell, slide_id)
            box = cell.box
            border = (f'<a:lnB w="{_emu(line.box.height)}"><a:solidFill><a:srgbClr val="{(line.line or line.fill)[1:].upper()}"/></a:solidFill></a:lnB>' if line else "")
            fill = f'<a:solidFill><a:srgbClr val="{ground.fill[1:].upper()}"/></a:solidFill>' if ground else "<a:noFill/>"
            made = parse_xml(
                f'<a:tc {_NAMESPACES}><a:txBody><a:bodyPr/><a:lstStyle/>{_paragraphs_xml(cell, fonts, language, theme)}</a:txBody>'
                f'<a:tcPr marL="{_emu(box.x - across[c])}" marR="{_emu(across[c + 1] - box.x - box.width)}" marT="{_emu(box.y - down[r])}" marB="{_emu(max(0, min(box.y - down[r], down[r + 1] - box.y - box.height)))}" anchor="t">'
                f'{border}{fill}</a:tcPr></a:tc>')
            old = table.cell(r, c)._tc
            old.getparent().replace(old, made)


def _add_figure(slide, element: FigureElement, figures_dir: Path) -> None:
    png = figures_dir / f"{element.figure_id}.png"
    if not png.is_file():
        raise SpecError(f"picture for figure {element.figure_id!r} is missing: {png}")
    box = element.box
    picture = slide.shapes.add_picture(str(png), _emu(box.x), _emu(box.y), _emu(box.width), _emu(box.height))
    picture.name = element.id
    picture._element.nvPicPr.cNvPr.set("descr", element.alt_text or element.figure_id)


def _add_shape(slide, element: ShapeElement, theme: str) -> None:
    """rect: fill and/or outline. line: a rule filling its box, in the line colour (falls back to fill). icon: a pictogram."""
    box = element.box
    if element.shape == "icon":
        picture = slide.shapes.add_picture(BytesIO(pictogram.png(element.icon, box.width, box.height, element.fill, theme)), _emu(box.x), _emu(box.y), _emu(box.width), _emu(box.height))
        picture.name = element.id
        picture._element.nvPicPr.cNvPr.set("descr", element.icon)
        return
    shape = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE, _emu(box.x), _emu(box.y), _emu(box.width), _emu(box.height)
    )
    shape.name = element.id
    shape.shadow.inherit = False
    fill = (element.line or element.fill) if element.shape == "line" else element.fill
    outline = None if element.shape == "line" else element.line
    if fill:
        shape.fill.solid()
        shape.fill.fore_color.rgb = RGBColor.from_string(fill[1:].upper())
    else:
        shape.fill.background()
    if outline:
        shape.line.color.rgb = RGBColor.from_string(outline[1:].upper())
        shape.line.width = _emu(float(text_layout(theme)["shape_outline_px"]))
    else:
        shape.line.fill.background()


def write_pptx(deck: DeckSpec, figures_dir: Path, path: Path) -> Path:
    """Write the fitted deck (every text element has its lines) as a pptx."""
    fonts = config.fonts_for(deck.language, deck.theme)
    presentation = Presentation()
    presentation.slide_width = _emu(CANVAS_WIDTH)
    presentation.slide_height = _emu(CANVAS_HEIGHT)
    presentation.core_properties.title = deck.title
    for spec in deck.slides:
        title, tables = spec.title(), tables_of(spec)
        slide = presentation.slides.add_slide(presentation.slide_layouts[_TITLE_LAYOUT if title else _BLANK_LAYOUT])
        for element in spec.elements:
            if name := getattr(element, "table", None):
                if name in tables:                          # the whole table, where its first part stands
                    marks = [part for part in spec.elements if isinstance(part, ShapeElement) and part.table == name]
                    _add_table(slide, name, tables.pop(name), marks, fonts, deck.language, deck.theme, spec.id)
            elif isinstance(element, TextElement):
                _add_text(slide, element, fonts, deck.language, deck.theme, spec.id, element is title)
            elif isinstance(element, FigureElement):
                _add_figure(slide, element, Path(figures_dir))
            else:
                _add_shape(slide, element, deck.theme)
        if spec.notes:
            slide.notes_slide.notes_text_frame.text = spec.notes
    presentation.save(str(path))
    return Path(path)
