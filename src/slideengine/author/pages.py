"""Places the pages of a story on the canvas.

Words are measured first and take the height they need; the pictures of a page share what is left. So a page fits by
construction, its edges line up, and the size of every picture is known before it is drawn.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from .. import config
from ..render import pictogram
from ..render.style import baseline_offset_px, line_height_px, verify_settings
from ..render.textfit import fit_text, line_breaks, text_width_px, two_lines
from ..specs import Box, DeckSpec, FigureElement, ShapeElement, Slide, TextElement
from ..specs.deck import NumberSpan
from .ask import settings
from .evidence import Evidence, Filled, _years, fill, units_once
from .standalone import number_text, usual_digits, with_unit
from .story import GRID, BulletsBlock, Column, Entity, LegendBlock, NumberBlock, Page, PictureBlock, Sample, Story, TableBlock, TextBlock

LEFT, WIDTH, TOP, BOTTOM = 48, 1184, 146, 634           # the body of a page, in slide pixels
RULE = 130                              # the line under the title and its context
CONTEXT_GAP, HEAD_AIR = 6, 8            # between the two, and the least room above and below them
SOURCE = Box(x=LEFT, y=660, width=1040, height=40)       # two lines of the smallest text
MARK, MARK_GAP, FOOT_GAP = 22, 8, 32    # the pictogram at the foot of a page is this high; the space to its words, and that between them and the source
COLUMN_GAP, BAND_GAP, BLOCK_GAP, HEADING_GAP = 28, 20, 16, 4
PANEL_PAD = 20
COVER, COVER_TOP = 1000, 72              # width of the words on the cover, and the least room above and below them
KEY_BAR, KEY_INDENT = 5, 20
SWATCH, SWATCH_GAP, LEGEND_GAP = 14, 10, 6              # the colored square of a legend, the space to its name, and that between two names
ROW_HEIGHT, CELL_PAD = 34, 28
SIZES = {"plain": 18, "beside": 16, "key": 20, "small": 14, "heading": 18, "bullets": 18, "value": 42, "label": 16, "legend": 15, "head_cell": 14, "cell": 15,
         "kicker": 16, "title": 25, "context": 16, "sample": 13, "source": 11, "page_number": 11,     # 25 pt: two lines of a title fit their place
         "cover_title": 40, "cover_date": 20}
VALUE_LEAST = 26                        # a large number is no larger than its place allows, and no smaller than this
GROWTH, GROWS = (1.2, 1.1, 1.0), ("plain", "key", "small", "heading", "bullets", "head_cell", "cell")      # type of a page without a picture, still below its title
KIND_OF_PART = {"answer": "conclusion", "trust": "checks", "limits": "limits", "next": "next_steps", "method": "appendix"}


@dataclass
class PlacedPage:
    elements: list[Any]
    pictures: dict[str, tuple[int, int]]            # name -> width and height it must be drawn at
    wrong: list[str] = field(default_factory=list)


@dataclass
class _Piece:
    """One block with the height its words need, or a picture that takes what is left."""

    block: Any
    height: int = 0
    texts: list[tuple[TextElement, int]] = field(default_factory=list)      # element, distance from the top of the block
    shapes: list[tuple[ShapeElement, int, int]] = field(default_factory=list)      # element, distance from the top, height


class _Placer:
    def __init__(self, page: Page, evidence: Evidence, language: str, look: list[Entity], growth: float = 1.0) -> None:
        self.page, self.evidence, self.language = page, evidence, language
        self.sizes = {**SIZES, **{name: round(SIZES[name] * growth, 1) for name in GROWS}}
        self.colors = {entity.name: settings()["colors"][entity.color] for entity in look if entity.color in settings()["colors"]}
        units = sorted({unit for fact in evidence.facts.values() for unit in (fact.unit, fact.what) if unit}, key=len, reverse=True)
        self.before_unit = re.compile(rf"(?<=\d) (?=(?:{'|'.join(map(re.escape, units))})(?![\w²³]))") if units else None
        self.fonts, self.breaks = tuple(config.fonts_for(language)), line_breaks(language)
        self.elements: list[Any] = []
        self.pictures: dict[str, tuple[int, int]] = {}
        self.wrong: list[str] = []
        self.count = 0

    # -- words

    def text(self, role: str, words: str, x: float, width: float, size: float, color: str, *, bold: bool = False,
             bullet: bool = False, align: str = "left", height: float = 600, name: str = "", literal: bool = False) -> tuple[TextElement, int]:
        """A text element at x with the height its words need. `height` is the most it may take. `literal` words come from the data:
        braces in them name no fact. `color` is a name of the theme or a hex value."""
        filled = Filled(words) if literal else fill(words, self.evidence)
        filled.text = self.together(filled.text)
        for start, end, fact in filled.spans:               # the percentage stays with the counts it comes from
            if self.evidence.facts[fact].share:
                filled.text = filled.text[:start] + filled.text[start:end].replace(" (", "\u00a0(") + filled.text[end:]
        self.count += 1
        element = TextElement(
            id=name or f"t{self.count}", role=role, box=Box(x=x, y=0, width=width, height=height), text=filled.text, font_size_pt=size,
            bold=bold, bullet=bullet, color=color if color.startswith("#") else config.color(color), align=align, fact_ids=list(dict.fromkeys(name for _, _, name in filled.spans)),
            spans=[NumberSpan(start=start, end=end, fact_id=name) for start, end, name in filled.spans])
        fit = fit_text(element, self.fonts, "default", self.page.id, **self.breaks)
        element.font_size_pt = fit.font_size_pt
        if fit.problems:
            self.wrong.append(f"{role} {filled.text[:60]!r} does not fit: {'; '.join(fit.problems)}")
        return element, math.ceil(fit.text_height_px)

    def tall(self, role: str, size: float, words: str = "0", bold: bool = False) -> int:
        """The height of these words in a wide place."""
        return self.text(role, words, 0, WIDTH, size, "text_primary", bold=bold, literal=True)[1]

    def line(self) -> int:
        """From one line of body text to the next."""
        return self.tall("annotation", SIZES["plain"], "0\n0") - self.tall("annotation", SIZES["plain"])

    def together(self, words: str) -> str:
        """No line ends between a number and its unit: the space between them becomes one that does not break."""
        return self.before_unit.sub("\u00a0", words) if self.before_unit else words

    def in_lines(self, words: str, width: float, size: float, bold: bool = True) -> str:
        """A title, or the line under it, on one line or two, broken where its reader pauses. A line holds a little less than its place: what is written there is broken so."""
        holds = width * (1 - verify_settings()["text_placement"]["width_slack_share"])
        return two_lines(self.together(units_once(words, self.evidence)), holds, lambda part: text_width_px(fill(part, self.evidence).text, self.fonts, size, bold))

    def number_size(self, places: list[tuple[str, float]], usual: float, least: float) -> float:
        """One size for the large numbers of a page: the usual one, or the largest at which each number fits the width it has."""
        return max(least, min([usual, *(math.floor(usual * width / text_width_px(fill(words, self.evidence).text, self.fonts, usual, True)) for words, width in places)]))

    # -- blocks

    def piece(self, block: Any, x: float, width: float, beside: bool = False) -> _Piece:
        """`beside`: it explains the picture of another column, which comes first, so its words are set smaller."""
        piece, sizes = _Piece(block), {**self.sizes, **dict.fromkeys(("plain", "heading", "bullets"), SIZES["beside"])} if beside else self.sizes
        if isinstance(block, PictureBlock):
            return piece
        if heading := getattr(block, "heading", None):
            element, height = self.text("label", heading, x, width, sizes["heading"], "text_primary", bold=True)
            piece.texts.append((element, 0))
            piece.height = height + HEADING_GAP
        if isinstance(block, TextBlock):
            key, small = block.tone == "key", block.tone == "small"
            indent = KEY_INDENT if key else 0
            element, height = self.text("body" if key else "annotation", block.text, x + indent, width - indent, sizes[block.tone],
                                        "text_secondary" if small else "text_primary", bold=key)
            piece.texts.append((element, piece.height))
            if key:
                self.count += 1
                piece.shapes.append((ShapeElement(id=f"bar{self.count}", box=Box(x=x, y=0, width=KEY_BAR, height=1), fill=config.color("accent")),
                                     piece.height, height))
            piece.height += height
        elif isinstance(block, BulletsBlock):
            element, height = self.text("bullets", "\n".join(block.items), x, width, sizes["bullets"], "text_primary", bullet=True)
            piece.texts.append((element, piece.height))
            piece.height += height
        elif isinstance(block, NumberBlock):
            value, height = self.text("kpi_value", block.value, x, width, self.sizes["value"], self.colors.get(block.of, "text_primary"), bold=True)
            label, label_height = self.text("kpi_label", block.label, x, width, SIZES["label"], "text_secondary")
            piece.texts += [(value, piece.height), (label, piece.height + height + 2)]
            piece.height += height + 2 + label_height
        elif isinstance(block, LegendBlock):
            indent, line = SWATCH + SWATCH_GAP, self.tall("annotation", SIZES["legend"])
            for number, thing in enumerate(block.things):
                name, height = self.text("annotation", thing, x + indent, width - indent, SIZES["legend"], "text_primary")
                at = piece.height + LEGEND_GAP * bool(number)
                self.count += 1
                piece.shapes.append((ShapeElement(id=f"swatch{self.count}", box=Box(x=x, y=0, width=SWATCH, height=SWATCH), fill=self.colors.get(thing, config.color("text_secondary"))),
                                     at + (line - SWATCH) // 2, SWATCH))          # beside the first line of a long name
                piece.texts.append((name, at))
                piece.height = at + height
        elif isinstance(block, TableBlock):
            self.table(block, piece, x, width)
        return piece

    def table(self, block: TableBlock, piece: _Piece, x: float, width: float) -> None:
        cells = cells_of(block, self.evidence)
        written, sizes = block.table is None, self.sizes
        titles = [f"{column.title} {column.unit}".strip() if written else column.title for column in block.columns]        # a number of the data brings its unit along, a written cell does not

        def said(text: str) -> str:
            return fill(text, self.evidence).text if written else text
        right = [block.table is not None and pd.api.types.is_numeric_dtype(self.evidence.tables[block.table].frame[column.column]) for column in block.columns]
        needs = [1.01 * max(text_width_px(line, self.fonts, size, True) for text, size in               # lines are broken a little short of their place
                            [(fill(title, self.evidence).text, sizes["head_cell"]), *((said(cell), sizes["cell"]) for cell in texts)] for line in text.split("\n")) + CELL_PAD
                 for title, texts in zip(titles, cells)]
        at, top = x, piece.height
        self.count += 1
        name = f"table{self.count}"
        if block.table is not None and sum(needs) > width:                              # it goes back, and its last columns could lie outside the page
            piece.height += ROW_HEIGHT * (len(cells[0]) + 1) + 2
            self.wrong.append(f"table {block.table} needs {sum(needs):.0f} px of width but has {width:.0f}: fewer or shorter columns, or a wider place")
            return
        placed: list[list[tuple[TextElement, int]]] = [[] for _ in range(len(cells[0]) + 1)]                       # row by row, with the height of each cell
        for title, texts, wide, to_right in zip(titles, cells, shared(needs, width), right):
            align = "right" if to_right else "left"
            head = self.text("table_header", title, at, max(1, wide - CELL_PAD), sizes["head_cell"], "text_secondary", bold=True, align=align)
            placed[0].append(head)
            for row, text in enumerate(texts):
                strong = block.strong is not None and said(cells[0][row]) == said(block.strong)
                cell = self.text("table_cell", text, at, max(1, wide - CELL_PAD), sizes["cell"], "accent" if strong else "text_primary",
                                    bold=strong, align=align, literal=block.table is not None)
                placed[row + 1].append(cell)
            at += wide
        tops = []
        for row, texts in enumerate(placed):
            tops.append(top + (7 if row else 6))
            top += ROW_HEIGHT + max(high for _, high in texts) - self.tall("table_cell" if row else "table_header", SIZES["cell" if row else "head_cell"])      # the air of a row of one line
            self.count += 1
            piece.shapes.append((ShapeElement(id=f"row{self.count}", table=name, shape="line", line=config.color("axis" if row == 0 else "border"),
                                              box=Box(x=x, y=0, width=width, height=1)), top, 1))
        piece.height = top + 2
        for column in zip(*placed):
            for (cell, _), at in zip(column, tops):
                cell.table = name
                piece.texts.append((cell, at))

    # -- bands

    def place(self, top: float = TOP) -> PlacedPage:
        columns: list[list[tuple[Column, float, float, list[_Piece]]]] = []
        unit = (WIDTH + COLUMN_GAP) / GRID
        large = [(block.value, column.width * unit - COLUMN_GAP - (2 * PANEL_PAD if column.panel else 0))
                 for band in self.page.bands for column in band.columns for block in column.blocks if isinstance(block, NumberBlock)]
        self.sizes = {**self.sizes, "value": self.number_size(large, self.sizes["value"], VALUE_LEAST)}
        for band in self.page.bands:
            row, start = [], 0
            pictured = [any(isinstance(block, PictureBlock) for block in column.blocks) for column in band.columns]
            for column, has_picture in zip(band.columns, pictured):
                x, width = LEFT + start * unit, column.width * unit - COLUMN_GAP
                pad = PANEL_PAD if column.panel else 0
                row.append((column, x, width, [self.piece(block, x + pad, width - 2 * pad, any(pictured) and not has_picture) for block in column.blocks]))
                start += column.width
            columns.append(row)
        needs = [max(self.words_height(column, pieces) for column, _, _, pieces in row) for row in columns]
        flexible = [any(isinstance(piece.block, PictureBlock) for _, _, _, pieces in row for piece in pieces) for row in columns]
        room = BOTTOM - top - BAND_GAP * (len(columns) - 1)
        left = room - sum(need for need, flex in zip(needs, flexible) if not flex)
        shares = sum(band.share for band, flex in zip(self.page.bands, flexible) if flex)
        y = top
        if not any(flexible):
            if sum(needs) > room:
                self.wrong.append(f"the words need {sum(needs):.0f} px of height but the page has {room}: about {self.lines(sum(needs) - room)} lines too many")
            y += min(BAND_GAP, max(0.0, room - sum(needs)))     # words alone begin at one place on every page, however few they are
        for band, row, need, flex in zip(self.page.bands, columns, needs, flexible):
            height = left * band.share / shares if flex else need
            if flex and height < need - 0.5:
                self.wrong.append(f"a band with a picture gets {height:.0f} px of height, but its fullest column needs {need:.0f} px, about "
                                  f"{self.lines(need - height)} lines too many: shorten the words, give them a wider column or move them to another page")
                height = max(height, 1)
            self.band(row, y, height, flex)
            y += height + BAND_GAP
        return PlacedPage(self.elements, self.pictures, self.wrong)

    def lines(self, pixels: float) -> int:
        return math.ceil(pixels / self.line())

    def words_height(self, column: Column, pieces: list[_Piece]) -> float:
        """Height of the column's words and gaps, with the smallest height for its pictures."""
        least = settings()["pages"]["picture_least"]["height"]
        return (sum(least if isinstance(piece.block, PictureBlock) else piece.height for piece in pieces)
                + BLOCK_GAP * (len(pieces) - 1) + (2 * PANEL_PAD if column.panel else 0))

    def band(self, row: list, y: float, height: float, flex: bool) -> None:
        least = settings()["pages"]["picture_least"]
        middles = [(height - sum(piece.height for piece in pieces) - BLOCK_GAP * (len(pieces) - 1)) / 2 for column, _, _, pieces in row
                   if column.middle and not any(isinstance(piece.block, PictureBlock) for piece in pieces)]
        start = min(middles, default=0.0)                   # columns of words in the middle begin at one height, that of the fullest
        for column, x, width, pieces in row:
            pad = PANEL_PAD if column.panel else 0
            if column.panel:
                self.count += 1
                top = min(719, round(y))                    # what is too full goes back to the writer; until then it ends at the edge
                self.elements.append(ShapeElement(id=f"panel{self.count}", box=Box(x=x, y=top, width=width, height=min(round(height), 720 - top)), fill=config.color("panel")))
            drawn = [piece for piece in pieces if isinstance(piece.block, PictureBlock)]
            words = sum(piece.height for piece in pieces if piece not in drawn) + BLOCK_GAP * (len(pieces) - 1)
            free, shares = height - 2 * pad - words, sum(piece.block.share for piece in drawn)
            at = y + (max(pad, start) if column.middle and not drawn else pad)
            for piece in pieces:
                if piece in drawn:
                    size = (round(width - 2 * pad), max(1, math.floor(free * piece.block.share / shares)))
                    self.pictures[piece.block.name] = size
                    if size[0] < least["width"] or size[1] < least["height"]:
                        self.wrong.append(f"picture {piece.block.name} would be {size[0]}x{size[1]} px; it needs at least {least['width']}x{least['height']}: "
                                          "give it more columns, fewer words beside it or a page of its own")
                    top = round(at)
                    if top + size[1] <= 720:
                        self.elements.append(FigureElement(id=f"f_{piece.block.name}", figure_id=piece.block.name, alt_text=fill(piece.block.shows, self.evidence).text,
                                                           box=Box(x=round(x + pad), y=top, width=size[0], height=size[1])))
                    at += size[1] + BLOCK_GAP
                    continue
                for shape, offset, tall in piece.shapes:
                    top = min(719, round(at + offset))
                    shape.box = Box(x=shape.box.x, y=top, width=shape.box.width, height=min(tall, 720 - top))
                    self.elements.append(shape)
                for element, offset in piece.texts:
                    top = min(700, round(at + offset))
                    fit = fit_text(element, self.fonts, "default", self.page.id, **self.breaks)
                    element.box = Box(x=element.box.x, y=top, width=element.box.width, height=max(1, min(math.ceil(fit.text_height_px), 720 - top)))
                    self.elements.append(element)
                at += piece.height + BLOCK_GAP


def shared(needs: list[float], width: float) -> list[float]:
    """The columns of a table: what each needs and an equal part of the rest. Where that is more than there is, the wide ones share what the narrow ones leave."""
    if sum(needs) <= width:
        return [need + (width - sum(needs)) / len(needs) for need in needs]
    wide, left = list(needs), width
    for place, number in enumerate(sorted(range(len(needs)), key=needs.__getitem__)):
        wide[number] = min(needs[number], left / (len(needs) - place))
        left -= wide[number]
    return wide


def cells_of(block: TableBlock, evidence: Evidence, units: bool = True) -> list[list[str]]:
    """The cells of a table as the page writes them, column by column. Without `units` for whoever names them in the titles."""
    if block.table is None:
        return [list(texts) for texts in zip(*block.cells)]
    frame, found = evidence.tables[block.table].frame, []
    for column in block.columns:
        held, written = frame[column.column], column if units else column.model_copy(update={"unit": ""})
        years = not column.unit and not column.digits and _are_years(held)
        found.append([_cell(value, written, years) for value in held.head(block.rows).tolist()])
    return found


def _are_years(column: pd.Series) -> bool:
    """Whether the whole numbers of a column are years and no amounts. With a gap among them they are held as decimals."""
    held = column.dropna()
    if pd.api.types.is_float_dtype(held) and len(held) < len(column) and (held % 1 == 0).all():
        held = held.astype("int64")
    return pd.api.types.is_integer_dtype(held) and bool(_years(held))


def _cell(value: Any, column: Any, year: bool = False) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)) or value is pd.NaT:
        return "–"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if year:                                                # 2019, not 2,019
        return str(int(value))
    if isinstance(value, (int, float)):
        digits = column.digits if column.digits is not None else 0 if isinstance(value, int) else usual_digits(value)
        written = number_text(value, digits)
        return with_unit(written, column.unit) if column.unit else written
    return value.strftime("%Y-%m-%d") if hasattr(value, "strftime") else str(value)


def place_page(page: Page, evidence: Evidence, language: str, corner: str, look: list[Entity], aside: bool = False) -> PlacedPage:
    """All elements of a page. `corner` is what stands in its corner; `look` holds the colors of the things in the report.
    `aside`: the source stands on the right, because in this report every page with numbers says on the left what they are out of the whole. Where only a page that was changed
    later does, the source of the others stays where it was.
    A page without a picture is set in the largest type that fits."""
    for growth in GROWTH if not page.pictures() else (1.0,):
        placed = _placed(page, evidence, language, corner, look, growth, aside)
        if not placed.wrong:
            break
    return placed


def _sampled(placer: _Placer, sample: Sample) -> tuple[list[Any], float]:
    """What the numbers of a page are out of the whole, at its bottom left: a pictogram and its words on the line of the source. And where they end."""
    wide, high = pictogram.size_of(sample.icon, MARK)
    start, most = LEFT + wide + MARK_GAP, WIDTH / 2
    words, tall = placer.text("annotation", sample.says, start, most, SIZES["sample"], "text_primary", name="sample")
    if tall > placer.tall("annotation", SIZES["sample"]):
        placer.wrong.append("the words at the foot of the page take more than one line: say only what the numbers on it are out of the whole")
        tall = placer.tall("annotation", SIZES["sample"])
    lower, upper = (baseline_offset_px(line_height_px(SIZES[name], "default")) for name in ("source", "sample"))
    top = round(SOURCE.y + lower - upper)                   # both stand on one line
    takes = math.ceil(text_width_px(words.text, placer.fonts, SIZES["sample"], False) / (1 - verify_settings()["text_placement"]["width_slack_share"])) + 1
    words.box = Box(x=start, y=top, width=min(most, takes), height=tall)
    return [ShapeElement(id="sample_icon", shape="icon", icon=sample.icon, fill=config.color("text_primary"), box=Box(x=LEFT, y=round(top + (tall - high) / 2, 2), width=wide, height=high)), words], start + min(most, takes)


def _placed(page: Page, evidence: Evidence, language: str, said: str, look: list[Entity], growth: float, aside: bool) -> PlacedPage:
    placer = _Placer(page, evidence, language, look, growth)
    title, high = placer.text("title", placer.in_lines(page.title, WIDTH, SIZES["title"]), LEFT, WIDTH, SIZES["title"], "text_primary", bold=True, height=config.slot("evidence", "title").height, name="title")
    kicker, _ = placer.text("kicker", page.kicker, LEFT, WIDTH, SIZES["kicker"], "accent", bold=True, height=config.slot("evidence", "kicker").height, name="kicker")
    head, section = config.slot("evidence", "title"), config.slot("evidence", "kicker")
    step = head.y - section.y if page.kicker else 0
    context, under = [], 0
    if page.context:
        line, tall = placer.text("annotation", placer.in_lines(page.context, WIDTH, SIZES["context"], bold=False), LEFT, WIDTH, SIZES["context"], "text_secondary", name="context")
        most = placer.tall("annotation", SIZES["context"], "0\n0")
        if tall > most:
            placer.wrong.append("the line under the title takes more than two lines: say only what one has to know to read the page")
        context, under = [line], CONTEXT_GAP + min(tall, most)
    rule = max(RULE, round(step + min(high, head.height)) + under + 2 * HEAD_AIR)       # lower where the title takes two lines and something stands under it
    section.y = max(0, (rule - 1 - step - high - under) // 2)       # in the middle above the line. A title of three lines goes back to its writer
    title.box, kicker.box = Box(x=head.x, y=section.y + step, width=head.width, height=high), section
    for line in context:
        line.box = Box(x=LEFT, y=title.box.y + high + CONTEXT_GAP, width=WIDTH, height=under - CONTEXT_GAP)
    corner, _ = placer.text("page_number", str(said), 1152, 80, SIZES["page_number"], "text_secondary", align="right", height=20, name="page_number")
    corner.box, foot = Box(x=1152, y=660, width=80, height=20), [corner]
    place = SOURCE
    if page.sample:
        mark, ends = _sampled(placer, page.sample)
        place, foot = Box(x=ends + FOOT_GAP, y=SOURCE.y, width=SOURCE.x + SOURCE.width - ends - FOOT_GAP, height=SOURCE.height), [*mark, corner]
    if page.source.strip():
        source, _ = placer.text("source", page.source, place.x, place.width, SIZES["source"], "text_secondary", height=place.height, align="right" if aside else "left", name="source")
        source.box, foot = place, [*foot[:-1], source, corner]
    placed = placer.place(TOP + rule - RULE)
    placed.elements = [title, *([kicker] if page.kicker else []), *context, _rule("header_rule", rule), ShapeElement(id="header_accent", box=Box(x=LEFT, y=rule - 1, width=48, height=3), fill=config.color("accent")),
                       *placed.elements, _rule("footer_rule", 652), *foot]
    return placed


def place_cover(story: Story, evidence: Evidence, language: str, made: str = "") -> PlacedPage:
    """The first page: the title, and the day the report was `made`, where that is known. The answer is for the pages, and for whoever presents them."""
    placer = _Placer(Page.model_construct(id="cover"), evidence, language, story.look)
    title, high = placer.text("cover_title", placer.in_lines(story.title, COVER, SIZES["cover_title"]), LEFT, COVER, SIZES["cover_title"], "#FFFFFF", bold=True, name="title")
    said = [(title, high, 28)]
    if made:
        date, below = placer.text("cover_subtitle", made, LEFT, COVER, SIZES["cover_date"], "#D9E2EC", literal=True, name="date")
        said.append((date, below, 52))
    needs, room = sum(height + gap for _element, height, gap in said), 720 - 2 * COVER_TOP      # the bar and its gap, the title, a line between two gaps, the date
    if needs > room:
        placer.wrong.append(f"the words need {needs} px of height but have {room}, about {placer.lines(needs - room)} lines too many: shorten the title")
    y = top = max(COVER_TOP, (720 - needs) // 2)
    elements: list[Any] = [ShapeElement(id="ground", box=Box(x=0, y=0, width=1280, height=720), fill=config.color("cover_bg")),
                           ShapeElement(id="edge", box=Box(x=0, y=0, width=12, height=720), fill=config.color("cover_accent")),
                           ShapeElement(id="title_bar", box=Box(x=LEFT, y=top, width=72, height=4), fill=config.color("cover_accent"))]
    for element, height, gap in said:
        y = min(700, y + gap)
        element.box = Box(x=LEFT, y=y, width=COVER, height=max(1, min(height, 720 - y)))
        elements.append(element)
        y += height
    if made:
        elements.append(ShapeElement(id="title_rule", shape="line", box=Box(x=LEFT, y=min(719, top + 28 + high + 26), width=WIDTH, height=1), line="#2B4A66"))
    return PlacedPage(elements, {}, placer.wrong)


def _rule(name: str, y: float) -> ShapeElement:
    return ShapeElement(id=name, shape="line", box=Box(x=LEFT, y=y, width=WIDTH, height=1), line=config.color("border"))


def build_deck(story: Story, evidence: Evidence, language: str, made: str = "", draft: bool = False) -> tuple[DeckSpec, dict[str, tuple[int, int]], dict[str, list[str]]]:
    """The deck, the size of every picture, and what does not fit, per page id. A `draft` says so beside the number of every page."""
    cover, answer = place_cover(story, evidence, language, made), fill(story.answer, evidence)
    slides = [Slide(id="S01", kind="cover", layout="authored", elements=cover.elements, notes=answer.text, fact_ids=list(dict.fromkeys([*_named(cover), *(name for _, _, name in answer.spans)])))]
    sizes, wrong, aside = {}, {"cover": cover.wrong} if cover.wrong else {}, all(page.sample for page in story.pages if page.draws_data()) and any(page.sample for page in story.pages)
    for number, page in enumerate(story.pages, start=2):
        corner = f"{config.phrase(language, 'deck', 'draft')} · {number}" if draft else str(number)
        placed, notes = place_page(page, evidence, language, corner, story.look, aside), fill(page.notes, evidence)
        sizes.update(placed.pictures)
        if placed.wrong:
            wrong[page.id] = placed.wrong
        slides.append(Slide(id=f"S{number:02d}", kind=next((KIND_OF_PART[part] for part in page.part if part in KIND_OF_PART), "evidence"),
                            layout="authored", elements=placed.elements, notes=notes.text,
                            fact_ids=list(dict.fromkeys([*_named(placed), *(name for _, _, name in notes.spans)]))))
    return DeckSpec(language=language, title=fill(story.title, evidence).text, slides=slides), sizes, wrong


def _named(placed: PlacedPage) -> list[str]:
    """The facts on a page, each once."""
    return list(dict.fromkeys(name for element in placed.elements for name in getattr(element, "fact_ids", [])))
