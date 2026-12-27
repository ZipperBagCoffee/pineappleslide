"""Fills a slide layout's slots: the one place that turns "a title, some points, a picture"
into positioned elements. Positions come from registry/layouts.yaml, sizes and colors
from the theme, fixed wording from the language file.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from .. import config
from ..render.style import baseline_offset_px, line_height_px
from ..render.textfit import fit_text, keeps_words, line_breaks, text_width_px
from ..specs import CANVAS_HEIGHT, CANVAS_WIDTH, Box, FigureElement, ShapeElement, Slide, SpecError, TextElement
from .wording import ascii_minus

WHITE = "#FFFFFF"
TEXT_LAYOUTS = ("conclusion", "checks_text", "limits", "next_steps", "appendix_text")

# Geometry inside the slots of registry/layouts.yaml, in canvas px (engine defaults).
CARD_GAP, CARD_PAD_X, CARD_PAD_Y = 20, 20, 16
CONTEXT_SEPARATOR = " · "                   # between the statements of a card's context
CARD_NAME_GAP = 6                           # between the name of a card and its number
STRIP_MIN_HEIGHT, STRIP_GAP = 144, 16       # the metric strip is as high as its cards need, up to its slot
METRIC_SIZES_PT = (33, 30, 27, 24)          # whole pixels: 44, 40, 36, 32
HERO_SIZES_PT = (54, 48, 42, 36, 33)        # the number of the title: 72, 64, 56, 48, 44 px
HERO_WIDTH = 1.5                            # its card, in widths of the other cards
FOCUS_SIZES_PT = (54, 48, 42, 36, 33, 30, 27, 24)
ANSWER_SIZE_PT = 22                         # title 28 pt / 1.25, the smallest title:body ratio of the theme's source
ROW_GAP, TAG_WIDTH = 8, 200
PANEL_PAD = 24
NOTE_TOP, NOTE_HEIGHT = 140, 496            # the note card starts where every other card does
PANEL_MIN_HEIGHT = 200
TABLE_COLUMNS = (3, 4)                      # method, purpose, role and assumption; or method, purpose, section, role
TABLE_HEADER_HEIGHT, CELL_PAD_X, CELL_PAD_Y = 36, 16, 5       # ten rows fit when half of them take two lines


@dataclass
class Metric:
    """One card of the executive summary: a number with its name and what it is read against."""

    name: str
    value: str
    context: list[str]                      # segments, most important first
    fact_id: str
    context_fact_id: str | None = None      # when the context states another fact


@dataclass
class Takeaway:
    """One row of the executive summary."""

    tag: str
    text: str
    fact_id: str | None = None
    second_fact_id: str | None = None       # when the text also states another fact
    role: str = "body"                      # "action" for a thing to do


@dataclass
class Points:
    """The items of one panel, with the fact each item states (None: it states no single fact)."""

    heading: str
    items: list[str]
    fact_ids: list[str] = field(default_factory=list)


# The chrome uses filled rectangles and separate rules for HTML and Office parity.
def _rect(name, x, y, width, height, token):
    return ShapeElement(id=name, box=Box(x=x, y=y, width=width, height=height), fill=config.color(token))


def _rule(name, x, y, width, height=1, color=None):
    return ShapeElement(id=name, box=Box(x=x, y=y, width=width, height=height),
                        shape="line", line=color or config.color("border"))


def _text(element_id: str, role: str, box: Box, text: str, *, color: str, bold: bool = False,
          bullet: bool = False, align: str = "left", fact_ids: list[str] | None = None) -> TextElement:
    return TextElement(id=element_id, role=role, box=box, text=ascii_minus(text), font_size_pt=config.font_size(role),
                       bold=bold, bullet=bullet, color=color, align=align, fact_ids=fact_ids or [])


def _fit(element, language, slide_id=""):
    return fit_text(element, tuple(config.fonts_for(language)), "default", slide_id, **line_breaks(language))


def _place(element, language, slide_id="") -> int:
    """Set the element's size, trim its box to the text and return the whole-pixel height it takes."""
    fit = _fit(element, language, slide_id)
    element.font_size_pt = fit.font_size_pt
    height = math.ceil(fit.text_height_px)
    element.box.height = height
    return height


def fits_one_line(role: str, slot: Box, text: str, language: str, *, bold: bool = False) -> bool:
    fit = _fit(_text("probe", role, slot, text, color="#000000", bold=bold), language)
    return fit.fits and len(fit.lines) == 1


def fits_takeaway(text: str, language: str) -> bool:
    """Does a row of the executive summary hold this action in two lines, at its full size?"""
    slot, size = config.slot("executive_summary", "takeaways"), config.font_size("action")
    box = Box(x=0, y=0, width=slot.width - 2 * PANEL_PAD - TAG_WIDTH, height=2 * math.ceil(line_height_px(size, "default")) + 2)
    fit = _fit(_text("probe", "action", box, text, color="#000000"), language)
    return fit.fits and len(fit.lines) <= 2 and fit.font_size_pt == size


def title_fits_one_line(title: str, language: str) -> bool:
    return fits_one_line("title", config.slot("evidence", "title_one_line"), title, language, bold=True)


def settle_header(slide: Slide, language: str) -> bool:
    """A subtitle is only shown under a one-line title. A title that wraps takes the header alone.

    Returns whether the slide has a subtitle now. Called again after a title was reworded.
    """
    title = next(e for e in slide.elements if e.id == "title")
    subtitle = next((e for e in slide.elements if e.id == "subtitle" and e.role == "subtitle"), None)
    if subtitle is None:
        return False
    if title_fits_one_line(title.text, language):
        title.box = config.slot(slide.layout, "title_one_line")
        return True
    title.box = config.slot(slide.layout, "title")
    slide.elements.remove(subtitle)
    return False


def _header(layout, language, title, *, kicker, subtitle=None, fact_ids=None, subtitle_fact_ids=None):
    """(title, the rest): the title comes first on every slide, then the picture."""
    rest = [
        _text("kicker", "kicker", config.slot(layout, "kicker"), config.phrase(language, "kickers", kicker),
              color=config.color("accent"), bold=True),
        _rule("header_rule", 48, 130, 1184),
        _rect("header_accent", 48, 129, 48, 3, "accent"),
        _rule("footer_rule", 48, 652, 1184),
    ]
    if subtitle:
        rest.append(_text("subtitle", "subtitle", config.slot(layout, "subtitle"), subtitle,
                          color=config.color("text_secondary"), fact_ids=subtitle_fact_ids))
    return _text("title", "title", config.slot(layout, "title"), title, color=config.color("text_primary"), bold=True,
                 fact_ids=fact_ids), rest


def _footer(layout, language, page, source=None, source_fact_ids=None):
    secondary = config.color("text_secondary")
    elements = []
    if source:
        elements.append(_text("source", "source", config.slot(layout, "source"),
                              config.phrase(language, "deck", "source", source=source), color=secondary,
                              fact_ids=source_fact_ids))
    elements.append(_text("page_number", "page_number", config.slot(layout, "page_number"), str(page),
                          color=secondary, align="right"))
    return elements


def _slide(slide_id, layout, language, elements, **kwargs):
    slide = Slide(id=slide_id, kind=config.layout_kind(layout), layout=layout, elements=elements, **kwargs)
    settle_header(slide, language)
    return slide


def cover_slide(slide_id: str, title: str, subtitle: str | None = None) -> Slide:
    elements = [
        _rect("background", 0, 0, CANVAS_WIDTH, CANVAS_HEIGHT, "cover_bg"),
        _text("title", "cover_title", config.slot("cover", "cover_title"), title, color=WHITE, bold=True),
        _rect("cover_edge", 0, 0, 12, CANVAS_HEIGHT, "cover_accent"),
        _rect("cover_accent_bar", 48, 210, 72, 4, "cover_accent"),
        _rule("cover_divider", 48, 386, 1184, color="#2B4B6B"),
    ]
    if subtitle:
        elements.append(_text("subtitle", "cover_subtitle", config.slot("cover", "cover_subtitle"), subtitle,
                              color="#D9E2EC"))
    return Slide(id=slide_id, kind="cover", layout="cover", elements=elements)


def section_slide(slide_id: str, language: str, *, badge: str, title: str, page: int, answer: str | None = None,
                  agenda: list[str] | None = None, current: int = 0, fact_ids: list[str] | None = None) -> Slide:
    """Opens a part of a long deck: which part it is, the question it answers, and where it sits in the deck."""
    layout = "section_divider"
    primary, secondary = config.color("text_primary"), config.color("text_secondary")
    elements = [
        _text("title", "cover_title", config.slot(layout, "section_title"), title, color=primary, bold=True),
        _rect("section_edge", 0, 0, 12, CANVAS_HEIGHT, "accent"),
        _text("section_badge", "kicker", config.slot(layout, "section_badge"), badge, color=config.color("accent"), bold=True),
        _rule("section_rule", 48, 394, 1184),
    ]
    if answer:
        elements.append(_text("answer", "cover_subtitle", config.slot(layout, "answer"), answer, color=secondary,
                              fact_ids=fact_ids))
    if agenda:
        strip = config.slot(layout, "agenda")
        width = (strip.width - CARD_GAP * (len(agenda) - 1)) // len(agenda)
        for index, part in enumerate(agenda):
            x, here = strip.x + index * (width + CARD_GAP), index == current
            elements.append(_rect(f"agenda_bar_{index + 1}", x, strip.y, width, 3, "accent" if here else "border"))
            elements.append(_text(f"agenda_{index + 1}", "label", Box(x=x, y=strip.y + 14, width=width, height=strip.height - 14),
                                  part, color=primary if here else secondary, bold=here))
    elements.extend(_footer(layout, language, page))
    slide = Slide(id=slide_id, kind="section", layout=layout, elements=elements, fact_ids=fact_ids or [])
    for element in elements:
        if element.id.startswith("agenda_") and isinstance(element, TextElement):
            # A label that fits gets a box of its own height. One that does not keeps the whole slot and its full text,
            # and the deck check reports it (verify/lint.py).
            _fit_slot(slide, element, language)
    return slide


def content_slide(
    slide_id: str,
    layout: str,
    language: str,
    *,
    title: str,
    page: int,
    kicker: str | None = None,              # section name above the title; default: the one of the slide kind
    subtitle: str | None = None,            # shown when the title takes one line
    points: list[str] | None = None,        # bullet points for the body slot
    figure_id: str | None = None,           # picture for the figure slot
    figure_alt: str = "",
    notes: list[str] | None = None,         # short notes for the annotation slot, one paragraph each
    focus: Metric | None = None,            # the large number of the focus slot
    source: str | None = None,
    fact_ids: list[str] | None = None,
    subtitle_fact_ids: list[str] | None = None,
    source_fact_ids: list[str] | None = None,
    sub_question_id: str | None = None,
) -> Slide:
    """A slide of one picture, bullet points or both. Gives an error when content is offered for a slot the layout lacks."""
    slots = config.load_layouts()["layouts"][layout]["slots"]
    for name, value in (("body", points), ("figure", figure_id), ("annotation", notes), ("focus", focus)):
        if value and name not in slots:
            raise SpecError(f"slide {slide_id}: layout {layout!r} has no {name} slot (slots: {', '.join(slots)})")

    primary = config.color("text_primary")
    heading, header = _header(layout, language, title, kicker=kicker or config.layout_kind(layout), subtitle=subtitle,
                              fact_ids=fact_ids, subtitle_fact_ids=subtitle_fact_ids)
    elements: list = [heading]
    if figure_id:
        elements.append(FigureElement(id="figure", box=config.slot(layout, "figure"), figure_id=figure_id,
                                      alt_text=figure_alt or title))
    elements.extend(header)
    if layout == "conclusion_with_figure" and figure_id and points:
        elements.append(_rule("split_rule", 608, 156, 1, 468))
    if points:
        if layout in TEXT_LAYOUTS:
            elements.extend([
                _rect("body_panel", 48, 140, 1184, 500, "panel"),
                _rect("body_accent", 48, 140, 4, 500, "accent"),
                _rule("body_top_rule", 52, 140, 1180),
                _rule("body_bottom_rule", 52, 639, 1180),
            ])
        elements.append(_text("body", "bullets", config.slot(layout, "body"), "\n".join(points), color=primary,
                              bullet=True, fact_ids=fact_ids))
    if focus:
        elements.extend(_focus_panel(focus, language, bool(notes)))
    if notes:
        if layout == "evidence_note":
            slot = config.slot(layout, "annotation")
            elements.append(_rect("note_bar", 48, slot.y, 4, slot.height, "accent"))
        if layout == "evidence":
            elements.extend([
                _rect("note_panel", 948, NOTE_TOP, 284, NOTE_HEIGHT, "panel"),
                _rect("note_accent", 948, NOTE_TOP, 284, 3, "accent"),
                _rule("note_bottom_rule", 948, NOTE_TOP + NOTE_HEIGHT - 1, 284),
            ])
        elements.append(_text("annotation", "annotation", config.slot(layout, "annotation"), "\n".join(notes),
                              color=primary, bullet=layout == "evidence" and len(notes) > 1, fact_ids=fact_ids))
    elements.extend(_footer(layout, language, page, source, source_fact_ids))
    return _slide(slide_id, layout, language, elements, fact_ids=fact_ids or [], sub_question_id=sub_question_id)


def _focus_panel(focus, language, noted):
    """A panel as high as the picture beside it: the name of the number, the number, and what it is read against.
    Centered when it is alone, and at the top when notes follow."""
    slot, figure = config.slot("evidence_focus", "focus"), config.slot("evidence_focus", "figure")
    ids = list(dict.fromkeys(filter(None, (focus.context_fact_id, focus.fact_id))))
    room = Box(x=slot.x, y=slot.y, width=slot.width, height=slot.height)
    name = _text("focus_name", "kpi_label", room.model_copy(), focus.name, color=config.color("text_primary"), bold=True,
                 fact_ids=[focus.fact_id])
    value = _text("focus_value", "kpi_value", room.model_copy(), focus.value, color=config.color("accent"), bold=True,
                  fact_ids=[focus.fact_id])
    context = _text("focus_context", "kpi_label", room.model_copy(), " · ".join(focus.context),
                    color=config.color("text_secondary"), fact_ids=ids)
    for size_pt in FOCUS_SIZES_PT:
        value.font_size_pt = float(size_pt)
        fit = _fit(value, language)
        if fit.fits and len(fit.lines) == 1 and fit.font_size_pt == size_pt:
            break
    texts = [element for element in (name, value, context) if element.text]
    heights = [_place(element, language) for element in texts]
    used = sum(heights) + CARD_NAME_GAP * (len(texts) - 1)
    y = slot.y if noted else figure.y + (figure.height - used) // 2
    for element, height in zip(texts, heights):
        element.box.y = y
        y += height + CARD_NAME_GAP
    left = slot.x - CARD_PAD_X
    return [_rect("focus_panel", left, figure.y, slot.width + 2 * CARD_PAD_X, figure.height, "panel"),
            _rect("focus_accent", left, figure.y, slot.width + 2 * CARD_PAD_X, 3, "accent"), *texts]


# ---------------------------------------------------------------- executive summary

def _card_texts(metrics, language, widths, segments, sizes):
    """(name, value, context) elements of each card at the origin, or None when a value does not fit at its size.
    The context stands in one line, its statements separated by CONTEXT_SEPARATOR."""
    cards = []
    for metric, card_width, size_pt in zip(metrics, widths, sizes):
        width = card_width - 2 * CARD_PAD_X
        primary, secondary = config.color("text_primary"), config.color("text_secondary")
        box = Box(x=0, y=0, width=width, height=CANVAS_HEIGHT)
        name = _text("name", "kpi_label", box.model_copy(), metric.name, color=primary, bold=True, fact_ids=[metric.fact_id])
        value = _text("value", "kpi_value", box.model_copy(), metric.value, color=config.color("accent"), bold=True,
                      fact_ids=[metric.fact_id])
        value.font_size_pt = float(size_pt)
        fit = _fit(value, language)
        if not fit.fits or len(fit.lines) > 1 or fit.font_size_pt != size_pt:
            return None
        context = _text("context", "kpi_label", box.model_copy(), _context_line(metric.context[:segments]), color=secondary,
                        fact_ids=list(dict.fromkeys([metric.context_fact_id or metric.fact_id, metric.fact_id])))
        cards.append((name, value, context))
    return cards


def _context_line(segments):
    """The statements of a context in one line. A context taken from another summary may hold one statement per line."""
    return CONTEXT_SEPARATOR.join(segments).replace("\n", CONTEXT_SEPARATOR)


def _card_rows(cards, language, room, separate):
    """Heights of the name, number and context rows across the cards, or None when they need more than `room`.

    separate: when a context does not fit in one line, every card starts each statement on a line of its own, so that a
    comparison and its sample are not run together and stand in the same order in all cards."""
    contexts = [card[2] for card in cards]
    if separate and any(len(_fit(context, language).lines) > 1 for context in contexts):
        for context in contexts:
            context.text = context.text.replace(CONTEXT_SEPARATOR, "\n")
    rows = [max(_place(card[row], language) for card in cards) for row in range(3)]
    return rows if 2 * CARD_PAD_Y + sum(rows) + CARD_NAME_GAP <= room else None


def _card_widths(strip, count, hero):
    """Equal cards, or a wider first one. The first card takes what rounding leaves."""
    room = strip.width - CARD_GAP * (count - 1)
    other = int(room // (count - 1 + (HERO_WIDTH if hero else 1)))
    return [room - other * (count - 1) if hero else other, *[other] * (count - 1)]


def _metric_cards(metrics, language, title_fact_ids=()):
    """The strip of cards at the largest number sizes that fit. When the texts need more room the last card goes first,
    then the last segment of the contexts. Statements on lines of their own may make the numbers smaller, but they never
    cost a card or a segment: then the contexts run on. Names and contexts start on the same lines across the strip, and
    the numbers stand on one baseline. The number the title states comes first and is set larger, on a filled card."""
    strip = config.slot("executive_summary", "metrics")
    metrics = sorted(metrics, key=lambda m: m.fact_id not in title_fact_ids)
    hero = metrics[0].fact_id in title_fact_ids
    for segments in range(max(1, *(len(m.context) for m in metrics)), 0, -1):
        for count in range(len(metrics), 0, -1):
            widths = _card_widths(strip, count, hero)
            if count == 1 and len(metrics) > 1 and segments > 1:
                continue                    # a pair of cards with less context says more than a single card
            sizes = [(size, first) for size in METRIC_SIZES_PT for first in (HERO_SIZES_PT if hero else (size,))]
            for separate, (size_pt, first_pt) in ((separate, pair) for separate in (True, False) for pair in sizes):
                cards = _card_texts(metrics[:count], language, widths, segments, [first_pt, *[size_pt] * (count - 1)])
                if cards is None:
                    continue
                rows = _card_rows(cards, language, strip.height, separate)
                if rows:
                    return _draw_cards(cards, strip, widths, rows, hero)
    raise SpecError(f"no metric fits a card: {[(m.name, m.value) for m in metrics]}")


def _draw_cards(cards, strip, widths, rows, hero):
    elements = []
    used = sum(rows) + CARD_NAME_GAP
    strip_height = max(STRIP_MIN_HEIGHT, 2 * CARD_PAD_Y + used)
    x = strip.x

    def baseline(value):
        return baseline_offset_px(line_height_px(value.font_size_pt, "default"))

    lowest = max(baseline(card[1]) for card in cards)
    for index, (card, width) in enumerate(zip(cards, widths)):
        prefix, filled = f"card_{index + 1}", hero and index == 0
        elements.append(_rect(f"{prefix}_panel", x, strip.y, width, strip_height, "accent" if filled else "panel"))
        elements.append(_rect(f"{prefix}_accent", x, strip.y, width, 3,
                              "cover_accent" if filled else "accent" if index == 0 else "context_line"))
        y = strip.y + (strip_height - used) // 2
        for element, height, gap in zip(card, rows, (CARD_NAME_GAP, 0, 0)):
            shift = round(lowest - baseline(element)) if element.id == "value" else 0
            element.id = f"{prefix}_{element.id}"
            element.box = Box(x=x + CARD_PAD_X, y=y + shift, width=element.box.width, height=height - shift)
            if filled:
                element.color = WHITE
            if element.text:
                elements.append(element)
            y += height + gap
        x += width + CARD_GAP
    return elements


def _takeaway_rows(takeaways, language, top):
    """One full-width row per takeaway: what kind of statement it is, then the statement."""
    slot = config.slot("executive_summary", "takeaways")
    area = Box(x=slot.x, y=top, width=slot.width, height=slot.y + slot.height - top)
    height = (area.height - ROW_GAP * (len(takeaways) - 1)) // len(takeaways)
    elements = []
    # A tag is smaller than its text, so it starts lower to stand on the same baseline.
    shift = round(baseline_offset_px(line_height_px(config.font_size("body"), "default"))
                  - baseline_offset_px(line_height_px(config.font_size("label"), "default")))
    for index, row in enumerate(takeaways):
        y, prefix = area.y + index * (height + ROW_GAP), f"takeaway_{index + 1}"
        left = area.x + PANEL_PAD + TAG_WIDTH
        body = _text(f"{prefix}_text", row.role, Box(x=left, y=y, width=area.x + area.width - PANEL_PAD - left, height=height),
                     row.text, color=config.color("text_primary"), fact_ids=[fid for fid in (row.fact_id, row.second_fact_id) if fid])
        used = _place(body, language)
        body.box.y = y + max(0, (height - used) // 2)
        elements.extend([_rect(f"{prefix}_bar", area.x, y, 4, height, "accent"),
                         _rule(f"{prefix}_rule", area.x + 4, y + height - 1, area.width - 4)])
        if index == 0 or row.tag != takeaways[index - 1].tag:        # one label stands for the rows of its kind below it
            elements.append(_text(f"{prefix}_tag", "label", Box(x=area.x + PANEL_PAD, y=body.box.y + shift, width=TAG_WIDTH - 16,
                                                                height=30), row.tag, color=config.color("accent"), bold=True))
        elements.append(body)
    return elements


def executive_slide(slide_id: str, language: str, *, title: str, page: int, metrics: list[Metric],
                    takeaways: list[Takeaway], fact_ids: list[str], subtitle: str | None = None,
                    subtitle_fact_ids: list[str] | None = None, source: str | None = None) -> Slide:
    """The answer in context: metric cards, then what supports the answer, what to decide and what to keep in mind."""
    layout = "executive_summary"
    heading, header = _header(layout, language, title, kicker="conclusion", subtitle=subtitle, fact_ids=fact_ids,
                              subtitle_fact_ids=subtitle_fact_ids)
    cards = _metric_cards(metrics, language, fact_ids)
    bottom = max(e.box.y + e.box.height for e in cards)
    elements = [heading, *header, *cards, *_takeaway_rows(takeaways, language, bottom + STRIP_GAP),
                *_footer(layout, language, page, source)]
    return _slide(slide_id, layout, language, elements, fact_ids=fact_ids)


# ---------------------------------------------------------------- other executive layouts

def decision_slide(slide_id: str, language: str, *, title: str, page: int, decision: Points, limits: Points) -> tuple[Slide, bool]:
    """Two panels filled from the top. Also returns whether both texts fit at one shared size.

    The decision panel holds things to do. When it carries fact ids, its numbers must come from those facts and its verbs
    are not read as findings (role "action", verify/numbers.py)."""
    layout = "decision_and_limits"
    heading, header = _header(layout, language, title, kicker="limits")
    elements, bodies = [heading, *header], []
    for name, content, accent in (("decision", decision, "accent"), ("limits", limits, "context_line")):
        box = config.slot(layout, name)
        x, width = box.x + PANEL_PAD, box.width - 2 * PANEL_PAD
        role = "action" if name == "decision" and content.fact_ids else "bullets"
        body = _text(f"{name}_body", role, Box(x=x, y=box.y + 66, width=width, height=box.height - 66 - PANEL_PAD),
                     "\n".join(content.items), color=config.color("text_primary"), bullet=True, fact_ids=content.fact_ids)
        bodies.append(body)
        elements.extend([
            _rect(f"{name}_panel", box.x, box.y, box.width, box.height, "panel"),
            _rect(f"{name}_accent", box.x, box.y, box.width, 3, accent),
            _text(f"{name}_heading", "label", Box(x=x, y=box.y + 22, width=width, height=30), content.heading,
                  color=config.color("accent"), bold=True),
            body,
        ])
    size = min(_fit(body, language).font_size_pt for body in bodies)
    for body in bodies:
        body.font_size_pt = size
    fitted = [_fit(body, language) for body in bodies]
    fits = all(fit.fits for fit in fitted)
    if fits:
        # Both panels end where the longer text does.
        used = math.ceil(max(fit.text_height_px for fit in fitted)) + 2
        for body in bodies:
            body.box.height = used
        for element in elements:
            if element.id in ("decision_panel", "limits_panel"):
                element.box.height = max(PANEL_MIN_HEIGHT, 66 + used + PANEL_PAD)
    elements.extend(_footer(layout, language, page))
    return _slide(slide_id, layout, language, elements), fits


def _table_text(element_id, role, column, box, text):
    """One cell: the header and the first column are bold, the first two columns in the primary color."""
    strong = role == "table_header" or column == 0
    return _text(element_id, role, box, text, bold=strong,
                 color=config.color("text_primary" if strong or column == 1 else "text_secondary"))


def _column_widths(rows, total, language):
    """Widths that follow the lines the texts are drawn in. Every column holds its longest word. When the texts do not all
    fit in one line, the width goes where it takes lines out of the table; among tables of equal height the one with the
    fewest words alone on a last line, then the fewest lines, then the most air in its tightest column is taken. Air is the
    width a column could lose without a further line in a cell. `rows`: the header first. A cell may hold lines of its own
    ("\\n"): it is as wide as the longest."""
    fonts = tuple(config.fonts_for(language))
    known = {}

    def measured(text, column, index):
        """The width of the longest line of its own in one cell."""
        size = config.font_size("table_header" if index == 0 else "table_cell")
        return max(text_width_px(line, fonts, size, bold=index == 0 or column == 0) for line in text.split("\n"))

    def lines(index, column, width):
        key = index, column, width
        if key not in known:
            box = Box(x=0, y=0, width=max(1, width - 2 * CELL_PAD_X), height=CANVAS_HEIGHT)
            role = "table_header" if index == 0 else "table_cell"
            known[key] = _fit(_table_text("probe", role, column, box, rows[index][column]), language).lines
        return known[key]

    def heights(widths):
        return [max(len(lines(i, c, w)) for c, w in enumerate(widths)) for i in range(len(rows))]

    def cost(widths):
        cells = [lines(i, c, w) for i in range(len(rows)) for c, w in enumerate(widths)]
        air = min(width - needed for width, needed in zip(widths, narrowest(widths)))
        return (sum(heights(widths)), sum(len(cell) > 1 and len(cell[-1].split()) == 1 for cell in cells),
                sum(map(len, cells)), -air)

    def width_for(index, column, count, low, high=None):
        """The smallest width from `low` at which a cell takes at most `count` lines, or `high` when none does: the width
        of its text in one line, or all of the table."""
        high = max(low, min(wanted[column], int(total)) if high is None else high)
        while low < high:
            middle = (low + high) // 2
            low, high = (low, middle) if len(lines(index, column, middle)) <= count else (middle + 1, high)
        return low

    def narrowest(widths):
        """The narrowest columns that keep the number of lines of every cell."""
        return [max(width_for(i, column, len(lines(i, column, width)), min(least[column], width), width) for i in range(len(rows)))
                for column, width in enumerate(widths)]

    def settled(widths):
        """The same number of lines in every cell from the narrowest columns, and what that frees as equal air."""
        return shared(narrowest(widths), [1] * len(widths))

    def shared(widths, weights=None):
        """The widths with the rest of the table's width divided by the weights, or by what each text lacks for one line.
        The last column takes what rounding leaves."""
        weights = weights or [max(0, high - width) for width, high in zip(widths, wanted)]
        rest = total - sum(widths)
        whole = [int(w + rest * weight / sum(weights)) for w, weight in zip(widths, weights)][:-1]
        return [*whole, int(total) - sum(whole)]

    least, wanted = [], []
    for column, cells in enumerate(zip(*rows)):
        pad = 2 * CELL_PAD_X + 8                    # and a few pixels for the slack line breaking keeps
        least.append(math.ceil(pad + max(measured(word, column, i) for i, text in enumerate(cells) for word in text.split() or [""])))
        wanted.append(math.ceil(pad + max(measured(text, column, i) for i, text in enumerate(cells))))
    if sum(wanted) <= total:
        return shared(wanted, [1] * len(wanted))
    if sum(least) >= total:
        return shared(least, [0] * (len(least) - 1) + [1])

    # From the narrowest columns, take the step that saves the most lines for its width, as long as one is affordable.
    widths = least
    while True:
        now, steps = heights(widths), []
        for index, height in enumerate(now):
            if height > 1:
                step = [width_for(index, column, height - 1, width) for column, width in enumerate(widths)]
                extra = sum(step) - sum(widths)
                if 0 < extra <= total - sum(widths):
                    steps.append(((sum(now) - sum(heights(step))) / extra, step))
        if not steps:
            break
        widths = max(steps, key=lambda pair: pair[0])[1]
    options, rest = [shared(least), shared(widths)], total - sum(widths)
    for column, (width, high) in enumerate(zip(widths, wanted)):        # or first to one column, up to its longest text
        if width < high:
            options.append(shared([*widths[:column], min(high, int(width + rest)), *widths[column + 1:]]))
    return min([*map(settled, options), *options], key=cost)


def methods_slide(slide_id: str, language: str, *, title: str, page: int, header: tuple[str, ...],
                  rows: list[tuple[str, ...]]) -> tuple[Slide, int]:
    """One table row per method. Also returns how many rows found room.

    The columns are method, purpose, role and assumption. A report of several sections adds a column that names the
    sections of each method: method, purpose, section, role. A cell with one statement per line runs them on, set apart by
    CONTEXT_SEPARATOR, when the lines would leave a row without room."""
    if len(header) not in TABLE_COLUMNS or any(len(texts) != len(header) for texts in rows):
        raise SpecError(f"slide {slide_id}: a methods table has 3 or 4 columns, and every row fills them all")
    layout = "methods_table"
    heading, chrome = _header(layout, language, title, kicker="methods")
    table = config.slot(layout, "table")
    columns = _column_widths([header, *rows], table.width, language)

    def cells(texts, prefix, role, y, height):
        x, made = table.x, []
        for column, (text, width) in enumerate(zip(texts, columns)):
            made.append(_table_text(f"{prefix}_{column + 1}", role, column,
                                    Box(x=x + CELL_PAD_X, y=y, width=width - 2 * CELL_PAD_X, height=height), text))
            x += width
        return made

    line = math.ceil(line_height_px(config.font_size("table_header"), "default"))
    pad = (TABLE_HEADER_HEIGHT - line) // 2
    names = cells(header, "head", "table_header", table.y + pad, table.height - 2 * pad)
    top = max(TABLE_HEADER_HEIGHT, max(_place(cell, language) for cell in names) + 2 * pad)      # a long name takes two lines
    elements = [heading, *chrome, _rect("table_header", table.x, table.y, table.width, top, "panel"), *names]
    y, placed = table.y + top, 0
    # A table that leaves height unused gives it to its rows, up to one line of air between two texts.
    used = sum(max(_place(cell, language) for cell in cells(texts, "probe", "table_cell", 0, CANVAS_HEIGHT)) for texts in rows)
    spare = (table.height - top - used) // (2 * len(rows)) if rows else 0
    air = max(CELL_PAD_Y, min(line // 2, int(spare)))
    for texts in rows:
        row = cells(texts, f"row_{placed + 1}", "table_cell", y + air, table.y + table.height - y - 2 * air)
        height = max(_place(cell, language) for cell in row) + 2 * air
        if placed and y + height > table.y + table.height:
            break
        elements.extend([*row, _rule(f"row_{placed + 1}_rule", table.x, y + height - 1, table.width)])
        y, placed = y + height, placed + 1
        if table.y + table.height - y < line + 2 * air:
            break
    if placed < len(rows) and any("\n" in text for texts in rows for text in texts):
        return methods_slide(slide_id, language, title=title, page=page, header=header,
                             rows=[tuple(text.replace("\n", CONTEXT_SEPARATOR) for text in texts) for texts in rows])
    for part in elements[1 + len(chrome):]:
        part.table = "table"
    elements.extend(_footer(layout, language, page))
    return _slide(slide_id, layout, language, elements), placed


def compare_slide(slide_id: str, language: str, *, title: str, page: int, figure_ids: tuple[str, str], takeaway: str,
                  subtitle: str | None = None, source: str | None = None, fact_ids: list[str] | None = None,
                  takeaway_fact_ids: list[str] | None = None, sub_question_id: str | None = None) -> Slide:
    """Two pictures drawn at the size of their slots, and one line that says what the pair shows."""
    layout = "two_panel_compare"
    heading, header = _header(layout, language, title, kicker="evidence", subtitle=subtitle, fact_ids=fact_ids)
    elements = [heading]
    for name, figure_id in zip(("figure_left", "figure_right"), figure_ids, strict=True):
        elements.append(FigureElement(id=name, box=config.slot(layout, name), figure_id=figure_id, alt_text=title))
    elements.extend([*header, _text("takeaway", "annotation", config.slot(layout, "takeaway"), takeaway,
                                    color=config.color("text_primary"), fact_ids=takeaway_fact_ids),
                     *_footer(layout, language, page, source)])
    return _slide(slide_id, layout, language, elements, fact_ids=fact_ids or [], sub_question_id=sub_question_id)


# ---------------------------------------------------------------- fitting of bullet and note cards

def _fit_slot(slide, element, language):
    fit = _fit(element, language, slide.id)
    if fit.fits:
        element.font_size_pt = fit.font_size_pt
        # Allow for rounding when the fitted deck is serialized and measured again.
        element.box.height = min(element.box.height, math.ceil(fit.text_height_px) + 2)
    return fit.fits


def fit_body(slide, language):
    """Set the points from the top of the slot, where every other slide starts, and end their card with them.

    An answer is set larger than a list of checks: the size follows what the text is, not how much room is left."""
    elements = {e.id: e for e in slide.elements}
    body = elements["body"]
    if slide.kind == "checks":
        body.role = "status"
    sizes = [config.font_size(body.role)]
    if slide.layout == "conclusion":
        sizes.insert(0, ANSWER_SIZE_PT)
    for size_pt in sizes:
        body.font_size_pt = float(size_pt)
        if _fit_slot(slide, body, language):
            break
    else:
        return False
    if "body_panel" in elements:
        panel = elements["body_panel"].box
        height = body.box.height + 2 * (body.box.y - panel.y)       # as much space below the text as above it
        for name in ("body_panel", "body_accent"):
            elements[name].box.height = height
        elements["body_bottom_rule"].box.y = panel.y + height - 1
    return True


def fit_annotation(slide, language):
    """Fit the notes into their place. A side card and the bar of a strip end with the text."""
    elements = {e.id: e for e in slide.elements}
    note = elements.get("annotation")
    if note is not None and slide.layout == "evidence_note":
        fits = _fit_slot(slide, note, language)
        elements["note_bar"].box.height = note.box.height
        return fits
    if note is not None and slide.layout == "evidence_focus":
        # The number and its notes are one group, in the middle of the panel.
        fits = _fit_slot(slide, note, language)
        group = [e for e in slide.elements if e.id in ("focus_name", "focus_value", "focus_context")]
        panel, top = elements["focus_panel"].box, group[0].box.y
        note.box.y = group[-1].box.y + group[-1].box.height + PANEL_PAD
        used = note.box.y + note.box.height - top
        for element in (*group, note):
            element.box.y += max(top, panel.y + (panel.height - used) // 2) - top
        return fits
    if slide.layout != "evidence" or "annotation" not in elements or "note_panel" not in elements:
        return False
    note = elements["annotation"]
    if note.bullet:
        # The marks take width. Words matter more: without room for them, or when a long word would be cut in two, they go.
        fit = _fit(note, language, slide.id)
        note.bullet = fit.fits and keeps_words(fit.lines, note.text)
    if not _fit_slot(slide, note, language):
        return False
    panel = elements["note_panel"].box
    panel.height = min(NOTE_HEIGHT, max(124, note.box.y - panel.y + note.box.height + 24))
    elements["note_bottom_rule"].box.y = panel.y + panel.height - 1
    return True
