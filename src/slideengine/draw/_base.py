"""Shared helpers for every drawing function.

THIS FILE IS COPIED VERBATIM INTO GENERATED SCRIPTS (make_charts.py), followed by
the source of the drawing functions a deck uses. So this file and every drawing
function may import ONLY: the standard library, numpy, pandas, matplotlib.
Nothing from the rest of slideengine.

The contract of a drawing function:

    @archetype("bar")
    def draw_bar(data, fields, options, style):
        fig, ax = new_axes(style)
        ...
        return fig

    data     pandas.DataFrame   the chart's sheet of deck_data.xlsx, exactly as stored
    fields   dict[str, str]     chart role -> column name   (e.g. {"category": "region", "value": "sales"})
    options  dict               archetype options            (e.g. {"sort": "desc", "orientation": "h"})
    style    dict               see `make_style` in slideengine.render (sizes, fonts, colors)

A drawing function draws; it does not compute analysis results. It must not put
any number on the picture that is not in `data` (or a plain formatting of it).
The picture carries no title: the slide title is the claim.
"""

import math

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.text import Text

PX_PER_INCH = 96            # slide canvas: 1280 px = 13.333 in, so 96 px per inch

ARCHETYPES = {}             # name -> drawing function

# How a reader of each language shortens large numbers, largest first.
NUMBER_SCALES = {
    "en": ((1e9, "B"), (1e6, "M"), (1e3, "K")),
    "ko": ((1e12, "조"), (1e8, "억"), (1e4, "만")),
}
SCALE_FROM = 100000         # shorter numbers are read as fast in full
MONEY_BINS_FROM = 10000     # ranges of amounts are shortened earlier: their last digits say nothing (engine choice)
CURRENCY_SIGNS = {"USD": "$", "EUR": "€", "GBP": "£", "KRW": "₩"}
QUIET_STEPS = 4             # background parts told apart by gray alone; more parts take tints of the palette (engine choice)
NOTE_MARGIN_SHARE = 0.22    # width of the column beside a plot for the names of its reference lines (engine choice)
NOTE_PLOT_SHARE = 0.6       # the plot keeps at least this share of its width when that column is added (engine choice)
SAME_LEVEL = 5e-7           # closer than this, six decimals cannot show the difference


def archetype(name):
    """Register a drawing function under its archetype name."""

    def register(function):
        if name in ARCHETYPES:
            raise ValueError("drawing archetype %r is defined twice" % name)
        ARCHETYPES[name] = function
        return function

    return register


def draw(name, data, fields, options, style):
    """Draw one figure with the named archetype. Fails loudly on an unknown name or a missing column."""
    if name not in ARCHETYPES:
        raise KeyError("unknown drawing archetype %r (known: %s)" % (name, ", ".join(sorted(ARCHETYPES))))
    missing = [column for column in fields.values() if isinstance(column, str) and column not in data.columns]
    if missing:
        raise KeyError("chart data has no column(s) %s (columns: %s)" % (missing, list(data.columns)))
    apply_style(style)
    if (options or {}).get("shared_rows"):
        style = dict(style, shared_rows=options["shared_rows"])
    fig = ARCHETYPES[name](data, fields, options or {}, style)
    if (options or {}).get("shared_frame"):
        _hold_frame(fig, options["shared_frame"])
    return fig


def _hold_frame(fig, frame):
    """Put the value axis where the picture beside this one has it, so that equal values are equally long in both.

    frame: {"axis": "x" or "y", "limits": [low, high], "span_px": [start, end]}, the span in slide pixels from the left
    (or lower) edge. slideengine.render.picture works it out for charts that share a value_axis_range.
    """
    ax, along_x = fig.axes[0], frame["axis"] == "x"
    fig.draw_without_rendering()                       # the layout is settled; from here on it stays
    fig.set_layout_engine("none")
    box = ax.get_position()
    size = (fig.bbox.width if along_x else fig.bbox.height) * PX_PER_INCH / fig.dpi
    start, end = [edge / size for edge in frame["span_px"]]
    ax.set_position([start, box.y0, end - start, box.height] if along_x else [box.x0, start, box.width, end - start])
    (ax.set_xlim if along_x else ax.set_ylim)(*frame["limits"])


def hold_range(ax, along_x, options):
    """options["value_axis_range"]: [low, high] in the drawn units, which stands for the same in every chart that is
    compared with this one. The value axis covers it, and any mark beyond it."""
    wanted = options.get("value_axis_range")
    if wanted is None:
        return
    if len(wanted) != 2 or not all(np.isfinite(float(v)) for v in wanted) or not float(wanted[0]) < float(wanted[1]):
        raise ValueError("value_axis_range must be [low, high] with low below high, got %r" % (wanted,))
    drawn = ax.dataLim.intervalx if along_x else ax.dataLim.intervaly
    (ax.set_xlim if along_x else ax.set_ylim)(min(float(wanted[0]), drawn[0]), max(float(wanted[1]), drawn[1]))


def apply_style(style):
    """Set matplotlib defaults from the style so every figure looks like one system."""
    colors = style["colors"]
    matplotlib.rcParams.update({
        "font.family": list(style["fonts"]),          # fallback order; covers Korean characters
        "font.size": style["font_size_pt"],
        "axes.unicode_minus": False,
        "axes.edgecolor": colors["axis"],
        "axes.linewidth": 0.85,
        "xtick.major.pad": 6,
        "ytick.major.pad": 6,
        "axes.labelcolor": colors["text_secondary"],
        "axes.titlesize": style["font_size_pt"],
        "axes.labelsize": style["font_size_pt"],
        "xtick.color": colors["axis"],
        "ytick.color": colors["axis"],
        "xtick.labelcolor": colors["text_secondary"],
        "ytick.labelcolor": colors["text_secondary"],
        "xtick.labelsize": style["font_size_min_pt"],
        "ytick.labelsize": style["font_size_min_pt"],
        "text.color": colors["text_primary"],
        "grid.color": colors["grid"],
        "grid.linewidth": 0.7,
        "lines.linewidth": 2.6,
        "lines.solid_capstyle": "round",
        "lines.solid_joinstyle": "round",
        "patch.linewidth": 0.6,
        "legend.frameon": False,
        "legend.fontsize": style["font_size_min_pt"],
        "figure.facecolor": colors["surface"],
        "axes.facecolor": colors["surface"],
        "savefig.facecolor": colors["surface"],
        "svg.fonttype": "path",                        # text as outlines: looks the same everywhere
        "svg.hashsalt": "slideengine",                 # stable ids, so re-running gives the same file
    })


def validate_options(options, *, flags=(), lists=(), **choices):
    """Validate gallery and direct calls, which may bypass the registry."""
    for name in ("value_labels", "direct_labels", "shaded_spans", "dual_axis", "three_d", *flags):
        if name in options and not isinstance(options[name], bool):
            raise ValueError(f"{name} must be boolean")
    for name in ("reference_lines", "x_reference_lines", "mark_points", "emphasis", *lists):
        if name in options and not isinstance(options[name], (list, tuple)):
            raise ValueError(f"{name} must be a list or tuple")
    choices["highlight"] = ("none", "one_item", "one_series", "latest", "top", "flagged")
    for name, allowed in choices.items():
        if name in options and (not isinstance(options[name], str) or options[name] not in allowed):
            raise ValueError(f"{name} must be one of {allowed}")


def new_figure(style):
    """An empty figure exactly the size of its slide slot.

    style["shared_rows"]: {"below_px", "above_px"}, room in slide pixels that the layout leaves free under and over the
    chart, so that its plot stands level with the one beside it although their titles take a different number of lines.
    slideengine.render.picture works it out. It is set before anything is drawn: labels are fitted at the final size.
    """
    fig = plt.figure(
        figsize=(style["width_px"] / PX_PER_INCH, style["height_px"] / PX_PER_INCH),
        dpi=style["dpi"],
        layout="constrained",
    )
    room = style.get("shared_rows")
    if room:
        below, above = room["below_px"] / style["height_px"], room["above_px"] / style["height_px"]
        fig.get_layout_engine().set(rect=(0, below, 1, 1 - below - above))
    return fig


def new_axes(style, grid="y"):
    """A figure with one styled axes. grid: "y", "x", "both" or None."""
    fig = new_figure(style)
    ax = fig.add_subplot()
    style_axes(ax, style, grid=grid)
    return fig, ax


def style_axes(ax, style, grid="y"):
    """Quiet frame: no top/right spine, light grid behind the marks."""
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("bottom", "left"):
        ax.spines[side].set_linewidth(0.85)
    ax.set_axisbelow(True)
    if grid in ("y", "x", "both"):
        ax.grid(True, axis=grid)
    ax.tick_params(length=0)


MONTH_FORMAT = "%Y-%m"      # January too: "2025" at the first of twelve months reads as the whole year


def date_locator(axis, style, most=None):
    """Places for the ticks of a time axis, at most `most`, and no more months than fit side by side as "2025-01"."""
    room = axis.axes.bbox.width * PX_PER_INCH / axis.figure.dpi
    label = (7 * 0.5 + 0.6) * style["font_size_min_pt"] * PX_PER_INCH / 72       # seven digits and the space between two labels
    months = int(max(2, min(most or 12, room // label)))                         # 12: what matplotlib allows by itself
    limits = dict.fromkeys(range(8), most) if most else {}
    return matplotlib.dates.AutoDateLocator(minticks=2 if most else 5, maxticks={**limits, matplotlib.dates.MONTHLY: months})


def date_ticks(axis, locator, numeric=False, show_offset=True):
    """Put the ticks of a time axis where the locator says. Months are printed as numbers (2025-01) in any language. numeric =
    years, days and hours as numbers as well, without a month name."""
    formatter = matplotlib.dates.ConciseDateFormatter(locator, show_offset=show_offset, **({
        "formats": ["%Y", MONTH_FORMAT, "%m-%d", "%H:%M", "%H:%M", "%S.%f"],
        "zero_formats": ["", MONTH_FORMAT, MONTH_FORMAT, "%m-%d", "%H:%M", "%H:%M"]} if numeric else {}))
    formatter.formats[1] = formatter.zero_formats[1] = MONTH_FORMAT
    formatter.offset_formats[1] = ""                    # the year is in every label
    axis.set_major_locator(locator)
    axis.set_major_formatter(formatter)


def limit_decimals(levels, decimals):
    """Keep the supplied precision unless distinct limits would share a label."""
    values = {float(x) for x in levels if isinstance(x, (int, float, np.number)) and np.isfinite(x)}
    if len(values) < 2:
        return decimals
    values.add(0.0)
    places = decimals or 0
    while len({round(v, places) for v in values}) < len(values):
        places += 1
    return places if places > (decimals or 0) else decimals


def reference_decimals(data, entries, decimals):
    levels = []
    for item in entries or []:
        if isinstance(item, str) and item in data:
            levels.extend(data[item].dropna().unique())
        else:
            levels.append(item["value"] if isinstance(item, dict) else item)
    return limit_decimals(levels, decimals)


def format_number(value, decimals=1, unit="", *, scale=None):
    """One way to print a number, shared by pictures and slide text.

    1234.5 -> "1,234.5"; with unit "%" -> "12.3%"; with another unit -> "12.3 days".
    With a scale from `pick_scale`, 27000000 -> "27.0M".
    """
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return ""
    divisor, suffix = scale or (1, "")
    text = "{:,.{d}f}".format(float(value) / divisor, d=int(decimals)) + suffix
    if unit == "%":
        return text + "%"
    if unit:
        return text + " " + unit
    return text


def pick_scale(values, language="en", start=SCALE_FROM):
    """(divisor, suffix) that shortens the largest of these values for this language, or None when they are short enough."""
    sizes = [abs(float(v)) for v in values if v is not None and np.isfinite(float(v))]
    largest = max(sizes, default=0)
    if largest < start:
        return None
    return next((s for s in NUMBER_SCALES.get(language, NUMBER_SCALES["en"]) if largest >= s[0]), None)


def scale_decimals(values, scale, max_decimals=2):
    """Decimals that keep different sizes different once shortened, within reason. Four digits need no decimal.
    The sign does not tell sizes apart: 5,461 and -4,795 are not both 0.5."""
    values = {abs(float(v)) for v in values if v is not None and np.isfinite(float(v))}
    decimals = 0 if max(map(abs, values), default=0) >= 1000 * scale[0] else 1
    while decimals < max_decimals and len({round(v / scale[0], decimals) for v in values}) < len(values):
        decimals += 1
    return decimals


def chart_number(value, decimals=1, unit="", *, scale=None, signed=False):
    """A value label: `format_number`, shortened by the scale, a currency as its sign in front, "+" on request.

    A value too small for the scale (under a tenth of it) is printed in full.
    """
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return ""
    value = float(value)
    if scale and 0 < abs(value) < scale[0] / 10:
        scale, decimals = None, 0 if value == round(value) else 1
    money = CURRENCY_SIGNS.get(unit) if scale else None
    text = format_number(abs(value), decimals, "" if money else unit, scale=scale)
    sign = "-" if value < 0 and shows_value(text) else "+" if signed and value > 0 else ""
    return sign + (money or "") + text


def currency_apart(unit, scale):
    """Is this currency said once beside the picture, not at every number? So where the scale word follows the digits:
    "$78.0만" reads in two directions, "78.0만" under "USD" does not."""
    return bool(scale) and unit in CURRENCY_SIGNS and scale not in NUMBER_SCALES["en"]


def unit_note(unit, options):
    return "%s: %s" % ((options.get("words") or {}).get("unit", "Unit"), unit)


def money_title(title, unit, values, style):
    """The title of a value axis, with the currency when the numbers along it leave it out."""
    if not currency_apart(unit, pick_scale(values, style.get("language", "en"))) or title.endswith("(%s)" % unit):
        return title
    return "%s (%s)" % (title, unit) if title else unit


def short_ticks(plain, unit, style, fixed=None):
    """Tick texts of a value axis: shortened together when the axis reaches large numbers, else with the decimals the ticks
    need, which are fewer than those of the values. `plain(value)` prints a tick of a logarithmic axis.
    Where the axis title ends in the unit, as in "Leak rate (kPa/min)", the ticks do not repeat it.
    `fixed` is the scale that other numbers of the picture already use."""
    def text(value, _position):
        axis = formatter.axis
        if axis.get_scale() != "linear":
            return plain(value)
        titles = [axis.get_label_text(), *(t.get_text() for t in axis.axes.texts)]
        shown = "" if unit and any(t.endswith(f"({unit})") for t in titles) else unit
        scale = fixed or pick_scale(axis.get_view_interval(), style.get("language", "en"))
        if not scale or unit == "%":
            low, high = sorted(axis.get_view_interval())
            ticks = np.asarray(axis.get_majorticklocs(), dtype=float)
            ticks = np.append(ticks[(ticks >= low) & (ticks <= high)], value)
            decimals = next((d for d in range(7) if np.allclose(ticks, ticks.round(d), rtol=0, atol=(high - low) * 1e-6)), None)
            return plain(value) if decimals is None else format_number(value + 0.0, decimals, shown)
        ticks = np.asarray(axis.get_majorticklocs(), dtype=float) / scale[0]
        decimals = next((d for d in range(4) if np.allclose(ticks, ticks.round(d), atol=1e-9)), 3)
        money = CURRENCY_SIGNS.get(shown)
        printed = format_number(abs(value), decimals, "" if money else shown, scale=scale) if value else "0"
        return ("-" if value < 0 else "") + (money or "" if value else "") + printed

    formatter = matplotlib.ticker.FuncFormatter(text)
    return formatter


def shows_value(text):
    """Does the printed number show anything but zeros? (-0.04 at one decimal is 0.0, not -0.0.)"""
    return any(c in "123456789" for c in text)


def same_level(a, b):
    return abs(float(a) - float(b)) < SAME_LEVEL


def decimals_apart(values, refs, decimals, max_decimals=6):
    """Decimals at which no value that differs from a reference prints as that reference (1.043 against 1 -> 2)."""
    decimals = int(decimals or 0)
    values = [float(v) for v in values if v is not None and np.isfinite(float(v))]
    refs = [float(r) for r in refs if r is not None and np.isfinite(float(r))]
    pairs = [(v, r) for v in values for r in refs if not same_level(v, r)]
    while decimals < max_decimals and any(round(v, decimals) == round(r, decimals) for v, r in pairs):
        decimals += 1
    return decimals


def count_axis(axis):
    """Ticks of an axis that counts things: whole numbers only."""
    axis.set_major_locator(matplotlib.ticker.MaxNLocator(nbins=6, integer=True, min_n_ticks=1))
    axis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _pos: format_number(v, 0)))


def group_palette(style, names, column=None):
    """The deck's fixed color of each of these groups, or None when the deck does not define all of them."""
    mappings = style.get("group_colors") or {}
    for mapping in [mappings.get(column, {})] if column else mappings.values():
        if names and all(str(name) in mapping for name in names):
            return [mapping[str(name)] for name in names]
    return None


def series_colors(style, names, column=None):
    """Categorical colors in their fixed order, for a number of series or for their names.

    Named groups that have a fixed color in this deck keep it in every chart.
    More series than colors is an error, not a new hue.
    """
    count = names if isinstance(names, (int, np.integer)) else len(names)
    if not isinstance(names, (int, np.integer)):
        fixed = group_palette(style, list(names), column)
        if fixed:
            return fixed
    palette = style["colors"]["categorical"]
    if count > len(palette):
        raise ValueError(
            "%d series but the palette has %d colors: fold the rest into 'Other' or use small multiples"
            % (count, len(palette))
        )
    return list(palette[:count])


def _mixed(first, second, share):
    """The color `share` of the way from the first to the second."""
    a, b = matplotlib.colors.to_rgb(first), matplotlib.colors.to_rgb(second)
    return matplotlib.colors.to_hex([x + (y - x) * share for x, y in zip(a, b)]).upper()


def _quiet_colors(count, style, lines, used):
    """Background colors that can be told apart. Lines share the one gray of thin lines: draw_line gives them hues where
    they meet."""
    colors = style["colors"]
    if lines:
        return [colors["context_line"]] * count
    hues = [c for c in colors["categorical"] if c not in used]
    if count <= QUIET_STEPS or count > len(hues):
        return [_mixed(colors["context"], colors["text_secondary"], i / count) for i in range(count)]
    # Neighbouring tints differ in depth as well as in hue.
    return [_mixed(hue, colors["surface"], 0.35 if i % 2 else 0.6) for i, hue in enumerate(hues[:count])]


def line_tints(quiet, names, style, used=()):
    """Muted colors for background lines that meet, or None when the palette has too few hues.
    Each is part gray, so the emphasised lines stay in front. The hue follows from the place of a name among all names
    of the chart, not from the order of the rows, so that a series looks the same in the next chart of these series."""
    colors = style["colors"]
    hues, free = colors["categorical"], [c for c in colors["categorical"] if c not in used]
    if len(quiet) > len(free):
        return None
    ranked, found = sorted({str(name) for name in names}), {}
    for name in sorted(map(str, quiet)):
        hue = hues[ranked.index(name) % len(hues)]
        if hue in free:
            free.remove(hue)
            found[name] = hue
    for name in sorted(map(str, quiet)):               # its hue is taken by an emphasised line: the next free one
        if name not in found:
            found[name] = free.pop(0)
    return [_mixed(found[str(name)], colors["context_line"], 0.35) for name in quiet]


def emphasis_colors(labels, targets, style, *, column=None, lines=False, by_color=False):
    """Accent for the emphasised labels, context gray for the rest. No targets: accent for all.

    by_color: color is what tells the labels apart (crossing lines, stacked parts, a legend). Then the first target
    takes the accent, further targets the next palette colors, and the rest different quiet shades.
    Compared groups of the named column keep their fixed color in this deck. Thin lines use the darker gray.
    """
    colors = style["colors"]
    if not targets:
        return [colors["accent"]] * len(labels)
    fixed = group_palette(style, list(labels), column) if column else None
    if fixed:
        return fixed
    rest = colors["context_line"] if lines else colors["context"]
    wanted = {str(target) for target in targets}
    if by_color:
        names = list(dict.fromkeys(str(label) for label in labels))
        loud = [name for name in dict.fromkeys(str(target) for target in targets) if name in names]
        quiet = [name for name in names if name not in wanted]
        palette = [colors["accent"]] + [c for c in colors["categorical"] if c != colors["accent"]]
        if len(loud) > len(palette):
            palette = [colors["accent"]] * len(loud)
        shades = dict(zip(loud, palette))
        shades.update(zip(quiet, _quiet_colors(len(quiet), style, lines, set(shades.values()))))
        return [shades[str(label)] for label in labels]
    return [colors["accent"] if str(label) in wanted else rest for label in labels]


def place_annotations(ax, notes, gap_px=6):
    """Fit offset-point annotations to the marks after layout, in display coordinates.

    A mixed-coordinate reference label can slide along its rule. Point labels
    search around their anchor, nearest first. Reserve the stroke and dot radii
    as well as the text boxes. The gap follows the chart's label spacing.
    When the marks leave no room along a horizontal line, the names of all these
    lines move to a column beside the plot, so that no observation is covered.
    """
    if not notes:
        return
    blocked = _fit_annotations(ax, notes, gap_px)
    levels = [note for note in notes if note.xycoords == ("axes fraction", "data")]
    if any(note in blocked for note in levels) and _notes_beside(ax, levels, gap_px):
        rest = [note for note in notes if note not in levels]      # the plot is narrower now
        for note in rest:
            note.set_bbox(None)
        if rest:
            _fit_annotations(ax, rest, gap_px)


def _notes_beside(ax, notes, gap_px):
    """Name horizontal lines in a column right of the plot, each at its line. False, with nothing changed, if it does not fit."""
    fig = ax.figure
    before = [(n, n.get_text(), n.xy, n.xyann, n.get_ha(), n.get_va(), n.get_bbox_patch(), n.get_in_layout()) for n in notes]
    width, pt = ax.bbox.width, fig.dpi / 72
    for note in notes:
        text = note.get_text()
        em = note.get_fontsize() * pt * (1.0 if any(ord(c) > 0x2E80 for c in text) else 0.55)
        room, words, lines = max(8, int(NOTE_MARGIN_SHARE * fig.bbox.width / em)), [], []
        for word in text.split():
            if words and words[-1][-1].isdigit():                  # a number stays with its unit
                words[-1] += " " + word
            else:
                words.append(word)
        for word in words:
            if lines and len(lines[-1]) + 1 + len(word) <= room:
                lines[-1] += " " + word
            else:
                lines.append(word)
        note.set_text("\n".join(lines))
        note.xy, note.xyann = (1.0, note.xy[1]), (gap_px * 72 / PX_PER_INCH, 0)
        note.set(ha="left", va="center", bbox=None, in_layout=True)
    fig.draw_without_rendering()
    renderer = fig.canvas.get_renderer()
    order = sorted(notes, key=lambda n: n.get_window_extent(renderer).y0)
    boxes = [n.get_window_extent(renderer) for n in order]
    air = 2 * fig.dpi / PX_PER_INCH
    bottoms = []
    for box in boxes:                                              # up from the lowest, then back down from the top edge
        bottoms.append(max(box.y0, bottoms[-1] + boxes[len(bottoms) - 1].height + air if bottoms else ax.bbox.y0))
    ceiling = ax.bbox.y1
    for index in range(len(boxes) - 1, -1, -1):
        bottoms[index] = min(bottoms[index], ceiling - boxes[index].height)
        ceiling = bottoms[index] - air
    moves = [bottom - box.y0 for bottom, box in zip(bottoms, boxes)]
    placed = [box.translated(0, move) for box, move in zip(boxes, moves)]
    others = [t.get_window_extent(renderer) for t in ax.texts if t not in notes and t.get_visible() and t.get_text()]
    others += [box for box in (other.get_tightbbox(renderer) for other in fig.axes if other is not ax) if box is not None]
    fits = (ax.bbox.width >= NOTE_PLOT_SHARE * width
            and all(abs(move) <= box.height for move, box in zip(moves, boxes))       # still beside its own line
            and all(box.x1 <= fig.bbox.x1 + 1 and not box.count_overlaps(others) for box in placed))
    if fits:
        for note, move in zip(order, moves):
            note.xyann = (note.xyann[0], move / pt)
        return True
    for note, text, xy, xyann, ha, va, patch, in_layout in before:
        note.set_text(text)
        note.xy, note.xyann = xy, xyann
        note.set(ha=ha, va=va, in_layout=in_layout)
        if patch is not None:
            note.set_bbox(dict(facecolor=ax.get_facecolor(), edgecolor="none", pad=1))
    fig.draw_without_rendering()
    return False


def _fit_annotations(ax, notes, gap_px):
    """Put each note at the nearest free place inside the plot. Returns the notes for which there is none."""
    blocked = []
    fig = ax.figure
    for note in notes:
        note.set_in_layout(False)
    fig.draw_without_rendering()
    renderer = fig.canvas.get_renderer()
    px, pt = fig.dpi / PX_PER_INCH, fig.dpi / 72
    frame = ax.bbox
    gap = gap_px * px
    occupied = [t.get_window_extent(renderer) for t in ax.texts
                if t not in notes and t.get_visible() and t.get_text()]
    paths = [(mark.get_transform().transform_path(mark.get_path()), mark.get_linewidth() * pt / 2)
             for mark in [*ax.lines, *ax.patches] if mark.get_visible()
             and isinstance(mark, (matplotlib.lines.Line2D, matplotlib.patches.FancyArrowPatch,
                                   matplotlib.patches.StepPatch))]
    dots = []
    for group in ax.collections:
        if isinstance(group, matplotlib.collections.PathCollection) and len(group.get_sizes()):
            xy = group.get_offset_transform().transform(group.get_offsets())
            radii = np.sqrt(group.get_sizes()) * pt / 2
            dots.append((xy[:, 0], xy[:, 1], radii))

    def clear(box):
        if box.count_overlaps(occupied):
            return False
        for x, y, r in dots:
            if np.any((x >= box.x0 - r) & (x <= box.x1 + r) & (y >= box.y0 - r) & (y <= box.y1 + r)):
                return False
        return not any(path.intersects_bbox(box.padded(radius), filled=False) for path, radius in paths)

    for note in notes:
        box = note.get_window_extent(renderer)
        w, h = box.width / 2, box.height / 2
        x, y = note.get_transform().transform((0, 0))
        vertical = note.xycoords == ("data", "axes fraction")
        horizontal = note.xycoords == ("axes fraction", "data")
        candidates = []
        if vertical and note.get_ha() == "center":
            # A span caption belongs over the middle of its shaded interval.
            candidates.append((x, frame.y1 - h - gap))
        if horizontal or vertical:
            start, end, half = (frame.y0, frame.y1, h) if vertical else (frame.x0, frame.x1, w)
            for pos in np.arange(start + half + gap, end - half, gap):
                for sign in (1, -1):
                    candidates.append((x + sign * (w + gap), pos) if vertical else (pos, y + sign * (h + gap)))
        else:
            # Start above or below a peak, then try the sides and diagonals.
            # D002_T010: allow room to clear a dense curve, keeping nearest candidates first.
            radius_limit = max(max(w, h) + 3 * gap, min(frame.width, frame.height) * 0.35)
            for distance in np.arange(gap, radius_limit, gap):
                for dx, dy in ((0, 1), (0, -1), (1, 0), (-1, 0), (1, 1), (-1, 1), (1, -1), (-1, -1)):
                    candidates.append((x + dx * (w + distance), y + dy * (h + distance)))
        candidates.sort(key=lambda p: math.hypot(p[0] - x, p[1] - y))
        for cx, cy in candidates:
            target = matplotlib.transforms.Bbox.from_extents(cx - w, cy - h, cx + w, cy + h)
            padded = target.padded(px * 2)  # same clearance as the surface ring around markers
            if frame.contains(*padded.min) and frame.contains(*padded.max) and clear(padded):
                note.set(ha="center", va="center")
                note.xyann = ((cx - x) / pt, (cy - y) / pt)
                occupied.append(target)
                break
        else:
            # A full panel may leave no free position. Keep the original anchor
            # with a surface halo so the data cannot obscure the text.
            note.set_bbox(dict(facecolor=ax.get_facecolor(), edgecolor="none", pad=1))
            note.set_zorder(max([a.get_zorder() for a in ax.get_children()]) + 1)
            occupied.append(box)
            blocked.append(note)
    return blocked


def drawn_texts(fig, *, include_ticks=True):
    """Every visible, non-empty text, optionally excluding only actual tick artists."""
    ticks = set()
    if not include_ticks:
        ticks = {label for axis in fig.findobj(matplotlib.axis.Axis)
                 for label in axis.get_ticklabels(which="both")}
    texts = []
    for item in fig.findobj(Text):
        content = item.get_text().strip()
        if content and item.get_visible() and item not in ticks:
            texts.append(content)
    return texts


def save_figure(fig, stem, style):
    """Write <stem>.png (at the style's dpi) and <stem>.svg, then release the figure."""
    fig.savefig(str(stem) + ".png", dpi=style["dpi"], metadata={"Software": None})
    fig.savefig(str(stem) + ".svg", metadata={"Date": None, "Creator": None})
    plt.close(fig)
