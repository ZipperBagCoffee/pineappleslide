"""Part-to-whole archetypes: stacked_bar, pie, waffle, packed_circles, venn.

The generated script carries a copy of this source without the package around it, next to
the copies of other drawing modules. So everything here uses only what `_base` provides and
the module-level names below, and every module-level name starts with `part`/`PART` so that
it cannot collide with a helper of another module in the same script.

Shared rules (dataviz skill; D001 plan): no title inside the picture, direct labels before a
legend, text in the text colours (white or near-black inside a fill), a surface-coloured gap
between touching marks, horizontal text only, the same picture for the same input.

A drawing function prints only what is in the data. The conversions that belong to a form
itself are the exceptions: the share of each bar in a 100 % stack, the share of each slice
of a pie, the total in the hole of a donut (registry: archetypes.yaml).
"""

import textwrap

from ._base import (
    PX_PER_INCH,
    archetype,
    validate_options,
    emphasis_colors,
    format_number,
    math,
    matplotlib,
    new_axes,
    new_figure,
    np,
    pd,
    series_colors,
)

# Mark sizes in slide pixels (dataviz skill, references/marks-and-anatomy.md).
PART_ICON_MAX_PX = 24       # D010 keeps the previous icon and circle limits
PART_ROW_MIN_R_PX = 12
PART_BAR_MAX_PX = 76        # a bar is at most this thick
PART_SLOT_SHARE = 0.64      # a bar never fills its slot
PART_GAP_PX = 2             # surface-coloured gap between touching marks
PART_LABEL_GAP_PX = 6       # between a mark and its direct label
PART_LINE_PX = 2.5
PART_MARGIN_PX = 12         # air kept free at the edge of a canvas picture
PART_LABEL_CHARS = 28       # a label wraps after this many characters (builder's choice)
PART_BIG = 2.5              # the one big number of a picture, as a multiple of the chart text size
                            # (builder's choice; the theme has no size for it)
PART_MIN_RADIUS_PX = 40     # below this a pie or a set circle is not readable (builder's choice)
PART_ICONS_PER_ROW = 25     # most icons in one pictogram row (builder's choice)
PART_ICON_UNITS = (1, 2, 5, 10, 20, 25, 50, 100, 200, 250, 500, 1000, 2000, 5000, 10000)
PART_VENN_GRID = 240        # sampling grid for the regions of a Venn diagram (cells per side)


def _part_number(value, decimals=None, unit=""):
    """Use whole numbers for counts. Preserve small nonzero fractions and explicit precision."""
    if decimals is None:
        magnitude = abs(float(value)) if value is not None else 0
        decimals = (0 if not magnitude or magnitude.is_integer() else
                    max(1, -int(np.floor(np.log10(magnitude)))) if np.isfinite(magnitude) else 1)
    return format_number(value, decimals, unit)


def _part_pt(pixels):
    """Slide pixels to points (matplotlib sizes are in points)."""
    return pixels * 72.0 / PX_PER_INCH


def _part_px(points):
    return points * PX_PER_INCH / 72.0


def _part_columns(fields, role):
    """Columns of a role that may take several: one list, or role, role2, role3, ..."""
    first = fields.get(role)
    if not first:
        return []
    if isinstance(first, (list, tuple)):
        return list(first)
    found, number = [first], 2
    while fields.get(role + str(number)):
        found.append(fields[role + str(number)])
        number += 1
    return found


def _part_refuse(name, options):
    """Stop on options that a hard rule removes (research doc 08, R-AX1, R-AX4, R-AX6, L03)."""
    if options.get("three_d"):
        raise ValueError("%s: three_d is not drawn (hard rule: no 3-D)" % name)
    if options.get("dual_axis"):
        raise ValueError("%s: dual_axis is not drawn (hard rule: one value scale per panel)" % name)
    if options.get("log_scale"):
        raise ValueError("%s: log_scale is not drawn on bars (hard rule: bars need a linear axis from zero)" % name)
    if options.get("zero_baseline", True) is False:
        raise ValueError("%s: zero_baseline false is not drawn (hard rule: bars start at zero)" % name)


def _part_printer(options, unit=None):
    decimals = options.get("value_decimals")
    unit = options.get("value_unit", "") if unit is None else unit
    return lambda value: _part_number(value, decimals, unit)


def _part_wrap(label):
    """A long label on several lines; line breaks already in the label are kept."""
    return "\n".join("\n".join(textwrap.wrap(line, PART_LABEL_CHARS)) or line for line in str(label).split("\n"))


def _part_ink(fill, style):
    """White or near-black, whichever reads better on the fill (WCAG contrast ratio)."""
    def luminance(color):
        channels = [c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4 for c in matplotlib.colors.to_rgb(color)]
        return 0.2126 * channels[0] + 0.7152 * channels[1] + 0.0722 * channels[2]

    dark = style["colors"]["text_primary"]
    on_white = 1.05 / (luminance(fill) + 0.05)
    on_dark = (luminance(fill) + 0.05) / (luminance(dark) + 0.05)
    return "#FFFFFF" if on_white >= on_dark else dark


def _part_canvas(style):
    """An axes that covers the whole figure, in slide pixels with the origin at the top left."""
    fig = new_figure(style)
    fig.set_layout_engine("none")                              # everything on a canvas is placed in pixels
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, style["width_px"])
    ax.set_ylim(style["height_px"], 0)
    ax.axis("off")
    return fig, ax


def _part_text_px(fig, text, size_pt, weight="normal"):
    """Width and height of a text in slide pixels, measured with the figure's renderer."""
    probe = fig.text(0, 0, text, fontsize=size_pt, fontweight=weight)
    box = probe.get_window_extent(fig.canvas.get_renderer())
    probe.remove()
    return box.width * PX_PER_INCH / fig.dpi, box.height * PX_PER_INCH / fig.dpi


def _part_collide(fig, texts):
    """True when two of the texts overlap or one leaves the figure (measured after the layout settles)."""
    fig.draw_without_rendering()
    renderer = fig.canvas.get_renderer()
    air = fig.dpi / PX_PER_INCH                              # one slide pixel of air around every text
    boxes = [text.get_window_extent(renderer).padded(air) for text in texts]
    edge = fig.bbox.padded(air)
    for index, box in enumerate(boxes):
        if box.x0 < edge.x0 or box.x1 > edge.x1 or box.y0 < edge.y0 or box.y1 > edge.y1:
            return True
        for other in boxes[index + 1:]:
            if box.x0 < other.x1 and other.x0 < box.x1 and box.y0 < other.y1 and other.y0 < box.y1:
                return True
    return False


def _part_spread(wanted, room, low, high, name):
    """Places as near to the wanted ones as possible, at least `room` apart, inside [low, high]."""
    order = np.argsort(wanted, kind="stable")
    places = np.asarray(wanted, dtype=float)[order]
    if len(places):
        places[0] = max(places[0], low)
    for index in range(1, len(places)):
        places[index] = max(places[index], places[index - 1] + room)
    if len(places):
        places[-1] = min(places[-1], high)
    for index in range(len(places) - 2, -1, -1):
        places[index] = min(places[index], places[index + 1] - room)
    if len(places) and places[0] < low - 1e-6:
        raise ValueError("%s: the %d labels on one side do not fit in the picture; use fewer parts or fold "
                         "the small ones into Others" % (name, len(places)))
    result = np.empty(len(places))
    result[order] = places
    return result


def _part_diverging_shade(place, style):
    """The theme's diverging scale at a place from 0 (negative end) over 0.5 (neutral) to 1 (positive end)."""
    ends = style["colors"]["diverging"]
    first, second, share = (ends["negative"], ends["neutral"], place * 2) if place <= 0.5 else \
        (ends["neutral"], ends["positive"], place * 2 - 1)
    mixed = [a + (b - a) * share for a, b in zip(matplotlib.colors.to_rgb(first), matplotlib.colors.to_rgb(second))]
    return matplotlib.colors.to_hex(mixed)


# ------------------------------------------------------------------ stacked_bar

def _part_stack_table(data, fields, options, name):
    """Categories, series names and the matrix of values (rows = categories, columns = series)."""
    series, value, category = fields["series"], fields["value"], fields.get("category")
    single = bool(options.get("single_bar")) or not category
    rows = data.dropna(subset=[series, value])
    names = list(dict.fromkeys(rows[series]))
    if single:
        groups = [""]
        matrix = rows.groupby(series, sort=False)[value].first().reindex(names).to_numpy(dtype=float)[None, :]
        first_rows = rows.head(1)
    else:
        groups = list(dict.fromkeys(rows[category]))
        wide = rows.pivot_table(index=category, columns=series, values=value, aggfunc="first", sort=False)
        matrix = wide.reindex(index=groups, columns=names).fillna(0.0).to_numpy(dtype=float)
        first_rows = rows.drop_duplicates(category).set_index(category).reindex(groups)
    if not len(names):
        raise ValueError("%s: no rows to draw" % name)
    return single, groups, names, matrix, first_rows


def _part_legend(fig, handles, texts):
    """A legend above the plot, in as many columns as fit the picture's width."""
    for columns in range(len(handles), 0, -1):
        legend = fig.legend(handles, texts, loc="outside upper left", ncols=columns)
        fig.draw_without_rendering()
        if columns == 1 or legend.get_window_extent().x1 <= fig.bbox.x1:
            return legend
        legend.remove()


def _part_values_beside(fig, ax, small, thick, others, style, names=None):
    """The values of segments too thin to hold them, right of their column, each tied to its segment by a line.
    names = the part each one shows: it stands before the value where the column has room for it, because two similar grays of
    thin parts cannot be found again in the legend.

    small = [(text, start, length, position)] of an upright stack. All of them or none: with one missing the value axis
    stays, and a few numbers beside the columns would only crowd it. Returns the texts, [] when they do not fit.
    """
    if names:
        for form in ("%s  %s", "%s\n%s"):
            named = [(form % (name, text), *rest) for name, (text, *rest) in zip(names, small)]
            if made := _part_values_beside(fig, ax, named, thick, others, style):
                return made
    fig.draw_without_rendering()
    device, pt = fig.dpi / PX_PER_INCH, fig.dpi / 72
    size, tie = style["font_size_min_pt"], 2 * PART_LABEL_GAP_PX
    slot = abs(ax.transData.transform((1, 0))[0] - ax.transData.transform((0, 0))[0]) / device
    measured = [_part_text_px(fig, text, size) for text, *_ in small]
    if max(width for width, _height in measured) + tie + PART_LABEL_GAP_PX > slot * (1 - thick) / 2:
        return []                                              # half the space between two columns belongs to each
    room = (max(height for _width, height in measured) + 2) * device
    frame, made = ax.bbox, []
    for position in dict.fromkeys(item[3] for item in small):
        members = [item for item in small if item[3] == position]
        if len(members) * room > frame.height:
            break
        wanted = [ax.transData.transform((position, start + length / 2))[1] for _text, start, length, _position in members]
        places = _part_spread(wanted, room, frame.y0 + room / 2, frame.y1 - room / 2, "stacked_bar")
        for (text, start, length, _position), at, place in zip(members, wanted, places):
            made.append(ax.annotate(text, (position + thick / 2, start + length / 2), xytext=(_part_pt(tie), (place - at) / pt),
                                    textcoords="offset points", ha="left", va="center", fontsize=size,
                                    color=style["colors"]["text_primary"], zorder=3,
                                    arrowprops={"arrowstyle": "-", "color": style["colors"]["text_secondary"], "linewidth": 0.8,
                                                "shrinkA": 0, "shrinkB": 0, "relpos": (0, 0.5)}))
    if len(made) == len(small):
        fig.draw_without_rendering()
        own = matplotlib.text.Text.get_window_extent           # an annotation counts its line as well
        renderer = fig.canvas.get_renderer()
        fixed = [own(text, renderer) for text in others]
        if not any(own(text, renderer).count_overlaps(fixed) for text in made):
            return made
    for text in made:
        text.remove()
    return []


@archetype("stacked_bar")
def draw_stacked_bar(data, fields, options, style):
    """Bars split into series segments: summed, scaled to 100 %, or centred on a neutral point.

    fields   series     the column that names the segments; the first series sits next to the axis
             value      one number per category and series (long form)
             category   optional: without it (or with single_bar) the sheet is one bar
             total      optional (not in the registry's field list): printed at the end of each summed bar
             summary    optional (not in the registry's field list): one number per bar printed at its end,
                        for example a net-positive score or an NPS; named once on the first bar
             n          optional (not in the registry's field list): sample size under the category label
    options  stack        "stacked" (default), "percent" (each bar scaled to 100 %; the same as value_axis
                          "percent") or "diverging" (series in their order from most negative to most positive,
                          the middle one of an odd count centred on zero)
             orientation  "v" (default) or "h"; a single bar is always horizontal
             single_bar   one band that shows the whole, each segment named above it
             sort         "none" (default), "asc", "desc": order of the categories (of the segments in a single bar)
             sort_by      "value" (the bar's sum, default), "first_segment" or "share_positive"
             summary_label  "none" (default), "net_positive" or "nps": prints the `summary` column
             emphasis, value_labels, value_decimals, value_unit, value_axis_label
    A segment gets its value inside it only when the text fits. The values of thinner segments stand
    beside an upright column where all of them have room. The value axis is hidden only when every
    segment is labelled. Summed and 100 % stacks need values of zero or more.
    """
    validate_options(options, flags=("single_bar", "zero_baseline", "log_scale"),
                     stack=("stacked", "percent", "diverging"), orientation=("h", "v"),
                     sort=("none", "auto", "asc", "desc"), sort_by=("value", "first_segment", "share_positive"),
                     summary_label=("none", "net_positive", "nps"), value_axis=("units", "percent"))
    _part_refuse("stacked_bar", options)
    single, groups, names, matrix, first_rows = _part_stack_table(data, fields, options, "stacked_bar")
    stack = options.get("stack", "stacked")
    if options.get("value_axis") == "percent" and stack == "stacked":
        stack = "percent"
    if matrix.min() < 0:
        raise ValueError("stacked_bar: negative values cannot be stacked; show them as a waterfall or as small multiples")
    horizontal = single or options.get("orientation", "v") == "h"
    colors = style["colors"]
    count = len(names)

    order = options.get("sort", "none")
    if single and order in ("asc", "desc"):
        ranked = np.argsort(matrix[0] if order == "asc" else -matrix[0], kind="stable")
        names, matrix = [names[index] for index in ranked], matrix[:, ranked]
    sums = matrix.sum(axis=1)
    shares = np.divide(matrix * 100.0, sums[:, None], out=np.zeros_like(matrix), where=sums[:, None] > 0)
    drawn = matrix if stack == "stacked" else shares
    unit = options.get("value_unit", "") if stack == "stacked" else "%"
    printer = _part_printer(options, unit)
    middle = count // 2 if count % 2 else None                 # the neutral series of a diverging stack
    negative = count // 2
    if stack == "diverging":
        starts = -(drawn[:, :negative].sum(axis=1) + (drawn[:, middle] / 2 if middle is not None else 0.0))
    else:
        starts = np.zeros(len(groups))
    if not single and order in ("asc", "desc"):
        keys = {"value": sums, "first_segment": drawn[:, 0],
                "share_positive": shares[:, count - negative:].sum(axis=1)}
        key = keys.get(options.get("sort_by", "value"), sums)
        ranked = np.argsort(key if order == "asc" else -key, kind="stable")
        groups = [groups[index] for index in ranked]
        drawn, starts, sums, first_rows = drawn[ranked], starts[ranked], sums[ranked], first_rows.iloc[ranked]

    emphasis = options.get("emphasis")
    if emphasis and stack == "percent" and len(groups) == 2:
        # Before and after: the reader takes the difference of the two labels. It has to round to the real change as the
        # text states it, with the decimals of the shares: 41.9 to 43.7 and 41.94 to 43.69 are not 1.7 more, 41.944 to
        # 43.686 is. Where two more decimals do not settle it, the labels stay short.
        wanted = {str(item) for item in emphasis}
        places = options["value_decimals"] if options.get("value_decimals") is not None else 1
        changes = [drawn[:, index] for index, name in enumerate(names) if str(name) in wanted]
        needed = next((p for p in range(places, places + 3)
                       if all(abs(np.diff(np.round(pair, p))[0] - np.round(np.diff(pair)[0], places))
                              < 0.5 * 10.0 ** -places - 1e-9 for pair in changes)), places)
        if needed > places:
            printer = _part_printer(dict(options, value_decimals=needed), unit)
    if emphasis:
        fills = emphasis_colors(names, emphasis, style, column=fields["series"], by_color=True)
    elif stack == "diverging" or options.get("summary_label") in ("net_positive", "nps"):
        fills = [_part_diverging_shade(index / max(count - 1, 1), style) for index in range(count)]
    else:
        fills = series_colors(style, count)

    fig, ax = new_axes(style, grid=None)
    labels = [_part_wrap(group) for group in groups]
    sample = fields.get("n")
    if sample and not single:
        labels = ["%s\nn = %s" % (label, _part_number(size, 0)) for label, size in zip(labels, first_rows[sample])]
    positions = np.arange(len(groups))
    along_px = style["height_px"] if horizontal else style["width_px"]
    thick = PART_SLOT_SHARE if single else min(PART_SLOT_SHARE, PART_BAR_MAX_PX * len(groups) / along_px)
    if not horizontal and options.get("value_labels", True):
        # a column that carries its segment values inside is as wide as the widest value needs
        widest = max(_part_text_px(fig, printer(number), style["font_size_min_pt"], "bold")[0] for number in drawn.ravel())
        thick = min(PART_SLOT_SHARE, max(thick, (widest + 2 * PART_LABEL_GAP_PX) * len(groups) / along_px))
    look = {"edgecolor": colors["surface"], "linewidth": _part_pt(PART_GAP_PX), "zorder": 2}
    lefts = starts.copy()
    boxes = []                                                 # (start, length, position, series index)
    for index, fill in enumerate(fills):
        lengths = drawn[:, index]
        if horizontal:
            ax.barh(positions, lengths, left=lefts, height=thick, color=fill, **look)
        else:
            ax.bar(positions, lengths, bottom=lefts, width=thick, color=fill, **look)
        boxes += [(lefts[row], lengths[row], positions[row], index) for row in range(len(groups))]
        lefts = lefts + lengths
    ends = lefts

    if horizontal:
        ax.set_yticks(positions, labels, fontsize=style["font_size_pt"])
        ax.set_ylim((0.5, -0.5) if single else (len(groups) - 0.5, -0.5))
        ax.spines["left"].set_visible(False)
        ax.axvline(0, color=colors["axis"], linewidth=0.8, zorder=2.5)
        value_axis, spine = ax.xaxis, "bottom"
    else:
        ax.set_xticks(positions, labels, fontsize=style["font_size_pt"])
        ax.set_xlim(-0.5, len(groups) - 0.5)
        ax.spines["bottom"].set_visible(False)
        ax.axhline(0, color=colors["axis"], linewidth=0.8, zorder=2.5)
        value_axis, spine = ax.yaxis, "left"
    if single:
        ax.yaxis.set_visible(False)
        if sample and sample in first_rows.columns and not pd.isna(first_rows[sample].iloc[0]):
            details = "n = %s" % _part_number(first_rows[sample].iloc[0], 0)
            if options.get("summary_label") == "nps" and "previous_nps" in data:
                previous = data["previous_nps"].dropna()
                if len(previous):
                    details += "    ·    Previous NPS " + _part_number(previous.iat[0])
            ax.annotate(details, (0, thick / 2),
                        xytext=(0, -_part_pt(PART_LABEL_GAP_PX)), textcoords="offset points", ha="left", va="top",
                        fontsize=style["font_size_min_pt"], color=colors["text_secondary"])

    # numbers at the bar ends: the total of a summed bar, the summary of a scaled one
    gap = _part_pt(PART_LABEL_GAP_PX)
    end_texts = []
    total, summary = fields.get("total"), fields.get("summary")
    wanted = total if (total and stack == "stacked") else summary      # a summed bar ends in its total, a scaled one in its summary
    if wanted and wanted in first_rows.columns:
        plain = _part_printer(options) if wanted == total else _part_printer(options, "")
        for row, (position, end) in enumerate(zip(positions, ends)):
            number = first_rows[wanted].iloc[row]
            if pd.isna(number):
                continue
            text = plain(number) if (wanted == total or row > 0) else "%s %s" % (options.get("display_names", {}).get(wanted, wanted.replace("_", " ")), plain(number))
            if wanted == summary and options.get("summary_label") == "nps" and row == 0:
                text = "NPS " + plain(number)
            if horizontal:
                end_texts.append(ax.annotate(text, (end, position), xytext=(gap, 0), textcoords="offset points",
                                             ha="left", va="center", fontsize=style["font_size_pt"], fontweight="bold"))
            else:
                end_texts.append(ax.annotate(text, (position, end), xytext=(0, gap), textcoords="offset points",
                                             ha="center", va="bottom", fontsize=style["font_size_pt"], fontweight="bold"))

    # names: above the segments of a single bar when they fit, otherwise a legend in stack order
    handles = [matplotlib.patches.Patch(facecolor=fill) for fill in fills]
    named = []
    if single:
        for start, length, position, index in boxes:
            if length > 0:
                named.append(ax.annotate(str(names[index]).replace("_", " "), (start, position - thick / 2), xytext=(0, gap),
                                         textcoords="offset points", ha="left", va="bottom",
                                         fontsize=style["font_size_min_pt"], color=colors["text_secondary"]))
        if _part_collide(fig, named):
            for text in named:
                text.remove()
            named = []
    if not named:
        _part_legend(fig, handles, [str(name).replace("_", " ") for name in names])

    # values inside the segments, where the text fits with air on both sides
    inside = []
    if options.get("value_labels", True):
        for start, length, position, index in boxes:
            if length <= 0:
                continue
            centre = (start + length / 2, position) if horizontal else (position, start + length / 2)
            inside.append((ax.text(centre[0], centre[1], printer(length), ha="center", va="center", fontweight="bold",
                                   fontsize=style["font_size_min_pt"], color=_part_ink(fills[index], style), zorder=3),
                           start, length, position, index))
        fig.draw_without_rendering()
        renderer = fig.canvas.get_renderer()
        pad = PART_LABEL_GAP_PX * fig.dpi / PX_PER_INCH
        kept, small, thin = 0, [], []
        for text, start, length, position, index in inside:
            box = text.get_window_extent(renderer)
            if horizontal:
                corners = ax.transData.transform([(start, position - thick / 2), (start + length, position + thick / 2)])
            else:
                corners = ax.transData.transform([(position - thick / 2, start), (position + thick / 2, start + length)])
            room_w, room_h = abs(corners[1][0] - corners[0][0]), abs(corners[1][1] - corners[0][1])
            if box.width + (pad if horizontal else 0) > room_w or box.height + (0 if horizontal else pad / 2) > room_h:
                small.append((text.get_text(), start, length, position))
                thin.append(_part_wrap(str(names[index]).replace("_", " ")))
                text.remove()
            else:
                kept += 1
        if small and not horizontal:
            kept += len(_part_values_beside(fig, ax, small, thick, end_texts, style, thin))
    every_value_printed = bool(inside) and kept == len(inside)

    if every_value_printed:
        value_axis.set_visible(False)
        ax.spines[spine].set_visible(False)
    else:
        ax.grid(True, axis="x" if horizontal else "y")
        decimals = options.get("value_decimals", 0)
        value_axis.set_major_formatter(matplotlib.ticker.FuncFormatter(
            lambda number, _position: _part_number(abs(number), decimals, unit)))
        title = options.get("value_axis_label", "")
        if title and horizontal:
            ax.set_xlabel(title, fontsize=style["font_size_min_pt"])
        elif title:
            ax.annotate(title, (0.0, 1.0), xycoords="axes fraction", xytext=(0, gap), textcoords="offset points",
                        ha="left", va="bottom", annotation_clip=False, fontsize=style["font_size_min_pt"],
                        color=colors["text_secondary"])
    ticks = [tick for tick in (ax.yaxis if horizontal else ax.xaxis).get_ticklabels() if tick.get_text()]
    if not single and _part_collide(fig, ticks):
        raise ValueError("stacked_bar: the %d category labels do not fit; use fewer categories, shorter labels%s"
                         % (len(groups), "" if horizontal else " or orientation h"))
    return fig


# ------------------------------------------------------------------ pie

@archetype("pie")
def draw_pie(data, fields, options, style):
    """Slices of a circle, the first one starting at 12 o'clock and running clockwise; ring and half ring as options.

    fields   category, value
    options  sort          "none" (default), "asc", "desc" (largest slice first)
             hole          False (default); True draws a ring
             half          False (default); True draws a half circle from left to right (seats, head counts)
             center_value  False (default); True prints the total of the values in the hole
             emphasis      slices drawn in the accent colour (the rest turn gray)
             reference_lines   with half: levels in the unit of the values (a majority line), each a number,
                               a {"value", "label"} mapping, or the name of a column that holds the level
             value_decimals, value_unit
    Every slice is named next to it, never in a legend. A full pie or ring prints each slice's
    share in per cent (the conversion a pie makes); a half ring prints the values as given,
    because its reference line is in their unit. Negative values and more than eight slices stop
    the function.
    """
    category, value = fields["category"], fields["value"]
    rows = data.dropna(subset=[category, value])
    if options.get("sort") in ("asc", "desc"):
        rows = rows.sort_values(value, ascending=options["sort"] == "asc", kind="stable")
    names = [str(item) for item in rows[category]]
    values = rows[value].astype(float).to_numpy()
    if not len(values) or values.min() < 0 or values.sum() <= 0:
        raise ValueError("pie: needs values of zero or more with a positive sum")
    total = float(values.sum())
    half, hole = bool(options.get("half")), bool(options.get("hole"))
    colors = style["colors"]
    emphasis = options.get("emphasis")
    fills = emphasis_colors(names, emphasis, style) if emphasis else series_colors(style, len(names))
    printer = _part_printer(options) if half else _part_printer(options, "%")
    texts = ["%s\n%s" % (_part_wrap(name), printer(number if half else number * 100.0 / total))
             for name, number in zip(names, values)]
    width, height = style["width_px"], style["height_px"]
    size = style["font_size_pt"]

    fig, ax = _part_canvas(style)
    label_w = max(_part_text_px(fig, text, size)[0] for text in texts)
    label_h = max(_part_text_px(fig, text, size)[1] for text in texts)
    reach = PART_LABEL_GAP_PX * 2 + PART_MARGIN_PX
    if half:
        radius = min(width / 2 - label_w - reach, height - label_h - reach - PART_MARGIN_PX)
        block = label_h + PART_LABEL_GAP_PX * 2 + radius       # labels above the arc, then the half circle
        centre = (width / 2, (height - block) / 2 + block)
        first, sweep = 180.0, 180.0                            # from 9 o'clock over the top to 3 o'clock
    else:
        radius = min(width / 2 - label_w - reach, height / 2 - label_h - reach)
        centre = (width / 2, height / 2)
        first, sweep = -90.0, 360.0                            # the canvas runs downwards: -90 degrees is 12 o'clock
    if radius < PART_MIN_RADIUS_PX:
        raise ValueError("pie: the slice labels leave no room for the circle; use shorter names or a bar chart")
    ring = radius * 0.42 if hole else None                     # ring thickness
    inner = radius - ring if hole else 0.0

    turned = first + sweep * np.concatenate([[0.0], np.cumsum(values) / total])
    notes = []
    for index, (text, fill) in enumerate(zip(texts, fills)):
        if values[index] <= 0:
            continue
        ax.add_patch(matplotlib.patches.Wedge(centre, radius, turned[index], turned[index + 1], width=ring,
                                              facecolor=fill, edgecolor=colors["surface"],
                                              linewidth=_part_pt(PART_GAP_PX), zorder=2))
        angle = math.radians((turned[index] + turned[index + 1]) / 2)
        notes.append((text, math.cos(angle), math.sin(angle)))

    # labels outside the circle, moved apart on each side where they would overlap
    line_h = _part_px(size) * 1.25 * 2                         # a label is two lines: name, value
    for side in (1, -1):
        group = [(text, dx, dy) for text, dx, dy in notes if (dx >= 0) == (side > 0)]
        if not group:
            continue
        wanted = [centre[1] + (radius + PART_LABEL_GAP_PX * 2) * dy for _text, _dx, dy in group]
        top = PART_MARGIN_PX + line_h / 2
        bottom = (centre[1] if half else height - PART_MARGIN_PX) - line_h / 2
        places = _part_spread(wanted, line_h, top, bottom, "pie")
        for (text, dx, dy), want, place in zip(group, wanted, places):
            edge = (centre[0] + radius * dx, centre[1] + radius * dy)
            moved = abs(place - want) > 1.0
            off = math.sqrt(max((radius + PART_LABEL_GAP_PX * 2) ** 2 - (place - centre[1]) ** 2, 0.0))
            x = centre[0] + side * max(off, abs(dx) * (radius + PART_LABEL_GAP_PX * 2)) if not moved else \
                centre[0] + side * (max(off, 0.0) + PART_LABEL_GAP_PX * 2)
            if abs(dx) < 0.25 and not moved:
                ax.text(centre[0] + (radius + PART_LABEL_GAP_PX * 2) * dx, place, text, ha="center",
                        va="bottom" if dy < 0 else "top", fontsize=size, linespacing=1.15)
                continue
            bound = width / 2 - label_w - PART_MARGIN_PX
            x = centre[0] + side * min(abs(x - centre[0]), bound)
            if moved:
                ax.plot([edge[0], x - side * PART_LABEL_GAP_PX / 2], [edge[1], place], color=colors["axis"],
                        linewidth=0.8, zorder=1)
            ax.text(x, place, text, ha="left" if side > 0 else "right", va="center", fontsize=size, linespacing=1.15)

    if options.get("center_value") and hole:
        big = style["font_size_pt"] * PART_BIG
        ax.text(centre[0], centre[1] - (inner * 0.35 if half else 0), _part_printer(options)(total), ha="center",
                va="center", fontsize=big, fontweight="bold")
    if half:
        for level, label in _part_levels(data, options):
            angle = math.radians(first + sweep * level / total)
            dx, dy = math.cos(angle), math.sin(angle)
            ax.plot([centre[0] + (inner - PART_LABEL_GAP_PX) * dx, centre[0] + (radius + PART_LABEL_GAP_PX) * dx],
                    [centre[1] + (inner - PART_LABEL_GAP_PX) * dy, centre[1] + (radius + PART_LABEL_GAP_PX) * dy],
                    color=colors["text_primary"], linewidth=_part_pt(PART_LINE_PX), zorder=3)
            spot = max(inner - PART_LABEL_GAP_PX * 3, 0.0)
            ax.text(centre[0] + spot * dx, centre[1] + spot * dy, label, ha="center", va="top" if hole else "bottom",
                    fontsize=style["font_size_min_pt"], color=colors["text_secondary"], zorder=4)
    if _part_collide(fig, list(ax.texts)):
        raise ValueError("pie: the slice labels overlap or leave the picture; use fewer slices, shorter names or a bar chart")
    return fig


def _part_levels(data, options, key="reference_lines"):
    """Reference levels as (value, label) pairs: numbers, {"value", "label"} mappings or column names."""
    printer = _part_printer(options)
    levels = []
    for entry in options.get(key) or []:
        if isinstance(entry, dict):
            levels.append((float(entry["value"]), str(entry.get("label", printer(entry["value"])))))
        elif isinstance(entry, str):
            if entry not in data.columns:
                raise KeyError("reference line %r is neither a number nor a column of the sheet (columns: %s)"
                               % (entry, list(data.columns)))
            found = data[entry].dropna().unique()
            if not len(found):
                raise ValueError("empty reference column: " + entry)
            name = options.get("display_names", {}).get(entry, entry.replace("_", " "))
            levels.extend((float(value), "%s %s" % (name, printer(value))) for value in found)
        else:
            levels.append((float(entry), printer(entry)))
    return levels


# ------------------------------------------------------------------ waffle

def _part_largest_remainder(amounts, total):
    """Whole cells per amount that add up to `total` (largest remainder method)."""
    floors = np.floor(amounts + 1e-9).astype(int)
    left = int(total - floors.sum())
    order = np.argsort(-(amounts - floors), kind="stable")
    for index in order[:max(left, 0)]:
        floors[index] += 1
    return floors


def _part_unit_rows(fig, ax, names, values, fills, options, style):
    """A row of equal marks per category; one mark stands for the same amount in every row."""
    width, height = style["width_px"], style["height_px"]
    size = style["font_size_pt"]
    unit = next((step for step in PART_ICON_UNITS
                 if values.max() / step <= PART_ICONS_PER_ROW and np.allclose(values / step, np.round(values / step))), None)
    if unit is None:
        raise ValueError("waffle: the values are not whole multiples of one unit that gives at most %d marks a row; "
                         "use a bar chart" % PART_ICONS_PER_ROW)
    counts = np.round(values / unit).astype(int)
    printer = _part_printer(options)
    name_w = max(_part_text_px(fig, _part_wrap(name), size)[0] for name in names)
    value_w = max(_part_text_px(fig, printer(number), size)[0] for number in values)
    key_h = _part_px(style["font_size_min_pt"]) * 2.2
    pitch_y = (height - 2 * PART_MARGIN_PX - key_h) / len(names)
    left = PART_MARGIN_PX + name_w + PART_LABEL_GAP_PX * 2
    pitch_x = (width - left - value_w - PART_LABEL_GAP_PX * 2 - PART_MARGIN_PX) / max(counts.max(), 1)
    mark = min(PART_ICON_MAX_PX, pitch_y * PART_SLOT_SHARE, pitch_x - PART_GAP_PX)
    if mark < PART_GAP_PX * 3 or pitch_y < _part_px(size) * 1.2:
        raise ValueError("waffle: %d rows of up to %d marks do not fit; use a bar chart" % (len(names), counts.max()))
    pitch_x = mark + PART_GAP_PX * 2
    round_marks = options.get("mark", "square") == "icon"
    for row, (name, number, count, fill) in enumerate(zip(names, values, counts, fills)):
        y = PART_MARGIN_PX + pitch_y * (row + 0.5)
        ax.text(PART_MARGIN_PX + name_w, y, _part_wrap(name), ha="right", va="center", fontsize=size)
        for index in range(count):
            x = left + pitch_x * index
            if round_marks:
                ax.add_patch(matplotlib.patches.Circle((x + mark / 2, y), mark / 2, facecolor=fill, edgecolor="none"))
            else:
                ax.add_patch(matplotlib.patches.Rectangle((x, y - mark / 2), mark, mark, facecolor=fill, edgecolor="none"))
        ax.text(left + pitch_x * count + PART_LABEL_GAP_PX, y, printer(number), ha="left", va="center", fontsize=size)
    key_y = height - PART_MARGIN_PX - key_h / 2
    small = min(mark, _part_px(style["font_size_min_pt"]))
    shade = style["colors"]["context"]
    if round_marks:
        ax.add_patch(matplotlib.patches.Circle((left + small / 2, key_y), small / 2, facecolor=shade, edgecolor="none"))
    else:
        ax.add_patch(matplotlib.patches.Rectangle((left, key_y - small / 2), small, small, facecolor=shade, edgecolor="none"))
    ax.text(left + small + PART_LABEL_GAP_PX, key_y, "= " + _part_number(unit, 0, options.get("value_unit", "")),
            ha="left", va="center", fontsize=style["font_size_min_pt"], color=style["colors"]["text_secondary"])


@archetype("waffle")
def draw_waffle(data, fields, options, style):
    """A grid of equal cells coloured by category, or rows of equal marks that count units.

    fields   value      layout "grid": each row's share of the whole in per cent (the rows sum to 100 or less);
                        layout "unit_rows": an amount that is a whole multiple of one unit
             category   optional: the names of the parts; without it the sheet is one share
    options  layout      "grid" (default: 10 x 10 cells, one cell = 1 %) or "unit_rows" (one row of marks per category)
             grid_total  100 (default) or 1000 (one cell = 0.1 %)
             mark        "square" (default) or "icon" (round marks)
             emphasis, value_decimals, value_unit
    The grid is filled row by row in the order of the sheet; cells beyond the sum of the shares
    stay light. The first row's number is printed large beside the grid, the others at text size.
    The key under the marks says what one mark stands for.
    """
    value, category = fields["value"], fields.get("category")
    rows = data.dropna(subset=[value])
    values = rows[value].astype(float).to_numpy()
    names = [str(item) for item in rows[category]] if category else [str(value)] * len(rows)
    if not len(values) or values.min() < 0:
        raise ValueError("waffle: needs at least one value, all zero or more")
    colors = style["colors"]
    emphasis = options.get("emphasis")
    if emphasis or len(names) == 1:
        fills = emphasis_colors(names, emphasis, style, by_color=True)
    else:
        fills = series_colors(style, len(names))
    width, height = style["width_px"], style["height_px"]
    fig, ax = _part_canvas(style)
    if options.get("layout", "grid") == "unit_rows":
        _part_unit_rows(fig, ax, names, values, fills, options, style)
        return fig

    total = int(options.get("grid_total", 100))
    if total not in (100, 1000):
        raise ValueError("waffle: grid_total must be 100 or 1000, got %r" % total)
    if values.sum() > 100.0 + 1e-6:
        raise ValueError("waffle: the shares sum to %s; a grid shows shares of one whole (100 or less)"
                         % _part_number(values.sum(), 1))
    columns, lines = (10, 10) if total == 100 else (40, 25)
    cells = _part_largest_remainder(values * total / 100.0, round(values.sum() * total / 100.0))
    owner = np.repeat(np.arange(len(values)), cells)
    key_h = _part_px(style["font_size_min_pt"]) * 2.2
    side = min((height - 2 * PART_MARGIN_PX - key_h) / lines, (width * 0.55 - PART_MARGIN_PX) / columns)
    gap = PART_GAP_PX if total == 100 else 1
    left, top = PART_MARGIN_PX, PART_MARGIN_PX
    for cell in range(total):
        x = left + (cell % columns) * side
        y = top + (cell // columns) * side
        fill = fills[owner[cell]] if cell < len(owner) else colors["grid"]
        ax.add_patch(matplotlib.patches.Rectangle((x + gap / 2, y + gap / 2), side - gap, side - gap,
                                                  facecolor=fill, edgecolor="none"))
    key_y = top + lines * side + key_h / 2
    small = _part_px(style["font_size_min_pt"]) * 0.8
    ax.add_patch(matplotlib.patches.Rectangle((left + gap / 2, key_y - small / 2), small, small,
                                              facecolor=colors["context"], edgecolor="none"))
    ax.text(left + small + PART_LABEL_GAP_PX, key_y, "= " + _part_number(100.0 / total, 0 if total == 100 else 1, "%"),
            ha="left", va="center", fontsize=style["font_size_min_pt"], color=colors["text_secondary"])

    # the numbers beside the grid: the first one large, the rest as a list with a swatch each
    printer = _part_printer(options, "%")
    x = left + columns * side + PART_MARGIN_PX * 3
    big = style["font_size_pt"] * PART_BIG
    big_h = _part_px(big) * 1.2
    line_h = _part_px(style["font_size_pt"]) * 1.6
    block = big_h + line_h * len(names)
    y = top + max((lines * side - block) / 2, 0.0)
    ax.text(x, y + big_h / 2, printer(values[0]), ha="left", va="center", fontsize=big, fontweight="bold")
    y += big_h
    swatch = _part_px(style["font_size_min_pt"]) * 0.8
    for index, (name, number, fill) in enumerate(zip(names, values, fills)):
        centre = y + line_h * (index + 0.5)
        ax.add_patch(matplotlib.patches.Rectangle((x, centre - swatch / 2), swatch, swatch, facecolor=fill, edgecolor="none"))
        text = _part_wrap(name) if index == 0 else "%s  %s" % (_part_wrap(name), printer(number))
        ax.text(x + swatch + PART_LABEL_GAP_PX, centre, text, ha="left", va="center", fontsize=style["font_size_pt"])
    if _part_collide(fig, list(ax.texts)):
        raise ValueError("waffle: the labels beside the grid do not fit; use fewer parts or shorter names")
    return fig


# ------------------------------------------------------------------ packed_circles

def _part_touching(first, second, radius):
    """Centres of a circle of the given radius that touches both placed circles (0 or 2 of them)."""
    (x1, y1, r1), (x2, y2, r2) = first, second
    d1, d2 = r1 + radius, r2 + radius
    gap = math.hypot(x2 - x1, y2 - y1)
    if gap == 0 or gap > d1 + d2 or gap < abs(d1 - d2):
        return []
    along = (d1 * d1 - d2 * d2 + gap * gap) / (2 * gap)
    off = math.sqrt(max(d1 * d1 - along * along, 0.0))
    ux, uy = (x2 - x1) / gap, (y2 - y1) / gap
    mx, my = x1 + along * ux, y1 + along * uy
    return [(mx - off * uy, my + off * ux), (mx + off * uy, my - off * ux)]


def _part_pack(radii):
    """Centres for circles packed around the origin without overlap, the same every time.

    Greedy: the largest circle goes first; each next one takes the free place nearest the
    origin among the places that touch two circles already there.
    """
    order = sorted(range(len(radii)), key=lambda index: (-radii[index], index))
    placed = []
    centres = [None] * len(radii)
    for index in order:
        radius = radii[index]
        if not placed:
            spot = (0.0, 0.0)
        elif len(placed) == 1:
            spot = (placed[0][2] + radius, 0.0)
        else:
            options = []
            for a in range(len(placed)):
                for b in range(a + 1, len(placed)):
                    for x, y in _part_touching(placed[a], placed[b], radius):
                        if all(math.hypot(x - px, y - py) >= pr + radius - 1e-7 for px, py, pr in placed):
                            options.append((round(math.hypot(x, y), 6), round(x, 6), round(y, 6)))
            _distance, x, y = min(options)
            spot = (x, y)
        placed.append((spot[0], spot[1], radius))
        centres[index] = spot
    return centres


def _part_enclose(centres, radii):
    """A circle around packed circles: centre of their bounding box, radius to the farthest edge."""
    xs = [x for x, _y in centres]
    ys = [y for _x, y in centres]
    low_x = min(x - r for x, r in zip(xs, radii))
    high_x = max(x + r for x, r in zip(xs, radii))
    low_y = min(y - r for y, r in zip(ys, radii))
    high_y = max(y + r for y, r in zip(ys, radii))
    cx, cy = (low_x + high_x) / 2, (low_y + high_y) / 2
    return cx, cy, max(math.hypot(x - cx, y - cy) + r for x, y, r in zip(xs, ys, radii))


def _part_nest(rows, levels, value, depth=0):
    """Pack a hierarchy: returns the circles as (x, y, radius, label, value or None, depth) around the origin."""
    level = levels[depth]
    if depth == len(levels) - 1:
        radii = [math.sqrt(max(number, 0.0)) for number in rows[value]]
        centres = _part_pack(radii)
        return [(x, y, r, str(name), float(number), depth)
                for (x, y), r, name, number in zip(centres, radii, rows[level], rows[value])]
    children, outer = [], []
    for name in dict.fromkeys(rows[level]):
        inner = _part_nest(rows[rows[level] == name], levels, value, depth + 1)
        leaves = [circle for circle in inner if circle[5] == depth + 1]
        cx, cy, radius = _part_enclose([(c[0], c[1]) for c in leaves], [c[2] for c in leaves])
        radius *= 1.06                                         # a little air between a parent and its children
        children.append([(x - cx, y - cy, r, label, number, level_depth) for x, y, r, label, number, level_depth in inner])
        outer.append((radius, str(name)))
    centres = _part_pack([radius for radius, _name in outer])
    circles = []
    for (x, y), (radius, name), inner in zip(centres, outer, children):
        circles.append((x, y, radius, name, None, depth))
        circles += [(x + ix, y + iy, r, label, number, level_depth) for ix, iy, r, label, number, level_depth in inner]
    return circles


@archetype("packed_circles")
def draw_packed_circles(data, fields, options, style):
    """Circles whose area is the value, in a row or packed; packed circles may sit inside their parent.

    fields   category   one column; with nested, two or three columns from the outer level to the inner one
             value      zero or more
    options  layout   "packed" (default) or "row" (side by side on one line, name and value under each circle)
             sort     "none" (default), "asc", "desc" (row layout: order of the circles)
             nested   False (default); True draws each inner level inside its parent's circle
             emphasis, value_decimals, value_unit
    The area, not the diameter, follows the value. In the packed layout a circle is labelled
    only when its name and value fit inside it; a parent is named above its circle.
    """
    levels, value = _part_columns(fields, "category"), fields["value"]
    rows = data.dropna(subset=levels + [value])
    if not len(rows) or rows[value].min() < 0:
        raise ValueError("packed_circles: needs at least one value, all zero or more")
    if options.get("sort") in ("asc", "desc"):
        rows = rows.sort_values(value, ascending=options["sort"] == "asc", kind="stable")
    printer = _part_printer(options)
    colors = style["colors"]
    width, height = style["width_px"], style["height_px"]
    size, small = style["font_size_pt"], style["font_size_min_pt"]
    fig, ax = _part_canvas(style)

    if options.get("layout", "packed") == "row":
        names = [str(item) for item in rows[levels[0]]]
        values = rows[value].astype(float).to_numpy()
        fills = emphasis_colors(names, options.get("emphasis"), style)
        texts = ["%s\n%s" % (_part_wrap(name), printer(number)) for name, number in zip(names, values)]
        boxes = [_part_text_px(fig, text, size) for text in texts]
        label_h = max(box[1] for box in boxes)
        shares = np.sqrt(values / values.max()) if values.max() > 0 else np.ones(len(values))
        room_h = height - 2 * PART_MARGIN_PX - label_h - PART_LABEL_GAP_PX * 2
        largest = room_h / 2                                   # radius of the largest circle; shrink until the row fits
        for _attempt in range(60):
            slots = [max(2 * largest * share, box[0]) + PART_MARGIN_PX for share, box in zip(shares, boxes)]
            if sum(slots) <= width - 2 * PART_MARGIN_PX:
                break
            largest *= 0.94
        if sum(slots) > width - 2 * PART_MARGIN_PX or largest < PART_ROW_MIN_R_PX:
            raise ValueError("packed_circles: %d circles with their labels do not fit in one row; use a bar chart"
                             % len(names))
        x = (width - sum(slots)) / 2
        middle = PART_MARGIN_PX + largest
        for share, slot, text, fill in zip(shares, slots, texts, fills):
            ax.add_patch(matplotlib.patches.Circle((x + slot / 2, middle), largest * share, facecolor=fill, edgecolor="none"))
            ax.text(x + slot / 2, middle + largest + PART_LABEL_GAP_PX * 2, text, ha="center", va="top",
                    fontsize=size, linespacing=1.15)
            x += slot
        return fig

    if options.get("nested") and len(levels) > 1:
        circles = _part_nest(rows, levels, value)
    else:
        circles = _part_nest(rows, levels[-1:], value)
    leaf_depth = max(circle[5] for circle in circles)
    head = _part_px(small) * 1.6 if leaf_depth > 0 else 0.0     # room for a parent's name above its circle
    low_x = min(x - r for x, _y, r, *_rest in circles)
    high_x = max(x + r for x, _y, r, *_rest in circles)
    low_y = min(y - r for _x, y, r, *_rest in circles)
    high_y = max(y + r for _x, y, r, *_rest in circles)
    scale = min((width - 2 * PART_MARGIN_PX) / max(high_x - low_x, 1e-9),
                (height - 2 * PART_MARGIN_PX - head) / max(high_y - low_y, 1e-9))
    shift_x = width / 2 - scale * (low_x + high_x) / 2
    shift_y = (height + head) / 2 - scale * (low_y + high_y) / 2
    top_names = list(dict.fromkeys(circle[3] for circle in circles if circle[5] == 0))
    emphasis = options.get("emphasis")
    if leaf_depth == 0:
        shade = dict(zip(top_names, emphasis_colors(top_names, emphasis, style)))
    else:
        shade = dict(zip(top_names, emphasis_colors(top_names, emphasis, style) if emphasis
                         else series_colors(style, len(top_names))))
    owner = None
    for x, y, r, label, number, depth in circles:
        px, py, pr = shift_x + scale * x, shift_y + scale * y, scale * r
        if depth == 0:
            owner = label
        if depth < leaf_depth:                                 # a parent: an outline with its name above
            ax.add_patch(matplotlib.patches.Circle((px, py), pr, facecolor=shade[owner], alpha=0.08 * (depth + 1),
                                                   edgecolor="none", zorder=1 + depth))
            ax.add_patch(matplotlib.patches.Circle((px, py), pr, fill=False, edgecolor=shade[owner],
                                                   linewidth=0.8, zorder=1 + depth))
            if depth == 0:
                ax.text(px, py - pr - PART_LABEL_GAP_PX / 2, label, ha="center", va="bottom", fontsize=small,
                        color=colors["text_secondary"], zorder=6)
            continue
        fill = shade[owner]
        ax.add_patch(matplotlib.patches.Circle((px, py), max(pr - PART_GAP_PX / 2, 0.5), facecolor=fill,
                                               edgecolor="none", zorder=4))
        text = "%s\n%s" % (_part_wrap(label), printer(number))
        text_w, text_h = _part_text_px(fig, text, small)
        if math.hypot(text_w, text_h) / 2 + PART_GAP_PX <= pr:  # labels on the large circles only
            ax.text(px, py, text, ha="center", va="center", fontsize=small, color=_part_ink(fill, style),
                    linespacing=1.15, zorder=5)
    if leaf_depth > 0 and _part_collide(fig, [text for text in ax.texts if text.get_zorder() == 6]):
        raise ValueError("packed_circles: the names of the outer circles overlap; use shorter names or fewer groups")
    return fig


# ------------------------------------------------------------------ venn

def _part_lens_area(first, second, gap):
    """Area shared by two circles whose centres are `gap` apart."""
    if gap >= first + second:
        return 0.0
    if gap <= abs(first - second):
        return math.pi * min(first, second) ** 2
    a = first * first * math.acos((gap * gap + first * first - second * second) / (2 * gap * first))
    b = second * second * math.acos((gap * gap + second * second - first * first) / (2 * gap * second))
    c = 0.5 * math.sqrt((-gap + first + second) * (gap + first - second) * (gap - first + second) * (gap + first + second))
    return a + b - c


def _part_gap_for(first, second, shared):
    """Distance between two centres that gives the shared area (bisection; the area falls as the gap grows)."""
    low, high = abs(first - second), first + second
    for _step in range(60):
        middle = (low + high) / 2
        if _part_lens_area(first, second, middle) > shared:
            low = middle
        else:
            high = middle
    return (low + high) / 2


def _part_region_spot(mask, xs, ys):
    """The point deepest inside a region of the sampling grid (None for an empty region)."""
    if not mask.any():
        return None
    inner = mask.copy()
    while True:
        core = inner.copy()
        core[1:, :] &= inner[:-1, :]
        core[:-1, :] &= inner[1:, :]
        core[:, 1:] &= inner[:, :-1]
        core[:, :-1] &= inner[:, 1:]
        core[0, :] = core[-1, :] = False
        core[:, 0] = core[:, -1] = False
        if not core.any():
            break
        inner = core
    lines, columns = np.nonzero(inner)
    middle = np.argmin((lines - lines.mean()) ** 2 + (columns - columns.mean()) ** 2)
    return xs[columns[middle]], ys[lines[middle]]


@archetype("venn")
def draw_venn(data, fields, options, style):
    """Two or three overlapping circles with the count of every region.

    fields   set     names the region of a row: the sets it belongs to, joined by "&" ("A", "B", "A & B")
             count   how many items are in exactly that region
    options  sized   True (default): circle areas follow the set sizes and, for two sets, the overlap
                     follows its count exactly; for three sets the pairwise overlaps are matched as far as
                     three circles allow. False: equal circles in a fixed arrangement.
             emphasis (set names), value_decimals, value_unit
    A region with a count but no area in the sized drawing makes the function fall back to the
    equal-circle arrangement, so every count has a place.
    """
    set_name, count_name = fields["set"], fields["count"]
    rows = data.dropna(subset=[set_name, count_name])
    regions = {}
    for label, number in zip(rows[set_name], rows[count_name]):
        members = tuple(part.strip() for part in str(label).split("&") if part.strip())
        regions[frozenset(members)] = (float(number), members)
    names = list(dict.fromkeys(name for _number, members in regions.values() for name in members))
    if not names:
        raise ValueError("venn: no rows to draw")
    if len(names) not in (2, 3):
        raise ValueError("venn: needs two or three sets, got %d (%s); use an UpSet plot or bars for more"
                         % (len(names), ", ".join(names)))
    if any(number < 0 for number, _members in regions.values()):
        raise ValueError("venn: region counts must be zero or more")
    printer = _part_printer(options)
    width, height = style["width_px"], style["height_px"]
    size, small = style["font_size_pt"], style["font_size_min_pt"]

    totals = {name: sum(number for key, (number, _m) in regions.items() if name in key) for name in names}

    def arrange(sized):
        if not sized or min(totals.values()) <= 0:
            radii = [1.0] * len(names)
            if len(names) == 2:
                return radii, [(-0.6, 0.0), (0.6, 0.0)]
            return radii, [(-0.6, -0.35), (0.6, -0.35), (0.0, 0.7)]
        radii = [math.sqrt(totals[name] / math.pi) for name in names]
        def pair_gap(i, j):
            shared = sum(number for key, (number, _m) in regions.items() if names[i] in key and names[j] in key)
            return _part_gap_for(radii[i], radii[j], shared)
        if len(names) == 2:
            gap = pair_gap(0, 1)
            return radii, [(-gap / 2, 0.0), (gap / 2, 0.0)]
        ab, ac, bc = pair_gap(0, 1), pair_gap(0, 2), pair_gap(1, 2)
        ab = max(ab, 1e-9)
        along = (ac * ac - bc * bc + ab * ab) / (2 * ab)
        off = math.sqrt(max(ac * ac - along * along, 0.0))     # a flat triangle when the three gaps do not close
        return radii, [(0.0, 0.0), (ab, 0.0), (along, off)]

    def measure(radii, centres):
        low_x = min(x - r for (x, _y), r in zip(centres, radii))
        high_x = max(x + r for (x, _y), r in zip(centres, radii))
        low_y = min(y - r for (_x, y), r in zip(centres, radii))
        high_y = max(y + r for (_x, y), r in zip(centres, radii))
        xs = np.linspace(low_x, high_x, PART_VENN_GRID)
        ys = np.linspace(low_y, high_y, PART_VENN_GRID)
        grid_x, grid_y = np.meshgrid(xs, ys)
        inside = [np.hypot(grid_x - x, grid_y - y) <= r for (x, y), r in zip(centres, radii)]
        spots = {}
        for key in regions:
            mask = np.ones_like(grid_x, dtype=bool)
            for name, within in zip(names, inside):
                mask &= within if name in key else ~within
            spots[key] = _part_region_spot(mask, xs, ys)
        return (low_x, high_x, low_y, high_y), spots

    radii, centres = arrange(options.get("sized", True))
    box, spots = measure(radii, centres)
    if any(spot is None and regions[key][0] > 0 for key, spot in spots.items()):
        radii, centres = arrange(False)
        box, spots = measure(radii, centres)

    fig, ax = _part_canvas(style)
    name_w = max(_part_text_px(fig, _part_wrap(name), size)[0] for name in names)
    name_h = max(_part_text_px(fig, _part_wrap(name), size)[1] for name in names)
    low_x, high_x, low_y, high_y = box
    scale = min((width - 2 * (PART_MARGIN_PX + name_w + PART_LABEL_GAP_PX)) / (high_x - low_x),
                (height - 2 * (PART_MARGIN_PX + name_h + PART_LABEL_GAP_PX)) / (high_y - low_y))
    if scale * min(radii) < PART_MIN_RADIUS_PX / 2:
        raise ValueError("venn: the set sizes differ too much to draw the smallest circle; use sized false or bars")
    shift_x = width / 2 - scale * (low_x + high_x) / 2
    shift_y = height / 2 - scale * (low_y + high_y) / 2
    emphasis = options.get("emphasis")
    fills = emphasis_colors(names, emphasis, style) if emphasis else series_colors(style, len(names))
    middle_x = sum(x for x, _y in centres) / len(centres)
    middle_y = sum(y for _x, y in centres) / len(centres)
    for name, (x, y), radius, fill in zip(names, centres, radii, fills):
        px, py, pr = shift_x + scale * x, shift_y + scale * y, scale * radius
        ax.add_patch(matplotlib.patches.Circle((px, py), pr, facecolor=fill, alpha=0.18, edgecolor="none", zorder=1))
        ax.add_patch(matplotlib.patches.Circle((px, py), pr, fill=False, edgecolor=fill,
                                               linewidth=_part_pt(PART_LINE_PX), zorder=2))
        dx, dy = x - middle_x, y - middle_y
        if len(names) == 2:
            dx, dy = (-1.0 if dx < 0 else 1.0), -1.2            # two sets: names above, towards the outer side
        reach = math.hypot(dx, dy) or 1.0
        dx, dy = dx / reach, dy / reach
        ax.text(px + (pr + PART_LABEL_GAP_PX) * dx, py + (pr + PART_LABEL_GAP_PX) * dy, _part_wrap(name),
                ha="center" if abs(dx) < 0.3 else ("left" if dx > 0 else "right"),
                va="center" if abs(dy) < 0.3 else ("top" if dy > 0 else "bottom"), fontsize=size, fontweight="bold")
    for key, (number, _members) in regions.items():
        spot = spots[key]
        if spot is not None:
            ax.text(shift_x + scale * spot[0], shift_y + scale * spot[1], printer(number), ha="center", va="center",
                    fontsize=size if len(key) == 1 else small, zorder=3)
    if _part_collide(fig, list(ax.texts)):
        raise ValueError("venn: the labels overlap or leave the picture; use shorter set names")
    return fig
