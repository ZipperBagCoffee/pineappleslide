"""Basic drawing archetypes: bar, line, scatter.

The generated script carries a copy of this source without the package around
it, so everything here uses only what `_base` provides (its helpers and its
`np`, `pd`, `plt`, `matplotlib`, `math`) and the module-level names below.

Shared rules (dataviz skill; D001 plan): no title inside the picture, one axis,
direct labels before a legend, one accent plus context gray when something is
emphasised, text in the text colours and never in a series colour.
"""

from ._base import (
    place_annotations,
    PX_PER_INCH,
    archetype,
    date_ticks,
    chart_number,
    currency_apart,
    pick_scale,
    scale_decimals,
    short_ticks,
    emphasis_colors,
    format_number,
    hold_range,
    line_tints,
    reference_decimals,
    math,
    matplotlib,
    money_title,
    new_axes,
    np,
    pd,
    series_colors,
    style_axes,
    unit_note,
)

# Mark sizes in slide pixels (dataviz skill, references/marks-and-anatomy.md).
BAR_MAX_PX = 48             # a bar is at most this thick
BAR_SLOT_SHARE = 0.64       # and never fills its slot
MARKER_PX = 9               # visible dot diameter: at least 8 px
RING_PX = 2                 # surface-coloured ring around a dot
LABEL_GAP_PX = 6            # between a mark and its direct label
MAX_AXIS_LABELS = 8         # category labels shown along a line chart's x axis


def _basic_display(options, column):
    return options.get("display_names", {}).get(column, str(column).replace("_", " "))


def _basic_number(value, decimals=None, unit=""):
    """Use whole numbers for counts. Preserve small nonzero fractions and explicit precision."""
    if decimals is None:
        magnitude = abs(float(value)) if value is not None else 0
        decimals = (0 if not magnitude or magnitude.is_integer() else
                    max(1, -int(np.floor(np.log10(magnitude)))) if np.isfinite(magnitude) else 1)
    return format_number(value, decimals, unit)


def _pt(pixels):
    """Slide pixels to points (matplotlib sizes are in points)."""
    return pixels * 72.0 / PX_PER_INCH


def _number_formatter(options, style):
    """The decimals of the values are for the values: a tick prints those its own step needs (_base.short_ticks)."""
    decimals, unit = options.get("value_decimals"), options.get("value_unit", "")
    return short_ticks(lambda value: _basic_number(value, max(decimals or 0, _line_decimals(value)), unit), unit, style)


def _label_above_axis(ax, text, style):
    """The value axis label, horizontal at the top left: readable without turning the head. A long one wraps."""
    if text:
        size_px = style["font_size_min_pt"] * PX_PER_INCH / 72
        wide = sum(1.0 if ord(c) > 0x2E80 else 0.55 for c in text) * size_px       # a Korean character fills its square
        text = _bar_wrap(text, int(len(text) * 0.85 * style["width_px"] / wide)) if wide > 0.85 * style["width_px"] else text
        ax.annotate(text, (0.0, 1.0), xycoords="axes fraction", xytext=(0, _pt(LABEL_GAP_PX)),
                    textcoords="offset points", ha="left", va="bottom", annotation_clip=False,
                    fontsize=style["font_size_min_pt"], color=style["colors"]["text_secondary"])


def _dot_style(style):
    diameter = _pt(MARKER_PX + RING_PX)
    return {"edgecolors": style["colors"]["surface"], "linewidths": _pt(RING_PX), "s": diameter ** 2}


# ---------------------------------------------------------------- bar chart
# Constants and helpers that only draw_bar uses. Their names start with BAR_ / _bar_ so that, in a
# generated script (all drawing modules in one namespace), they cannot replace another module's.
#
# How the pieces of a chart spec reach draw_bar (the registry names the options; these forms are the
# drawing code's reading of "the chart spec resolves it"):
#   hierarchy levels   fields["category"] as a list of columns from the outer level to the inner one
#                      (or category, category2, category3); a parent row leaves the inner columns empty
#   reference_lines    each entry a number, a {"label": ..., "value": ...} pair, or the name of a column
#                      of the sheet that holds that one value (the line is labelled with name and value)

BAR_LABEL_CHARS = 28          # a category label wraps after this many characters (builder's choice)
BAR_INDENT = "\u00a0" * 4     # one hierarchy level of indent in front of a category label
BAR_HAIRLINE_PX = 1           # reference lines and interval whiskers
BAR_TARGET_PX = 3             # target marker line: heavier than a whisker, lighter than a bar


def _bar_columns(fields, role):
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


def _bar_wrap(name, characters=None):
    """A long category label on several lines, broken between words (never turned, never cut)."""
    lines, line = [], ""
    for word in name.split(" "):
        if line and len(line) + 1 + len(word) > (characters or BAR_LABEL_CHARS):
            lines.append(line)
            line = word
        else:
            line = line + " " + word if line else word
    return "\n".join(lines + [line])


def _bar_title_below(fig, ax, text, options, style):
    """The value axis title under the plot, on as many lines as it takes to stay inside the picture.

    It is centred on the plot, so the nearer edge of the picture limits it. A plot that is moved to stand like the one
    beside it (options["shared_frame"], see _base) has its place there.
    """
    title = ax.set_xlabel(text, fontsize=style["font_size_min_pt"])
    if not text:
        return
    fig.draw_without_rendering()                       # the names beside the bars have their room now
    box, frame = ax.get_window_extent(), options.get("shared_frame") or {}
    start, end = [_pt(edge) / 72 * fig.dpi for edge in frame["span_px"]] if frame.get("axis") == "x" else (box.x0, box.x1)
    middle = (start + end) / 2
    room = 2 * min(middle, fig.bbox.width - middle)
    lines = []
    for word in text.split(" "):
        title.set_text(" ".join([*lines[-1:], word]))
        if lines and title.get_window_extent().width > room:
            lines.append(word)
        else:
            lines[-1:] = [title.get_text()]
    title.set_text("\n".join(lines))


def _bar_refuse(options):
    """Stop on options that a hard rule removes (research doc 08: R-AX1, R-AX4, R-AX6, L03)."""
    if options.get("three_d"):
        raise ValueError("bar: three_d is not drawn (hard rule: no 3-D)")
    if options.get("dual_axis"):
        raise ValueError("bar: dual_axis is not drawn (hard rule: one value scale per panel)")
    if options.get("log_scale"):
        raise ValueError("bar: log_scale is not drawn on bars (hard rule: bars need a linear axis from zero)")
    if options.get("zero_baseline", True) is False:
        raise ValueError("bar: zero_baseline false is not drawn (hard rule: bars start at zero)")
    if options.get("stack", "none") not in (None, "none"):
        raise ValueError("bar: stack %r is drawn by the stacked_bar archetype" % options["stack"])


def _bar_levels(data, options, printer):
    """Reference levels as (value, label) pairs."""
    levels = []
    for entry in options.get("reference_lines") or []:
        if isinstance(entry, dict):
            levels.append((float(entry["value"]), str(entry.get("label", printer(entry["value"])))))
        elif isinstance(entry, str):
            if entry not in data.columns:
                raise KeyError("reference line %r is neither a number nor a column of the sheet (columns: %s)"
                               % (entry, list(data.columns)))
            found = data[entry].dropna().unique()
            if not len(found):
                raise ValueError("empty reference column: " + entry)
            name = _basic_display(options, entry)
            levels.extend((float(value), "%s %s" % (name, printer(value))) for value in found)
        else:
            levels.append((float(entry), printer(entry)))
    return levels


def _bar_collide(fig, texts):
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


def _bar_make_room(fig, ax, texts, horizontal):
    """Widen the value axis until the texts at the bar ends sit inside the plot area.

    A text that hangs over the low end would otherwise run into the category labels.
    """
    for _attempt in range(4):
        fig.draw_without_rendering()
        renderer = fig.canvas.get_renderer()
        frame = ax.get_window_extent(renderer)
        low, high = ax.get_xlim() if horizontal else ax.get_ylim()
        start, size = (frame.x0, frame.width) if horizontal else (frame.y0, frame.height)
        grow_low = grow_high = 0.0
        for text in texts:
            box = text.get_window_extent(renderer)
            near, far = (box.x0, box.x1) if horizontal else (box.y0, box.y1)
            anchor = ax.transData.transform(text.xy)[0 if horizontal else 1]
            under, over = start - near, far - (start + size)
            if under > 0.5 and size > anchor - near:
                grow_low = max(grow_low, (high - low) * under / (size - (anchor - near)))
            if over > 0.5 and size > far - anchor:
                grow_high = max(grow_high, (high - low) * over / (size - (far - anchor)))
        if not grow_low and not grow_high:
            return
        (ax.set_xlim if horizontal else ax.set_ylim)(low - grow_low, high + grow_high)


def _bar_has_others(table, options):
    """After the top_n_other step the last row of the sheet is the folded rest: it stays last and turns gray."""
    return options.get("transform") == "top_n_other" and len(table) > 1


def _bar_table(data, fields, options):
    """The rows to draw, in drawing order, with each row's label and hierarchy depth."""
    levels, value = _bar_columns(fields, "category"), fields["value"]
    table = data.dropna(subset=[levels[0], value])
    if len(levels) > 1:                                        # a hierarchy keeps the order of the sheet
        filled = table[levels].notna() & (table[levels].astype(str) != "")
        depth = (filled.sum(axis=1) - 1).to_numpy()
        names = [str(row[levels[level]]) for (_index, row), level in zip(table.iterrows(), depth)]
        if options.get("level", "all") == "top_only":
            keep = depth == 0
            table, depth, names = table[keep], depth[keep], [name for name, kept in zip(names, keep) if kept]
        return table, names, depth
    order = options.get("sort") or "none"
    if order == "auto":                                        # ordered by itself: dates, numbers, ordered categories
        kind = table[levels[0]].dtype
        ordered = (pd.api.types.is_numeric_dtype(kind) or pd.api.types.is_datetime64_any_dtype(kind)
                   or (isinstance(kind, pd.CategoricalDtype) and kind.ordered))
        order = "none" if ordered else "desc"
    if order in ("asc", "desc"):
        key = options.get("sort_by") or "value"
        column = fields.get(key, key) if key != "value" else value
        if column not in table.columns:
            raise KeyError("bar: sort_by %r is neither a role of the chart nor a column of the sheet" % key)
        rest = table.iloc[-1:] if _bar_has_others(table, options) else table.iloc[:0]
        ranked = table.iloc[:len(table) - len(rest)].sort_values(column, ascending=order == "asc", kind="stable")
        if options.get("category_order"):              # the rows of the chart beside this one, in its order
            place = {str(name): index for index, name in enumerate(options["category_order"])}
            ranked = ranked.sort_values(levels[0], key=lambda names: names.astype(str).map(place), kind="stable")
        table = pd.concat([ranked, rest])
    # Format a date axis as a series so midnight timestamps omit the time.
    labels = table[levels[0]].astype(str).tolist()
    return table, labels, np.zeros(len(table), dtype=int)


@archetype("bar")
def draw_bar(data, fields, options, style):
    """One bar per category, from a zero baseline, with its value at the tip.

    fields   category   one column; or the columns of a hierarchy from the outer level to the inner one,
                        where a parent row leaves the inner columns empty and carries its own value
             value
             target     optional: a marker line per bar, named in a legend by its column name
             color      optional: a column that groups the bars by colour (named in a legend)
             n          optional: sample size, printed under the category label as "n = ..."
             lower, upper   optional: an interval drawn as a whisker on each bar
             share, amount  optional: the percent of the whole behind a count, or the count or summed amount
                        behind a percent, printed after the value: "225 (70.3%)", "70.3% (225)"
    options  orientation   "h" (default) or "v"
             sort          "desc", "asc", "none"/None (keep the sheet's order) or "auto" (descending unless the
                           category column is dates, numbers or an ordered categorical)
             sort_by       "value" (default), or the role or column to order by
             value_axis    "units" (default) or "percent" (each value as a share of the sum of the values;
                           values whose value_unit is "%" are drawn as given)
             transform     "top_n_other" (the step ran before drawing): the last row of the sheet is the folded
                           rest; it stays last whatever the sort and is drawn in the context gray
             indent_levels hierarchy: indent the labels by level; parents are drawn dark, children light
             level         hierarchy: "all" (default) or "top_only"
             emphasis      list of categories (or colour groups) drawn in the accent colour (the rest turn gray)
             value_labels  True (default): value at each bar tip and no value axis; when the values would
                           overlap, the value axis is shown instead
             value_decimals, value_unit   how values are printed (see format_number)
             value_axis_label             shown only when the value axis is shown
             reference_lines              labelled lines at levels of the value axis
             value_axis_range             [low, high] in the drawn units, shared with the chart this one is compared with
             category_order               with a sort: the order of the categories in that other chart
    Not drawn (a hard rule removes them): log_scale, zero_baseline false, three_d, dual_axis. A stack
    other than "none" belongs to the stacked_bar archetype.
    """
    _bar_refuse(options)
    value = fields["value"]
    table, names, depth = _bar_table(data, fields, options)
    if not len(table):
        raise ValueError("bar: no rows to draw (every row misses a category or a value)")
    values = table[value].astype(float).to_numpy()
    horizontal = options.get("orientation", "h") == "h"
    decimals, unit = options.get("value_decimals"), options.get("value_unit", "")
    palette = style["colors"]

    def column(role):
        return table[fields[role]].astype(float).to_numpy() if fields.get(role) else None

    target, lower, upper = column("target"), column("lower"), column("upper")
    # The share of the whole: the conversion this option names. Values that are percentages already stay as they are:
    # their sum need not be 100 (61.7 % stayed, 38.3 % moved, 27.3 % of them up), so dividing by it changes them.
    if options.get("value_axis", "units") == "percent" and unit != "%":
        whole = float(np.nansum(values))
        if whole <= 0:
            raise ValueError("bar: value_axis percent needs values with a positive sum")
        values, unit = values * 100.0 / whole, "%"
        target, lower, upper = [None if part is None else part * 100.0 / whole for part in (target, lower, upper)]

    scale = None if unit == "%" else pick_scale(values, style.get("language", "en"))
    unit_apart = currency_apart(unit, scale)

    def printer(number):
        return (chart_number(number, scale_decimals(values, scale), "" if unit_apart else unit, scale=scale) if scale
                else _basic_number(number, decimals, unit))

    beside = [""] * len(table)
    if fields.get("share"):
        beside = [" (%s)" % _basic_number(part, 1, "%") for part in table[fields["share"]].astype(float)]
    elif fields.get("amount"):
        amounts = table[fields["amount"]].astype(float).to_numpy()
        short = pick_scale(amounts, style.get("language", "en"))
        places = scale_decimals(amounts, short) if short else 0 if np.all(amounts == np.round(amounts)) else 1
        beside = [" (%s)" % chart_number(amount, places, scale=short) for amount in amounts]

    nested = len(_bar_columns(fields, "category")) > 1
    labels = [_bar_wrap(name) if len(name) > BAR_LABEL_CHARS else name for name in names]
    if fields.get("n"):
        labels = ["%s\nn = %s" % (label, _basic_number(size, 0)) for label, size in zip(labels, table[fields["n"]])]
    if nested and options.get("indent_levels"):
        labels = [BAR_INDENT * level + label.replace("\n", "\n" + BAR_INDENT * level) for label, level in zip(labels, depth)]

    fig, ax = new_axes(style, grid=None)
    handles, legend_names = [], []
    group_name = fields.get("color")
    emphasis = options.get("emphasis")
    if group_name:
        groups = list(dict.fromkeys(table[group_name]))
        shades = emphasis_colors(groups, emphasis, style, column=group_name, by_color=True) if emphasis and {
            str(item) for item in emphasis} & {str(group) for group in groups} else series_colors(style, groups, group_name)
        key = dict(zip(groups, shades))
        colors = [key[group] for group in table[group_name]]
        handles = [matplotlib.patches.Patch(facecolor=key[group]) for group in groups]
        legend_names = [str(group) for group in groups]
    elif nested and not emphasis:
        colors = [palette["accent"] if level == 0 else palette["sequential"][2] for level in depth]
    else:
        colors = emphasis_colors(names, emphasis, style, column=_bar_columns(fields, "category")[0])
        if _bar_has_others(table, options):
            colors[-1] = palette["context"]
    positions = np.arange(len(labels))
    along_px = style["height_px"] if horizontal else style["width_px"]
    thickness = min(BAR_SLOT_SHARE, BAR_MAX_PX * max(len(labels), 1) / along_px)
    gap = _pt(LABEL_GAP_PX)
    baseline = {"color": palette["axis"], "linewidth": 0.8}

    if horizontal:
        ax.barh(positions, values, height=thickness, color=colors)
        ax.set_yticks(positions, labels, fontsize=style["font_size_pt"])
        ax.set_ylim(len(labels) - 0.5, -0.5)           # one slot per category; first row of the sheet on top
        ax.axvline(0, **baseline)
        ax.spines["left"].set_visible(False)
        value_axis, value_spine, category_axis = ax.xaxis, "bottom", ax.yaxis
    else:
        ax.bar(positions, values, width=thickness, color=colors)
        ax.set_xticks(positions, labels, fontsize=style["font_size_pt"])
        ax.set_xlim(-0.5, len(labels) - 0.5)           # one slot per category
        ax.axhline(0, **baseline)
        ax.spines["bottom"].set_visible(False)
        value_axis, value_spine, category_axis = ax.yaxis, "left", ax.xaxis
    ticks = category_axis.get_ticklabels()
    if nested:
        for tick, level in zip(ticks, depth):
            tick.set_fontweight("bold" if level == 0 else "normal")
        if horizontal:                                 # left-aligned labels show the indent
            fig.draw_without_rendering()
            widest = max(tick.get_window_extent(fig.canvas.get_renderer()).width for tick in ticks)
            for tick in ticks:
                tick.set_horizontalalignment("left")
            ax.tick_params(axis="y", pad=widest * 72.0 / fig.dpi + gap)

    # what stands at the bar ends besides the value: interval whiskers, target markers, reference lines
    reach_high, reach_low = np.maximum(values, 0.0), np.minimum(values, 0.0)
    ink = palette["text_primary"]
    if lower is not None and upper is not None:
        whisker = {"colors": ink, "linewidth": _pt(BAR_HAIRLINE_PX * 1.5), "zorder": 3}
        cap = thickness * 0.3
        if horizontal:
            ax.hlines(positions, lower, upper, **whisker)
            ax.vlines(np.concatenate([lower, upper]), np.tile(positions - cap, 2), np.tile(positions + cap, 2), **whisker)
        else:
            ax.vlines(positions, lower, upper, **whisker)
            ax.hlines(np.concatenate([lower, upper]), np.tile(positions - cap, 2), np.tile(positions + cap, 2), **whisker)
        reach_high, reach_low = np.fmax(reach_high, upper), np.fmin(reach_low, lower)
    if target is not None:
        half = thickness * 0.8
        marker = {"colors": ink, "linewidth": _pt(BAR_TARGET_PX), "zorder": 3}
        if horizontal:
            ax.vlines(target, positions - half, positions + half, **marker)
        else:
            ax.hlines(target, positions - half, positions + half, **marker)
        reach_high, reach_low = np.fmax(reach_high, target), np.fmin(reach_low, target)
        handles.append(matplotlib.lines.Line2D([], [], linestyle="", marker="|" if horizontal else "_", color=ink,
                                               markersize=_pt(14), markeredgewidth=_pt(BAR_TARGET_PX)))
        legend_names.append(str(fields["target"]))
    if options.get("value_labels", True):
        value_axis.set_visible(False)                  # hidden before the legend is measured; it comes back without labels
    if handles:
        _line_legend(fig, handles, legend_names)
    places = reference_decimals(data, options.get("reference_lines"), decimals)
    for level, label in _bar_levels(data, options, lambda v: _basic_number(v, places, unit)):
        look = {"color": palette["text_secondary"], "linewidth": _pt(BAR_HAIRLINE_PX), "zorder": 1.5}
        note = {"fontsize": style["font_size_min_pt"], "color": palette["text_secondary"], "annotation_clip": False,
                "textcoords": "offset points"}
        if horizontal:
            ax.axvline(level, **look)
            ax.annotate(label, (level, 1.0), xycoords=("data", "axes fraction"), xytext=(0, gap), ha="center",
                        va="bottom", **note)
        else:
            ax.axhline(level, **look)
            ax.annotate(label, (1.0, level), xycoords=("axes fraction", "data"), xytext=(gap, 0), ha="left",
                        va="center", **note)

    hold_range(ax, horizontal, options)
    texts = []
    if options.get("value_labels", True):
        wanted = set(map(str, emphasis or []))
        keys = [str(key) for key in (table[group_name] if group_name else names)]
        # Weight repeats what the color says. Compared groups keep the deck's colors, so a wanted bar can be a quiet
        # one, or stand beside another bar in the accent color: a bold value there would point at a second subject.
        quiet = {palette["context"], palette["text_secondary"]}
        if any(color == palette["accent"] and key not in wanted for key, color in zip(keys, colors)):
            wanted = set()
        for position, number, high, low, key, second in zip(positions, values, reach_high, reach_low, keys, beside):
            weight = "bold" if key in wanted and colors[position] not in quiet else "normal"
            away, end = (gap, high) if number >= 0 else (-gap, low)
            label = printer(number) + second
            if target is not None:
                label = options.get("words", {}).get("actual", "Actual") + " " + label
            if horizontal:
                texts.append(ax.annotate(label, (end, position), xytext=(away, 0),
                                         textcoords="offset points", va="center", ha="left" if number >= 0 else "right",
                                         fontsize=style["font_size_pt"], fontweight=weight))
            else:
                texts.append(ax.annotate(label, (position, end), xytext=(0, away),
                                         textcoords="offset points", ha="center", va="bottom" if number >= 0 else "top",
                                         fontsize=style["font_size_pt"], fontweight=weight))
        value_axis.set_visible(False)
        ax.spines[value_spine].set_visible(False)
        limits = ax.get_xlim() if horizontal else ax.get_ylim()
        _bar_make_room(fig, ax, texts, horizontal)
        shown = [tick for tick in ticks if tick.get_text()]
        if _bar_collide(fig, texts + shown) and not _bar_collide(fig, shown):
            for text in texts:                         # the values do not fit at the bars: the axis carries them
                text.remove()
            texts = []
            (ax.set_xlim if horizontal else ax.set_ylim)(limits)
    if texts and unit_apart:
        ax.annotate(unit_note(unit, options), (0.0, 0.0 if horizontal else 1.0), xycoords="axes fraction",
                    xytext=(0, -gap if horizontal else gap), textcoords="offset points", ha="left",
                    va="top" if horizontal else "bottom", annotation_clip=False,
                    fontsize=style["font_size_min_pt"], color=palette["text_secondary"])
    if not texts:
        value_axis.set_visible(True)
        ax.spines[value_spine].set_visible(True)
        ax.grid(True, axis="x" if horizontal else "y")
        value_axis.set_major_formatter(_number_formatter(dict(options, value_unit=unit), style))
        if horizontal:
            _bar_title_below(fig, ax, options.get("value_axis_label", ""), options, style)
        else:
            _label_above_axis(ax, options.get("value_axis_label", ""), style)
    if _bar_collide(fig, [tick for tick in ticks if tick.get_text()]):
        raise ValueError(
            "bar: the %d category labels do not fit %s; use fewer categories (top N plus Others), shorter labels%s"
            % (len(labels), "down the side" if horizontal else "along the bottom", "" if horizontal else " or orientation h"))
    return fig


# ---------------------------------------------------------------- line chart
# Constants and helpers that only draw_line uses. Their names start with LINE_ / _line_ so that,
# in a generated script (all drawing modules in one namespace), they cannot replace another module's.
#
# How the pieces of a chart spec reach draw_line (the registry names the options; these forms are
# the drawing code's reading of "the chart spec resolves it"):
#   a second y column                    fields["y2"] (or fields["y"] as a list of two)
#   reference_lines / x_reference_lines  each entry a number (or date / category for x), a
#                                        {"label": ..., "value": ...} pair, or the name of a column
#                                        of the sheet that holds that one value
#   mark_points                          each entry {"label", "x", "y"}, or the name of a column of the
#                                        sheet that is true on the rows to mark
#   shaded_spans                         options["spans"] = [{"start", "end", "label"}], or rows of the
#                                        sheet under fields span_start, span_end, span_label
#   a gap                                a row whose y is empty; rows that are simply absent are not seen

LINE_HAIRLINE_PX = 1          # reference lines, context and spaghetti lines, leaders
LINE_CENTER_PX = 4            # the centre line over a spaghetti of thin lines (research doc 08, 4.13: 2.5-3 pt, proposed)
LINE_SPAGHETTI_ALPHA = 0.6    # many thin lines: let crossings show through (engine choice)
LINE_FILL_ALPHA = 0.16        # fill between two lines: a wash, not a block (engine choice; dataviz: about 10 %)
LINE_SPAN_ALPHA = 0.5         # shaded period: the grid gray, lighter (research doc 14, CMP-03: light gray)
LINE_DASH = (0, (4, 3))       # dashed: reference, plan and benchmark lines (never the grid)
LINE_ISO_DATE = r"\d{4}-\d{2}(-\d{2})?([ T]\d{2}:\d{2}(:\d{2}(\.\d+)?)?)?"
LINE_QUIET_MARKERS = ("o", "s", "^", "D", "v", "P")   # gray lines share a colour: their dots tell them apart
LINE_ZOOM_SHARE = 0.42        # height of the panel that enlarges background lines (engine choice); at most half
LINE_ZOOM_NOTE = "Other series, enlarged scale"       # its name (options["words"]["enlarged"] replaces it)
LINE_GAP_NOTE = "No data"     # written at a gap when annotate_gaps is on (options["gap_label"] replaces it)
LINE_LOG_NOTE = "log scale"   # added to the title of a logarithmic axis (research doc 08, R-AX5)
LINE_CENTER_NOTE = "Mean"     # name of the centre line (options["center_label"] replaces it)


def _line_columns(fields, role):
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


def _line_truthy(column):
    """Rows a flag column marks: true, a non-zero number, or the words true / yes / y / 1."""
    if pd.api.types.is_bool_dtype(column.dtype):
        return column.fillna(False).to_numpy(dtype=bool)
    if pd.api.types.is_numeric_dtype(column.dtype):
        return (column.fillna(0) != 0).to_numpy(dtype=bool)
    return column.astype(str).str.strip().str.lower().isin(["true", "yes", "y", "1"]).to_numpy(dtype=bool)


def _line_decimals(value):
    """Decimal places needed to print a number given in the options as it was given (at most 6)."""
    return len(("%.6f" % abs(float(value))).rstrip("0").split(".")[1])


def _line_positions(column):
    """Where each x value sits: (kind, positions, place).

    kind is "number", "date" or "text". Numbers and dates sit at their value, so uneven
    steps keep their real distance; text keeps the sheet's order, one step apart. Text
    that is ISO dates all through (2024-03 or 2024-03-15) is read as dates.
    place(value) gives the position of any further value on the same axis.
    """
    if pd.api.types.is_numeric_dtype(column.dtype) and not pd.api.types.is_bool_dtype(column.dtype):
        return "number", column.astype(float).to_numpy(), float
    if pd.api.types.is_datetime64_any_dtype(column.dtype):
        dated = column
    else:
        texts = column.astype(str)
        if len(texts) == 0 or not texts.str.fullmatch(LINE_ISO_DATE).all():
            order = {item: float(index) for index, item in enumerate(dict.fromkeys(texts))}

            def place_text(value):
                if str(value) not in order:
                    raise ValueError("%r is not one of the x values of the chart" % (value,))
                return order[str(value)]

            return "text", texts.map(order).to_numpy(dtype=float), place_text
        dated = pd.to_datetime(texts, format="ISO8601")
    positions = np.asarray(matplotlib.dates.date2num(dated.to_numpy()), dtype=float)
    return "date", positions, lambda value: float(matplotlib.dates.date2num(pd.Timestamp(value).to_pydatetime()))


def _line_label_budget(style, characters):
    """How many x labels of that many characters fit side by side in the picture: at most
    MAX_AXIS_LABELS, at least 2. A character is taken as half the text size wide (a Korean one as
    two), plus 0.6 of the text size between labels; about 80 % of the picture's width is the axis."""
    width = (characters * 0.5 + 0.6) * style["font_size_min_pt"] * PX_PER_INCH / 72
    return int(max(2, min(MAX_AXIS_LABELS, style["width_px"] * 0.8 // width)))


def _line_ticks(ax, kind, positions, column, style, log=False, name="", log_note=LINE_LOG_NOTE):
    """Tick labels of the x axis for the kind of x. Dates are printed as numbers (2024-03), in any language."""
    if log:
        if kind != "number" or (positions <= 0).any():
            raise ValueError("a logarithmic x axis needs positive numbers")
        ax.set_xscale("log")
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(
            lambda value, _position: _basic_number(value, _line_decimals(value))))
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_xlabel("%s (%s)" % (name, log_note) if name else log_note)
    elif kind == "text":
        labels = list(dict.fromkeys(column.astype(str)))
        widest = max(sum(2 if ord(letter) > 0x2E7F else 1 for letter in label) for label in labels)
        step = max(1, math.ceil(len(labels) / _line_label_budget(style, widest)))
        ax.set_xticks(range(0, len(labels), step), labels[::step])
    elif kind == "date":
        locator = matplotlib.dates.AutoDateLocator(minticks=2, maxticks=_line_label_budget(style, 7))
        date_ticks(ax.xaxis, locator, numeric=True, show_offset=False)
    elif len(positions) and np.all(positions == np.round(positions)):
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(nbins=_line_label_budget(style, 6), integer=True))


def _line_resolve(item, data, text_is_value):
    """One reference entry as a list of (label or None, value). A column name gives one line per
    distinct value of the column, the first one carrying the name. See the accepted forms above."""
    if isinstance(item, dict):
        return [(str(item.get("label", "")), item["value"])]
    if isinstance(item, str) and item in data.columns:
        values = list(dict.fromkeys(data[item].dropna()))
        if not values:
            raise ValueError("reference %r: its column is empty" % item)
        return [(item if index == 0 else "", value) for index, value in enumerate(values)]
    if isinstance(item, str) and not text_is_value:
        raise ValueError("reference %r is a name, not a value: give a number, a {label, value} pair, "
                         "or a column of that name holding the value" % item)
    return [(None, item)]


def _line_levels(ax, data, options, style):
    """reference_lines: dashed hairlines across the plot, each named at its left end."""
    colors, gap = style["colors"], _pt(LABEL_GAP_PX)
    decimals, unit = options.get("value_decimals"), options.get("value_unit", "")
    decimals = reference_decimals(data, options.get("reference_lines"), decimals)
    for label, value in [found for item in options.get("reference_lines") or []
                         for found in _line_resolve(item, data, False)]:
        value = float(value)
        ax.axhline(value, color=colors["axis"], linewidth=_pt(LINE_HAIRLINE_PX), linestyle=LINE_DASH, zorder=1.5)
        text = _basic_number(value, max(decimals or 0, _line_decimals(value)), unit) if label is None else _basic_display(options, label)
        if text:
            ax.annotate(text, (0.04, value), xycoords=("axes fraction", "data"), xytext=(gap, gap),
                        textcoords="offset points", ha="left", va="bottom", fontsize=style["font_size_min_pt"],
                        color=colors["text_secondary"])


def _line_x_notes(ax, data, fields, options, place, style, named=True):
    """Shaded spans and x_reference_lines, with their names along the top of the plot (one row each
    for the lines, so that names of neighbouring lines cannot run into each other)."""
    colors, gap, size = style["colors"], _pt(LABEL_GAP_PX), style["font_size_min_pt"]
    spans = list(options.get("spans") or [])
    if not spans and fields.get("span_start") and fields.get("span_end"):
        rows = data.dropna(subset=[fields["span_start"], fields["span_end"]])
        name = fields.get("span_label")
        spans = [{"start": row[fields["span_start"]], "end": row[fields["span_end"]],
                  "label": row[name] if name else ""} for _index, row in rows.iterrows()]
    if options.get("shaded_spans") and not spans:
        raise ValueError("shaded_spans is on but no span was given (options['spans'] or fields span_start, span_end)")
    for span in spans:
        start, end = place(span["start"]), place(span["end"])
        ax.axvspan(start, end, color=colors["grid"], alpha=LINE_SPAN_ALPHA, linewidth=0, zorder=0.5)
        if named and span.get("label"):
            ax.annotate(str(span["label"]), ((start + end) / 2, 1.0), xycoords=("data", "axes fraction"),
                        xytext=(0, -gap), textcoords="offset points", ha="center", va="top", fontsize=size,
                        color=colors["text_secondary"])
    first_row = 1 if any(span.get("label") for span in spans) else 0
    marks = [found for item in options.get("x_reference_lines") or [] for found in _line_resolve(item, data, True)]
    for row, (label, value) in enumerate(marks, start=first_row):
        position = place(value)
        ax.axvline(position, color=colors["axis"], linewidth=_pt(LINE_HAIRLINE_PX), linestyle=LINE_DASH, zorder=1.5)
        text = str(value) if label is None else _basic_display(options, label)
        if named and text:
            ax.annotate(text, (position, 1.0), xycoords=("data", "axes fraction"),
                        xytext=(gap, -gap - row * 1.3 * size), textcoords="offset points", ha="left", va="top",
                        fontsize=size, color=colors["text_secondary"])


def _line_gap_notes(ax, xs, ys, options, style):
    """annotate_gaps: a short note under each run of empty values that has values on both sides."""
    if not options.get("annotate_gaps"):
        return
    empty = np.isnan(ys)
    index = 1
    while index < len(ys) - 1:
        if empty[index] and not empty[index - 1]:
            stop = index
            while stop < len(ys) and empty[stop]:
                stop += 1
            if stop < len(ys):
                ax.annotate(str(options.get("gap_label", LINE_GAP_NOTE)), ((xs[index - 1] + xs[stop]) / 2, 0.0),
                            xycoords=("data", "axes fraction"), xytext=(0, _pt(LABEL_GAP_PX)),
                            textcoords="offset points", ha="center", va="bottom",
                            fontsize=style["font_size_min_pt"], color=style["colors"]["text_secondary"])
            index = stop
        index += 1


def _line_marks(ax, table, positions, y_names, options, place, style):
    """mark_points: a dark dot with its name beside it."""
    found = []
    for item in options.get("mark_points") or []:
        if isinstance(item, dict):
            found.append((str(item.get("label", "")), place(item["x"]), float(item["y"])))
        elif isinstance(item, str) and item in table.columns:
            for row in np.flatnonzero(_line_truthy(table[item])):
                values = table.iloc[row][y_names].dropna()
                if len(values):
                    found.append((_basic_display(options, item), positions[row], float(values.iloc[0])))
        else:
            raise ValueError("mark point %r is a name, not a point: give {label, x, y}, or a column of that "
                             "name that is true on the row to mark" % (item,))
    offset = _pt(MARKER_PX / 2 + LABEL_GAP_PX)
    for label, x, y in dict.fromkeys(found):           # several lines through one marked point: one mark
        ax.scatter([x], [y], color=style["colors"]["text_primary"], zorder=5, **_dot_style(style))
        if label:
            ax.annotate(label, (x, y), xytext=(offset, offset), textcoords="offset points", ha="left", va="bottom",
                        fontsize=style["font_size_pt"])


def _line_legend(fig, handles, labels):
    """A legend above the plot, in as many columns as fit the picture's width."""
    for columns in range(len(labels), 0, -1):
        legend = fig.legend(handles, labels, loc="outside upper left", ncols=columns)
        fig.draw_without_rendering()
        if columns == 1 or legend.get_window_extent().x1 <= fig.bbox.x1:
            return legend
        legend.remove()


def _line_some_labels(fig, ax, ends, texts, boxes, centers, halves, order, focus, style, others):
    """Keep the names of the lines in focus, then those of the highest lines that still have room.

    The remaining lines share one gray, so a legend could not tell them apart: one key says what the gray is.
    """
    kept, dropped = [], []
    ranked = [i for i in reversed(order) if i in focus] + [i for i in reversed(order) if i not in focus]
    for index in ranked:
        def clash():
            return [i for i in kept if boxes[index].x0 < boxes[i].x1 and boxes[i].x0 < boxes[index].x1
                    and abs(centers[index] - centers[i]) < halves[index] + halves[i] - 1e-6]
        hit = clash() if index in focus else []
        while hit:                                      # names in focus move down until they are clear
            centers[index] = min(centers[i] - halves[i] for i in hit) - halves[index]
            hit = clash()
        if index not in focus and clash():
            dropped.append(index)
            texts[index].remove()
            continue
        kept.append(index)
        moved = (centers[index] - (boxes[index].y0 + boxes[index].height / 2)) * 72.0 / fig.dpi
        texts[index].xyann = (texts[index].xyann[0], moved)
    if dropped:
        _line_legend(fig, [ends[dropped[0]][3]], [others])


def _line_meeting(ax, behind):
    """Do two of these lines cross, or run closer than one dot somewhere? Then the reader cannot follow one of them back
    from its end label."""
    near = MARKER_PX * ax.figure.dpi / PX_PER_INCH
    heights = [ax.transData.transform(np.column_stack([xs, ys]))[:, 1] for _place, _name, xs, ys, *_rest in behind]
    for at, line in enumerate(behind):
        for after in range(at + 1, len(behind)):
            _shared, mine, other = np.intersect1d(line[2], behind[after][2], return_indices=True)
            apart = heights[at][mine] - heights[after][other]
            apart = apart[~np.isnan(apart)]
            if (abs(apart) < near).any() or (np.sign(apart[1:]) != np.sign(apart[:-1])).any():
                return True
    return False


def _line_touching(ax, ends):
    """Do two of these line ends sit closer than one dot?"""
    points = ax.transData.transform([(x, y) for x, y, *_rest in ends])
    near = MARKER_PX * ax.figure.dpi / PX_PER_INCH
    return any(math.hypot(*(a - b)) < near for index, a in enumerate(points) for b in points[index + 1:])


def _line_zoom_share(fig, count, style):
    """Share of the height in which `count` names fit under each other with a title and an axis, or None above half."""
    line_pt = 1.4                                      # line pitch in text sizes, with the air between two names
    need = line_pt * (count * style["font_size_pt"] + 3 * style["font_size_min_pt"])
    share = max(LINE_ZOOM_SHARE, need / (fig.bbox.height * 72 / fig.dpi))
    return share if share <= 0.5 else None


def _line_say_values(ax, ends, ended, title, options, style):
    """Add the last value to the names of these ends, shortened like the ticks of the axis, never beside them in full."""
    decimals, unit = options.get("value_decimals"), options.get("value_unit", "")
    scale = None if unit == "%" or ax.get_yscale() != "linear" else pick_scale(ax.get_ylim(), style.get("language", "en"))
    lasts = [float(ends[index][1]) for index in ended]
    said = "" if unit and title.endswith("(%s)" % unit) else unit
    for index, value in zip(ended, lasts):
        x, y, label, handle = ends[index]
        number = (chart_number(value, scale_decimals(lasts, scale), said, scale=scale) if scale
                  else _basic_number(value, decimals, unit))
        ends[index] = (x, y, label + "  " + number, handle)


def _line_zoom(fig, ax, share, series, ends, x_notes, y_title, data, options, style):
    """The background lines once more under the plot, on their own scale: there their small differences show and every
    one is named. series: [(xs, ys, color, marker, connected, name)], ends as in `_line_end_labels`."""
    grid = fig.add_gridspec(2, 1, height_ratios=[1 - share, share])
    ax.set_subplotspec(grid[0])
    panel = fig.add_subplot(grid[1], sharex=ax)
    style_axes(panel, style, grid="y")
    x_notes(panel)
    for xs, ys, color, marker, connected, name in series:
        if connected:
            panel.plot(xs, ys, color=color, linewidth=1.8, zorder=2, label=name)
        dots = slice(None) if options.get("markers") or not connected else [np.flatnonzero(~np.isnan(ys))[-1]]
        panel.scatter(xs[dots], ys[dots], color=color, marker=marker, zorder=2.5, **_dot_style(style))
    ax.tick_params(labelbottom=False)
    panel.set_xlabel(ax.get_xlabel(), fontsize=ax.xaxis.label.get_fontsize())
    ax.set_xlabel("")
    low, high = panel.get_ylim()
    for item in options.get("reference_lines") or []:  # named in the plot above
        for _label, level in _line_resolve(item, data, False):
            if low <= float(level) <= high:
                panel.axhline(float(level), color=style["colors"]["axis"], linewidth=_pt(LINE_HAIRLINE_PX),
                              linestyle=LINE_DASH, zorder=1.5)
    title = options.get("words", {}).get("enlarged", LINE_ZOOM_NOTE)
    title = money_title("%s: %s" % (title, y_title) if y_title else title, options.get("value_unit", ""), (low, high), style)
    panel.yaxis.set_major_formatter(_number_formatter(options, style))
    _label_above_axis(panel, title, style)
    if options.get("end_values"):
        _line_say_values(panel, ends, range(len(ends)), title, options, style)
    _line_end_labels(fig, panel, ends, style, tied=True)


def _line_end_labels(fig, ax, ends, style, left=False, focus=(), others="Other series", tied=False):
    """Name each line at its selected end: ends = [(x, y, text, legend handle)].

    Labels that would overlap are moved apart vertically and tied back to their end with a
    hairline. When two ends sit closer than one dot, or the labels do not fit the plot's
    height, the names go to a legend above the plot instead. When the lines outside `focus`
    (indices of the emphasised ends) share one color, a legend would say nothing: then the
    emphasised names and as many others as fit stay at their lines (`_line_some_labels`).
    `tied`: every line has its own color, and the hairline takes it. Then ends on one spot can still be named there.
    """
    if not ends:
        return
    shift = _pt(MARKER_PX + LABEL_GAP_PX) * (-1 if left else 1)
    texts = [ax.annotate(label, (x, y), xytext=(shift, 0), textcoords="offset points", va="center",
                         ha="right" if left else "left",
                         fontsize=style["font_size_pt"]) for x, y, label, _handle in ends]
    fig.draw_without_rendering()                       # settle the layout, then look for label overlaps
    boxes = [text.get_window_extent() for text in texts]
    points = ax.transData.transform([(x, y) for x, y, _label, _handle in ends])
    device = fig.dpi / PX_PER_INCH                     # device pixels per slide pixel
    frame = ax.get_window_extent()
    order = sorted(range(len(ends)), key=lambda index: (points[index][1], index))
    centers = [box.y0 + box.height / 2 for box in boxes]
    halves = [box.height / 2 + device for box in boxes]             # 1 px of air around each label

    def beside(a, b):
        return boxes[a].x0 < boxes[b].x1 and boxes[b].x0 < boxes[a].x1

    def sweep(sequence, direction):
        placed = []
        for index in sequence:
            moved = True
            while moved:
                moved = False
                for other in placed:
                    need = halves[index] + halves[other]
                    if beside(index, other) and abs(centers[index] - centers[other]) < need - 1e-6:
                        centers[index] = centers[other] + direction * need
                        moved = True
            placed.append(index)

    merged = not tied and any(beside(a, b) and math.hypot(*(points[a] - points[b])) < MARKER_PX * device
                              for position, a in enumerate(order) for b in order[position + 1:])
    if not merged:
        sweep(order, +1)
        if max(centers[i] + halves[i] for i in order) > frame.y1:
            for index in order:
                centers[index] = min(centers[index], frame.y1 - halves[index])
            sweep(order[::-1], -1)
    if merged or min(centers[i] - halves[i] for i in order) < frame.y0 - 1e-6:
        rest = [ends[i][3].get_color() for i in order if i not in focus]
        if focus and len(rest) > 1 and len(set(rest)) == 1:
            centers = [box.y0 + box.height / 2 for box in boxes]
            _line_some_labels(fig, ax, ends, texts, boxes, centers, halves, order, set(focus), style, others)
            return
        for text in texts:
            text.remove()
        _line_legend(fig, [handle for _x, _y, _label, handle in ends], [label for _x, _y, label, _handle in ends])
        return
    for index, text in enumerate(texts):
        moved = (centers[index] - (boxes[index].y0 + boxes[index].height / 2)) * 72.0 / fig.dpi
        if abs(moved) > 0.5:
            text.xyann = (shift, moved)
            x, y = ends[index][0], ends[index][1]
            ax.annotate("", (x, y), xytext=(shift - math.copysign(_pt(2), shift), moved), textcoords="offset points",
                        arrowprops={"arrowstyle": "-", "shrinkA": 0, "shrinkB": _pt(MARKER_PX / 2 + RING_PX),
                                    "color": ends[index][3].get_color() if tied else style["colors"]["axis"],
                                    "linewidth": _pt(LINE_HAIRLINE_PX * (2 if tied else 1))})


def _line_count_panel(fig, ax, positions, counts, name, style):
    """count_panel: a short panel under the plot with one bar per x for the count behind each point."""
    grid = fig.add_gridspec(2, 1, height_ratios=[3, 1])
    ax.set_subplotspec(grid[0])
    panel = fig.add_subplot(grid[1], sharex=ax)
    for side in ("top", "right"):
        panel.spines[side].set_visible(False)
    panel.set_axisbelow(True)
    panel.grid(True, axis="y")
    panel.tick_params(length=0)
    ax.tick_params(labelbottom=False)
    per_x = pd.Series(counts, index=positions).dropna().groupby(level=0).first()
    steps = np.diff(per_x.index.to_numpy())
    slot = float(steps.min()) if len(steps) else 1.0
    span = (positions.max() - positions.min()) + slot
    panel.bar(per_x.index.to_numpy(), per_x.to_numpy(),
              width=min(BAR_SLOT_SHARE * slot, BAR_MAX_PX * span / style["width_px"]), color=style["colors"]["context"])
    panel.set_ylim(bottom=0)
    panel.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(nbins=3, integer=True))
    panel.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda value, _position: _basic_number(value, 0)))
    _label_above_axis(panel, str(name), style)
    return panel


@archetype("line")
def draw_line(data, fields, options, style):
    """One line per series over an ordered x, each named at its right end.

    fields   x, y (and y2: a second measure on the same axis), series (optional; without it the sheet
             is one line per y column), context (optional: a column drawn behind the lines, such as raw
             values or a plan), flag (optional: marks rows for highlight "flagged", or new lesions on
             spider plots with an optional best_response column per series), count (optional:
             the number behind each point, for count_panel)
    options  emphasis      list of series drawn in the accent colour (the rest turn gray)
             highlight     when no emphasis is given: "latest" (the last series), "top" (the
                           highlight_count series with the largest last value) or "flagged"
             end_values    False (default); True adds the last value after the series name
             connect       True (default); False draws the points without a line
             markers       False (default); True puts a dot on every point (for uneven steps)
             connect_gaps  False (default): an empty y breaks the line; True joins across it
             annotate_gaps False (default); True writes a note at each gap
             y_from_zero   False (default)
             x_scale, y_scale   "linear" (default) or "log" (stated in the axis title)
             fill_between  "none" (default) or "by_sign": fill between two lines, coloured by the one on top
             style         "lines" (default) or "spaghetti": many thin gray lines, only emphasised ones named
             center_line   False (default); True draws the mean of the lines at each x over them
             context_style "faint" (default: thin gray) or "dashed"
             reference_series   names of series drawn dashed in the axis gray (benchmark, baseline)
             reference_lines, x_reference_lines, mark_points, shaded_spans   see the forms listed above
             count_panel   False (default); True adds a short panel of count bars under the plot
             y_label       text above the value axis (default: the y column's name)
             x_label       text under the x axis (default: none)
             value_decimals, value_unit   how values are printed (see format_number)
             value_axis_range   [low, high]: the value axis shared with the chart this one is compared with
    Background lines that cross, or run closer than one dot, take their own muted colours. Where they end on one spot and their
    own range is small, a panel under the plot draws them again on an enlarged scale, each with its name.
    Text x values are kept in the sheet's order; numbers and dates are placed by value.
    End labels that would overlap are moved apart; if two lines end on the same spot, a legend
    above the plot names the series instead.
    Not drawn: index_base (the sheet already holds the index), forecast_style (no field says
    which rows are a forecast; use line_band).
    """
    x_name, series_name = fields["x"], fields.get("series")
    y_names = _line_columns(fields, "y")
    context_name, flag_name, count_name = fields.get("context"), fields.get("flag"), fields.get("count")
    if not y_names:
        raise ValueError("line needs the field y")
    if series_name and len(y_names) > 1:
        raise ValueError("line takes either two y columns or a series column, not both")
    palette = style["colors"]
    decimals, unit = options.get("value_decimals"), options.get("value_unit", "")
    table = data.dropna(subset=[x_name])
    if table.empty:
        raise ValueError("no rows to draw: column %r is empty" % x_name)
    kind, positions, place = _line_positions(table[x_name])
    if kind != "text":
        order = np.argsort(positions, kind="stable")
        positions, table = positions[order], table.iloc[order]

    lines = []                                         # (name, xs, ys)
    if series_name:
        values = table[y_names[0]].astype(float).to_numpy()
        for name in dict.fromkeys(table[series_name].dropna()):
            chosen = (table[series_name] == name).to_numpy()
            lines.append((name, positions[chosen], values[chosen]))
    else:
        lines = [(name, positions, table[name].astype(float).to_numpy()) for name in y_names]
    if options.get("connect_gaps"):
        lines = [(name, xs[~np.isnan(ys)], ys[~np.isnan(ys)]) for name, xs, ys in lines]
    lines = [line for line in lines if not np.isnan(line[2]).all()]
    if not lines:
        raise ValueError("no values to draw in %s" % ", ".join(y_names))

    reference = {str(item) for item in options.get("reference_series") or []}
    main = [name for name, _xs, _ys in lines if str(name) not in reference]
    spaghetti = options.get("style", "lines") == "spaghetti"
    emphasis = [str(item) for item in options.get("emphasis") or []]
    rule = options.get("highlight", "none")
    if not emphasis and rule == "one_series" and main:
        emphasis = [str(main[0])]
    elif not emphasis and rule == "latest" and len(main) > 1:
        emphasis = [str(main[-1])]
    elif not emphasis and rule == "top" and len(main) > 1:
        last = {str(name): ys[~np.isnan(ys)][-1] for name, _xs, ys in lines if str(name) not in reference}
        emphasis = sorted(last, key=last.get, reverse=True)[:int(options.get("highlight_count", 1))]
    elif not emphasis and rule == "flagged" and flag_name and series_name:
        emphasis = [str(name) for name in dict.fromkeys(table[series_name][_line_truthy(table[flag_name])])]
    contrast = bool(emphasis) and any(str(name) not in emphasis for name in main)
    spider = spaghetti and flag_name and rule != "flagged"
    responses = {}
    if spider and series_name and "best_response" in table:
        grouped = table.groupby(series_name, sort=False)["best_response"]
        if not grouped.nunique().eq(1).all():
            raise ValueError("Expected one best response per series")
        classes = grouped.first()
        responses = dict(zip(classes.unique(), series_colors(style, classes.nunique())))
        colors = {str(name): responses[response] for name, response in classes.items()}
    elif spaghetti or emphasis:
        colors = dict(zip(map(str, main), emphasis_colors(main, emphasis or ["\0"], style, column=series_name, lines=True,
                                                              by_color=bool(emphasis))))
    elif series_name or len(y_names) > 1:
        colors = dict(zip(map(str, main), series_colors(style, main, series_name)))
    else:
        colors = {str(main[0]): palette["accent"]} if main else {}

    fig, ax = new_axes(style, grid="y")
    if options.get("count_panel"):
        if not count_name:
            raise ValueError("count_panel needs the field count")
        _line_count_panel(fig, ax, positions, table[count_name].astype(float).to_numpy(), count_name, style)
    _line_x_notes(ax, data, fields, options, place, style)
    quiet = [str(name) for name in main if contrast and str(name) not in emphasis and colors[str(name)] == palette["context_line"]]
    shapes = {name: LINE_QUIET_MARKERS[index % len(LINE_QUIET_MARKERS)] for index, name in enumerate(quiet)}

    ends, drawn, focused = [], [], []                  # focused: the legend handles of the emphasised lines
    ended = []                                         # the ends that also print their last value
    behind = []                                        # background lines: (place in ends, name, xs, ys, line, dots)
    round_ends = {"solid_capstyle": "round", "solid_joinstyle": "round"}
    if context_name:
        ys = table[context_name].astype(float).to_numpy()
        look = ({"color": palette["axis"], "linestyle": LINE_DASH} if options.get("context_style", "faint") == "dashed"
                else {"color": palette["context_line"], "linewidth": _pt(LINE_HAIRLINE_PX)})
        ax.plot(positions, ys, zorder=1.8, **look, **round_ends)
        found = np.flatnonzero(~np.isnan(ys))
        if len(found):
            ends.append((positions[found[-1]], ys[found[-1]], str(context_name), matplotlib.lines.Line2D([], [], **look)))
    for name, xs, ys in lines:
        last = np.flatnonzero(~np.isnan(ys))[-1]
        label = _basic_display(options, name)
        if options.get("end_values"):
            ended.append(len(ends))
        if str(name) in reference:
            look = {"color": palette["axis"], "linestyle": LINE_DASH}
            ax.plot(xs, ys, zorder=1.9, **look, **round_ends)
            ends.append((xs[last], ys[last], label, matplotlib.lines.Line2D([], [], **look)))
            continue
        color, chosen = colors[str(name)], str(name) in emphasis
        if spaghetti and not chosen:
            ax.plot(xs, ys, color=color, linewidth=_pt(LINE_HAIRLINE_PX), alpha=LINE_SPAGHETTI_ALPHA, zorder=1.7,
                    **round_ends)
            drawn.append((name, xs, ys, color))
            continue
        front = 3 if chosen else 2
        connected = options.get("connect", True)
        weight = {"linewidth": 2.8 if chosen else 1.8} if contrast else {}
        path = ax.plot(xs, ys, color=color, zorder=front, label=str(name), **round_ends, **weight)[0] if connected else None
        spots = slice(None) if options.get("markers") or not connected else [last]
        dots = ax.scatter(xs[spots], ys[spots], color=color, zorder=front + 0.5, marker=shapes.get(str(name), "o"),
                          **_dot_style(style))
        if str(name) in shapes:
            behind.append((len(ends), str(name), xs, ys, path, dots))
        _line_gap_notes(ax, xs, ys, options, style)
        drawn.append((name, xs, ys, color))
        ends.append((xs[last], ys[last], label, matplotlib.lines.Line2D([], [], color=color, **weight)))
        if chosen:
            focused.append(ends[-1][3])

    if spider:
        handles = [matplotlib.lines.Line2D([], [], color=color, label=_basic_display(options, response))
                   for response, color in responses.items()]
        flagged = _line_truthy(table[flag_name])
        if flagged.any():
            handles.append(ax.scatter(positions[flagged], table.loc[flagged, y_names[0]], marker="D", zorder=4,
                                      color=palette["text_primary"],
                                      label=options.get("words", {}).get("lesion", "New lesion"), **_dot_style(style)))
        if handles:
            fig.legend(handles=handles, loc="outside upper center", ncols=min(3, len(handles)))
    if options.get("fill_between", "none") == "by_sign":
        if len(drawn) != 2 or len(drawn[0][1]) != len(drawn[1][1]) or (drawn[0][1] != drawn[1][1]).any():
            raise ValueError("fill_between needs exactly two lines over the same x values")
        (_first, xs, upper, upper_color), (_second, _xs, lower, lower_color) = drawn
        both = ~(np.isnan(upper) | np.isnan(lower))
        ax.fill_between(xs, upper, lower, where=both & (upper >= lower), interpolate=True, color=upper_color,
                        alpha=LINE_FILL_ALPHA, linewidth=0, zorder=1.6)
        ax.fill_between(xs, upper, lower, where=both & (upper < lower), interpolate=True, color=lower_color,
                        alpha=LINE_FILL_ALPHA, linewidth=0, zorder=1.6)
    if options.get("center_line") and drawn:
        center = pd.concat([pd.Series(ys, index=xs) for _name, xs, ys, _color in drawn]).groupby(level=0).mean()
        look = {"color": palette["axis"] if emphasis else palette["accent"], "linewidth": _pt(LINE_CENTER_PX)}
        ax.plot(center.index.to_numpy(), center.to_numpy(), zorder=4, **look, **round_ends)
        ends.append((center.index[-1], center.iloc[-1], str(options.get("center_label", LINE_CENTER_NOTE)),
                     matplotlib.lines.Line2D([], [], **look)))

    _line_ticks(ax, kind, positions, table[x_name], style, options.get("x_scale") == "log",
                options.get("x_label") or _basic_display(options, x_name), options.get("words", {}).get("log", LINE_LOG_NOTE))
    if options.get("x_label") and options.get("x_scale") != "log":
        ax.set_xlabel(options["x_label"], fontsize=style["font_size_min_pt"])
    y_title = options.get("y_label") or (_basic_display(options, y_names[0]) if len(y_names) == 1 else "")
    if options.get("y_scale") == "log":
        ax.set_yscale("log")
        ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        log_note = options.get("words", {}).get("log", LINE_LOG_NOTE)
        y_title = "%s (%s)" % (y_title, log_note) if y_title else log_note
    elif options.get("y_from_zero"):
        ax.set_ylim(bottom=0)
    plain_title = y_title
    if options.get("y_scale") != "log":
        hold_range(ax, False, options)
        y_title = money_title(y_title, unit, ax.get_ylim(), style)
    ax.yaxis.set_major_formatter(_number_formatter(options, style))
    tied, zoom = False, None
    if len(behind) > 1:
        fig.draw_without_rendering()
        firsts = [(xs[~np.isnan(ys)][0], ys[~np.isnan(ys)][0]) for _at, _name, xs, ys, _path, _dots in behind]
        at_start = options.get("direct_labels") and not options.get("end_values") and not _line_touching(ax, firsts)
        meet = not at_start and _line_touching(ax, [ends[item[0]] for item in behind])
        shades = line_tints(shapes, [name for name, *_rest in lines], style, {end[3].get_color() for end in ends})
        if shades and (meet or _line_meeting(ax, behind)):
            tied = True
            for (at, name, _xs, _ys, path, dots), shade in zip(behind, shades):
                dots.set_facecolor(shade)
                if path is not None:
                    path.set_color(shade)
                ends[at][3].set(color=shade, marker=shapes[name], markersize=_pt(MARKER_PX))
        if tied and meet and options.get("y_scale") != "log" and not options.get("count_panel"):
            share = _line_zoom_share(fig, len(behind), style)
            own = np.concatenate([ys[~np.isnan(ys)] for _at, _name, _xs, ys, _path, _dots in behind])
            # only where the panel does draw them larger than the whole plot did
            if share and 0 < np.ptp(own) < share * abs(np.subtract(*ax.get_ylim())):
                zoom = (share, [(xs, ys, shade, shapes[name], path is not None, name)
                                for (_at, name, xs, ys, path, _dots), shade in zip(behind, shades)],
                        [ends[item[0]] for item in behind])
                gone = {item[0] for item in behind}
                ended = [new for new, old in enumerate(i for i in range(len(ends)) if i not in gone) if old in ended]
                ends = [end for index, end in enumerate(ends) if index not in gone]
    start = len(ax.texts)
    _line_levels(ax, data, options, style)
    _line_marks(ax, table, positions, y_names, options, place, style)
    notes = list(ax.texts)[start:]
    _label_above_axis(ax, y_title, style)
    if ended:
        _line_say_values(ax, ends, ended, y_title, options, style)
    if zoom:
        share, series, their_ends = zoom
        _line_zoom(fig, ax, share, series, their_ends,
                   lambda panel: _line_x_notes(panel, data, fields, options, place, style, named=False),
                   plain_title, data, options, style)

    if len(ends) > 1 or series_name or options.get("end_values"):
        # Shrinkage paths converge at the right. Use the separated end
        # when one side coincides within a marker diameter.
        left = False
        if options.get("direct_labels") and len(drawn) == len(ends) and len(ends) > 1:
            starts = []
            for (_, xs, ys, _), (_, _, label, handle) in zip(drawn, ends):
                first = np.flatnonzero(~np.isnan(ys))[0]
                starts.append((xs[first], ys[first], label, handle))

            def separation(points):
                coords = ax.transData.transform([(x, y) for x, y, *_ in points])
                return np.min(np.diff(np.sort(coords[:, 1])))

            left = not options.get("end_values") and separation(ends) < MARKER_PX * fig.dpi / PX_PER_INCH <= separation(starts)
            if left:
                ends = starts
                lo, hi = ax.get_xlim()
                axis = ax.xaxis.get_transform()
                low, high = axis.transform([lo, hi])
                width = max(fig.canvas.get_renderer().get_text_width_height_descent(
                    label, matplotlib.font_manager.FontProperties(size=style["font_size_pt"]), False)[0]
                            for _, _, label, _ in ends)
                room = width + (MARKER_PX + 2 * LABEL_GAP_PX) * fig.dpi / PX_PER_INCH
                if room < ax.bbox.width:
                    ax.set_xlim(left=axis.inverted().transform([low - (high - low) * room / (ax.bbox.width - room)])[0])
        in_focus = [index for index, end in enumerate(ends) if end[3] in focused]
        _line_end_labels(fig, ax, ends, style, left, in_focus, options.get("words", {}).get("others", "Other series"),
                         tied=tied and not zoom)
    place_annotations(ax, notes, LABEL_GAP_PX)
    return fig


SCATTER_MARKERS = ("o", "s", "^", "D", "v", "P")    # one marker per value of the shape field, in sheet order
SCATTER_LIMIT_LEVELS = (95,)  # registry/charts/archetypes.yaml, scatter.limit_levels
SCATTER_BAND_ALPHA = 0.15     # a band around a line: a wash, so the dots stay readable (engine choice)
SCATTER_CROWDED_SHARE = 0.1   # dots that together would cover more of the plot than this overlap: thinner rings,
SCATTER_CROWDED_ALPHA = 0.5   # see-through dots, so that density shows (engine choice)
SCATTER_MAX_PANELS = 6        # panels of facet_by_group that keep their text at the minimum size (engine choice)
SCATTER_KDE_POINTS = 128      # points of a marginal density curve (engine choice)
SCATTER_WORDS = {"median": "Median"}      # options["words"] replaces any of them


def _scatter_texts(fig):
    """The texts that are really drawn: visible with every parent visible, tick labels only for ticks in view."""
    found = []

    def walk(artist):
        if not artist.get_visible():
            return
        if isinstance(artist, matplotlib.axis.Axis):
            low, high = sorted(artist.get_view_interval())
            slack = (high - low) * 1e-6
            for tick in artist.get_major_ticks() + artist.get_minor_ticks():
                if low - slack <= tick.get_loc() <= high + slack:
                    found.extend(label for label in (tick.label1, tick.label2)
                                 if label.get_visible() and label.get_text().strip())
            found.extend(item for item in (artist.label, artist.offsetText)
                         if item.get_visible() and item.get_text().strip())
        elif isinstance(artist, matplotlib.text.Text):
            if artist.get_text().strip():
                found.append(artist)
        else:
            for child in artist.get_children():
                walk(child)

    walk(fig)
    return found


def _scatter_keep_readable(fig, optional):
    """Hide each optional text that would leave the picture or run into a text already kept. Earlier entries win."""
    if not optional:
        return
    fig.draw_without_rendering()
    renderer = fig.canvas.get_renderer()
    width, height = fig.canvas.get_width_height()
    slack = fig.dpi / PX_PER_INCH                      # one slide pixel
    chosen = {id(text) for text in optional}
    kept = [text.get_window_extent(renderer) for text in _scatter_texts(fig) if id(text) not in chosen]
    for text in optional:
        box = text.get_window_extent(renderer)
        fine = box.x0 >= 0 and box.y0 >= 0 and box.x1 <= width and box.y1 <= height
        for other in kept:
            if not fine:
                break
            fine = not (min(box.x1, other.x1) - max(box.x0, other.x0) > slack
                        and min(box.y1, other.y1) - max(box.y0, other.y0) > slack)
        if fine:
            kept.append(box)
        else:
            text.set_visible(False)


def _scatter_auto_ticks(axis):
    """Tick texts through format_number, with as many decimals as the tick step needs."""

    def text(value, _position):
        ticks = np.asarray(axis.get_majorticklocs(), dtype=float)
        step = abs(value) if axis.get_scale() == "log" else (float(np.min(np.diff(ticks))) if len(ticks) > 1 else 1.0)
        # Tick steps such as 2.5 and 0.025 need one more place than the exponent alone.
        decimals = len(("%.12f" % float("%.9g" % step)).rstrip("0").partition(".")[2]) if step > 0 else 0
        return _basic_number(value, decimals)

    axis.set_major_formatter(matplotlib.ticker.FuncFormatter(text))


def _scatter_quiet(ax, grid):
    """The quiet frame of new_axes for a panel made later: no top/right spine, light grid behind the marks."""
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(grid)
    ax.tick_params(length=0)


def _scatter_columns(data, fields, role):
    """Columns of a role that may take several: a list, one name, or numbered keys role, role2, ..."""
    given = fields.get(role)
    names = [str(name) for name in given] if isinstance(given, (list, tuple)) else ([given] if given else [])
    index = 2
    while fields.get(role + str(index)):
        names.append(fields[role + str(index)])
        index += 1
    # Older sheets used underscore numbering from one.
    index = 1
    while fields.get("%s_%d" % (role, index)):
        names.append(fields["%s_%d" % (role, index)])
        index += 1
    missing = [name for name in names if name not in data.columns]
    if missing:
        raise KeyError("chart data has no column(s) %s (columns: %s)" % (missing, list(data.columns)))
    return names


def _scatter_given(fields, role, what):
    """The column of a line or mark that must come with the data: nothing is fitted or picked while drawing."""
    if not fields.get(role):
        raise ValueError("scatter: %s must come with the data (fields[%r] names its column); the drawing "
                         "function does not compute it" % (what, role))
    return fields[role]


def _scatter_reference_lines(ax, data, entries, along, style, options):
    """Labelled lines: along="y" at levels of the y axis, along="x" at positions of the x axis.

    An entry is a number, a {"value": ..., "label": ...} dict, "diagonal" (the x = y line), or the
    name of a column of the sheet that holds the level (several distinct values give several
    lines). Returns the label texts and the places of the lines.
    """
    colors, labels, places = style["colors"], [], []
    decimals = reference_decimals(data, entries, options.get("value_decimals"))
    unit = options.get("value_unit", "")
    line = {"color": colors["text_secondary"], "linewidth": _pt(1), "zorder": 1.6}
    for entry in entries or []:
        if entry == "diagonal":
            # An explicit transform keeps the two guide points out of the data limits.
            ax.axline((1.0, 1.0), (10.0, 10.0), transform=ax.transData, **line)
            continue
        if isinstance(entry, dict):
            levels = [(entry["value"], str(entry.get("label", "")))]
        elif isinstance(entry, str):
            if entry not in data.columns:
                raise ValueError("reference line %r is not a number and the chart data has no column of that name"
                                 % entry)
            label = _basic_display(options, entry)
            levels = [(level, label) for level in data[entry].dropna().unique()]
            if not levels:
                raise ValueError("empty reference column: " + entry)
        else:
            levels = [(entry, "")]
        for level, name in levels:
            place = float(level)
            places.append(place)
            text = (name + " " + (_basic_number(place, decimals, unit if along == "y" else "")
                                  if name or place != 0 else "")).strip()
            if along == "y":
                ax.axhline(place, **line)
                where = {"xy": (1.0, place), "xycoords": ("axes fraction", "data"), "xytext": (-2, 2),
                         "ha": "right", "va": "bottom"}
            else:
                ax.axvline(place, **line)
                where = {"xy": (place, 1.0), "xycoords": ("data", "axes fraction"), "xytext": (3, -2),
                         "ha": "left", "va": "top"}
            if text:
                labels.append(ax.annotate(text, textcoords="offset points", fontsize=style["font_size_min_pt"],
                                          color=colors["text_secondary"], **where))
    return labels, places


def _scatter_margin(ax, values, kind, upright, style):
    """A thin picture of one variable's distribution beside the main panel: bins or a density curve."""
    colors = style["colors"]
    values = values[np.isfinite(values)]
    if kind == "density" and len(values) > 1 and values.std() > 0:
        width = values.std(ddof=1) * len(values) ** (-0.2)              # Scott's rule (scipy's default)
        grid = np.linspace(values.min(), values.max(), SCATTER_KDE_POINTS)
        curve = np.exp(-0.5 * ((grid[None, :] - values[:, None]) / width) ** 2).sum(axis=0)
        if upright:
            ax.fill_betweenx(grid, curve, color=colors["context"], linewidth=0)
        else:
            ax.fill_between(grid, curve, color=colors["context"], linewidth=0)
    else:
        counts, edges = np.histogram(values, bins="auto")
        ax.stairs(counts, edges, fill=True, color=colors["context"], orientation="horizontal" if upright else "vertical")
    ax.axis("off")


def _scatter_panel(fig, ax, table, data, fields, options, style, look):
    """One panel: the dots and what the options add to them. Returns the optional texts, most important first."""
    colors, words = style["colors"], dict(SCATTER_WORDS, **(options.get("words") or {}))
    x_name, y_name, label_name = fields["x"], fields["y"], fields.get("label")
    xs, ys = table[x_name].astype(float).to_numpy(), table[y_name].astype(float).to_numpy()
    rows = table.index.to_numpy()
    chosen, hollow = look["chosen"][rows], look["hollow"][rows]
    first, second = [], []                              # optional texts: first are kept before second

    # ---- lines under the dots: references, splits, bands, fits
    edges, cuts = _scatter_reference_lines(ax, data, options.get("x_reference_lines"), "x", style, options)
    levels, _places = _scatter_reference_lines(ax, data, options.get("reference_lines"), "y", style, options)
    second += edges + levels
    if options.get("quadrant_lines"):
        ax.margins(y=0.18)
        splits = []
        for role, along, given in (("x_split", "x", cuts), ("y_split", "y", _places)):
            if given:
                splits.append(given[0])
                continue
            column = _scatter_given(fields, role, "the %s position of the quadrant line" % along)
            texts, at = _scatter_reference_lines(ax, data, [column], along, style, options)
            second += texts
            splits.append(at[0])
        if fields.get("quadrant"):
            for name, part in table.dropna(subset=[fields["quadrant"]]).groupby(fields["quadrant"], sort=False):
                right = float(part[x_name].astype(float).mean()) >= splits[0]
                top = float(part[y_name].astype(float).mean()) >= splits[1]
                first.append(ax.annotate(str(name), (0.99 if right else 0.01, 0.98 if top else 0.02),
                                         xycoords="axes fraction", ha="right" if right else "left",
                                         va="top" if top else "bottom", fontsize=style["font_size_min_pt"],
                                         color=colors["text_secondary"]))
    if options.get("median_lines"):
        rule = {"color": colors["text_secondary"], "linewidth": _pt(1), "zorder": 1.6}
        ax.axvline(float(np.median(xs)), **rule)
        ax.axhline(float(np.median(ys)), **rule)
        second.append(ax.annotate(words["median"], (1.0, float(np.median(ys))), xycoords=("axes fraction", "data"),
                                  xytext=(-2, 2), textcoords="offset points", ha="right", va="bottom",
                                  fontsize=style["font_size_min_pt"], color=colors["text_secondary"]))
    by_x = np.argsort(xs, kind="stable")
    pieces = [by_x]
    if options.get("split_fit_at_reference") and cuts:
        pieces = [by_x[xs[by_x] < cuts[0]], by_x[xs[by_x] >= cuts[0]]]
    banded = options.get("band", "none") != "none" or options.get("funnel_limits")
    vertical = options.get("funnel_axis") == "y" and options.get("funnel_limits")
    if vertical:
        ax.invert_yaxis()
        ax.set_ylim(max(ys) + (max(ys) or 1) * (MARKER_PX + RING_PX) / style["height_px"], 0)
        pieces = [np.argsort(ys)]
    if banded:
        lowers, uppers = _scatter_columns(data, fields, "lower"), _scatter_columns(data, fields, "upper")
        if not lowers or len(lowers) != len(uppers):
            raise ValueError("scatter: a band or funnel limits must come with the data (fields['lower'] and "
                             "fields['upper'] name their columns); the drawing function does not compute them")
        for level, (lower, upper) in enumerate(zip(lowers, uppers)):
            low, high = table[lower].astype(float).to_numpy(), table[upper].astype(float).to_numpy()
            for piece in pieces:
                piece = piece[np.isfinite(low[piece]) & np.isfinite(high[piece])]
                if options.get("funnel_limits"):
                    for side in (low, high):
                        coords = (side[piece], ys[piece]) if vertical else (xs[piece], side[piece])
                        # At zero standard error both confidence limits meet the pooled estimate.
                        if vertical and len(cuts) == 1 and len(piece) and ys[piece[0]] > 0:
                            coords = (np.r_[cuts[0], coords[0]], np.r_[0, coords[1]])
                        ax.plot(*coords, color=colors["text_secondary"], linewidth=_pt(1), zorder=1.7)
                else:
                    ax.fill_between(xs[piece], low[piece], high[piece], color=colors["text_secondary"],
                                    alpha=SCATTER_BAND_ALPHA, linewidth=0, zorder=1.4)
            shares = options.get("limit_levels") or SCATTER_LIMIT_LEVELS
            if options.get("funnel_limits") and level < len(shares) and len(by_x):
                end = int(np.argmax(ys)) if vertical else by_x[np.isfinite(high[by_x])][-1]
                second.append(ax.annotate(_basic_number(shares[level], 0 if float(shares[level]).is_integer() else 1,
                                                        "%"), (high[end], ys[end]) if vertical else (xs[end], high[end]), xytext=(-2, 2),
                                          textcoords="offset points", ha="right", va="bottom",
                                          fontsize=style["font_size_min_pt"], color=colors["text_secondary"]))
    for role, option, shade in (("fit", options.get("fit", "none") != "none", colors["text_primary"]),
                                ("smooth", options.get("smoother"), colors["text_secondary"])):
        if not option:
            continue
        curve = table[_scatter_given(fields, role, "the fitted line" if role == "fit" else "the smooth line")]
        curve = curve.astype(float).to_numpy()
        for piece in pieces:
            piece = piece[np.isfinite(curve[piece])]
            line_x, line_y = xs[piece], curve[piece]
            if role == "fit" and fields.get("slope") and len(pieces) == 2 and len(piece):
                # Carry each local linear fit to the cutoff without adding a fictitious observed bin.
                left = line_x[-1] < cuts[0]
                end = -1 if left else 0
                slope = float(table[fields["slope"]].iloc[piece[end]])
                at_cut = line_y[end] + slope * (cuts[0] - line_x[end])
                insert = len(piece) if left else 0
                line_x = np.insert(line_x, insert, cuts[0])
                line_y = np.insert(line_y, insert, at_cut)
            ax.plot(line_x, line_y, color=shade, linewidth=_pt(2), zorder=2.6)
    if options.get("frontier_line"):
        on_line = table[_scatter_given(fields, "frontier", "which points are on the frontier")]
        on_line = on_line.fillna(False).astype(bool).to_numpy()
        piece = by_x[on_line[by_x]]
        ax.plot(xs[piece], ys[piece], color=colors["text_primary"], linewidth=_pt(2), zorder=1.9)
    if options.get("connect"):
        path = np.argsort(table[fields["order"]].to_numpy(), kind="stable") if fields.get("order") \
            else np.arange(len(table))
        ax.plot(xs[path], ys[path], color=colors["accent"] if not look["emphasis"] else colors["context_line"],
                linewidth=_pt(2), zorder=1.9)
        if options.get("direction_arrows") and len(path) > 1:
            step = max(1, (len(path) - 1) // 12)                        # at most a dozen arrow heads
            for start, stop in list(zip(path[:-1], path[1:]))[::step]:
                ax.annotate("", (xs[start] + 0.6 * (xs[stop] - xs[start]), ys[start] + 0.6 * (ys[stop] - ys[start])),
                            xytext=(xs[start] + 0.4 * (xs[stop] - xs[start]), ys[start] + 0.4 * (ys[stop] - ys[start])),
                            arrowprops={"arrowstyle": "-|>", "color": colors["text_primary"], "linewidth": 0,
                                        "shrinkA": 0, "shrinkB": 0, "mutation_scale": _pt(12)})
        if fields.get("order") and len(path):
            for spot, side in ((path[0], "right"), (path[-1], "left")):
                first.append(ax.annotate(str(table[fields["order"]].to_numpy()[spot]), (xs[spot], ys[spot]),
                                         xytext=((1 if side == "left" else -1) * _pt(MARKER_PX / 2 + LABEL_GAP_PX), 0),
                                         textcoords="offset points", ha=side, va="center",
                                         fontsize=style["font_size_pt"]))

    if options.get("zero_line"):
        ax.axhline(0, color=colors["axis"], linewidth=_pt(1), zorder=1.6)

    # ---- the dots
    spread_x = spread_y = 0.0
    if options.get("jitter") and len(xs):                               # an even spread, no random draw
        count = np.arange(1, len(xs) + 1)
        spread_x = ((count * 0.6180339887498949) % 1.0 - 0.5) * 0.02 * (np.ptp(xs) or 1.0)
        spread_y = ((count * 0.7548776662466927) % 1.0 - 0.5) * 0.02 * (np.ptp(ys) or 1.0)
    dots = dict(_dot_style(style), alpha=0.5 if options.get("opacity", "full") == "reduced" else None,
                rasterized=bool(options.get("rasterize_points")))
    if len(xs) * (MARKER_PX + RING_PX) ** 2 > SCATTER_CROWDED_SHARE * ax.bbox.width * ax.bbox.height * (
            PX_PER_INCH / fig.dpi) ** 2:
        dots.update(alpha=SCATTER_CROWDED_ALPHA, linewidths=_pt(RING_PX / 4))
    mapped = None
    for marker in dict.fromkeys(look["marker"][rows]):
        for front in (False, True):
            pick = (look["marker"][rows] == marker) & (chosen == front)
            if not pick.any():
                continue
            where = (xs[pick] + (spread_x[pick] if options.get("jitter") else 0.0),
                     ys[pick] + (spread_y[pick] if options.get("jitter") else 0.0))
            if look["measure"] is not None:
                mapped = ax.scatter(*where, c=look["measure"][rows][pick], cmap=look["ramp"], norm=look["norm"],
                                    marker=marker, zorder=3 if front else 2, **dots)
                continue
            shades = np.array(look["shade"], dtype=object)[rows][pick]
            solid = ~hollow[pick]
            if solid.any():
                ax.scatter(where[0][solid], where[1][solid], c=list(shades[solid]), marker=marker,
                           zorder=3 if front else 2, **dots)
            if (~solid).any():                                          # flagged rows: an open marker
                ax.scatter(where[0][~solid], where[1][~solid], facecolors=colors["surface"],
                           edgecolors=list(shades[~solid]), linewidths=_pt(2), marker=marker,
                           s=dots["s"], zorder=3 if front else 2, alpha=dots["alpha"])
    if options.get("group_means"):
        key = fields.get("group") or x_name
        centre = table.groupby(key, sort=False)[[x_name, y_name]].mean()
        ax.scatter(centre[x_name], centre[y_name], marker="D", color=colors["text_primary"], zorder=3.5,
                   edgecolors=colors["surface"], linewidths=_pt(RING_PX), s=_pt(MARKER_PX + 2 * RING_PX) ** 2)
    if options.get("rug"):
        ax.plot(xs, np.zeros(len(xs)), "|", transform=ax.get_xaxis_transform(), color=colors["text_secondary"],
                markersize=_pt(MARKER_PX), markeredgewidth=_pt(1), alpha=0.5, clip_on=False, zorder=2)
    for name in options.get("mark_points") or []:
        if name not in table.columns:
            raise ValueError("scatter: marked point %r is not a column of the chart data" % name)
        hit = table[name].fillna(False).astype(bool).to_numpy()
        ax.scatter(xs[hit], ys[hit], facecolors="none", edgecolors=colors["text_primary"], linewidths=_pt(2),
                   s=_pt(MARKER_PX + 4 * RING_PX) ** 2, zorder=3.6)
        if hit.sum() > 1:
            first.append(ax.annotate(_basic_display(options, name),
                                     (0.5, 0.5), xycoords="axes fraction", ha="center", va="center",
                                     fontsize=style["font_size_min_pt"]))
            continue
        first += [ax.annotate(_basic_display(options, name), (xs[spot], ys[spot]),
                              xytext=(_pt(MARKER_PX / 2 + LABEL_GAP_PX),) * 2, textcoords="offset points",
                              ha="left", va="bottom", fontsize=style["font_size_pt"]) for spot in np.flatnonzero(hit)]

    # ---- names beside the dots: the emphasised ones, or every row when label_points is "all"
    if label_name:
        named = np.ones(len(table), dtype=bool) if options.get("label_points", "none") == "all" else chosen
        if fields.get("selected"):
            named = named | table[fields["selected"]].fillna(False).astype(bool).to_numpy()
        offset = _pt(MARKER_PX / 2 + LABEL_GAP_PX)
        texts = table[label_name].astype(str).str.replace("_", " ", regex=False).to_numpy()
        for spot in np.argsort(~chosen, kind="stable"):                 # emphasised names are kept first
            if named[spot]:
                first.append(ax.annotate(texts[spot], (xs[spot], ys[spot]), xytext=(offset, offset),
                                         textcoords="offset points", ha="left", va="bottom",
                                         fontsize=style["font_size_pt"]))
    return first + second, mapped


def _scatter_screening_table(ax, table, fields, style):
    """Show the problem region in order of increasing capability."""
    flagged = table.loc[table[fields["selected"]].fillna(False).astype(bool)]
    ranked = flagged.sort_values(fields["y"], kind="stable")
    ax.set_axis_off()
    # One header and one minimum-size text line per process, with half a line of leading.
    step = 1.5 * style["font_size_min_pt"] * PX_PER_INCH / 72 / (ax.get_position().height * style["height_px"])
    headers = ["Process", "X", "Y"]
    rows = [(str(name).replace("_", " "), format_number(x, 2), format_number(y, 2))
            for name, x, y in ranked[[fields["label"], fields["x"], fields["y"]]].itertuples(index=False, name=None)]
    for index, cells in enumerate([headers, *rows]):
        y = 1 - step * (index + 1)
        if y < 0:
            raise ValueError("Selected processes do not fit the screening table")
        for x, value in zip((0, .72, 1), cells):
            ax.text(x, y, value, transform=ax.transAxes, ha="left" if x == 0 else "right", va="center",
                    fontsize=style["font_size_min_pt"], weight="bold" if not index else "normal",
                    color=style["colors"]["accent" if not index else "text_primary"])


@archetype("scatter")
def draw_scatter(data, fields, options, style):
    """One dot per row for two measures; lines, bands, splits and margins are options.

    fields   x, y; label (optional: a name per row); group (optional: colour by group); color (optional:
             a third measure on the sequential ramp); shape (optional: marker by category); flag (optional:
             true rows get an open marker); order (optional: the order in which `connect` joins the rows)
             Lines and marks that an analysis produces come with the data, never from this function:
             fit, smooth (y of the fitted / smooth line at each row's x); lower, upper (band or funnel
             limits: one column each or several); fit_label (text: method and coefficient);
             slope (optional local slope extending each split fit to the cutoff);
             band_label (text: what the band is); frontier (true on frontier points);
             x_split, y_split (quadrant line positions); quadrant (the quadrant's name on its rows)
    options  emphasis   list of labels or groups drawn in the accent colour (the rest turn gray);
                        emphasised rows with a label get that label beside the dot
             label_points  "all" names every row (names that would collide are left out);
                           "selected" / "outliers" name the emphasised rows (also the default)
             color_by   "third_measure" requires the color field; "category" the group field
             fit, smoother   draw the fit / smooth column as a line (any fit other than "none")
             band       "confidence" or "prediction": shade lower..upper; needs band_label (option or column)
             funnel_limits, limit_levels   draw lower/upper as limit lines, named by their percent levels
             split_fit_at_reference   break the lines at the first x reference line
             reference_lines, x_reference_lines   numbers, {"value", "label"}, column names, or "diagonal"
             quadrant_lines, median_lines, group_means, frontier_line, connect, direction_arrows, rug
             mark_points   names of columns that are true on the rows to ring and name
             x_scale, y_scale   "log"; equal_axes (same range and scale); axis_ticks False hides tick values
             jitter (an even spread without a random draw), opacity "reduced", rasterize_points
             marginals  "histogram" or "density": thin distributions above and to the right
             facet_by_group   one panel per group, same axes (at most 6 groups)
             x_label, y_label   axis texts (default: the column names; axis_label_suffix is part of them)
             value_decimals, value_unit   how y values are printed (see format_number); words
    Groups without emphasis get the categorical colours and a legend above the plot.
    ellipse uses precomputed center_x, center_y, width, height, angle (degrees), interval_level per group.
    """
    x_name, y_name = fields["x"], fields["y"]
    label_name, group_name = fields.get("label"), fields.get("group")
    color_name, shape_name, flag_name = fields.get("color"), fields.get("shape"), fields.get("flag")
    if options.get("ellipse"):
        params = ["center_x", "center_y", "width", "height", "angle", "interval_level"]
        if not set(params).issubset(data) or data["interval_level"].nunique() != 1:
            raise ValueError("scatter: ellipse parameters and one level must come with the data")
        level = float(data["interval_level"].dropna().iloc[0])
        if not 0 < level < 1:
            raise ValueError("scatter: invalid ellipse level")
    table = data.dropna(subset=[x_name, y_name]).reset_index(drop=True)
    for name, scale in ((x_name, options.get("x_scale", "linear")), (y_name, options.get("y_scale", "linear"))):
        if scale == "log" and (table[name].astype(float) <= 0).any():
            raise ValueError("scatter: a log axis cannot show the values at or below zero in %r" % name)
    emphasis = {str(item) for item in options.get("emphasis") or []}
    colors = style["colors"]
    faceted = bool(options.get("facet_by_group")) and group_name
    groups = list(dict.fromkeys(table[group_name])) if group_name else []
    if faceted and len(groups) > SCATTER_MAX_PANELS:
        raise ValueError("scatter: %d groups are too many panels for one picture (at most %d)"
                         % (len(groups), SCATTER_MAX_PANELS))
    if options.get("color_by") == "third_measure" and not color_name:
        raise ValueError("scatter: color_by third_measure needs the color field")

    # ---- how each row looks
    chosen = np.zeros(len(table), dtype=bool)
    for name in (label_name, group_name):
        if name and emphasis:
            chosen |= table[name].astype(str).isin(emphasis).to_numpy()
    look = {"chosen": chosen, "emphasis": bool(emphasis), "measure": None, "ramp": None, "norm": None,
            "hollow": table[flag_name].fillna(False).astype(bool).to_numpy() if flag_name
            else np.zeros(len(table), dtype=bool),
            "marker": np.full(len(table), "o", dtype=object)}
    shapes = list(dict.fromkeys(table[shape_name])) if shape_name else []
    if len(shapes) > len(SCATTER_MARKERS):
        raise ValueError("scatter: %d shapes but only %d markers stay apart" % (len(shapes), len(SCATTER_MARKERS)))
    for shape, marker in zip(shapes, SCATTER_MARKERS):
        look["marker"][(table[shape_name] == shape).to_numpy()] = marker
    group_shades = {}
    if emphasis:
        look["shade"] = [colors["accent"] if hit else colors["context"] for hit in chosen]
    elif color_name:
        look["measure"] = table[color_name].astype(float).to_numpy()
        look["ramp"] = matplotlib.colors.LinearSegmentedColormap.from_list("theme_sequential", colors["sequential"])
        look["norm"] = matplotlib.colors.Normalize(np.nanmin(look["measure"]), np.nanmax(look["measure"]))
    elif group_name and not faceted:
        group_shades = dict(zip(groups, series_colors(style, groups, group_name)))
        look["shade"] = [group_shades[group] for group in table[group_name]]
    else:
        look["shade"] = [colors["accent"]] * len(table)

    # ---- panels
    fig, ax = new_axes(style, grid="both")
    margins = options.get("marginals", "none")
    top = side = None
    if faceted:
        ax.remove()
        panels = list(np.atleast_1d(fig.subplots(1, len(groups), sharex=True, sharey=True)))
        for panel in panels:
            _scatter_quiet(panel, True)
    elif margins != "none":
        ax.remove()
        grid = fig.add_gridspec(2, 2, width_ratios=[6, 1], height_ratios=[1, 6])
        ax = fig.add_subplot(grid[1, 0])
        _scatter_quiet(ax, True)
        top, side = fig.add_subplot(grid[0, 0], sharex=ax), fig.add_subplot(grid[1, 1], sharey=ax)
        panels = [ax]
    else:
        panels = [ax]
        if options.get("quadrant_lines") and options.get("label_points") == "selected" and fields.get("selected"):
            grid = fig.add_gridspec(1, 2, width_ratios=[2, 1])
            ax.set_subplotspec(grid[0])
            _scatter_screening_table(fig.add_subplot(grid[1]), table, fields, style)
    for panel in panels:
        if options.get("x_scale", "linear") == "log":
            panel.set_xscale("log")
            panel.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        if options.get("y_scale", "linear") == "log":
            panel.set_yscale("log")
            panel.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())

    optional, mapped = [], None
    for index, panel in enumerate(panels):
        part = table[table[group_name] == groups[index]] if faceted else table
        if options.get("ellipse"):
            parts = part.groupby(group_name, observed=True, sort=False) if group_name else [(None, part)]
            for group, points in parts:
                contour = points[params].dropna().drop_duplicates()
                if len(contour) != 1:
                    raise ValueError("scatter: expected one ellipse per group")
                cx, cy, width, height, angle, _ = contour.iloc[0].to_numpy(float)
                if not np.isfinite([cx, cy, width, height, angle]).all() or min(width, height) <= 0:
                    raise ValueError("scatter: invalid ellipse geometry")
                shade = group_shades.get(group, colors["accent"])
                panel.add_patch(matplotlib.patches.Ellipse((cx, cy), width, height, angle=angle,
                                                           fill=False, edgecolor=shade, lw=2))
                panel.scatter(cx, cy, marker="X", s=100, color=shade, edgecolor=colors["surface"], zorder=4)
        texts, drawn = _scatter_panel(fig, panel, part, data, fields, options, style, look)
        optional += texts
        mapped = drawn if drawn is not None else mapped
        if faceted:
            panel.annotate(str(groups[index]), (0.5, 1.0), xycoords="axes fraction", xytext=(0, _pt(LABEL_GAP_PX)),
                           textcoords="offset points", ha="center", va="bottom", fontsize=style["font_size_pt"])
        if options.get("y_scale", "linear") == "log":
            panel.yaxis.set_major_locator(matplotlib.ticker.LogLocator(subs=[1, 2, 5]))
            _scatter_auto_ticks(panel.yaxis)
        else:
            panel.yaxis.set_major_formatter(_number_formatter(options, style))
        if options.get("x_scale") == "log":
            lo, hi = panel.get_xlim()
            ticks = [tick for tick in panel.get_xticks() if lo <= tick <= hi]
            if len(ticks) < 2:
                ticks = np.geomspace(lo, hi, 4)
            panel.xaxis.set_major_locator(matplotlib.ticker.FixedLocator(ticks))
        _scatter_auto_ticks(panel.xaxis)
        if options.get("equal_axes"):
            low = min(panel.get_xlim()[0], panel.get_ylim()[0])
            high = max(panel.get_xlim()[1], panel.get_ylim()[1])
            panel.set_xlim(low, high)
            panel.set_ylim(low, high)
            panel.set_aspect("equal")
        if options.get("axis_ticks", True) is False:
            panel.tick_params(labelbottom=False, labelleft=False)
            panel.grid(False)
        if index == 0:
            panel.set_xlabel(options.get("x_label") or _basic_display(options, x_name), fontsize=style["font_size_min_pt"])
    if top is not None:
        _scatter_margin(top, table[x_name].astype(float).to_numpy(), margins, False, style)
        _scatter_margin(side, table[y_name].astype(float).to_numpy(), margins, True, style)
    ylabel = options.get("y_label") or _basic_display(options, y_name)
    if faceted:
        if ylabel:
            panels[0].annotate(ylabel, (0.0, 1.0), xycoords="axes fraction",
                               xytext=(0, _pt(LABEL_GAP_PX) + style["font_size_pt"] + 4),
                               textcoords="offset points", ha="left", va="bottom", annotation_clip=False,
                               fontsize=style["font_size_min_pt"], color=style["colors"]["text_secondary"])
    else:
        _label_above_axis(top if top is not None else panels[0], ylabel, style)

    # ---- what colours, shapes and bands mean
    handles, names = [], []
    if options.get("ellipse"):
        handles.append(matplotlib.lines.Line2D([], [], marker="X", color=colors["text_primary"]))
        names.append(f"{level:.0%} covariance ellipse and centre")
    if flag_name and look["hollow"].any():
        handles.append(matplotlib.lines.Line2D([], [], marker="o", linestyle="", color=colors["accent"],
                                               markerfacecolor=colors["surface"], markersize=_pt(MARKER_PX)))
        names.append(_basic_display(options, flag_name))
    if fields.get("fit_label") and options.get("fit", "none") != "none":
        for note in table[fields["fit_label"]].dropna().unique():
            handles.append(matplotlib.lines.Line2D([], [], color=colors["text_primary"]))
            names.append(str(note))
    if group_shades:
        handles += [matplotlib.lines.Line2D([], [], linestyle="", marker="o", markersize=_pt(MARKER_PX), color=shade)
                    for shade in group_shades.values()]
        names += [str(group) for group in group_shades]
    if shapes:
        handles += [matplotlib.lines.Line2D([], [], linestyle="", marker=marker, markersize=_pt(MARKER_PX),
                                            color=colors["text_secondary"])
                    for _shape, marker in zip(shapes, SCATTER_MARKERS)]
        names += [str(shape) for shape in shapes]
    if options.get("band", "none") != "none":
        said = options.get("band_label") or (list(dict.fromkeys(data[fields["band_label"]].dropna().astype(str)))
                                             if fields.get("band_label") else [])
        said = [said] if isinstance(said, str) else list(said)
        if not said:
            raise ValueError("scatter: a band is drawn only with its kind written on the picture (for example "
                             "'95% confidence band'): give it in options['band_label'] or a band_label column")
        handles += [matplotlib.patches.Patch(facecolor=colors["text_secondary"], alpha=SCATTER_BAND_ALPHA * 2,
                                             edgecolor="none") for _text in said]
        names += said
    for columns in range(min(len(handles), 4), 0, -1):                 # as many columns as fit the width
        legend = fig.legend(handles, names, loc="outside upper left", ncols=columns)
        fig.draw_without_rendering()
        if columns == 1 or legend.get_window_extent().x1 <= fig.bbox.x1:
            break
        legend.remove()
    if mapped is not None:
        bar = fig.colorbar(mapped, ax=panels + ([side] if side is not None else []), shrink=0.7, aspect=18,
                           pad=0.02, anchor=(0.0, 1.0))
        bar.outline.set_visible(False)
        bar.solids.set_alpha(1.0)
        bar.ax.tick_params(length=0, labelsize=style["font_size_min_pt"])
        _scatter_auto_ticks(bar.ax.yaxis)
        bar.ax.set_title(_basic_display(options, color_name), fontsize=style["font_size_min_pt"], color=colors["text_secondary"],
                         loc="right", pad=_pt(2 * LABEL_GAP_PX))
    if options.get("equal_axes") and "diagonal" in options.get("reference_lines", []):
        # Matching ticks near the origin can collide. Preserve space for
        # annotations when the existing tick padding already clears them.
        fig.draw_without_rendering()
        visible = set(_scatter_texts(fig))
        for panel in panels:
            x_boxes = [t.get_window_extent() for t in panel.xaxis.get_majorticklabels() if t in visible]
            y_boxes = [t.get_window_extent() for t in panel.yaxis.get_majorticklabels() if t in visible]
            if any(x.fully_overlaps(y) for x in x_boxes for y in y_boxes):
                panel.tick_params(axis="x", pad=style["font_size_min_pt"])
        # Let the equal-aspect panels settle after adjusting tick padding.
        fig.draw_without_rendering()
    for panel in panels:
        notes = [t for t in optional if t.axes is panel and t.anncoords == "offset points"]
        place_annotations(panel, notes, LABEL_GAP_PX)
    _scatter_keep_readable(fig, optional)
    return fig
